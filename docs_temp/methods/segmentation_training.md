# Segmentation CNN training (developer notes)

How the ARM2 segmentation networks are trained: the training stack and what its 2026-11
reviews changed, the fine-tuning recipe, monitoring, and the T1w v4 and T2w models. For
maintainers. How the models are used at inference (passes, template prior, model choice,
the T2w-only path): `cnn_segmentation_design.md`. User-facing: `docs/processing.rst`
("Skull stripping and segmentation").

Code: `src/fastsurfer_nn/training/` (step1 split, step2 HDF5, step3 + `trainer.py`),
`data_loader/{dataset,loader,gpu_augment}.py`, `utils/{monitor,lr_scheduler,metrics,checkpoint}.py`,
`scripts/{run_training_pipeline.sh,make_training_yaml.py,evaluate_checkpoint.py,training_dashboard.py}`.
Training data: `macaque/monkey_unet_prep` (its README). Tests: `tests/test_fastsurfer_training*.py`.

## 1. Terminology: sparse and dense labels

* **sparse** = atlas label IDs as stored in label NIfTIs and the ColorLUT (0, 2, 16, 1002, 502, -1, -1501 ...).
* **dense** = contiguous network class indices 0..N-1, 0 = background. ARM2: N = 71 bilateral
  (axial/coronal), 36 hemisphere-merged (sagittal, by `key_nohemi`).

Not the TensorFlow sense (sparse = integer class, dense = one-hot). The HDF5 `aseg_dataset`
holds dense labels; `AtlasConfig` region sets hold sparse IDs; `AtlasManager.to_dense /
dense_to_sparse / dense_ids_of / cortex_dense / dense_class_names(plane)` convert per plane.
The checkpoint key `dense_to_sparse_mapping` (bilateral) is unchanged; sagittal checkpoints
also store `bilateral_dense_to_sagittal_dense`, which inference prefers over rebuilding
the mapping from the runtime roiinfo.

## 2. What was wrong and what changed

Two reviews of the training stack (2026-11); all fixes shipped in 4.0.0.

| Problem | Effect | Fix |
|---|---|---|
| `tio.Compose(dict)` | every augmentation ran with p = 1; `AUG_PROBABILITIES` ignored | per-transform `p=` (CPU path); GPU path samples per slice |
| CPU path: Gaussian scale jitter at p = 1; torchio bias field got `(0.3, 0.7)` = U(0.3, 0.7) | CPU ≠ GPU augmentation | jitter gated by `AUG_PROBABILITIES.Gaussian`; bias coefficients U(−max, max) on both |
| cortex weight mask matched sparse cortex IDs against dense labels; `cortex_labels` contained 0 | "thin cortex" weights landed on background and dense classes 2/16/50 | `cortex_dense(plane)`, 0 removed |
| HDF5 stored the ORIGINAL header zooms (pre-conform, original axis order) | wrong VINN scale input for anisotropic sources (uwmadison 0.27×0.5, UNC 0.55×0.8) | conformed zooms |
| `PRETRAINED_MODEL` path stale (`brainana/fastsurfer_nn/...`); load error caught and logged | would train from random weights | load failure raises; bare names resolve in `pretrained_model/` |
| `PRETRAINED_MODEL` with a stale directory silently fell back to `pretrained_model/` | could fine-tune from a different file than written | fallback only for a bare file name; provenance records `pretrained_sha256` |
| tensorboard not installed; `SummaryWriter=None` then called | training crashed at start | TensorBoard and `training_metrics.csv` dropped; the monitor files are the only log |
| step 1 commented out; step 2 used all subjects when no split | train = val (leak); split also by session, not animal | split mandatory, by animal, never silently replaced |
| step2 returned "all subjects already processed" before the stale-source and split cleanup | a subject moved to val stayed in the train HDF5 | cleanup always runs on an existing file; stale subjects are reprocessed only if still in the split; `sources` attr pruned; trainer refuses train ∩ val ≠ ∅ |
| `scheduler.step(epoch + it/len)` with `T_ZERO: 500` | T_ZERO counted in epochs: LR never restarted, stayed ~2e-3 | one fractional-epoch scheduler; new `cosine` (warmup + decay) |
| resume looked in `checkpoints/<EXPR_NUM>/`, epoch saved +1 and restored +1 | resume found nothing / skipped 2 epochs; early-stop state lost | flat folder, `checkpoint_format: 2`, trainer state saved |
| resume restarted the GPU-augmentation and site-sampler generators | not an exact continuation | trainer_state `rng`: python/numpy/torch/CUDA, GpuAugment and WeightedRandomSampler generators, fp16 GradScaler; an early-stopped run stays stopped. Shuffle order with loader workers is still not bit-identical (worker seeds) |
| fresh run (no `--resume`) into an OUTPUT_DIR with old `Epoch_*` | kept-last-3 pruning deleted the new epoch 1 (list `[1,38,39,40]`), `Best_training_state.pkl` overwritten | step3/trainer refuse such a folder (use `--resume` or a new `--output_dir`); pruning only touches epochs ≤ the current one; `--profile` writes only `monitor/profile.json` (no config, status, metrics) |
| best checkpoint by val Dice, early stopping by val loss | two criteria disagree | one `SELECTION_METRIC` (default per-subject 3-D Dice) |
| val loss ~2× train loss | val batches are ordered slices of one subject: absent classes score Dice-loss ≈ 1 | not a bug of the loss; val loss is not comparable to train loss, so it no longer selects |
| plot LUT from `get_labels()` (background LAST) | all colours shifted by one class | dense→sparse per plane |
| h5py handle opened in the main process (snapshot slices) inherited by forked val workers | shared HDF5 handle across processes | handle reopened when the pid changes |
| HDF5 float32 + gzip, 8 GB chunk cache per worker × 12 workers | ~1.8 MB/slice, gzip CPU, page cache blow-up risk | uint8 / uint8 / float16, lzf, 1 slice per chunk (~0.32 MB/slice); 64 MB cache |
| `DiceScore` built two B×65536×C one-hots per iteration + 0.5 s background `.item()` thread | GPU time and syncs | `DiceAccumulator` (bincount) |

`utils.checkpoint.make_shipped_checkpoint(src, dst)` writes a release copy with only
`model_state`, `config`, `atlas_metadata` (provenance inside); inference and fine-tuning read it.
Removed: `TRAIN.RESUME_EXPR_NUM`, `TRAIN.NUM_STEPS`, `TRAIN.EARLY_STOPPING_MODE` (YAMLs that set
them fail to load), the `T1w_ARM2_*_ras.yaml` configs, unused metric/plot helpers.

Not changed: network, loss (Dice + weighted CE), preprocessing (`conform`: LIA, finest voxel,
uint8 0-255 with the 2.5×p99 centre cap). The `channels_last` and `torch.compile` options exist
but are off (both slower here, §3).

## 3. Speed

The bottleneck was the data side: ~2.3 s/iteration (batch 16) in Dec 2025 runs, ~30 min per
epoch (744 iterations), from CPU torchio augmentation at p = 1 (bias field is expensive) and
gzip float32 HDF5 reads.

Profile on the new stack (A6000, batch 16, 256², coronal, `step3 --profile`):

| | s/iter | data wait | note |
|---|---|---|---|
| GPU augmentation, bf16 | 0.52 | 0.02 % | default |
| CPU torchio augmentation (fixed p), bf16 | 0.57 | 13 % | 3 workers |
| network only, fp32 | 0.69 | – | microbenchmark |
| network only, bf16 | 0.44 | – | |
| bf16 + channels_last | 0.51 | – | 71 filters (not a multiple of 8) |
| bf16 + torch.compile | 0.47 | – | recompiles in the interpolation layer |

The remaining time is the network itself (convolutions, maxout, batch norm at 256² with 71
filters); the architecture is fixed when fine-tuning. VINN groups samples by scale factor in
Python, so scale factors stay on the CPU (GPU tensors would sync on every comparison).

## 4. Recipe (fine-tuning, `scripts/make_training_yaml.py`)

MODEL and DATA.{PLANE, CLASS_OPTIONS, SIZES, PADDED_SIZE, PREPROCESSING} are copied from the
starting checkpoint; the rest:

* AdamW, LR 1e-3 (batch 16), 1-epoch warmup from 10 %, cosine to 1e-5 over 40 epochs.
* Augmentation on the GPU: scale 0.85–1.15 (p 0.8), rotation ±10° (0.5), translation ±15 px (0.8),
  bias field order 3, |c| ≤ 0.5 (0.6), gamma log ±0.2 (0.3), noise σ ≤ 0.03 (0.2).
* Selection and early stopping: mean per-subject foreground Dice, patience 10 after 5 epochs.
* bf16 autocast; loss in fp32.

## 5. Monitoring

`TrainingMonitor` writes `<OUTPUT_DIR>/monitor/{metrics.jsonl,status.json,snapshots/}`;
`python -m fastsurfer_nn.scripts.training_dashboard --root <training_output>` serves a live page
(port 8765, plotly from the installed package, offline) and `--export report.html` a static copy.

## 6. T1w v4 models (4.0.0)

The T1w ARM2 models were retrained (v4: refreshed template-atlas labels, `monkey_unet_prep`
step 4c, QC'd; 131 train / 38 val animals, site-balanced, UNC neonates included; 29 held-out
test animals; recipe in `fastsurfer_nn/config/T1w_ARM2_*_lia.yaml`). Old files:
`FastSurferCNN_training/pretrained_model_bak-feb2026/`.

- Held-out test (37 sessions, labels on the image grid): mean Dice 0.803 → 0.835, better on
  37/37; cortex +0.016, subcortex +0.051, WM +0.033, CSF +0.000, mask +0.007.
- Pipeline seg step (3.3.0 image, conform once, both model sets on the same
  `desc-conform_T1w`; 30 subjects, one per dataset, `prep_test/brainana_test/dataset_T1w`):
  vs labels in scanner space (11 subjects) 0.786 → 0.818, 11/11; masks barely move (median
  mask Dice between models 0.990). Shipped step-only reproduces the full pipeline (Dice
  0.999), the noise floor.
- **Forcing pass 2 hurts v4**: 0.818 → 0.814, worse on 8/11 (v4 never saw the pre-inference
  N4 in training). So `pre_inference_n4.enabled` stays `auto`.
- The rockefeller 032116 regression (the 3.x model needed pass 2, v4 pass 1 dropped right
  lateral PFC) led to the label volume rule; its calibration is in `cnn_segmentation_design.md` 3.4.

Tools: `scripts/scratch/seg_model_compare/` (`extract_conform.py`, `run_seg_step.py` +
`run_seg_arm.sh` — the image's seg step with checkpoints or modules bind-mounted, run as
root: CUDA is unavailable to `--user` in the image; `score_labels.py`, `compare_arms.py`,
`label_ratio_calibration.py`). Data, report and figures:
`prep_test/brainana_test/preproc/T1w_seg_model_compare/`.

## 7. T2w model

### Data and labels (`macaque/monkey_unet_prep/4b_build_from_brainana.py`)

Image: the raw T2w as acquired (brainana `space-T2wScanner_T2w` = BIDS T2w).

Label: brainana's template atlas in T1w scanner space (`atlas_space-scanner`, the same source
as the T1w labels, step 4c), moved to T2w scanner space with brainana's T2w↔T1w rigid
(`from-scanner_to-T2wScanner` .h5) in one nearest-neighbour resampling (`--label-source atlas`,
the default). Not the T1w CNN segmentation: ARM2 parcels are defined by template
correspondence; a T2w model trained on CNN labels would estimate an estimate (capped by the T1w
CNN); the network averages subject-to-subject registration noise by itself; T1w and T2w models
share one ground truth. The CNN label (`--label-source cnn`) is kept only as a QC signal
(per-session agreement, `QC_order.tsv`): registration and network fail independently, so low
agreement marks a session to look at first.

- Per-session self-check: brainana's `atlas_space-T1w` pushed through the conform inverse
  (FLIRT .mat converted with `sitk_rigid_registration.fsl_mat_to_world_affine`) must reproduce
  its own `atlas_space-scanner` (brain Dice ≥ 0.99, Dice 1.000 when correct), else the session
  is skipped.
- brainana's T2w→T1w registration was checked and is fine: its `desc-T2w2T1w` QC is aligned, and in
  its conformed outputs the CNN label fits the T2w within 0–1 voxel (bright CSF shifts the T2w edge).

History: the first version (2026-11-24) trained on the CNN label and converted the FLIRT matrix
with `c3d_affine_tool -fsl2ras`, which misplaced labels when the scanner T1w (det < 0) and
conformed T1w (det > 0) differ in handedness (mcgill 032207 brain Dice 0.815; amu 032214 ~1 voxel).

### Models (4.0.0)

`T2w_seg-ARM2_{coronal,axial,sagittal}.pkl` fine-tuned from the T1w v4 checkpoints
(data `T2w_seg-ARM2_v2`, UNC capped at 100 sessions, 40 epochs; YAMLs
`src/fastsurfer_nn/config/T2w_ARM2_*_lia.yaml`). Best val Dice per view: coronal 0.714, axial
0.718, sagittal 0.742. Test, 3 views: mean 0.774 (cortex .788, subcortex .769, WM .734, CSF .700,
mask .939). Better than the T1w model run on the same T2w (0.071) on 30/30 sessions; −0.065 vs the
T1w model on the T1w of the same sessions.

The T2w templates the T2w-only path registers to: `template_zoo.md`. How the T2w model is
picked and run: `cnn_segmentation_design.md` 3.8.
