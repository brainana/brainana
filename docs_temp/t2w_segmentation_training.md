# Segmentation CNN training: 2026-11 review, T2w model (developer notes)

How the ARM2 segmentation networks are trained, what was wrong with the training stack before
2026-11, and how the T2w model was made. For maintainers. User-facing: `docs/processing.rst`.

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
also store `bilateral_dense_to_sagittal_dense`, which inference now prefers over rebuilding
the mapping from the runtime roiinfo.

## 2. What was wrong (found 2026-11) and what changed

| Problem | Effect | Fix |
|---|---|---|
| `tio.Compose(dict)` | every augmentation ran with p = 1; `AUG_PROBABILITIES` ignored | per-transform `p=` (CPU path); GPU path samples per slice |
| cortex weight mask matched sparse cortex IDs against dense labels; `cortex_labels` contained 0 | "thin cortex" weights landed on background and dense classes 2/16/50 | `cortex_dense(plane)`, 0 removed |
| HDF5 stored the ORIGINAL header zooms (pre-conform, original axis order) | wrong VINN scale input for anisotropic sources (uwmadison 0.27×0.5, UNC 0.55×0.8) | conformed zooms |
| `PRETRAINED_MODEL` path stale (`brainana/fastsurfer_nn/...`); load error caught and logged | would train from random weights | load failure raises; bare names resolve in `pretrained_model/` |
| tensorboard not installed; `SummaryWriter=None` then called | training crashed at start | TensorBoard and `training_metrics.csv` dropped (2026-11-30); the monitor files are the only log |
| step 1 commented out; step 2 used all subjects when no split | train = val (leak); split also by session, not animal | split mandatory, by animal, never silently replaced |
| `scheduler.step(epoch + it/len)` with `T_ZERO: 500` | T_ZERO counted in epochs: LR never restarted, stayed ~2e-3 | one fractional-epoch scheduler; new `cosine` (warmup + decay) |
| resume looked in `checkpoints/<EXPR_NUM>/`, epoch saved +1 and restored +1 | resume found nothing / skipped 2 epochs; early-stop state lost | flat folder, `checkpoint_format: 2`, trainer state saved |
| best checkpoint by val Dice, early stopping by val loss | two criteria disagree | one `SELECTION_METRIC` (default per-subject 3-D Dice) |
| val loss ~2× train loss | val batches are ordered slices of one subject: absent classes score Dice-loss ≈ 1 | not a bug of the loss; val loss is not comparable to train loss, so it no longer selects |
| plot LUT from `get_labels()` (background LAST) | all colours shifted by one class | dense→sparse per plane |
| HDF5 float32 + gzip, 8 GB chunk cache per worker × 12 workers | ~1.8 MB/slice, gzip CPU, page cache blow-up risk | uint8 / uint8 / float16, lzf, 1 slice per chunk (~0.32 MB/slice); 64 MB cache |
| `DiceScore` built two B×65536×C one-hots per iteration + 0.5 s background `.item()` thread | GPU time and syncs | `DiceAccumulator` (bincount) |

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

## 5. T2w model

Data: T2w images from brainana runs are already resampled onto their T1w
(`space-T1w_desc-preproc_T2w`), so the QC'd T1w ARM2 labels are used as they are
(`monkey_unet_prep/4_build_modal_set.py`; QC overlays on the T2w also catch bad T2w→T1w
registrations).

### Label source (2026-11-25): brainana's template atlas, not the CNN

The T2w label is brainana's template atlas in T1w scanner space (`atlas_space-scanner`, the same
source as the T1w label refresh), moved to T2w scanner space with brainana's T2w↔T1w rigid. Not
the T1w CNN segmentation: ARM2 parcels are defined by template correspondence; a T2w model trained
on CNN labels would estimate an estimate (capped by the T1w CNN); the network averages
subject-to-subject registration noise by itself; T1w and T2w models share one ground truth. The
CNN label is kept only as a QC signal (per-session agreement, `QC_order.tsv`): registration and
network fail independently, so low agreement marks a session to look at first.

### Label projection into T2w scanner space (2026-11-24)

Training T2w are the raw acquisitions (brainana `space-T2wScanner_T2w` = BIDS T2w). The label is
brainana's CNN ARM2 on the conformed T1w, projected conformed → T1w scanner (conform inverse:
FLIRT .mat, converted with `sitk_rigid_registration.fsl_mat_to_world_affine`) → T2w scanner
(`from-scanner_to-T2wScanner` .h5, brainana's ANTs rigid) in one nearest-neighbour resampling
(`macaque/monkey_unet_prep/4b_build_from_brainana.py`).

- A first version converted the FLIRT matrix with `c3d_affine_tool -fsl2ras`; with a scanner T1w
  of det < 0 and a conformed T1w of det > 0 that misplaced labels (mcgill 032207 brain Dice 0.815
  vs the correct route; amu 032214 ~1 voxel). `fsl_mat_to_world_affine` reproduces brainana's own
  `atlas_space-scanner` from `atlas_space-T1w` exactly (Dice 1.000), which is now a per-session
  self-check.
- brainana's T2w→T1w registration was checked and is fine: its `desc-T2w2T1w` QC is aligned, and in
  its conformed outputs the CNN label fits the T2w within 0–1 voxel (bright CSF shifts the T2w edge).

<!-- counts, split, results: filled in when training is done -->

### Second review (2026-11-30)

| Problem | Effect | Fix |
|---|---|---|
| fresh run (no `--resume`) into an OUTPUT_DIR with old `Epoch_*` | kept-last-3 pruning deleted the new epoch 1 (list `[1,38,39,40]`), `Best_training_state.pkl` overwritten | step3/trainer refuse such a folder (use `--resume` or a new `--output_dir`); pruning only touches epochs ≤ the current one; `--profile` writes only `monitor/profile.json` (no config, status, metrics) |
| step2 returned "all subjects already processed" before the stale-source and split cleanup | a subject moved to val stayed in the train HDF5 | cleanup always runs on an existing file; stale subjects are reprocessed only if still in the split; `sources` attr pruned; trainer refuses train ∩ val ≠ ∅ |
| resume restarted the GPU-augmentation and site-sampler generators | not an exact continuation | trainer_state `rng`: python/numpy/torch/CUDA, GpuAugment and WeightedRandomSampler generators, fp16 GradScaler; an early-stopped run stays stopped. Shuffle order with loader workers is still not bit-identical (worker seeds) |
| h5py handle opened in the main process (snapshot slices) inherited by forked val workers | shared HDF5 handle across processes | handle reopened when the pid changes |
| CPU path: Gaussian scale jitter at p = 1; torchio bias field got `(0.3, 0.7)` = U(0.3, 0.7) | CPU ≠ GPU augmentation | jitter gated by `AUG_PROBABILITIES.Gaussian`; bias coefficients U(−max, max) on both |
| `PRETRAINED_MODEL` with a stale directory silently fell back to `pretrained_model/` | could fine-tune from a different file than written | fallback only for a bare file name; provenance records `pretrained_sha256` |

`utils.checkpoint.make_shipped_checkpoint(src, dst)` writes a release copy with only
`model_state`, `config`, `atlas_metadata` (provenance inside); inference and fine-tuning read it.
Removed: `TRAIN.RESUME_EXPR_NUM`, `TRAIN.NUM_STEPS`, `TRAIN.EARLY_STOPPING_MODE` (YAMLs that set
them fail to load), the `T1w_ARM2_*_ras.yaml` configs, unused metric/plot helpers.

## 6. Monitoring

`TrainingMonitor` writes `<OUTPUT_DIR>/monitor/{metrics.jsonl,status.json,snapshots/}`;
`python -m fastsurfer_nn.scripts.training_dashboard --root <training_output>` serves a live page
(port 8765, plotly from the installed package, offline) and `--export report.html` a static copy.

## 7. T2w models v2 and the T2w-only path (2026-11-30)

**Models.** `T2w_seg-ARM2_{coronal,axial,sagittal}.pkl` fine-tuned from the T1w v4 checkpoints
(data `T2w_seg-ARM2_v2`, UNC capped at 100 sessions, 40 epochs; YAMLs
`src/fastsurfer_nn/config/T2w_ARM2_*_lia.yaml`). Best val Dice per view: coronal 0.714, axial
0.718, sagittal 0.742. Test, 3 views: mean 0.774 (cortex .788, subcortex .769, WM .734, CSF .700,
mask .939). Better than the T1w model run on the same T2w (0.071) on 30/30 sessions; −0.065 vs the
T1w model on the T1w of the same sessions. The per-label volume trigger (0.65) fires on 0 test
and 1 val session (UNC sub-033, 1 month, 0.53), so the T1w threshold is kept for T2w.

**Path.** `anat.primary_modality: auto` (`bids_discovery._assign_anat_roles`): per subject, a T2w
is primary when the subject has no T1w after filters; it runs the T1w chain with
`contrast="T2w"` (skull-strip model, `SEG_MODELS["T2w"]`, template prior on
`tpl-NMT2Sym_res-05_T2w`), registers to `templates._with_contrast(spec, "T2w")`, and outputs in
`space-T2w`. No surfaces. Custom templates and zoo templates without a T2w are refused in
discovery. The mask sidecar's `SegmentationModel` names the checkpoint stem.

**Templates** (`macaque/monkey_unet_prep/tools/build_t2w_template.py`):
* NMT2Sym (synthetic): `space-NMT2Sym_desc-preproc_T2w` from PRIME-DE brainana v3.1.0, one session
  per animal, minus badQC / `EXCLUDE_SUBJECTS` / T2w QC failures and the user's `QC_failed`
  marks (`unet_training_dataset/T2w_template/QC/QC.tsv`). Each image ÷ its brain median;
  outliers = r with a first-pass median < median − 3·1.4826·MAD (68 in, 7 dropped, 61 kept,
  list in `T2w_inputs.tsv`); mean; scaled so the brain p99 equals the T1w template's (float32).
  res-1: Gaussian anti-alias σ = √(s_out² − s_in²)/2.355 then cubic B-spline; res-025: B-spline.
  Brain = head × that resolution's T1w brain mask. Interior r(T1w, T2w) −0.80 to −0.84;
  r(new, old synthetic) 0.88.
* MEBRAINS: the original T2 (`res-04`, same grid as the zoo T1w); `res-05` by the same
  anti-alias + B-spline (this method reproduces the zoo res-05 T1w at r = 0.995).
* Sidecars state the source ("Synthetic … NOT an original NMT v2 template" / original MEBRAINS,
  CC BY-NC-SA).
* NMT2Sym `res-05_desc-MEBRAINS_CT` (added for 4.0.0, made by the user): the MEBRAINS CT warped
  to NMT2Sym. It has its own 168×196×140 grid, larger than the T1w's 128×156×100, so it is not
  voxel-aligned with the T1w. Re-saved float64 → float32 (max change 3e-5). Not read by the pipeline.

**End-to-end** (`dataset_T2wonly`: ucdavis032125, unc031, devT2w; anat only): NMT2Sym:res-05,
MEBRAINS:res-05 and res-04 all succeed, 1 pass, template-prior Dice 0.963–0.979, masks equal
across templates. ARM2 atlas in scanner space vs the old-template NMT2Sym run: 0.87–0.89 per
label (0.97 brain) for the new NMT2Sym T2w; 0.67–0.81 (0.91–0.95) for MEBRAINS — a different
registration, and MEBRAINS's ARM2 is itself warped from NMT2Sym.
