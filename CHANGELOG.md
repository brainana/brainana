# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **The work directory is about half the size.** Task inputs are now linked rather than copied wherever the work directory supports symlinks; elsewhere they are copied as before. Set `BRAINANA_STAGE_IN_MODE=copy` (or `symlink`) to choose. The run log shows which mode is in use.
- **Large intermediates (warps, bias fields, N4 images) are deleted from the work directory** once each step's outputs exist. Set `general.keep_intermediates: true` to keep them for debugging. Outputs and `-resume` are not affected.
- **The template starting surface is always aligned with SyN.** With `registration.anat2template_xfm_type` set to `rigid` or `affine`, surface reconstruction now runs its own SyN registration to NMT2Sym (about a minute with FireANTs on CPU) instead of reusing the linear one.

### Fixed

- **`?h.sphere` now represents cortical area faithfully.** It used to be a quick spectral projection that squeezed the frontal and occipital poles more than 10×. Template-path subjects now get the NMT2Sym template's icosahedral sphere, and tessellated subjects get FreeSurfer `mris_sphere`. Re-run anything computed through the old sphere, such as surface registration or resampling.


## [4.0.0] - 2026-11-30

### Upgrading from 3.3.0

New segmentation models change every brain mask, segmentation and atlas map; re-run rather than mixing 3.x and 4.0.0 output in one analysis.

- **Subjects with only a T2w are now processed** instead of stopping after discovery. Set `anat.primary_modality: t1w` to keep the previous behavior.
- **Connectome Workbench is no longer needed.**

### Added

- **112RM-SL template** (`--output_space 112RMSL:res-05`): the McLaren et al. (2009) average of 112 rhesus monkeys, in Saleem & Logothetis stereotaxic space. It is a different image from D99. All zoo atlases are available in this space; there are no template surfaces yet.
- **UWPaxinos atlas**: the Wisconsin rhesus parcellation (286 Paxinos regions plus cerebellum, VTA, dorsal raphe and substantia nigra), in every template space. Volume only, not on the template surfaces.
- **Second segmentation pass for a partly missed region**: it now also runs when a cortical region is much smaller than in the template atlas, as when part of a lobe is dark under a surface coil. Set `anat.skullstripping_segmentation.fastSurferCNN.pre_inference_n4.min_label_ratio` (default 0.65; `null` turns this off). The mask sidecar's `LabelVolumeCheck` shows the smallest region.
- **Subjects with only a T2w are processed**: their T2w runs the anatomical pipeline (skull stripping, segmentation, template registration, atlases) with new T2w segmentation models, and serves as the functional reference. Surface reconstruction is skipped. Needs `--output_space` NMT2Sym or MEBRAINS; set `anat.primary_modality: t1w` for the previous behavior.
- **T2w templates**: MEBRAINS (`res-04`, `res-05`, the original MEBRAINS T2) and NMT2Sym (`res-025`, `res-05`, `res-1`; a synthetic average of PRIME-DE T2w scans, not part of NMT v2). Each has a JSON sidecar stating its source.
- **`SegmentationModel`** in the brain mask sidecar names the segmentation model used (e.g. `T2w_seg-ARM2`).
- **MEBRAINS CT in NMT2Sym space** (`template_zoo/template/NMT2Sym/tpl-NMT2Sym_res-05_desc-MEBRAINS_CT.nii.gz`): a skull reference image. Its field of view is larger than the T1w template's; the pipeline does not use it.
- **`anat.skullstripping_segmentation.fastSurferCNN.model`** (`auto`, `T1w`, `T2w`) picks the segmentation model per contrast: `T2w` applies only to T2w images and `T1w` only to T1w images, so a named model never segments the other contrast in a mixed dataset. `auto` follows each image's contrast.

### Changed

- **Surface reconstruction QC figure** (`desc-surfReconTissueSeg`): white (blue) and pial (red) outlines are now drawn on slices spread across each brain and cropped to it, so no panel is empty. Rows are axial, sagittal, coronal, as in the other QC figures.
- **Volume QC figures with several rows** (e.g. brain mask, registration, surface reconstruction) draw every row at the same scale, so a slice's size on screen reflects its size in the brain. Before, a row whose slice was taller than wide (usually axial) was drawn smaller. Connectome Workbench is no longer needed.
- **New T1w segmentation models**, trained on refreshed, checked labels from more sites and ages (including newborn macaques). On held-out scans the parcellation is more accurate (mean Dice 0.80 → 0.84) and the brain mask slightly so. Segmentations differ from earlier releases; do not mix them in one analysis.
- **Smaller model files**: the shipped segmentation models hold only the network weights (7.6 MB instead of 22.6 MB each). They can still be fine-tuned.
- **Model training** (`fastsurfer_nn`):
  - A new run refuses an output directory that already has checkpoints; pass `--resume` or use a new directory.
  - Resuming continues the sampling and augmentation sequence where it stopped.
  - Step 2 (HDF5) now always removes subjects whose labels changed or that left the split.
  - `TRAIN.PRETRAINED_MODEL` must be a bare file name in `pretrained_model/` or an existing path.
  - Metrics are written only to `monitor/` (no `training_metrics.csv` or TensorBoard logs).
  - The unused config keys `RESUME_EXPR_NUM`, `NUM_STEPS` and `EARLY_STOPPING_MODE` were removed.

### Fixed

- **`--output_space` on the command line** is now checked against T2w-only subjects at discovery. Before, a space without a T2w template, or a custom template file, was only caught partway through the run, or the T2w was registered to a T1w template.
- **Methods text in the QC report** for T2w-only subjects no longer describes T1w preprocessing and surface reconstruction.
- **Template-space brain mask sidecar** of a T2w-only subject now names the T2w template.

- **D99 reference in the template zoo docs** pointed to the McLaren et al. (2009) paper; it now cites Saleem et al. (2021), the D99 v2.0 that Brainana bundles.


## [3.3.0] - 2026-10-26

### Added

- **`--anat_from PATH`: functional-only runs.** Reuses the anatomical outputs of an earlier brainana run (same `--output_space`) instead of recomputing anatomy, for example to reprocess functional data after an update. Write the run to a new `--output_dir`; in Docker, mount `PATH` into the container.
- **`space-bold_desc-biascorrect_boldref`**: the functional reference after bias correction within the brain, which the brain mask and registration now use. For visual inspection.

### Changed

- **Inflated surfaces are less inflated** (`fastsurfer/*/surf/?h.inflated`, `?h.sulc`): the visualization inflation now runs 2 iterations instead of 3. Do not mix inflated surfaces from 3.2.0 and this release in one figure or analysis.

### Fixed

- **Functional brain mask cut off part of the brain under a strong receive-coil gradient** (often the frontal lobe): the darker end fell outside the mask. The mask is now computed in two passes, the second after bias correction within the first mask, and registration uses the corrected image. The mask sidecar flags a second pass that grew the mask by more than 10%.


## [3.2.0] - 2026-10-09

### Added

- **Every atlas in every template space**: D99, MacBNA, retinotopy, somatotopy, FuncNetwork, CortHierarchy and FuncConnGrad are now provided in NMT2Sym, NMT2Asym, MEBRAINS, Yerkes19 and D99. Runs with any of these as `output_space` get the extra maps in `anat/atlas_space-fsnative/` and the matching volume outputs. FuncNetwork, CortHierarchy and FuncConnGrad cover the left hemisphere only.

### Fixed

- **DataLad / git-annex datasets**: discovery found no subjects, because every NIfTI is a symlink into `.git/annex`. Symlinked files are now found where they sit in the dataset.
- **Scans that include the neck or body**: the anatomical conform could align the brain upside down or tilted, and every later step failed while the run still reported success. Conform now registers only the region around the brain found by its skull strip; outputs keep the full field of view. Cropping scans by hand is no longer needed.
- **Conform could align background noise instead of the brain**: when the skull-strip model also marked a brain-sized patch of background, conform could keep that patch, and every later step then ran on noise. The model's most confident region is now kept, not the largest; the same applies to the functional brain mask.
- **A skull strip that finds no brain now stops that subject**: a brain mask under 10% of the template brain fails `ANAT_SKULLSTRIPPING` for that subject only, and the rest of the run continues. Previously later steps ran on an empty mask and the first error came from surface reconstruction. Check the subject's conform QC figure first. The QC report now lists failed tasks by name.
- **`desc-conformFullFOV` kept only the standard field of view** for scans that include the neck or body, and for high-resolution scans (about 0.3 mm or finer). It now always holds the whole input, up to 512 voxels per axis; a longer axis keeps its central 512 voxels. The sidecar's `FullFOVPadding.status` reads `clipped` when that happens.
- **Atlas surface maps had unlabelled cortex** (`anat/atlas_space-fsnative/*.func.gii`): up to about 9% of cortex vertices had no label, and labels spilled past the cortex. Vertices are now sampled across cortical depth, maps are limited to the cortex, and unlabelled cortex in label atlases takes its neighbours' label. Each map moves by about 1–2% of vertices at area borders. Continuous maps (retinotopy, somatotopy, cortical hierarchy) are not filled.

## [3.1.0] - 2026-09-30

### Upgrading from 3.0.0

A 3.0.0 config runs unchanged; no config key or output file was renamed or removed. Default anatomical and surface outputs change, so do not mix 3.0.0 and 3.1.0 results in one analysis.

- Surfaces start from the NMT2Sym template (shared mesh and vertex numbering, V1 held at the template). `anat.surface_reconstruction.template_surface.enabled: false` restores the 3.0.0 tessellation.
- `fix_V1_WM: "auto"` fills V1 white matter only for tessellated surfaces; set `true` to keep it.
- GPU steps now run on the GPU. When GPUs are visible, a `general.gpu_device` index that does not exist stops the run at start-up.
- A config without `anat.synthesis_level` gets `subject`, as documented (3.0.0 used `session`).
- The work directory must support file locks (GPU slots under `<work_dir>/.gpu_slots`).

### Added

- **Template-initialised surfaces** (`anat.surface_reconstruction.template_surface.enabled`, default on): the NMT2Sym white surface is warped into the subject and fitted to the image, except V1, which stays at the template. Records: `label/?h.template.V1.label`, `scripts/?h.template_init.json`. Falls back to tessellation when the warped surface does not fit the brain mask. Longitudinal timepoints inherit the base's mesh and V1 label.
- **Second segmentation pass when the first one misses brain** (`fastSurferCNN.pre_inference_n4`, `.template_prior`): the NMT2Sym template is registered to the subject; when it shows brain outside the mask, the image is N4-corrected and segmented again, and the second result is kept only if it agrees with the template at least as well. If any of this fails, the first pass is kept.
- **Segmentation provenance in the mask and segmentation sidecars**: mask volume and ratio to the template brain (`MaskUndersized`), intensity cap, segmentation passes, template agreement (`TemplatePrior`).
- **Optional relabelling of small label fragments** (`fastSurferCNN.label_island_min_volume_mm3`, default off).
- **`all_subjects_report.html`**: every subject's QC on one page, by subject or by step.
- **`scripts/surface_qc.json` records cortical thickness** (flagged `collapsed` when implausibly thin) and, for tessellated surfaces, the topology-fix path.

### Changed

- **`fix_V1_WM` defaults to `"auto"`** (on only for tessellated surfaces) and runs once, on the segmentation that is kept.
- **Intensity rescaling before segmentation is capped relative to brain intensity.**
- **Tessellated surfaces use FreeSurfer's quasi-homeomorphic sphere** (`mris_sphere -q`) for the topology fix.
- **Anatomicals labelled `part-phase`, `part-real` or `part-imag` are skipped.**

### Fixed

- **Output spaces other than NMT2Sym** (MEBRAINS, D99, Yerkes19, custom templates, conform off): the template prior, the second pass, `fix_V1_WM` and the template surface misregistered. The image is now placed in NMT2Sym coordinates first (bundled rigid transforms in `template_zoo/template/xfm/`, or a rigid registration for custom templates and conform off), recorded as `Nmt2SymFrame`. `fix_V1_WM` was affected in 3.0.0 too.
- **The undersized-mask rule always compares with the NMT2Sym brain.**
- **`T1w` is no longer offered as an output space**; it could not run.
- **GPU use**: GPU steps ran on the CPU; every task now starts with no visible GPU and only GPU steps take one; CPU tasks no longer initialise CUDA (CPU mode aborted on Windows/WSL2); `general.gpu_device: N` means physical GPU N; one device policy for every step; a CUDA out-of-memory error reruns the step on the CPU; `--use_gpu` is ignored with a warning.
- **`-resume`** no longer re-runs steps whose GPU, placeholder files or input order changed.
- **Resources and diagnostics**: the segmentation network uses the task's CPU allocation; `NXF_MAX_CPUS`/`NXF_MAX_MEMORY` are clamped to the container; an unlockable work directory fails with a message; per-task containers get the GPU and thread settings; native crashes leave a Python stack trace.
- **A partial `--config` could switch anatomical synthesis to per-session** (2.1.0 and 3.0.0).
- **`--anat_only` on the command line reaches BIDS discovery.**
- **A single numeric value for `--subjects`, `--sessions`, `--tasks` or `--runs` no longer aborts the run.** Lists are comma-separated.
- **Surface reconstruction normalised intensities on cortex instead of white matter.**
- **Topology fix (tessellated surfaces)**: a failed `mris_fix_topology -ga` search is retried with the default search, also on `-resume`; an inside-out premesh is flipped; unknown `mris_place_surface` options are an error.
- The report generator's fallback config is read over the package defaults.

## [3.0.0] - 2026-09-19

### Upgrading from 2.1.0

Output filenames changed and input validation is stricter; re-run rather than mixing 2.1.0 and 3.0.0 output in one derivatives tree.

- **Runs may abort on a malformed BIDS layout** (always on): a directory and a filename that disagree about subject or session (`BIDS101`–`BIDS104`), or a subject mixing session and datatype directories (`BIDS105`). Each error names the files and the fix.
- **Renamed outputs**:

| 2.1.0 | 3.0.0 |
| --- | --- |
| `…_space-<tpl>_desc-preproc_desc-func2target_bold.png` | `…_space-<tpl>_desc-func2target_bold.png` |
| `sub-01_ses-001ref` (from a `_boldref` input) | `sub-01_ses-001` |
| `…_desc-a_desc-b_…` | `…_desc-b_…` |
| `…_space-scanner_space-T1w_desc-preproc_…` | `…_space-T1w_desc-preproc_…` |
| custom entities emitted alphabetically | emitted in source order |

- **Removed** two Brainana Lite overrides that were already no-ops: `registration.fireants_allow_cpu` and `general.anat_only`.

### Added

- **`anat.synthesis_level: "session_longitudinal"`**: within-subject longitudinal surfaces. Each subject gets a base template and a base-seeded reconstruction per session, with per-vertex and per-ROI rates of change. Needs surface reconstruction and two or more anatomical sessions; settings under `anat.surface_reconstruction.longitudinal`.
- **Output-naming contract** and validator (`scripts/check_output_naming.py`).
- **Uncropped conformed anatomical (`desc-conformFullFOV`)**, with a paired QC figure.
- **BIDS layout validation** before processing (errors `BIDS101`–`BIDS105`, warnings `BIDS201`–`BIDS204`).
- **`func.confounds.fd_radius_mm`**: configurable FD head radius.
- **Confounds and motion QC figures mark flagged frames** and thresholds.
- **Brainana Lite publishes** the uncropped conform, the hemisphere mask, ingest provenance, a `dataset_description.json` and its effective config.

### Changed

- **MacBNA lookup table gains an `ID_nohemi` column** (second column); consumers reading by column position must update.
- **Brainana Lite** fetches atlases at the resolution the runtime picks, publishes QC figures at `sub-XX/figures`, and validates config overrides.

### Fixed

- The confounds sidecar reports the FD radius actually used; `func.confounds` thresholds are validated.
- Motion QC recorded the wrong figure path.
- ARM6 area 32 had the wrong hemisphere label; the ARM4 lookup table now matches the other ARM tables.
- Brainana Lite: several hangs, unneeded re-clones and reruns failing, and one failed QC figure aborting a complete run.

## [2.1.0] - 2026-07-26

### Added

- **"Data findings" in the QC report**: what ingest repaired and what it could not.
- **`scripts/surface_qc.json`**: the measured topology of each key surface.

### Fixed

#### Anatomical ingest

- **4D anatomicals** no longer crash conform; they are made 3D at ingest (`Input4DCollapsed`).
- **Anatomicals with no stored orientation** get the FSL convention written into the header (`OrientationRecovered`). **Caveat:** this is a convention, not ground truth; confirm left/right handedness before trusting hemisphere-wise results.
- **Disagreeing qform and sform** are reconciled to the sform (`QformSformReconciled`).
- Uncompressed `.nii` anatomicals are compressed at ingest.
- Header defects with no safe repair are reported as `InputHeaderWarnings`.
- The scanner-space anatomical's JSON sidecar was never published.

#### Surface reconstruction

- **Topology repair had silently stopped working**, so some runs completed with unrepaired surfaces. Re-run surface reconstruction for subjects processed without `pyvista` installed; run status does not identify them.
- **Inside-out surfaces** are detected and flipped.
- **A defective mesh fails at the stage that made it** instead of producing surfaces built on it.
- Stages verify their outputs before reporting success; resuming into a half-finished stage reruns it; a failure in one hemisphere keeps the other's work.

#### Runtime

- Local runs pin Nextflow 25.10.2 (`NXF_VER`).

### Changed

- CI checks dependencies with a real install; `psutil` is declared in the `train` extra; development scripts moved to `scripts/dev/`.
- The BIDS discovery summary separates input files from processing jobs; QC report titles include the session.

### Removed

- The unreachable `ANAT_REORIENT`/`FUNC_REORIENT` processes and their AFNI helpers (update direct imports), and the unused `read_yaml_config.py`.

## [2.0.0] - 2026-07-20

### Added

- **Brainana Viewer companion docs** — a new [Brainana Viewer](https://brainana.readthedocs.io/en/stable/viewer.html) page introduces the cross-platform NiiVue desktop viewer for exploring per-subject pipeline output (anatomical volumes, cortical surfaces, atlas overlays, and functional maps), with a link to the [viewer's repository](https://github.com/brainana/brainana-viewer)
- **Bundled demo dataset + "Try a demo" guide** — a small, ready-to-run BIDS dataset (`examples/dataset_example/`, one macaque subject: two T1w, one T2w, two resting-state runs) exercises the full pipeline end to end; the [Try a demo](https://brainana.readthedocs.io/en/stable/demo.html) page documents the run command, expected run time, and expected output
- **New bundled atlases** — **D99**, **MacBNA** (Macaque Brainnetome Atlas), and **FuncNetwork** (functional network parcellation) added to `template_zoo/atlas/`, with accompanying `.tsv`/`.md`/`.bib` metadata sidecars

### Changed

- **ARM atlas metadata** — ARM1–ARM6 TSVs now include a `color` column (hex RGB lookup) for consistent region coloring; rows reformatted to match


## [1.3.0] - 2026-07-13

### Added

- **Atlas surface projection (fsnative)** — when surface reconstruction is enabled, T1w-space atlases are projected into FastSurfer space and onto the cortical surface (nearest-neighbour throughout), published under `anat/atlas_space-fsnative/` as resampled label volumes `atlas-<name>_space-fsnative_<prefix>.nii.gz` and per-hemisphere maps `atlas-<name>_space-fsnative_hemi-<L|R>_<prefix>.func.gii`
- **Custom template files** — `--output_space` (`template.output_space`) accepts an absolute path to a `.nii/.nii.gz` file; outputs use the fixed BIDS space label `template`. Strict validation (wrong extension or missing file aborts at run start, no silent fallback); the resolved path is recorded in each sidecar and in `dataset_description.json` (`TemplateSource.Custom`). Custom templates have no bundled atlases, so atlas outputs are skipped for that space
- **JSON sidecars on derivatives** — anatomical *and* functional publish processes emit BIDS JSON sidecars (`write_derivative_sidecar`) recording `TemplateSource`, `SkullStripped`/`Type`/`Sources`, and BOLD timeseries fields; a `dataset_description.json` is written at run start
- **Engine-aware transform sidecars** — `*_xfm.json` `GeneratedBy` names the actual registration engine after any runtime fallback (FireANTs / ANTs / ANTsPy / FLIRT / SimpleITK)
- **Atlas metadata sidecars** — `atlas-{name}.tsv`, `.md`, and `.bib` are copied into every output space (T1w, scanner, fsnative)
- **Centralized CLI flag handling** — `flags.sh` + `known_flags.txt` as the single source of truth; `-h/--help` prints `USAGE.txt` before any heavy setup; unknown args are rejected fast; underscore is canonical with hyphenated aliases (`--work-dir` → `--work_dir`)

### Changed

- QC reports read the merged Nextflow config, so they reflect CLI overrides such as custom `output_space` templates
- `stc_enabled` default aligned to `defaults.yaml` (`false` → `true`)

### Fixed

- **Anisotropic skull strip** — resample a NIfTI-path input to isotropic (0.5 mm) before 2.5D U-Net inference, then map back to the native grid; previously an anisotropic T1w distorted the aspect ratio and collapsed the mask, breaking anatomical conform (native grid/affine/header unchanged)
- Atlas projected counter increments only when a hemisphere is actually projected
- Dropped the `template_dir` override; the bundled template manager is always used
- Clarified the `main.nf` hyphen-normalization error message


## [1.2.0] - 2026-07-03

### Added

- **Functional confound regressors** — fMRIPrep-compatible nuisance regressors written per run as `*_desc-confounds_timeseries.tsv` (+ JSON sidecar), compatible with `nilearn...load_confounds`: 24-parameter motion, framewise displacement (macaque 27 mm radius) and RMSD, DVARS/std-DVARS, global-signal and (when a T1w segmentation is available) CSF/WM tissue regressors, plus non-steady-state and motion-outlier indicators. Regressors only — the BOLD image is never scrubbed ([docs](https://brainana.readthedocs.io/en/stable/processing.html))
- **Confounds QC** — fMRIPrep-style confounds panel (global signal, CSF, WM, DVARS, FD) in the HTML report
- **QC run-status badge** — reports are now always generated on completion and carry a status badge: **Pass**, **Pass with warnings** (an optional step failed; partial outputs), or **Fail** (early abort)
- `func.confounds.enabled` toggle and support for runs without motion correction
- Config-validation hardening with defaults/config-generator consistency tests

### Changed

- Confound computation is gated behind `func.confounds.enabled`

### Fixed

- Functional pipeline emits a dummy sentinel for skipped tSNR runs
- QC report: About/Methods headings wrapped in prose measure; confounds pipeline fixes

### Docs

- **SEO metadata** — canonical URLs, Open Graph / Twitter cards, per-page meta descriptions, `SoftwareApplication` JSON-LD, and Google Search Console verification
- Restructured functional processing docs: added confound-regressors, tSNR, and despike method sections and renumbered the functional steps
- Template/atlas zoo note that more atlases are bundled; documented the QC status badge


## [1.1.0] - 2026-06-03

### Added

- **Brainana Lite** — lightweight, notebook-driven T1w volumetric preprocessing for Jupyter and Google Colab (no Docker required): BIDS organization → synthesis → conform → skull strip/segment → bias correction → template registration → atlas backprojection, with inline QC figures ([`examples/BrainanaLite.ipynb`](examples/BrainanaLite.ipynb), [docs](https://brainana.readthedocs.io/en/stable/brainana_lite.html))
- Colab vs local Jupyter auto-detection; Google Drive mounts, T1w input validation/sync checks, demo mode (`RUN_DEMO`), and isolated env under `WORKING_DIR/brainana_lite_env/`
- Example T1w (`examples/exam_T1w_ple.nii.gz`) and local launcher (`examples/test_BrainanaLite_local_instruction.sh`)
- **SimpleITK rigid registration** — FSL-free alternative to FLIRT for anatomical conform; selectable via `anat.conform.rigid_method` (`flirt` | `sitk`)
- **ANTsPy fallback** (`antspyx_ops.py`) when ANTs CLI is absent; Lite uses `brainana[lite]` and `set_ants_backend("antspyx")`
- **FireANTs CPU syn** — `registration.fireants_allow_cpu` (default `true`) runs affine+greedy on CPU when no GPU (FireANTs 1.5.0)
- Optional dependency extras: `[lite]`, `[surf]`, `[func]`, `[train]`, `[full]` (see `pyproject.toml`)
- `tests/test_create_output_link.py`

### Changed

- Core Python dependencies slimmed; full Docker/runtime should install `brainana[full]` (surfaces, func/BIDS, psutil)
- Lite defaults: SimpleITK rigid (`rigid_method=sitk`), ANTsPy backend, FireANTs syn on CPU when no GPU
- **Logging** — `quiet_external_output()` suppresses third-party print/tqdm when not verbose; sibling package loggers deduplicated for Jupyter; `fix_roi_wm` uses logger instead of `print`
- Dev/scratch scripts moved from `tests/` to `scripts/scratch/` (Docker and local test scripts, surf recon helpers; `test_brainana_local.sh` adds `ENABLE_GPU` toggle)
- `.dockerignore` expanded (excludes `examples/`, `scripts/`, `docs_temp/`, notebooks, local venvs) for slimmer image builds
- Docs CI uses docs-only install in the Sphinx workflow

### Fixed

- **GPU scheduling** — skull stripping and functional brain-mask no longer claim GPU when `use_gpu=false` / CPU mode
- SimpleITK conform output matrix aligned with FLIRT-style convention; center-of-gravity direction and resume-directory bugs
- Colab FUSE / file-existence checks in the Lite notebook
- Sphinx `-W` build: RST warnings corrected; `brainana_lite` page added; README and installation updated for Lite vs full pipeline

### Removed

- Obsolete `scripts/brainana_lite.ipynb`, `scripts/bak_*`, and `tests/test_anat_conformation.py`


## [1.0.0] - 2026-05-28

First public release of **Brainana**, a unified preprocessing framework for macaque MRI: BIDS in, anatomical and functional preprocessing, optional cortical surface reconstruction, and HTML QC reports.

- **Run via Docker** — `docker pull liuxingyu987/brainana:1.0.0` (see [Installation](https://brainana.readthedocs.io/en/stable/installation.html))
- **Nextflow pipeline** — parallel processing across subjects/sessions/runs with resume on failure
- **Anatomical** — synthesis, conform, skull strip/segmentation, bias correction, template registration, optional T2w coregistration and surface reconstruction
- **Functional** — slice timing (when metadata allow), motion correction, registration to anatomy/template, tSNR
- **QC** — per-step snapshots and a combined HTML report
- **Docs** — [Read the Docs](https://brainana.readthedocs.io/en/stable/) (usage, outputs, templates/atlases, FAQ)

Research software, beta stage — see README for license and citation.
