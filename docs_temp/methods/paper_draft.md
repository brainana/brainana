# Paper Draft: Introducing brainana (Macaque Neuroimaging Preprocessing)

Skeleton for the brainana paper. §3 is drafted prose; the other sections are outlines. Methods detail, tool versions and citations live in [methods_reference.md](methods_reference.md), which §4 points to instead of repeating. State: brainana 4.0.0 (2026-11-30) plus `[Unreleased]`, checked 2026-12-14.

---

## 1. Abstract

- One paragraph: brainana is a BIDS-based, Nextflow-orchestrated preprocessing pipeline for macaque anatomical and functional MRI, distributed as a Docker image.
- Key points: header repair and multi-run synthesis at ingest; template conform with a UNet skull strip; CNN segmentation (per-contrast T1w/T2w models, ARM2 labels) with a template-guided second pass; N4 bias correction; GPU-accelerated FireANTs registration with ANTs fallback; atlases in native, scanner and surface space; cortical surface reconstruction on by default, including a longitudinal stream; fMRIPrep-compatible confounds; T2w-only subjects; integrated HTML QC with run status.
- Template support: NMT2Sym (default), NMT2Asym, MEBRAINS, Yerkes19, D99, 112RM-SL, or a custom template.

---

## 2. Introduction / Background

- **Motivation:** reproducible, standardized preprocessing of non-human primate (NHP) MRI; human-focused tools (e.g. fMRIPrep) assume human anatomy, contrast and field of view.
- **BIDS and NHP:** BIDS as input contract and derivatives layout; NHP datasets often break assumptions (headers without orientation, 4D anatomicals, neck/body in the field of view, surface receive coils).
- **Scope:** brainana as a dedicated macaque pipeline from raw BIDS to preprocessed anatomy, surfaces, atlases and BOLD, with QC.

---

## 3. Design and Architecture

### 3.1 High-level design

brainana is a Nextflow (DSL2) workflow. Every processing step (synthesis, conform, segmentation, bias correction, registration, atlas backprojection, surface reconstruction, and each functional step) is a separate Nextflow process, so subjects, sessions and runs proceed in parallel wherever their dependencies allow. Nextflow caches completed tasks, so a run interrupted or failed at any point can be resumed with `-resume` without repeating finished work.

Resources are assigned per process. Most steps are CPU tasks; the steps that run neural networks or GPU registration (the skull-strip network inside conform, the anatomical segmentation network, the functional brain mask, and FireANTs registration) are GPU steps. GPU use follows a default-deny policy: every task starts with no visible GPU, and a GPU step claims a slot from a file-locked table in the work directory, with a configurable number of slots per GPU (`general.gpu_device` selects all GPUs, one GPU, or CPU only). When no GPU is available, the same algorithms run on the CPU, and a CUDA out-of-memory error reruns the step on the CPU.

Error handling is also per process. A subject whose surface reconstruction fails, or whose skull strip finds no brain, is dropped from the remaining steps while the rest of the run continues; most other failures are retried once and then stop the run. In either case, QC reports are generated when the workflow completes, so a report with the run status is always produced.

The workflow has two phases. The anatomical workflow runs first, and the functional workflow consumes its outputs: the bias-corrected anatomical brain, the anatomical-to-template transforms and template reference, the surface reconstruction subjects, and the segmentation with its label table. Nextflow channel dependencies enforce this ordering. Two options change it: `--anat_only` skips the functional phase, and `--anat_from` skips the anatomical phase and rebuilds its outputs from an earlier brainana run, for functional-only reprocessing.

### 3.2 Data flow

1. **Input.** A BIDS dataset with anatomical and/or functional MRI. DataLad / git-annex datasets, whose NIfTI files are symlinks, are supported.
2. **Discovery.** Before Nextflow starts, the entry script (`run_brainana.sh`) runs a Python discovery step (`discover_bids_for_nextflow.py`). It validates the BIDS layout and stops with the offending files named when directory and file names disagree, then writes job lists (`anatomical_jobs.json`, `functional_jobs.json`) describing each subject, session, run and file. Each anatomical job is labelled primary (the T1w, or the T2w of a subject without a T1w) or secondary (a T2w that will be registered to a T1w). Discovery also checks that the chosen output template can serve T2w-only subjects.
3. **Configuration.** At start-up, command-line parameters, the user YAML and the packaged defaults are merged into one effective configuration file, which every process reads and which is published with the outputs.
4. **Anatomical branch.** Every anatomical image first passes ingest normalization, which repairs header defects that have a single unambiguous fix (4D anatomicals, missing or conflicting qform/sform) without resampling, and reports the rest. When a session or subject has several T1w (or T2w) images, they are rigidly registered to the first and averaged. The primary anatomical is then conformed to the output template, skull-stripped and segmented by the CNN, bias-corrected, and registered to the template. Template atlases are backprojected to the anatomical and to the original scanner grid. For T1w anatomy, cortical surfaces are reconstructed and the atlases are projected onto them. A secondary T2w is registered to its T1w and reuses the T1w's conform, brain mask and template registration.
5. **Functional branch.** Each BOLD run is slice-time corrected when metadata allow, motion-corrected, and optionally despiked. Runs of a session are coregistered and their temporal means averaged. Nextflow then selects the anatomical reference for each session: a subject-level anatomical, else the same session, else another session, else none, in which case the template is the target. Bias correction, conform, brain masking and registration are computed on the mean image, and the resulting transforms are applied to the 4D series and the mask. tSNR maps and confound regressors complete the branch.
6. **Quality control.** QC processes render figures from intermediate and final outputs as they become available; the report generator assembles them into per-subject HTML reports and an all-subjects page.
7. **Output.** Results are written as BIDS derivatives with JSON sidecars that record sources, template, the registration engine actually used, and any ingest repairs, plus a `dataset_description.json`. Surface reconstructions are FreeSurfer-compatible subject directories under `fastsurfer/`.

Figures: `docs/_static/pipeline_details/pipeline_overview.png`, `anat_workflow.png`, `surf_workflow.png`, `func_workflow.png`. The decision rules for synthesis level and for the functional anatomical reference are documented in `docs/synthesis_level.rst` and `docs/anat_selection_for_func.rst`; spaces and transforms in `docs/spaces_and_transforms.rst`.

### 3.3 Modularity: pipeline, steps, operations and models

The code separates orchestration, step logic and low-level operations, with the neural-network and surface packages kept apart from the pipeline package.

**Pipeline layer.** `main.nf`, the workflows in `workflows/` (`anatomical_workflow.nf`, `surfrecon_workflow.nf`, `functional_workflow.nf`, with Groovy helpers for channel joins, anatomical selection and parameter resolution) and the process definitions in `modules/anatomical.nf`, `modules/functional.nf` and `modules/qc.nf`. This layer decides what runs when, groups inputs by subject and session, passes files between steps, and sets resources and error strategies. Each process runs a short inline Python script that loads the effective configuration, calls a step function or, for simple apply steps, an operation directly, and names its outputs in BIDS derivatives form.

**Step layer.** `src/nhp_mri_prep/steps/` (`bids_discovery.py`, `anatomical.py`, `functional.py`, `surface_longitudinal.py`, `tsnr.py`, `qc.py`). Step functions implement the logic of one pipeline step: honouring its configuration switches, sequencing operations, and returning outputs and metadata in a common `StepOutput` structure. Most external tool calls happen in the operations layer, but not all: surface projection calls FreeSurfer `mri_vol2vol` and `mri_vol2surf` from `steps/anatomical.py` and `steps/tsnr.py`, and functional registration calls AFNI `3dresample` from `steps/functional.py`.

**Operations layer.** `src/nhp_mri_prep/operations/`: `preprocessing.py` (conform, skull stripping, segmentation checks, N4, slice timing, motion correction, despiking, masking), `registration.py` (the registration dispatcher, ANTs and FLIRT), `fireants_registration.py`, `antspyx_ops.py` (ANTsPy fallback), `sitk_rigid_registration.py` (FSL-free rigid conform), `segmentation_prior.py` and `nmt2sym_frame.py` (template prior for segmentation), `synthesis_multiple_anat.py`, `confounds.py` and `validation.py`. Operations build and run command lines, run PyTorch models, and read and write images with nibabel.

**Models and surface packages.** `src/nhp_skullstrip_nn/` (UNet brain-mask models), `src/fastsurfer_nn/` (segmentation network, inference and training) and `src/fastsurfer_surfrecon/` (staged surface reconstruction over FreeSurfer).

The split keeps the workflow graph readable and lets the same operations serve several steps: the registration dispatcher serves anatomical synthesis, template registration, the segmentation prior, the template surface prior and every functional registration. Operations can be tested without Nextflow.

### 3.4 Discovery and job creation

Discovery keeps BIDS parsing in one place (Python with pybids) so that Nextflow consumes a precomputed job list and never scans the file system itself. Each anatomical job records whether it needs synthesis (`needs_synthesis`) and of which contrast; these fields only feed the run summary and the report, because every anatomical job passes through the same synthesis process, which passes single images through unchanged. The synthesis level comes from the configuration (`anat.synthesis_level`: `subject` by default, `session`, or `session_longitudinal`). Files labelled `part-phase`, `part-real` or `part-imag` are listed as not processed.

Cross-branch dependencies are resolved in Nextflow, not in the job files. The anatomical reference for each functional session is chosen by a channel helper after the anatomical workflow has produced its outputs, and a secondary T2w is matched to its T1w the same way.

### 3.5 Key design principles

- **Modularity:** orchestration, step logic, operations and models are separate layers with narrow interfaces.
- **Dependency safety:** the two-phase structure and channel-level matching ensure that every T2w and functional run is processed against the correct anatomical reference, or against the template when none exists.
- **Repair at ingest:** malformed but unambiguous inputs are fixed once, at the first step, and recorded; ambiguous ones are reported, not guessed.
- **BIDS compliance:** inputs are validated; outputs follow BIDS derivatives naming with JSON sidecars.
- **Fail per subject where possible:** subject-level failures in surface reconstruction or skull stripping do not stop the run; reports always state the run status.
- **Quality control as part of the pipeline:** QC figures are pipeline processes, and reports are generated on completion or abort.
- **One configuration:** a single effective configuration, merged from defaults, the user YAML and command-line flags, drives discovery, every process and the report's Methods text.

---

## 4. Core Components and Methods

Methods, tools, parameters and citations for each component are in [methods_reference.md](methods_reference.md); this section of the paper will summarise them. Components and their reference sections:

- **4.1** BIDS discovery and job creation — methods_reference §1
- **4.2** Anatomical processing: ingest normalization, synthesis, conform, segmentation, bias correction, registration, secondary and T2w-only anatomy — §2
- **4.3** Atlases: template and atlas zoo, backprojection, surface projection — §3
- **4.4** Surface reconstruction, cross-sectional and longitudinal — §4
- **4.5** Functional processing, including tSNR, confounds and functional-only runs — §5
- **4.6** Execution, device policy and quality control — §6
- **4.7** Report Methods text and its known issues — §7

---

## 5. Implementation

- **Stack:** Python ≥ 3.11 and Nextflow 25.10.2; ANTs 2.5.0, FireANTs 1.5.0, FSL 6.0.5.1, AFNI, FreeSurfer 7.4.1, SimpleITK, PyTorch; ANTsPy as fallback when the ANTs CLI is absent (Brainana Lite); nibabel, pybids, NumPy/pandas. Versions: methods_reference §0.
- **Configuration:** `defaults.yaml` plus a user YAML (generated with the online configuration generator or by hand) plus CLI flags, merged with that precedence into the effective configuration; validation at start-up; known flags checked by `run_brainana.sh` and `main.nf`.
- **Execution:** `run_brainana.sh` runs discovery and then `nextflow run main.nf`; the Docker image runs the same entry point. GPU detection and slot allocation in `nextflow.config`.
- **Resource usage:** measured CPU, memory and GPU needs of heavy steps (segmentation, registration, surface reconstruction) in `docs_temp/architecture/resource_calibration.md`; work-directory footprint in `docs_temp/architecture/work_dir_file_management.md`.

---

## 6. Usage and Workflow

- **Input:** BIDS dataset (anatomical and/or functional); optional filters for subjects, sessions, tasks and runs.
- **Output:** BIDS derivatives (preprocessed images, masks, transforms, segmentations, atlases in T1w/scanner/fsnative space, surfaces, confounds, tSNR), JSON sidecars, per-subject and all-subjects QC reports.
- **Example:** `docker run … liuxingyu987/brainana:<version> /input /output --output_space NMT2Sym:res-05 …`, or `run_brainana.sh … --no_docker` locally; `--anat_only`, `--anat_from`, a config YAML for step switches.
- **Reproducibility:** versioned Docker image; `uv.lock`; effective configuration saved with the outputs; sidecars naming the engine actually used.
- **Brainana Lite:** notebook-based T1w volumetric pipeline for Jupyter/Colab without Docker (SimpleITK rigid conform, ANTsPy backend).

---

## 7. Validation and Quality Control

- **QC figures:** conform (with the uncropped field of view), brain mask, segmentation, bias correction, registration, T2w alignment, surface outlines and measures, motion, functional mask and registration, within-session coregistration, tSNR, confounds.
- **Reports:** per-subject HTML in the output root with run-status badge, failed tasks, *Data findings* and Methods; `all_subjects_report.html` by subject or by step; generated on completion or abort.
- **Recorded checks:** segmentation sidecars (mask volume vs template, passes and triggers, template agreement), functional mask growth, `surface_qc.json` (topology, collapsed thickness).
- **Validation of outputs:** documented so far — held-out segmentation Dice (T1w models 0.84, T2w models 0.77; `docs/processing.rst`, CHANGELOG 4.0.0). Further validation (comparison with manual masks or other pipelines, test-retest) to be added.

---

## 8. Availability and Reproducibility

- **Software:** https://github.com/brainana/brainana; AGPL-3.0; installable Python package with extras (`[lite]`, `[surf]`, `[func]`, `[train]`, `[full]`).
- **Containers:** Docker image `liuxingyu987/brainana:<version>`; GPU optional.
- **Documentation:** https://brainana.readthedocs.io (installation, usage notes, processing details, outputs, template and atlas zoo, synthesis level, spaces and transforms, FAQ); CHANGELOG.
- **Templates and atlases:** bundled in `template_zoo/` with reference files; template surfaces with atlases in the companion `macaque_template_surfaces` repository.
- **Companion tools:** Brainana Viewer (desktop viewer for outputs); Brainana Lite.
- **Preprint:** bioRxiv (link in README).

---

## 9. Discussion

- **Strengths:** BIDS-native and NHP-specific; repairs common header defects at ingest; per-contrast segmentation with template-guided recovery of missed brain; T2w-only subjects; shared-mesh surfaces across subjects and timepoints; atlases in every space; GPU acceleration with CPU fallback; QC and run status always reported.
- **Limitations:** macaque-focused (models, templates, FD radius); T2w models less accurate than T1w and no surfaces without a T1w; FreeSurfer license needed for surfaces; template-space BOLD is resampled in sequence (conform, functional→anatomical, anatomical→template) rather than in one interpolation; recovered orientation for headerless inputs is a convention, not verified handedness.
- **Future work:** other NHP species and templates, template surfaces for 112RM-SL, further validation studies, single-interpolation BOLD resampling.

---

## 10. Conclusion

- brainana as a dedicated, BIDS-based, Nextflow-driven pipeline for macaque MRI from raw data to preprocessed anatomy, surfaces, atlases and BOLD, with QC and reproducibility built in.
- Intended users (NHP imaging labs, method developers); invitation to use and contribute.

---

## Suggested Figures/Tables

- **Figure 1:** pipeline overview (`docs/_static/pipeline_details/pipeline_overview.png` or `brainana_unified_framework.png`).
- **Figure 2:** anatomical, surface and functional workflows (`anat_workflow.png`, `surf_workflow.png`, `func_workflow.png`; mermaid versions in methods_reference §2 and §5).
- **Figure 3:** template and atlas zoo (`template_atlas_zoo.png`).
- **Figure 4:** example QC outputs (conform full field of view, brain mask, registration, surfaces, motion/confounds).
- **Table 1:** pipeline steps with main tool per step (methods_reference §8).
- **Table 2:** software versions and execution environment (methods_reference §0).
