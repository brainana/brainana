# Methods Reference: brainana Pipeline

Per-step reference of the methods, tools and citations used by brainana, for manuscripts and for the QC report's Methods section (`src/nhp_mri_prep/quality_control/reports.py` points here as the full reference for `_METHODS_REFERENCE_MAP`).

Scope: brainana 4.0.0 (2026-11-30) plus the `[Unreleased]` entries of `CHANGELOG.md`, as of 2026-12-14. Sources of truth, in order: `docs/processing.rst` (maintained per release), `CHANGELOG.md`, `workflows/*.nf`, `modules/*.nf`, `src/`. When this file and those disagree, they win; fix this file.

Paper skeleton: [paper_draft.md](paper_draft.md). Design notes with evidence: [cnn_segmentation_design.md](cnn_segmentation_design.md), [segmentation_training.md](segmentation_training.md), [surf_recon_design.md](surf_recon_design.md), [atlas_surface_projection.md](atlas_surface_projection.md); GPU policy in `docs_temp/architecture/device_management.md`; resources in `docs_temp/architecture/resource_calibration.md`.

---

## 0. Pipeline overview

Results come from preprocessing performed with **brainana**, a BIDS-based, Nextflow-orchestrated pipeline for macaque (and other NHP) anatomical and functional MRI. It adapts to the data and the config:

- Every anatomical passes ingest normalization (input repair); synthesis averages images only when a session or subject has more than one T1w or T2w at the configured `anat.synthesis_level`.
- A subject with a T2w but no T1w is processed from its T2w (`anat.primary_modality: auto`, default).
- Slice timing correction runs only when BIDS slice timing metadata are valid.
- Surface reconstruction is on by default (`anat.surface_reconstruction.enabled: true`), runs only on T1w anatomy, and needs a FreeSurfer license.
- Atlas outputs exist for every bundled template space; a custom template file has no atlases.

**Software stack** (versions are those of the Docker image, `Dockerfile`):

| Tool | Version | Used for |
|---|---|---|
| Nextflow | 25.10.2 (`NXF_VER`) | orchestration |
| Python | ≥ 3.11 | all step logic |
| ANTs | 2.5.0 | rigid/affine/SyN registration (CLI), `antsApplyTransforms`, `N4BiasFieldCorrection` |
| FireANTs | 1.5.0 | default SyN registration (affine + greedy), GPU or CPU |
| ANTsPy (`antspyx`) | ≥ 0.6.3, `[lite]` extra only | fallback when the ANTs CLI is absent (Brainana Lite) |
| FSL | 6.0.5.1 | FLIRT (conform), `mcflirt`, `fslroi`/`fslmaths` (motion reference) |
| AFNI | `linux_rocky_8` build | `3dTshift`, `3dDespike`, `3dresample` (grid resampling) |
| FreeSurfer | 7.4.1 | surface reconstruction tools, `mri_vol2vol`/`mri_vol2surf` (surface projection) |
| SimpleITK | ≥ 2.3.0 | N4 inside surface reconstruction; optional rigid conform backend |
| PyTorch | ≥ 2.3.0 | the two CNNs below |
| nibabel, pybids, NumPy/pandas | — | NIfTI I/O, header repair, masking, BIDS discovery, confounds |

**Bundled models and modules:**

- `nhp_skullstrip_nn` — UNet brain-mask models (T1w, T2w, EPI), fine-tuned from [NHP-BrainExtraction / DeepBet](https://github.com/HumanBrainED/NHP-BrainExtraction) (Wang et al., 2021). Used only for the conform skull strip and the functional brain mask.
- `fastsurfer_nn` — FastSurferCNN-style segmentation network (Henschel et al., 2020), one model per contrast (`T1w_seg-ARM2`, `T2w_seg-ARM2`), trained on macaque MRI with ARM2 labels (CHARM + SARM level 2; Jung et al., 2021; Hartig et al., 2020). Produces the anatomical brain mask and segmentation.
- `fastsurfer_surfrecon` — surface reconstruction modified from [FastSurfer recon_surf](https://github.com/Deep-MI/FastSurfer/tree/dev/recon_surf), calling FreeSurfer tools through Python wrappers.

---

## 1. BIDS discovery and job creation

- **When:** before Nextflow starts (`src/nhp_mri_prep/nextflow_scripts/discover_bids_for_nextflow.py`, logic in `steps/bids_discovery.py`). No imaging algorithms.
- **Validation (always on, 3.0.0):** directory and filename must agree on subject/session (`BIDS101`–`BIDS104`); a subject may not mix session and datatype directories (`BIDS105`). Errors stop the run with the offending files named; `BIDS201`–`BIDS204` are warnings.
- **Inputs found:** DataLad / git-annex symlinked NIfTIs are found where they sit (3.2.0). T1w/T2w with `part-phase`, `part-real` or `part-imag` are listed as not processed and never averaged (3.1.0).
- **Job records:** `nextflow_reports/anatomical_jobs.json` and `functional_jobs.json`. Each anatomical job carries `needs_synthesis` and `synthesis_type` (`t1w`/`t2w`); these are **metadata for the summary and report only** — every anatomical job goes through `ANAT_SYNTHESIS`, which passes single files through. There is no `synthesis_type` config key.
- **Synthesis level** (`anat.synthesis_level`): `subject` (default; one anatomical per subject across sessions), `session`, or `session_longitudinal` (3.0.0; per-session plus a longitudinal surface stream, §4.2).
- **Anatomical role** (`anat_role`, 4.0.0): `primary` = the T1w, or the T2w of a subject with no T1w after filters; `secondary` = a T2w that is registered to a T1w. Decided per subject.
- **Output-space check (4.0.0):** T2w-only subjects need a template with a T2w image (NMT2Sym or MEBRAINS). With any other `--output_space`/`template.output_space`, including one given on the command line, discovery stops and names the subjects.
- **Not done in discovery:** the choice of anatomical reference for each functional session is made in Nextflow (§5.6).
- **References:** BIDS specification; pybids.

---

## 2. Anatomical processing

Order (`workflows/anatomical_workflow.nf`): ingest normalization + synthesis → conform → skull stripping and segmentation → bias correction → registration to template → atlas backprojection (T1w, then scanner space) → surface reconstruction → fsnative atlas projection. There is no reorientation step: `ANAT_REORIENT`/`FUNC_REORIENT` (AFNI `3dresample -orient`) were removed in 2.1.0 as unreachable.

```mermaid
flowchart TB
  subgraph P["Primary anatomical (T1w, or T2w of a T2w-only subject)"]
    A1[BIDS T1w runs] --> A2[Ingest normalization + synthesis]
    A2 --> A3[Conform to output template]
    A3 --> A4[Skull stripping & segmentation]
    A4 --> A5[N4 bias correction]
    A5 --> A6[Publish desc-preproc]
    A6 --> A7[Registration to template]
    A7 --> A8[Brain mask to template]
    A7 --> A9[Atlas backprojection to T1w]
    A9 --> A10[Atlases to scanner space]
    A6 --> A11{T1w and surfaces on?}
    A9 -. ARM6 .-> A11
    A11 -->|yes| A12[Surface reconstruction]
    A12 --> A13[Atlas projection to fsnative]
    A9 --> A13
  end
  subgraph S["Secondary T2w (subject has a T1w)"]
    B1[BIDS T2w runs] --> B2[Ingest normalization + synthesis]
    B2 --> B3[Rigid T2w to T1w]
    B3 --> B4[Apply T1w conform]
    B4 --> B5[N4 with T1w brain mask]
    B5 --> B6[Apply T1w registration]
    B5 --> B7[T1wT2wCombined]
  end
  A2 -. pre-conform T1w .-> B3
  A3 -. conform xfm .-> B4
  A4 -. mask, segmentation .-> B5
  A4 -. segmentation .-> B7
  A7 -. template xfm .-> B6
```

### 2.1 Ingest normalization (input repair)

- **When:** every anatomical, inside `ANAT_SYNTHESIS` (`steps/anatomical.py: anat_synthesis` → `utils/mri.py: normalize_anat_input`), before synthesis. One read/write pass; well-formed inputs stay byte-identical.
- **Repairs (header only; images are never resampled or reoriented):**
  - 4D anatomical: drop a trailing singleton axis, or average a true multi-volume image over its last axis (`Input4DCollapsed`).
  - qform and sform codes both 0: write the nibabel/FSL fallback to both, code 2 (`OrientationRecovered`). This is a convention, not verified handedness; check left/right before hemisphere-level claims.
  - qform and sform disagree: copy the sform to both (`QformSformReconciled`).
  - `.nii` → `.nii.gz` (not logged).
- **Reported, not repaired** (`InputHeaderWarnings`, and the report's *Data findings*): voxel units not mm; `pixdim` inconsistent with the affine.
- **Tools:** nibabel.

### 2.2 Anatomical synthesis

- **When:** more than one T1w (or T2w) in the session or subject, per `anat.synthesis_level`.
- **Method:** the lexicographically first image is the fixed reference; every other image is rigidly registered to it with ANTs (`ants_register`, `xfm_type="rigid"`; FireANTs is never used for rigid), resampled with `antsApplyTransforms`, and all images are averaged in reference space (`operations/synthesis_multiple_anat.py`). Output name drops `run` (and `ses` at subject level).
- **Tools:** ANTs `antsRegistration`, `antsApplyTransforms`.
- **References:** Avants et al., 2008.

### 2.3 Conform to the output template

- **Purpose:** put the head on the template's orientation and grid so later registrations and resamplings are well defined. The target is the output template (`template.output_space`), of the image's contrast (the T2w template for a T2w-only subject).
- **Method** (`operations/preprocessing.py: conform_to_template`):
  1. Skull-strip with `nhp_skullstrip_nn` (T1w or T2w model). Anisotropic input is resampled to 0.5 mm isotropic for inference and the mask mapped back (1.3.0). When the network marks several regions, the one it is most confident in is kept, not the largest (3.2.0). If `anat.skullstripping_segmentation.enabled` is false, the input is assumed already skull-stripped.
  2. Crop the brain to its bounding box plus a margin, for registration only (3.2.0); scans with neck or body no longer misalign.
  3. Pad the template; downsample it if it is finer than the input.
  4. Rigid registration (6 DOF) of the cropped brain to the template: FSL FLIRT by default; SimpleITK when `anat.conform.rigid_method: sitk` (Brainana Lite default, 1.1.0). The matrix is re-expressed for the uncropped input.
  5. Resample the padded template to the input's finest voxel size (isotropic) with AFNI `3dresample -rmode Cu` (SimpleITK on the `sitk` path).
  6. Apply the transform to the full-head input (`flirt -applyxfm`, trilinear).
- **Outputs:** the conformed image on the template's (padded) box, used by every later step; `desc-conformFullFOV` (3.0.0), the same conform on a grid enlarged to hold every input voxel (≤ 512 voxels/axis; `FullFOVPadding.status: clipped` otherwise), not read by anything downstream; scanner↔T1w `.mat` transforms.
- **Tools:** `nhp_skullstrip_nn` (PyTorch), FSL FLIRT or SimpleITK, AFNI `3dresample`.
- **References:** Wang et al., 2021; Jenkinson et al., 2002; Cox, 1996.

### 2.4 Skull stripping and segmentation

- **Role:** the only source of the anatomical brain mask and of the ARM2 segmentation used by bias correction, registration QC, confounds and surfaces. `anat.skullstripping_segmentation.enabled` exists (default true, "highly recommended"); turning it off leaves no anatomical mask, no segmentation and no surfaces.
- **Model** (`operations/preprocessing.py: apply_segmentation` → `fastsurfer_nn.inference.run_segmentation`): FastSurferCNN-style 2.5D network, three planes fused (weights coronal 0.4, axial 0.4, sagittal 0.2). Each image uses the model of its contrast; `fastSurferCNN.model` (`auto` | `T1w` | `T2w`) names a model that applies only to images of that contrast (4.0.0). New T1w and T2w models in 4.0.0 (refreshed labels, more sites and ages); the model used is recorded as `SegmentationModel`.
- **Intensity scaling:** rescaled to 0–255 with a cap relative to brain intensity (3.1.0), so bright non-brain tissue does not compress the brain range (`IntensityCapApplied`).
- **Second pass** (`_anat_segmentation_checks`; 3.1.0, label trigger 4.0.0): the image is first placed in NMT2Sym coordinates (`operations/nmt2sym_frame.py`: bundled rigid transforms in `template_zoo/template/xfm/`, or a rigid registration for custom templates and conform off). The NMT2Sym head is registered to the subject (`operations/segmentation_prior.py`) and the brain it places outside the mask is measured. With `pre_inference_n4.enabled: auto`, the image is N4-corrected inside the template brain + 15 mm (shrink 4, spline distance 60 mm) and segmented again when: missed brain > `template_prior.min_missed_cm3` (0.5 cm³); or the mask is undersized and misses > 0.25 cm³; or (prior off/failed) the mask is undersized; or a cortical label's volume share is below `min_label_ratio` (default 0.65; `null` disables) of its share in the template atlas. Pass 2 is kept unless its Dice with the template is lower than pass 1's by more than 0.005. The prior never edits a segmentation.
- **Stops and flags:** mask < 80% of the NMT2Sym brain → `MaskUndersized` warning; mask < 10% → "no brain found", `ANAT_SKULLSTRIPPING` exits 3 and that subject stops while the run continues (3.2.0).
- **Optional:** `fix_V1_WM` (`auto` = only for tessellated surfaces; fills thin V1 WM from the template, T1w only, once on the kept pass); `label_island_min_volume_mm3` (off by default) relabels small detached fragments.
- **Mask application:** nibabel (`utils/mri.py: apply_brain_mask`, equivalent to `fslmaths -mas`); FSL is not used.
- **Provenance:** mask/segmentation sidecars record `MaskVolumeCm3`, `SegmentationPasses`, `PreInferenceN4`, `TemplatePrior`, `LabelVolumeCheck`, `Nmt2SymFrame`.
- **Tools:** `fastsurfer_nn` (PyTorch); ANTs N4 and FireANTs/ANTs for the template prior; nibabel.
- **References:** Henschel et al., 2020; Jung et al., 2021; Hartig et al., 2020; Tustison et al., 2010.

### 2.5 Bias field correction

- **Method:** ANTs `N4BiasFieldCorrection` on the conformed full-head image with the brain mask (`-x`); shrink factor 2, `-b [150]`; non-zero mean rescaled to 100 and negatives clamped to 0 first. Outputs the corrected head and the corrected brain (mask applied with nibabel). Published as `desc-preproc`. ANTsPy is used only when the CLI is absent.
- **References:** Tustison et al., 2010.

### 2.6 Registration to template

- **Input:** the bias-corrected brain (transform computed), applied to the bias-corrected head. Target: the output template (its T2w image for a T2w-only subject).
- **Configurable:** only `registration.anat2template_xfm_type` (`translation` | `rigid` | `affine` | `syn`, default `syn`) and `registration.interpolation` (default `BSpline`). Stage metrics, iterations, shrink factors and smoothing are fixed (`REGISTRATION_STEP_DEFAULTS`).
- **Engine for `syn`** (`operations/registration.py: ants_register`): with `registration.enable_fireants: true` (default), **FireANTs runs the whole registration** — `AffineRegistration` then `GreedyRegistration` (compositive warp, cross-correlation kernel 5, scales 4/2/1, 200/100/50 iterations, Adam) — on the GPU when the step holds a GPU slot, otherwise on the CPU (`registration.fireants_allow_cpu`, default true, not in `defaults.yaml`). There is no FireANTs translation/rigid stage; the preceding conform supplies the rigid alignment. The inverse warp comes from a second, independent FireANTs registration (template → subject). Fallbacks: CUDA out-of-memory → same FireANTs run on the CPU; any other FireANTs error → ANTs `antsRegistration` CLI → ANTsPy. `*_xfm.json` `GeneratedBy` names the engine actually used.
- **ANTs path** (non-`syn` types, FireANTs off, or fallback): stages translation → rigid → affine (MI, 32 bins, shrink 8x4x2x1) → SyN (`[0.1,3,0]`, Mattes + CC radius 4, shrink 4x2x1), centre-of-mass initialisation, winsorized intensities, composite `.h5` forward/inverse transforms.
- **Also:** the brain mask is warped to template space (nearest neighbour).
- **References:** Jena et al., 2024; Jena et al., 2026; Avants et al., 2008.

### 2.7 Secondary T2w (subject also has a T1w)

- **Reference T1w:** subject-level T1w first, then same session, then another session; a T2w with no usable T1w is not processed (warning).
- **Method:** ANTs rigid registration of the T2w to the **pre-conform** T1w (`anat_t2w_to_t1w_registration`; `antsApplyTransforms`, configured interpolation) → the T1w's conform transform (FLIRT apply) → N4 with the **T1w's brain mask** → the T1w's template transform (`antsApplyTransforms`). The T2w is never segmented in this path.
- **T1wT2wCombined** (when segmentation is on and T1w/T2w share a session): `(T1w − sT2w)/(T1w + sT2w)` with the T2w scaled by the gray-matter intensity ratio; used for surfaces only if `anat.surface_reconstruction.use_t1wt2wcombined: true` (default false).
- **References:** Avants et al., 2008; Tustison et al., 2010.

### 2.8 Subjects with only a T2w (4.0.0)

- The T2w runs the primary chain above with T2w skull-strip and segmentation models and is registered to the template's T2w image; outputs are `space-T2w`; it is the functional reference. Surface reconstruction is skipped. Needs NMT2Sym or MEBRAINS (§1). `anat.primary_modality: t1w` restores the old behaviour (T2w synthesized, then stops).
- The NMT2Sym T2w template is synthetic (mean of 61 PRIME-DE T2w scans brought through their T1w registrations; sidecar `tpl-NMT2Sym_res-05_T2w.json`); the MEBRAINS T2w is the original (Balan et al., 2024).
- `docs/processing.rst` reports held-out mean Dice 0.77 (T2w models) vs 0.84 (T1w).

---

## 3. Atlases

### 3.1 Template and atlas zoo (`template_zoo/`)

- **Templates** (`template.output_space`, default `NMT2Sym:res-05`): NMT2Sym (`res-025`, `res-05`, `res-1`) and NMT2Asym (`res-05`) (NMT v2; Jung et al., 2021); MEBRAINS (`res-04`, `res-05`; Balan et al., 2024); Yerkes19 (`res-05`; Donahue et al., 2016); D99 v2.0 (`res-025`, `res-05`; Saleem et al., 2021); 112RMSL (`res-05`; McLaren et al., 2009; 4.0.0). T2w images: NMT2Sym and MEBRAINS only. A custom `.nii/.nii.gz` path is accepted (space label `template`, no atlases; 1.3.0).
- **Atlas families** (`template_zoo/atlas/`, each with `.tsv`/`.md`/`references.bib` sidecars where provided): ARM1–ARM6 (CHARM + SARM; Jung et al., 2021; Hartig et al., 2020; Reveley et al., 2017), D99 (Saleem et al., 2021), MacBNA (Lu et al., 2024), FuncNetwork (Xu et al., 2020; Yeo et al., 2011), FuncConnGrad (Xu et al., 2020), CortHierarchy (Markov et al., 2014; Froudist-Walsh et al., 2021), retinotopy (Arcaro & Livingstone, 2017), somatotopy (Arcaro et al., 2019), UWPaxinos (McLaren et al., 2009; Paxinos et al., 2009; Moirano & Converse, 2018; 4.0.0, volume only). FuncNetwork, CortHierarchy and FuncConnGrad cover the left hemisphere only. Every family is provided in every bundled template space (3.2.0; 112RMSL from 4.0.0).

### 3.2 Backprojection to T1w and scanner space

- **When:** registration on and a bundled template (`ANAT_BACKPROJECT_ATLASES_TO_T1W`, `..._TO_SCANNER`).
- **Method:** each atlas in the output space is resampled to the bias-corrected anatomical with the inverse anat→template transform (`antsApplyTransforms`, nearest neighbour) → `anat/atlas_space-T1w/` (`-T2w` for T2w-only subjects). These are then taken to the original scanner grid with the inverse conform transform (`flirt -applyxfm` nearest neighbour; SimpleITK on the `sitk` path) → `anat/atlas_space-scanner/`. Atlas sidecars travel with the images.
- **Use downstream:** the backprojected ARM6 feeds surface reconstruction (§4.1).

### 3.3 Projection to the subject's surface (fsnative; 1.3.0, sampling fix 3.2.0)

- **When:** registration and surface reconstruction succeeded, bundled template (`ANAT_PROJECT_ATLASES_TO_SURFACE`, `steps/anatomical.py: anat_project_atlases_to_surface`).
- **Method:** T1w-space atlas → FastSurfer grid (`mri_vol2vol --regheader`, nearest) → each hemisphere sampled with `mri_vol2surf --interp nearest` at 11 cortical depths (projfrac 0.0–1.0). Label atlases take the most common positive label across depths (ties to mid-thickness); continuous maps take the sample nearest mid-thickness (never averaged). Values are restricted to `?h.cortex.label`; for label atlases covering ≥ 50% of cortex, remaining holes take neighbouring labels on the white surface. Continuous maps are not filled.
- **Outputs:** `anat/atlas_space-fsnative/atlas-<name>_space-fsnative_*.nii.gz` and `*_hemi-{L,R}_*.func.gii`.
- **Tools:** FreeSurfer `mri_vol2vol`, `mri_vol2surf`; nibabel.

---

## 4. Surface reconstruction

### 4.1 Cross-sectional reconstruction

- **When:** `anat.surface_reconstruction.enabled` (default true), segmentation on, T1w anatomy only; FreeSurfer license required. CPU task (`ANAT_SURFACE_RECONSTRUCTION`); a failed subject is ignored, the run continues.
- **Inputs:** preprocessed T1w (or T1wT2wCombined), ARM2 segmentation and brain mask (§2.4), backprojected ARM6 (§3.2), and the subject→template transform. The template surface reuses that transform when registration targeted NMT2Sym on a conformed image; otherwise the step registers the brain to NMT2Sym itself (same function and settings), after placing it in the NMT2Sym frame.
- **Method** (`fastsurfer_surfrecon`, stages `s01`–`s22`): ARM2 labels converted to a FreeSurfer-compatible aseg; N4 (SimpleITK) and white-matter intensity normalization; Talairach and corpus-callosum segmentation skipped for macaque (identity `talairach.xfm`, no eTIV); macaque refinements — ARM2 thin-WM filled from ARM6 (orbitofrontal/lateral prefrontal) and claustrum filled (`s07b`), both skipped without ARM6 (custom template); hi-res mode chosen from voxel size.
- **Starting surface:**
  - *Template (default, 3.1.0; `template_surface.enabled: true`):* the NMT2Sym white surface is warped into the subject and fitted to the image, except V1, whose white surface stays at the template; the pial surface is fitted everywhere. All subjects share the template mesh and vertex numbering. Falls back to tessellation when the warped surface does not fit the brain mask. Records: `scripts/?h.template_init.json`, `label/?h.template.V1.label`.
  - *Tessellation (`false`, the 3.0.0 behaviour):* marching cubes on the WM segmentation, smoothing/inflation, topology fix on a FreeSurfer quasi-homeomorphic sphere (`mris_sphere -q`, 3.1.0) with `mris_fix_topology -ga` retried without `-ga`, inside-out meshes flipped (2.1.0).
- **Then:** white/pial placement (`mris_place_surface`), mapped ARM2 parcellation, morphometry (thickness, area, curvature), cortical ribbon, statistics. Surface registration to a template sphere is off by default.
- **`?h.sphere` (Unreleased):** the template's icosahedral sphere on the template path, FreeSurfer `mris_sphere` for tessellated subjects. Earlier releases wrote a spectral projection that compressed the frontal/occipital poles; re-run anything computed through it.
- **Visualization inflation:** `?h.inflated`/`?h.sulc` use 2 iterations since 3.3.0 (3 before); do not mix.
- **QC record:** `scripts/surface_qc.json` — topology of key surfaces (2.1.0), median thickness per hemisphere, `collapsed` below 1.0 mm (3.1.0).
- **Tools:** FreeSurfer 7.4.1 (`mri_*`, `mris_*`), SimpleITK, nibabel.
- **References:** Dale et al., 1999; Henschel et al., 2020.

### 4.2 Longitudinal stream (`session_longitudinal`, 3.0.0)

- **When:** `anat.synthesis_level: session_longitudinal`, surfaces on, ≥ 2 sessions with anatomy.
- **Method** (`steps/surface_longitudinal.py`): unbiased within-subject base (`mri_robust_template`), base segmentation and atlas backprojection (`ANAT_SURFACE_BASE_ATLAS`, a GPU step), base reconstruction, then a base-seeded reconstruction per session (`max_cbv_dist` 3.5, `pial_blend_weight` 0.25) sharing one mesh (timepoints inherit the base's mesh and V1 label), and per-vertex/per-ROI change statistics; time from `sub-XX_sessions.tsv` (`age`, then `acq_time`) or per scan.
- **Outputs:** `fastsurfer/sub-<id>_base/`, `fastsurfer/sub-<id>_ses-<id>_long/`. Functional processing and fsnative atlases keep using the cross-sectional reconstructions.

---

## 5. Functional processing

Order (`workflows/functional_workflow.nf`): slice timing → motion correction + temporal mean → despike → within-session coregistration + session-mean → anatomical selection → compute on the mean (bias correction, conform, brain mask, registration) → apply to 4D (conform, then registration) → tSNR, confounds. No reorientation (removed 2.1.0).

```mermaid
flowchart TB
  subgraph T["Time-series steps (per run)"]
    F1[BOLD] --> F2{Slice timing metadata?}
    F2 -->|yes| F3[Slice timing 3dTshift]
    F2 -->|no| F4
    F3 --> F4[Motion correction + tmean]
    F4 --> F5[Despike, off by default]
    F5 --> F6{Several runs in session?}
    F6 -->|yes| F7[Rigid coreg to first run + averaged tmean]
    F6 -->|no| F8[Run tmean]
  end
  subgraph C["Compute on the mean image"]
    F7 --> C0[Anatomical selection]
    F8 --> C0
    C0 --> C1[N4 on tmean]
    C1 --> C2[Conform to selected anatomical brain]
    C2 --> C3[Two-pass brain mask]
    C3 --> C4[Registration to anatomical or template]
  end
  subgraph A["Apply to 4D"]
    C4 --> A1[Apply conform to BOLD]
    A1 --> A2[Apply transforms to BOLD and mask]
    A2 --> A3[tSNR]
    A2 --> A4[Confounds]
  end
```

### 5.1 Slice timing correction

- **When:** `func.slice_timing_correction.enabled` (default true) and valid BIDS `SliceTiming`/`RepetitionTime` for the run; otherwise skipped for that run (config adapted per run in `FUNC_SLICE_TIMING`, `config/bids_adapter.py`).
- **Method:** AFNI `3dTshift`; `-tpattern` derived from `SliceTiming`, `-tzero` at `slice_time_ref` (0.5, mid-TR); data swapped to z when `SliceEncodingDirection` is not z, then swapped back.
- **References:** Cox, 1996; Cox & Hyde, 1997.

### 5.2 Motion correction

- **Method:** FSL `mcflirt -dof 6 -reffile <ref> -mats -plots`; reference `ref_vol` = middle volume (default, extracted with `fslroi`), a given index (`fslroi`) or the temporal mean (`fslmaths -Tmean`). The `cost`, `smooth` and tolerance keys under `func.motion_correction` are not passed to `mcflirt`, so its own defaults apply. Outputs realigned 4D, matrices, motion parameters (TSV), temporal mean. Runs with < 15 volumes skip it (pass-through tmean, zero motion parameters). With motion correction off, only the temporal mean is computed.
- **References:** Jenkinson et al., 2002.

### 5.3 Despike

- **Method:** AFNI `3dDespike` with `-localedit`, `c1`/`c2` 5/10; `ignore_first_volumes`. Off by default (`func.despike.enabled: false`); skipped for runs of ≤ 15 volumes.
- **References:** Cox, 1996; Cox & Hyde, 1997.

### 5.4 Within-session coregistration

- **When:** `func.coreg_runs_within_session` (default true) and > 1 run in the session.
- **Method:** each later run's tmean → first run's tmean (run-id order) with ANTs rigid (`antsRegistration` CLI; FireANTs is never used for rigid); transform applied to the run's 4D BOLD (`antsApplyTransforms`, configured interpolation); coregistered tmeans averaged into a session mean, which drives §5.5–5.8 for the whole session. `func_within_ses_coreg` also has a FLIRT branch (`method="flirt"`), but the pipeline never passes it and no config key exposes it.
- **References:** Avants et al., 2008.

### 5.5 Bias field correction of the mean

- **Method:** ANTs `N4BiasFieldCorrection` on the (session- or run-) mean only (shrink 2, `-b [100]`, mean rescaled to 100), **without a mask**. The field is never applied to the 4D BOLD.
- **References:** Tustison et al., 2010.

### 5.6 Anatomical selection (Nextflow)

- `channelHelpers.performFuncAnatomicalSelection` (`workflows/channel_helpers.groovy`) picks one reference per functional session: subject-level anatomical, else same session, else another session of the subject, else none (the template is then the target). The reference is the bias-corrected anatomical brain (T1w, or T2w for T2w-only subjects). See `docs/anat_selection_for_func.rst`.

### 5.7 Conform and brain mask

- **Conform:** the N4-corrected mean is conformed to the **selected anatomical brain** (the output template when there is none) with the same routine as §2.3, using the EPI skull-strip model and FLIRT, without the anatomical crop and without a full-FOV output.
- **Brain mask** (`func_skullstrip_two_pass`, 3.3.0): EPI model on the conformed mean (most confident component kept); N4 refitted inside that mask dilated by 6 mm (shrink 2, spline distance 80 mm); the model runs again on the corrected image. `MaskGrowthWarning` when pass 2 adds > 10%. The corrected image × final mask (`space-bold_desc-biascorrect_boldref`) is the registration input.
- **The BOLD series is not masked;** the mask is resampled with the BOLD transforms and published alongside.
- **References:** Wang et al., 2021; Jenkinson et al., 2002; Tustison et al., 2010.

### 5.8 Registration

- **Target:** the selected anatomical brain (`func2anat_xfm_type`) or, without one, the template (`func2template_xfm_type`); both default `syn`. With `registration.keep_func_resolution` (default true) the target is first resampled to the functional voxel size (AFNI `3dresample -rmode Cu`).
- **Engine:** as §2.6 — FireANTs affine + greedy for `syn` (GPU or CPU), ANTs/ANTsPy otherwise or on fallback.
- **Apply phase:** the conform transform is applied to the 4D BOLD with `flirt -applyxfm` (trilinear); then `antsApplyTransforms` (BOLD: configured interpolation, default BSpline; mask: nearest neighbour) produces anatomical-space outputs and, when an anat→template transform exists, template-space outputs by applying the anat→template warp to the anatomical-space result. These are **sequential resamplings**, not one composed interpolation.
- **References:** Jena et al., 2024; Jena et al., 2026; Avants et al., 2008; Jenkinson et al., 2002.

### 5.9 Temporal SNR

- Voxelwise `|mean| / SD` of the preprocessed 4D BOLD, per run and session-average (`*_stat-tsnr_boldmap`), optionally projected to the surface with `mri_vol2surf` (`steps/tsnr.py`). Runs not 4D or with < 10 timepoints are skipped.

### 5.10 Confound regressors (1.2.0)

- `func.confounds.enabled` (default true), after registration, in registered BOLD space. NumPy/pandas/nibabel reimplementation of the Power/Jenkinson/nipype formulas (`operations/confounds.py`), compatible with `nilearn.interfaces.fmriprep.load_confounds`: 24-parameter motion, `framewise_displacement` (Power et al., 2012) and `rmsd` (Jenkinson, 1999) on a sphere of `fd_radius_mm` (27 mm), `dvars`/`std_dvars`, `global_signal`, `csf`/`white_matter`/`csf_wm` when a segmentation exists, `non_steady_state_outlier##` and `motion_outlier##` (FD > 0.25 mm or std DVARS > 1.5). No CompCor or cosine regressors. Regressors only; the BOLD is never scrubbed.

### 5.11 Functional-only runs (`--anat_from`, 3.3.0)

- `main.nf` skips `ANAT_WF` and rebuilds the six anatomical inputs of `FUNC_WF` from an earlier brainana output directory (`nextflow_scripts/collect_reused_anat.py`, `utils/anat_reuse.py`); same `--output_space` required; write to a new `--output_dir`.

---

## 6. Execution, devices and QC

### 6.1 Orchestration and GPU policy

- One Nextflow process per step; subjects, sessions and runs in parallel; `-resume` restarts from the last completed task. Entry point `run_brainana.sh` (Docker image `liuxingyu987/brainana`, or local with `--no_docker`).
- `general.gpu_device` (`auto` | `-1`/`cpu` | index; 3.1.0): default-deny — every task starts with no visible GPU; GPU steps take a slot from a file-locked table under `<work_dir>/.gpu_slots` (`bin/brainana_gpu_slot.sh`), `max_jobs_per_gpu` slots per GPU estimated from free VRAM. A CUDA out-of-memory error reruns the network or FireANTs on the CPU.
- **GPU steps:** anatomical and functional conform (skull-strip network), anatomical segmentation (`ANAT_SKULLSTRIPPING`), functional brain mask, registrations that run FireANTs SyN, and the longitudinal base segmentation (`ANAT_SURFACE_BASE_ATLAS`). Synthesis, bias correction, surface reconstruction and the rest are CPU.

### 6.2 Quality control and reports

- **QC processes** (`modules/qc.nf`, 17 definitions; some invoked twice via aliases): anatomical — conform (standard and full FOV), skull-strip mask, atlas segmentation, bias correction (T1w and T2w), registration to template, T2w→T1w, T2w in template space, T1wT2wCombined; surface — tissue segmentation with white/pial outlines, cortical surfaces and measures (also for longitudinal trees); functional — motion, conform, brain mask, registration (func→anat intermediate and func→target), within-session coregistration, tSNR, confounds.
- **Reports** are built in `workflow.onComplete` (`main.nf` → `nextflow_scripts/generate_reports.py`), so a report exists even after an early abort: per-subject `sub-*.html` with a run-status badge (Pass / Pass with warnings / Fail; 1.2.0), failed tasks by name (3.2.0), *Data findings* from ingest (2.1.0), and a Methods section (§7); `all_subjects_report.html` shows every subject by subject or by step (3.1.0).

---

## 7. Methods text in the QC report

`HtmlGenerator.create_methods_section()` in `src/nhp_mri_prep/quality_control/reports.py` writes the report's Methods section; there is no fixed boilerplate template and no `N_*` placeholders.

- **Inputs:** the effective config (`nextflow_reports/config.yaml`, which carries CLI overrides) and the subject's dataset context.
- **Version:** the only inserted value: "Results included in this manuscript come from preprocessing performed using brainana *VERSION*."
- **Anatomical text:** `_build_anat_methods_paragraph(config, has_t2w, t2w_primary)`. Sentences are switched by config flags (`anat.conform.enabled`, `anat.skullstripping_segmentation.enabled`, `anat.bias_correction.enabled`, `registration.anat2template_xfm_type`, `anat.surface_reconstruction.enabled`). T1w/T2w counts only select paragraphs: a T2w present adds a "T2w preprocessing" paragraph; a T2w-only subject (`t2w_primary`, from discovery's `anat_role`, else from counts) gets a T2w-only paragraph and no surface or T2w paragraph.
- **Functional text:** `_build_func_methods_paragraph(config)`, switched by `general.anat_only`, `func.slice_timing_correction.enabled`, `func.motion_correction.enabled`, `func.despike.enabled`, `func.coreg_runs_within_session`, `func.conform.enabled`, `func.skullstripping.enabled`, `registration.func2anat_xfm_type`.
- **References:** only entries of `_METHODS_REFERENCE_MAP` whose in-text key ("Author et al., YEAR") appears in the text, sorted.
- **For manuscripts:** copy the rendered Methods section from a generated report, then correct it against this file (see below).

**Known issues in the generated text** (verified in `reports.py` on 2026-12-14; not fixed):

1. Anatomical registration sentence: "…translation, rigid, affine, and non-linear (SyN) registration with antsRegistration… For the non-linear stage, FireANTs… was used when available." With FireANTs (default), FireANTs performs the whole affine + greedy registration and `antsRegistration` is not run. The sentence is also printed when `registration.enable_fireants` is false.
2. Functional registration sentence states FireANTs unconditionally for `syn` ("ANTs (rigid and affine…); for non-linear registration, FireANTs… was used"), regardless of `enable_fireants` or a runtime fallback.
3. The functional transform type is always read from `registration.func2anat_xfm_type` and the target is always "the selected anatomical reference", even for runs registered directly to the template (`func2template_xfm_type`).
4. The last functional sentence is a dangling fragment: "Runs with fewer than 15 volumes skipped motion correction[ and despiking]; ". (Despike's actual cut is ≤ 15 volumes.)
5. Grammar: "a CNN fine-tuned from FastSurfer one".
6. The slice-timing sentence follows the config flag only, so it is printed even when every run was skipped for missing or invalid slice timing metadata.
7. In `--anat_from` runs the anatomical paragraph describes anatomical processing as if this run performed it.
8. The `Jung et al., 2021` entry lists the wrong co-authors (Suber, Donahue, Coalson, Glasser, …); the paper's authors are Jung, Taylor, Seidlitz, Sponheim, Perkins, Ungerleider, Glen & Messinger (`template_zoo/atlas/ARM/references.bib`).
9. The `Jena et al., 2024` entry has no volume, pages or DOI.

---

## 8. Summary table

| Domain | Step | Main tool / method |
|---|---|---|
| Anatomical | Ingest normalization | nibabel header repair (4D collapse, missing or conflicting qform/sform) |
| Anatomical | Synthesis | ANTs rigid + average |
| Anatomical | Conform | UNet skull strip + FLIRT rigid (or SimpleITK) + `3dresample` |
| Anatomical | Skull strip & segmentation | FastSurferCNN-style CNN (per contrast), template-prior second pass |
| Anatomical | Bias correction | ANTs N4 (masked) |
| Anatomical | Registration | FireANTs affine + greedy (default) or ANTs |
| Anatomical | Secondary T2w | ANTs rigid to T1w + T1w's conform / N4 mask / registration |
| Atlases | Backprojection | `antsApplyTransforms` / FLIRT, nearest neighbour |
| Atlases | fsnative projection | `mri_vol2vol` + multi-depth `mri_vol2surf` |
| Surface | Reconstruction | fastsurfer_surfrecon + FreeSurfer; template-initialised white surface |
| Surface | Longitudinal | base template + base-seeded per-session recon |
| Functional | Slice timing | AFNI `3dTshift` |
| Functional | Motion correction | FSL `mcflirt` |
| Functional | Despike (off) | AFNI `3dDespike` |
| Functional | Within-session coreg | ANTs rigid + averaged mean |
| Functional | Bias correction (mean only) | ANTs N4 |
| Functional | Conform / brain mask | UNet + FLIRT + `3dresample`; two-pass mask |
| Functional | Registration | FireANTs affine + greedy (default) or ANTs |
| Functional | tSNR | nibabel |
| Functional | Confounds | NumPy/pandas reimplementation, fMRIPrep-compatible |

---

## 9. Code locations

| Layer | Location |
|---|---|
| Entry point | `run_brainana.sh` (wrapper, flags via `flags.sh` + `known_flags.txt`), `main.nf` |
| Discovery | `src/nhp_mri_prep/nextflow_scripts/discover_bids_for_nextflow.py`, `steps/bids_discovery.py` |
| Workflows | `workflows/anatomical_workflow.nf`, `surfrecon_workflow.nf`, `functional_workflow.nf`; helpers `channel_helpers.groovy`, `functional_channels.groovy`, `param_resolver.groovy`, `config_helpers.groovy` |
| Processes | `modules/anatomical.nf`, `modules/functional.nf`, `modules/qc.nf` |
| Step logic | `src/nhp_mri_prep/steps/anatomical.py`, `functional.py`, `surface_longitudinal.py`, `tsnr.py`, `qc.py` |
| Operations | `src/nhp_mri_prep/operations/preprocessing.py` (conform, skull strip, segmentation checks, N4, slice timing, mcflirt, despike, masks), `registration.py` (dispatcher, ANTs, FLIRT), `fireants_registration.py`, `antspyx_ops.py`, `sitk_rigid_registration.py`, `segmentation_prior.py`, `nmt2sym_frame.py`, `synthesis_multiple_anat.py`, `confounds.py`, `validation.py` |
| Utilities | `src/nhp_mri_prep/utils/mri.py` (ingest normalization, `apply_brain_mask`), `templates.py`, `gpu_device.py`, `sidecar.py`, `anat_reuse.py`, `bids.py` |
| Models | `src/nhp_skullstrip_nn/`, `src/fastsurfer_nn/`, `src/fastsurfer_surfrecon/` |
| Config | `src/nhp_mri_prep/config/defaults.yaml`, `config_validation.py`, `bids_adapter.py` |
| QC / reports | `src/nhp_mri_prep/quality_control/reports.py`, `dataset_report.py`, `run_status.py`, `data_findings.py`, `snapshots.py`; `nextflow_scripts/generate_reports.py` |
| Figures | `docs/_static/pipeline_details/*.png` (`anat_workflow`, `func_workflow`, `surf_workflow`, `pipeline_overview`, …) |

---

## 10. Software sources

- **nhp_skullstrip_nn:** fine-tuned from [HumanBrainED/NHP-BrainExtraction](https://github.com/HumanBrainED/NHP-BrainExtraction) (DeepBet; Wang et al., 2021).
- **fastsurfer_nn:** architecture and training from [Deep-MI/FastSurfer FastSurferCNN](https://github.com/Deep-MI/FastSurfer/tree/dev/FastSurferCNN) (Henschel et al., 2020); macaque models trained on ARM2 labels.
- **fastsurfer_surfrecon:** modified from [Deep-MI/FastSurfer recon_surf](https://github.com/Deep-MI/FastSurfer/tree/dev/recon_surf); requires FreeSurfer.
- **FireANTs:** `fireants==1.5.0` (Jena et al., 2024; Jena et al., 2026).

---

## 11. References

**Cited by the QC report** (`_METHODS_REFERENCE_MAP`; text as there, except Jung et al., corrected from the repository bib):

- Avants, B. B., Epstein, C. L., Grossman, M., & Gee, J. C. (2008). Symmetric diffeomorphic image registration with cross-correlation: Evaluating automated labeling of elderly and neurodegenerative brain. *Medical Image Analysis*, 12(1), 26–41. https://doi.org/10.1016/j.media.2007.06.004
- Cox, R. W. (1996). AFNI: Software for analysis and visualization of functional magnetic resonance neuroimages. *Computers and Biomedical Research*, 29(3), 162–173. https://doi.org/10.1006/cbmr.1996.0014
- Cox, R. W., & Hyde, J. S. (1997). Software tools for analysis and visualization of fMRI data. *NMR in Biomedicine*, 10(4–5), 171–178. https://doi.org/10.1002/(SICI)1099-1492(199706/08)10:4/5<171::AID-NBM453>3.0.CO;2-L
- Dale, A. M., Fischl, B., & Sereno, M. I. (1999). Cortical surface-based analysis: I. Segmentation and surface reconstruction. *NeuroImage*, 9(2), 179–194. https://doi.org/10.1006/nimg.1998.0395
- Henschel, L., Conjeti, S., Estrada, S., Diers, K., Fischl, B., & Reuter, M. (2020). FastSurfer: A fast and accurate deep learning based neuroimaging pipeline. *NeuroImage*, 219, 117012. https://doi.org/10.1016/j.neuroimage.2020.117012
- Jena, R., Chaudhari, P., & Gee, J. C. (2024). FireANTs: Adaptive Riemannian optimization for multi-scale diffeomorphic registration. *Nature Communications*. (volume/DOI to be completed)
- Jena, R., Zope, V., Chaudhari, P., & Gee, J. C. (2026). A scalable distributed framework for multimodal GigaVoxel image registration. *The Fourteenth International Conference on Learning Representations*. https://openreview.net/forum?id=8dLexnao2h
- Jenkinson, M., Bannister, P., Brady, M., & Smith, S. (2002). Improved optimization for the robust and accurate linear registration and motion correction of brain images. *NeuroImage*, 17(2), 825–841. https://doi.org/10.1006/nimg.2002.1132
- Jung, B., Taylor, P. A., Seidlitz, J., Sponheim, C., Perkins, P., Ungerleider, L. G., Glen, D., & Messinger, A. (2021). A comprehensive macaque fMRI pipeline and hierarchical atlas. *NeuroImage*, 235, 117997. https://doi.org/10.1016/j.neuroimage.2021.117997 (CHARM, NMT v2)
- Tustison, N. J., Avants, B. B., Cook, P. A., Zheng, Y., Egan, A., Yushkevich, P. A., & Gee, J. C. (2010). N4ITK: Improved N3 bias correction. *IEEE Transactions on Medical Imaging*, 29(6), 1310–1320. https://doi.org/10.1109/TMI.2010.2046908
- Wang, X., Li, X., & Xu, T. (2021). U-net model for brain extraction: Trained on humans for transfer to non-human primates. *NeuroImage*, 235, 118001. https://doi.org/10.1016/j.neuroimage.2021.118001

**General toolbox citations** (steps still used; not in the report):

- Smith, S. M., Jenkinson, M., Woolrich, M. W., et al. (2004). Advances in functional and structural MR image analysis and implementation as FSL. *NeuroImage*, 23(S1), 208–219. https://doi.org/10.1016/j.neuroimage.2004.07.051
- Tustison, N. J., Cook, P. A., Klein, A., et al. (2014). Large-scale evaluation of ANTs and FreeSurfer cortical thickness measurements. *NeuroImage*, 99, 166–179. https://doi.org/10.1016/j.neuroimage.2014.05.044

**Confounds** (cited in `docs/processing.rst` and `operations/confounds.py`; full entries to be completed):

- Jenkinson, M. (1999). Measuring transformation error by RMS deviation (FMRIB technical report).
- Power, J. D., et al. (2012). *NeuroImage* (framewise displacement, DVARS).

**Templates** (DOIs from `docs/template_atlas_zoo.rst`):

- NMT v2 (NMT2Sym, NMT2Asym): Jung et al. (2021), above.
- MEBRAINS: Balan, P. F., et al. (2024). *Imaging Neuroscience*. https://doi.org/10.1162/imag_a_00077
- Yerkes19: Donahue et al. (2016). *Journal of Neuroscience*. https://doi.org/10.1523/JNEUROSCI.0493-16.2016
- D99 v2.0: Saleem, K. S., Avram, A. V., Glen, D., Yen, C. C.-C., Ye, F. Q., Komlosh, M., & Basser, P. J. (2021). High-resolution mapping and digital atlas of subcortical regions in the macaque monkey based on matched MAP-MRI and histology. *NeuroImage*, 245, 118759. https://doi.org/10.1016/j.neuroimage.2021.118759
- 112RM-SL: McLaren, D. G., Kosmatka, K. J., Oakes, T. R., Kroenke, C. D., Kohama, S. G., Matochik, J. A., Ingram, D. K., & Johnson, S. C. (2009). A population-average MRI-based atlas collection of the rhesus macaque. *NeuroImage*, 45(1), 52–59. https://doi.org/10.1016/j.neuroimage.2008.10.058

**Atlases** (from `template_zoo/atlas/*/references.bib`; DOIs only where the repo gives one):

- ARM / SARM: Hartig, R., Glen, D., Jung, B., Logothetis, N. K., Paxinos, G., Garza-Villarreal, E. A., Messinger, A., & Evrard, H. C. (2020). Subcortical Atlas of the Rhesus Macaque (SARM) for magnetic resonance imaging. *bioRxiv*. (The repo bib cites the preprint; check for the journal version before submission.)
- ARM / CHARM source: Reveley, C., Gruslys, A., Ye, F. Q., Glen, D., Samaha, J., Russ, B. E., Saad, Z., Seth, A. K., Leopold, D. A., & Saleem, K. S. (2017). Three-dimensional digital template atlas of the macaque brain. *Cerebral Cortex*, 27(9), 4463–4477.
- MacBNA: Lu, Y., Cui, Y., Cao, L., Dong, Z., Cheng, L., Wu, W., Wang, C., Liu, X., Liu, Y., Zhang, B., et al. (2024). Macaque Brainnetome Atlas: A multifaceted brain map with parcellation, connection, and histology. *Science Bulletin*, 69(14), 2241–2259.
- FuncNetwork, FuncConnGrad: Xu, T., Nenning, K.-H., Schwartz, E., Hong, S.-J., Vogelstein, J. T., Goulas, A., Fair, D. A., Schroeder, C. E., Margulies, D. S., Smallwood, J., et al. (2020). Cross-species functional alignment reveals evolutionary hierarchy within the connectome. *NeuroImage*, 223, 117346.
- FuncNetwork: Yeo, B. T. T., Krienen, F. M., Sepulcre, J., Sabuncu, M. R., Lashkari, D., Hollinshead, M., Roffman, J. L., Smoller, J. W., Zöllei, L., Polimeni, J. R., et al. (2011). The organization of the human cerebral cortex estimated by intrinsic functional connectivity. *Journal of Neurophysiology*.
- CortHierarchy: Markov, N. T., Vezoli, J., Chameau, P., et al. (2014). Anatomy of hierarchy: Feedforward and feedback pathways in macaque visual cortex. *Journal of Comparative Neurology*, 522(1), 225–259. https://doi.org/10.1002/cne.23458
- CortHierarchy: Froudist-Walsh, S., Bliss, D. P., Ding, X., Rapan, L., Niu, M., Knoblauch, K., Jbabdi, S., & Wang, X.-J. (2021). A dopamine gradient controls access to distributed working memory in the large-scale monkey cortex. *Neuron*, 109(21), 3500–3520.e13. https://doi.org/10.1016/j.neuron.2021.09.024
- Retinotopy: Arcaro, M. J., & Livingstone, M. S. (2017). Retinotopic organization of scene areas in macaque inferior temporal cortex. *Journal of Neuroscience*, 37(31), 7373–7389. https://doi.org/10.1523/JNEUROSCI.0569-17.2017
- Somatotopy: Arcaro, M. J., Schade, P. F., & Livingstone, M. S. (2019). Body map proto-organization in newborn macaques. *PNAS*, 116(49), 24861–24871.
- UWPaxinos: McLaren et al. (2009), above; Paxinos, G., Huang, X.-F., Petrides, M., & Toga, A. W. (2009). *The Rhesus Monkey Brain in Stereotaxic Coordinates* (2nd ed.). Academic Press; Moirano, J. M., & Converse, A. K. (2018). Wisconsin Rhesus Brain Parcellation (rhesusROIs_20180830). NITRC, https://www.nitrc.org/projects/uw_rhesus_brain/

**RRIDs**

- ANTs: RRID:SCR_004757
- AFNI: RRID:SCR_005927
- FSL: RRID:SCR_002823
- FreeSurfer: RRID:SCR_001847
