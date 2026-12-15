# Surface reconstruction: template-surface start with V1 held (developer notes)

How surface reconstruction builds its starting mesh from the NMT2Sym template instead of
tessellating the white-matter segmentation, why V1's white surface is held at the template,
and what was tried on the way. For maintainers; the user-facing summary is in
`docs/processing.rst` ("Surface reconstruction") and `docs/outputs.rst`.

Code: `src/fastsurfer_surfrecon/processing/template_init.py`,
`src/fastsurfer_surfrecon/stages/s12b_template_init.py` (`TemplateInit`, `frozen_label`),
`stages/s13_white_preaparc.py`, `stages/s15_surface_placement.py`, `stages/s00_long_init.py`,
`src/fastsurfer_surfrecon/config.py` (`template_*` fields, `validate_template_init`),
`src/nhp_mri_prep/steps/anatomical.py` (`surface_prior_transform`, `anat_surface_reconstruction`),
`src/nhp_mri_prep/operations/preprocessing.py` (`resolve_fix_v1_wm`),
`workflows/surfrecon_workflow.nf`, `workflows/anatomical_workflow.nf`, `modules/anatomical.nf`
(`ANAT_SURFACE_RECONSTRUCTION`). Template: `template_zoo/fastsurfer/sub-NMT2Sym/` (its README
records provenance).
Tests: `tests/surfrecon/test_template_init.py`, `tests/surfrecon/test_long_init_seed_set.py`,
`tests/surfrecon/test_final_sphere.py`, `tests/test_template_surface.py`,
`tests/test_nmt2sym_frame.py`.

---

## 1. The problem

The occipital surfaces, V1 in particular, were often wrong and lost V1's characteristic
fold shape. Two things combine:

| Cause | Example | What goes wrong |
|---|---|---|
| Strong bias field / surface coil | PRIME-DE rockefeller 032116/121, sub-monkeyB, uwmadison 1224, bordeaux m03 | the white-matter segmentation at the pole is fragmented; the tessellated mesh inherits it before any placement runs |
| V1's own contrast | every subject, including normal-quality ones | V1 is thin and heavily myelinated, so its grey/white contrast on T1w is weak; the image-fitted white surface stops ~0.4 mm too far out |

Measurements that shaped the design:

- **The registration is good enough to be a prior.** The NMT2Sym white surface carried into
  each subject by the pipeline's own T1w→NMT2Sym warp sits a median 0.25–0.5 mm from the
  subject's white surface, in V1 and elsewhere alike (24 hard + 5 normal subjects).
- **Broken V1s are far from the template.** Share of subject V1 vertices > 1.5 mm from the
  warped template: normal data 0.1–1.2%; worst hard hemispheres 5–10% (monkeyB-lh 10.3,
  032116-rh 8.2, 032121-rh 8.2, 1224-rh 7.7, m03-rh 6.2), matching the QC figures.
- **Most of the damage precedes placement.** For monkeyB, 032121, m03 and 1224 the deviation
  is already there on `orig.nofix` (the tessellated mesh); placement adds more on 032116-rh
  (3% → 8%) and 1224-rh. So fixing placement alone cannot work.
- **V1 thickness is biased low by image fitting.** Median V1 thickness (per hemisphere, then
  median over hemispheres): v3.0.0 1.42 mm on the hard set, 1.50 mm on the normal set; the
  template's own V1 is 1.87 mm (rest of cortex 2.12). Macaque V1 is ~1.7–2.0 mm.

## 2. Flow

★ = added by this design. With `template_surface.enabled: false`, or when a subject falls back
(§3.1), the pipeline runs the tessellation path (s08–s12 on the left). It is no longer exactly
v3.0.0's: since 3.1.0 s11 makes the spherical map with FreeSurfer `mris_sphere -q`
(`use_fs_qsphere`) and s12 retries a failed `mris_fix_topology -ga` with the default search
(`topology_fix_ga`) and flips an inside-out premesh; s12 then ends with a final
`mris_sphere` (`final_sphere`, §3.7).

```
 ANAT_REGISTRATION (earlier step)
   skull-stripped T1w ─► NMT2Sym (FireANTs SyN by default)
   forward transform from-T1w_to-<output space> -─────────────────┐
        │                                                         │
        ▼                                                         │
 ANAT_SURFACE_RECONSTRUCTION ─ anat_surface_reconstruction()      │
 ┌─────────────────────────────────────────────────────────────┐  │
 │ ★ surface_prior_transform()                                 │◄─┘
 │    name has "_to-NMT2Sym_" and is non-empty ─► reuse it     │
 │    otherwise (other output space, registration off,         │
 │    longitudinal base, missing) ─► ants_register(skull-      │
 │    stripped T1w → tpl-NMT2Sym_res-05_T1w_brain), same       │
 │    registration settings                                    │
 │ postprocess_for_freesurfer ─► orig.mgz (LIA, T1w world)     │
 │ volume stages s00–s07b (unchanged)                          │
 └─────────────────────────────────────────────────────────────┘
        │  per hemisphere
        ▼
   template_surface on?
     no ─► s08 tessellate ─► s09 smooth ─► s10 inflate ─► s11 qsphere ─► s12 topology fix
                                                                         (+ final sphere, §3.7)
     yes (s08–s12 disable themselves)
        ▼
 ★ s12b TemplateInit
     template surf/?h.white (surface RAS) ─► scanner RAS (template world)
       ─► antsApplyTransformsToPoints (forward transform; LPS; moves points
          template → subject, see note below)
       ─► subject scanner RAS ─► orig.mgz surface RAS           = orig.nofix
     mris_remove_intersection ─► orig ; orientation check
     mris_smooth ─► smoothwm (= smoothwm.nofix) ; mris_inflate ─► inflated, sulc
     template surf/?h.sphere ─► sphere, qsphere, qsphere.nofix (copied: shared mesh; §3.7)
     template label/?h.V1.label ─► label/?h.template.V1.label
        │
        ▼
   s13 white.preaparc   mris_place_surface --white --nsmooth 3 --max-cbv-dist 5
                        ★ --rip-label template.movable   (= all vertices − V1)
   s14 parcellation     (unchanged: subject cortex.label, subject ARM2 annot)
                        then inflate2 for visualization: smoothwm and inflated rebuilt
                        from white.preaparc (inflate2_iterations: 2; 3 up to 3.2.0;
                        processing/inflate2_visualization.py)
   s15 white            ★ --rip-label template.cortex_movable (= cortex.label − V1)
       pial             (unchanged: fitted everywhere, V1 included)
   s16 morphometry, s17 registration, s18–s22 (unchanged)
```

**Why the forward transform warps the template surface into T1w space.** The template
surface does go template → T1w. ANTs transforms images and points in opposite
directions. An image transform maps *fixed-space* coordinates to *moving-space*
coordinates. That is how resampling works: for each output voxel (fixed space), it looks
up where to sample in the moving image. The registration has moving = T1w and fixed =
template, so `from-T1w_to-<template>` resamples the T1w *image* into the template. Read as
a map of points, the same transform takes template points to T1w points. So
`antsApplyTransformsToPoints` with the forward (T1w → template) transform moves template
vertices onto the subject. The inverse would move subject points into the template. This is
the documented ANTs convention, and the reviewed code agrees with it
(`template_init.transform_points_ants`). On the old devtest set (now `dataset_devtest_bak`),
99.95–99.98% of the warped vertices land inside the subject's brain mask.

The segmentation template prior is a different case. It warps *images* (the NMT2Sym brain
mask and atlas) into the subject, so it runs its own registration with fixed = subject and
moving = template, and applies that forward transform to the images.

The subject ends up with the template's mesh (ico6, 40962 vertices per hemisphere) and
vertex numbering. V1's white surface is the warped template plus light smoothing; everything
else, and the whole pial surface, is fitted to the subject's image as before.

## 3. The stages

### 3.1 The transform (`surface_prior_transform`)

The prior is always NMT2Sym, whatever `template.output_space` is: surface reconstruction runs
in the subject's space, and only the mesh and its held label come from the template.

- **Reuse** when the anatomical registration's forward transform targets NMT2Sym (the name
  carries `_to-NMT2Sym_`; any resolution) and `anat2template_xfm_type` is `syn`. This is the
  transform the study used.
- **Register** otherwise: the skull-stripped T1w (T1w × brain mask) to
  `tpl-NMT2Sym_res-05_T1w_brain`, with `ants_register`, always SyN (`SURFACE_PRIOR_XFM_TYPE`),
  and the run's `enable_fireants` / `fireants_allow_cpu`. This covers other output
  spaces, a linear-only anatomical registration (below), `registration.enabled: false` (the
  passthrough names its identity transform `_to-<output space>_`, so reuse also requires
  `registration.enabled`), and the longitudinal base, which is built by `reconstruct_base()`
  without a transform. On CPU it took about a minute (032116) and placed V1 within a median
  0.10–0.17 mm of the reused one. The surface task is a CPU task, so FireANTs runs on CPU here
  (`fireants_allow_cpu`).
- **Rejected:** reusing the segmentation template-prior registration
  (`segmentation_prior.register_template_prior`), which is computed for every subject anyway.
  It registers the head, on the unstripped image, earlier in the pipeline; its accuracy at the
  occipital pole was never measured, and the whole approach depends on it.
- **Linear-only registrations are never reused.** With `anat2template_xfm_type` `translation`,
  `rigid` or `affine`, the prior registers its own SyN. V1 is held at the warped template, so
  a linear warp would put it directly where the template's V1 lands, not where the
  subject's is. Up to 4.0.0 it was reused with a warning. Failing the config was also
  rejected: a linear output-space registration is a legitimate choice and should not cost
  the template surfaces.
- **Placement first.** Reuse also requires the subject to be in NMT2Sym world already
  (identity frame, see `cnn_segmentation_design.md` 3.7). Otherwise the T1w brain is placed
  there by its header (bundled rigid for MEBRAINS/D99/Yerkes19, runtime FLIRT/SimpleITK rigid
  for custom templates and conform off) and registered from there. The points then come out
  in the placed copy's world, and `template_xfm_post` (ITK text,
  `nmt2sym_world_to_t1w_world.txt`) takes them back to the T1w's world.
  `antsApplyTransformsToPoints` applies its `-t` list to points **in the order given**
  (measured: `-t A -t B` gives B(A(p))), so the call is `-t xfm -t post`. This is the opposite of
  the image convention, and `tests/test_nmt2sym_frame.py` pins it.
- **Fallback to tessellation.** Before the pipeline runs, the template white surfaces are
  warped and checked against the brain mask (`warped_fraction_in_mask`). Below 80% inside, or
  if the transform cannot be computed, `template_init` is off for this subject and the
  step metadata records `template_surface_fallback`. A correct transform puts 99.9% inside;
  one that started 25 mm off put the surface largely outside. s12b still warns below 95%,
  since a mask that missed brain also lowers the share and the template surface is still
  the better start there.

Nextflow passes the transform as an optional input (`anat_reg_transforms` → `[sub, ses, fwd]`,
joined with `remainder: true`, empty placeholder `dummy_template_xfm.dummy` when absent;
transform-only remainder rows are filtered out).

### 3.2 Coordinates (`template_init.py`)

FreeSurfer surfaces store surface RAS (tkr) of the volume they were made from. **Surface RAS
is always framed LIA, whatever the volume's orientation**, so the conversion goes through
voxels: `scanner = vox2ras · inv(vox2ras_tkr) · surface`, both matrices rebuilt from the
volume-geometry block each surface carries (`volume`, `voxelsize`, `x/y/zras`, `cras`). Only
for LIA volumes — conformed `orig.mgz` and the template's own volume — does this reduce to
`scanner = surface + c_ras`. The first implementation used that shortcut; the oblique case in
`test_surface_scanner_conversion_matches_freesurfer` caught it.

Points go template → subject through the subject-to-template *image* transform: an ANTs image
transform maps fixed-space (template) points to moving-space (subject) points.
`antsApplyTransformsToPoints` reads `.nii.gz` fields, `.h5` composites and `.mat` affines
alike, in LPS. The subject's `orig.mgz` is conformed from the same T1w and keeps its world
space, which is what makes the T1w transform valid for it.

Check against the study (which sampled the displacement field in numpy): 032116 and 1224,
both hemispheres, max difference 0.0001 mm. The volume-geometry block written by
`volume_info_from_mgz` matches a pipeline-written surface field for field.

### 3.3 s12b outputs

`orig`, `orig.nofix`, `smoothwm`, `smoothwm.nofix`, `inflated` (+ `sulc`), `sphere`, `qsphere`,
`qsphere.nofix`, `label/?h.template.V1.label`, `scripts/?h.template_init.json`.

- `mris_remove_intersection` because a smooth warp keeps the topology but can push opposite
  banks of a tight sulcus through each other. The study logs show 16–57 intersections found
  per hemisphere; 5/48 hemispheres kept 3–10 afterwards and placement ran normally on all.
- The `*.nofix` files and the copied sphere are what s00 seeds a longitudinal timepoint from
  and what the s08–s11 skip rules look for; with them a template-initialised base seeds
  exactly like a tessellated one.
- `verify_outputs` asserts `orig` is closed, oriented, Euler 2 (strict only with
  `processing.strict_surface_checks`).

### 3.4 Holding V1 (s13, s15)

`mris_place_surface --rip-label L` holds every vertex **outside** `L`. So the label passed is
the movable set: all vertices minus V1 in s13, `cortex.label` minus V1 in s15. The pial pass is
unchanged. `frozen_label()` applies the hold only when the mesh is the template's
(`template_init` or `longitudinal`) and the label file exists, so a stale label in a reused
tree cannot freeze a tessellated mesh whose numbering it does not match.

**The hold is not absolute.** s13 runs with `--nsmooth 3`, and `mris_place_surface` smooths the
whole surface *before* ripping (log: "Smoothing surface before ripping"). V1 therefore moves by
smoothing only — at most ~1.2 mm — and never by the image.
This is exactly the arm that won the comparisons (measured on CN: 31–52% of V1 vertices per
subject moved > 0.1 mm); kept as is.

V1 label: CHARM level 2 "V1" ∩ the template's `cortex.label` — 4789 (lh) / 4714 (rh) vertices.

Differences from the study arm (CN): the study used the template's `cortex.label` and ARM2
annotation for placement; the pipeline uses the subject's own (built in s14), the natural
choice. V1 is unaffected (identical, §6.3); elsewhere the white surface moves a median
0.12–0.18 mm, below the 0.6 mm (p90) that placement varies between otherwise identical runs.

### 3.5 fix_V1_WM: "auto"

The CNN-stage V1 white-matter fill (`fix_roi_wm`) pastes the template's V1 white matter into
the segmentation with no intensity check. Audit on the hard set: 1–8.7k voxels added per
subject (63k on the 0.27 mm 1224); in 14/24 subjects their T1w intensity was grey-matter-like
(median index ≤ 0.2 on a local GM = 0 / WM = 1 scale), though mostly at plausible depth
(2.3–3.5 mm below the brain edge; too shallow in 032197 55%, 032194 41%, 032300 28%,
m03 22%, 032190 16%). On 032116/032117 the tessellated white surface reached the pole tip
through these voxels.

Blind result: with tessellation the fill helps (AN — tessellation without it — was never
picked over A); with the template surface it barely matters (all noted ties were C vs CN,
CN picked 24 vs C 10). `"auto"` = on only when tessellated surfaces are built (surface
reconstruction on and `template_surface` off). Note it changes the segmentation itself, not
only the surfaces.

Without surface reconstruction (Brainana Lite, volume-only runs) it is off too (it was on
there up to 3.0.0): its only effect is relabelling ~200 voxels of the segmentation, with no
evidence of benefit, and those voxels change with a 0.05° / 0.02 mm move of the image
(measured in `cnn_segmentation_design.md` 3.7). The fill is also not applied when a subject
falls back to tessellation at surface time, since segmentation already ran with template
surfaces in the config. Where it runs in the segmentation step: `cnn_segmentation_design.md` 3.6.

### 3.6 Longitudinal

The base is reconstructed with the template (option-2 registration, since `reconstruct_base()`
passes no transform). s00 seeds each timepoint from the base's surfaces and now also copies
`label/?h.template.V1.label` when present, so timepoints hold the same vertices. Timepoints
never warp anything, so `validate_template_init` does not require a transform for them.

### 3.7 The spherical map (`?h.sphere`)

`?h.sphere` is meant to be a faithful spherical map (area kept within ~2× everywhere), because
surface registration and resampling go through it. Distortion is measured as log2(share of
sphere / share of midthickness area) over cortex, reported as the 5th…95th percentile and the
share of cortex squeezed more than 2×.

- **Template path:** `template_zoo/fastsurfer/sub-NMT2Sym/surf/?h.sphere` is now the regular
  icosahedral sphere of the CIVET mesh. The mesh is an exact ico6 subdivision: 12 degree-5
  vertices and the rest degree 6. The sphere is rebuilt from the connectivity alone, with no
  parameters, and it is one-to-one. It measures −0.36…+0.28 and 1% squeezed, with shear
  log2(λ1/λ2) 1.1, as before. Subjects copy it, so correspondence with the template is the identity.
  Against 6 PRIME-DE subjects' own midthickness it measures about −0.95…+0.75.
- **Tessellation path:** s12 step 8 runs `mris_sphere -seed 1234 inflated sphere` as
  `recon-all -sphere` does, when the library key `processing.final_sphere` is `fs` (the
  default; `spectral` restores the old map; brainana does not expose it). `mris_sphere` can
  stall with folded patches: on the D99 template,
  1.3% (lh) and 0.5% (rh) of triangles. `-remove_negative 1` did not clear them, and a more
  inflated input only reduced them. So `unfold_sphere_file` relaxes those patches locally:
  - gnomonic projection, a Tutte solve with the surrounding ring fixed, then back-projection;
  - the patch grows until no folds remain;
  - nothing outside the patches moves.

  `scripts/?h.topology_fix.json` records `final_sphere` (method, folded triangles,
  vertices moved). `qsphere` stays a copy of `sphere`, because it is s12's completion marker.
- **QC:** `scripts/surface_qc.json` has a `sphere` block per hemisphere: area log2 p5/p50/p95,
  the share squeezed or stretched by more than 2×, and folded triangles.

History (up to 4.0.0; fixed after it in 4bc7778, CHANGELOG [Unreleased]): every `?h.sphere` was a
spectral projection, 3 Laplace–Beltrami eigenfunctions plus 3 mean-curvature-flow steps
(`processing/spherical.py`), with no area term. It measured −5…+1.6 with 38–47% of cortex
squeezed more than 2× (the frontal and occipital poles), on all 5 template folders in
`macaque_template_surfaces` (their `sphere` was a copy of `qsphere.nofix`) and so on every
template-path subject (all 181 PRIME-DE v3.1.0 subjects carried it byte-for-byte). Nothing
inside brainana used the sphere, but surface registration and resampling through it did:
human_mac 4.2 cross-species MSM was distorted by it.

The template-repo scripts and the comparison of candidates live outside brainana:
`macaque/NMT_surf_recon/6_make_sphere.py`, `7_sphere_qc.py`, and the page
`prep_test/brainana_test/preproc/sphere_fix/index.html`.

### 3.8 Surface correspondence (subject vertex ↔ template vertex)

How a subject's surface data gets into template space, and how the two surface paths differ
here. Background for anyone resampling brainana surfaces or adding surface registration (§9).

**Why on the surface, not in 3D.** The two banks of a sulcus are ~1 mm apart in 3D but far apart
along the sheet. A volume warp that is 1 mm off can carry a value across the sulcus. A surface
correspondence measures distance along the sheet, so the banks stay apart.

**Why the sphere.** With the medial wall closed, a hemisphere's white surface is a closed genus-0
mesh (V − E + F = 2), so it maps one-to-one onto the unit sphere S². Registration is then a smooth
one-to-one φ: S² → S² minimising

  E(φ) = Σ_k ∫ w_k (F_k^subj(φ(x)) − F_k^tpl(x))² dA + λ R(φ)

- The features F_k are folding: `sulc` (coarse), then curvature (fine), fitted coarse to fine.
- `mris_register` sets w_k = 1/σ²_k from a folding atlas (`?h.folding.atlas.tif`: per-feature
  mean and variance across subjects).
- R penalises stretch, shear and folding: metric-distortion and area terms in FreeSurfer, a
  strain energy in MSM.

Both R and the resampling weights are computed on the sphere. So the sphere must represent
cortical area faithfully (§3.7): where it squeezes the cortex, a step on the sphere is a larger
step on the cortex, and the regulariser is too loose there. The old spectral sphere distorted
human_mac 4.2 MSM this way.

**The icosahedral mesh.** Start from the icosahedron (12 vertices, 20 faces), split every triangle
into 4 at its edge midpoints, and project onto the sphere. Order n has V = 10·4ⁿ + 2,
F = 20·4ⁿ, E = 30·4ⁿ:

| Order | Vertices | Used as |
|---|---|---|
| ico5 | 10,242 | |
| ico6 | 40,962 | the NMT2Sym template mesh |
| ico7 | 163,842 | fsaverage |

- **Nearly uniform:** 12 vertices of degree 5, all others degree 6, small spread in triangle
  area. No part of the sphere is over- or under-sampled.
- **Nested:** every ico(n) vertex is an ico(n+1) vertex. That gives free downsampling and the
  coarse-to-fine control grids MSM uses.
- **A shared index:** once every subject is on ico6, vertex k is the same place in every animal.
  Group data is a (subjects × 40962) matrix.
- **No parameters:** the template sphere is rebuilt from the connectivity alone (§3.7). It is
  area-faithful to the icosahedron, which is not the same as area-faithful to any one brain.

**Template path (template_init): correspondence by construction.** The subject's white surface
is P(W(T)):
- T is the template white surface;
- W is the volume warp (§3.1);
- P is `mris_place_surface`, which moves vertices but never renumbers them.

So subject vertex k matches template vertex k, and the registered sphere is simply the
template's `?h.sphere` (the identity). The registration happened in 3D, through W. The same
holds for the pial surface (same indices) and for longitudinal timepoints (seeded from the base,
§3.6). Data reaches template space with no resampling. The correspondence can still be wrong in
three ways:
1. **Residual error of W:** a median 0.25–0.5 mm (§1).
2. **Sideways drift during P.** Vertices move mostly along their normals, but smoothing and the
   spring terms let them slide along the sheet. This has not been measured. There is none in V1
   beyond the `--nsmooth 3` smoothing, because V1 is held (§3.4).
3. **Folds the warp cannot create.** A smooth W keeps the template's fold layout. Where the
   animal's folds differ (the seam, §7), vertex k sits where the template expects that spot to be.

The subject's `?h.sphere` is the template's sphere, not a spherical map of the subject's own
surface: against the subject's midthickness it measures −0.95…+0.75 (§3.7). That does not matter
for reading data by index. It matters slightly for any tool that registers this sphere again,
whose area term then uses the template's area, not the subject's.

**Tessellation path: correspondence must be computed.** The mesh comes from the segmentation
(51–66k irregular vertices, numbering unrelated to the template). Three steps take it to ico6:
1. The subject's own sphere (`mris_sphere`, §3.7).
2. A rigid rotation (s17 `compute_sphere_rotation`), then a nonlinear φ on folding features →
   `?h.sphere.reg`.
3. Resampling: each ico6 vertex takes barycentric weights from the `sphere.reg` triangle that
   contains it (`mri_surf2surf`, or `msmresample`). For area-like data, area-corrected weights
   are needed.

Today step 2 does not run: s17 is off by default, and `mris_register` needs a folding atlas that
is not shipped (§7). **A tessellated subject therefore has no template correspondence at all.**

| | Template path | Tessellation path |
|---|---|---|
| Correspondence comes from | the 3D volume warp (intensity) | folding matched on the sphere |
| Where folds are unusual | follows the template | follows the subject's folds; can mismatch a missing or split sulcus |
| Resampling blur | none (identity) | one barycentric resample |
| Individual V1 shape | suppressed (held, §7) | kept |
| Needs | a good SyN (§3.1) | an area-faithful sphere + a folding target (atlas or MSM) |

**Mixing the two in one cohort.** Subjects that fall back to tessellation (§3.1) are put into
correspondence by a different method from the rest. That is a systematic difference that can
look like a group effect. If a study keeps fallback subjects, put everyone into correspondence
by the same method (§9).

## 4. Provenance

| File | Meaning |
|---|---|
| `scripts/?h.template_init.json` | template dir, transform path, held label, `warped_fraction_in_mask`, `registration_suspect` |
| `label/?h.template.V1.label` | held vertices (template indices) |
| `label/?h.template.movable.label`, `label/?h.template.cortex_movable.label` | the rip labels s13 / s15 passed |
| step `metadata.json` | `template_surface` (bool), `template_surface_transform` (`reused` / `registered`), `template_surface_in_mask` (lower of lh/rh), `template_surface_nmt2sym_frame` (non-identity frame), `template_surface_fallback` (why it tessellated) |
| `surf/?h.orig.noorient` | only if the orientation check had to flip `orig` |

Work files: `work/surface_prior_registration/` (the moving brain, the `nmt2sym_frame/`
placement, a registered transform, `nmt2sym_world_to_t1w_world.txt`). Its top-level images are
deleted at the end of ANAT_SURFACE_RECONSTRUCTION (and ANAT_SURFACE_BASE_RECON) unless
`general.keep_intermediates: true`; the `.txt` affines are kept
(`architecture/work_dir_file_management.md`).

## 5. Configuration

```yaml
anat:
  skullstripping_segmentation:
    fastSurferCNN:
      fix_V1_WM: "auto"        # true | false | "auto" (on only for tessellated surfaces)
  surface_reconstruction:
    template_surface:
      enabled: true            # false = tessellation (s08–s12, §2)
```

Library (`fastsurfer_surfrecon/config/default.yaml` and `config.py`, set by the step, not by
users): `template_init` (false in the library; the step turns it on), `template_subject_dir`
(`template_zoo/fastsurfer/sub-NMT2Sym`), `template_xfm`, `template_xfm_post` (ITK point map
applied after `template_xfm` when the T1w was placed in NMT2Sym world first, §3.1),
`template_freeze_label` (`V1`; `null` fits the whole white surface — the "B" arm),
`processing.final_sphere` (`fs` | `spectral`, tessellation path only, §3.7).

Constants, deliberately not exposed: the template (`SURFACE_PRIOR_TEMPLATE = "NMT2Sym"`,
`SURFACE_PRIOR_TEMPLATE_SPEC = "NMT2Sym:res-05"` in `steps/anatomical.py`), its transform type
(`SURFACE_PRIOR_XFM_TYPE = "syn"`, §3.1), s13's
`--nsmooth 3 --max-cbv-dist 5` (unchanged from v3.0.0).

Cost: s12b replaces s08–s12 (no tessellation, sphere or topology fix to compute); not timed
against them in isolation. The whole surface task took 8 min (032116) and 18 min (032125)
with three tasks sharing 4 CPUs; the v3.0.0 surface tasks of the hard run took 9–12 min each.
Option-2 registration added ~1 min on CPU.

## 6. Validation

All comparisons were blind: per subject the versions were shuffled and labelled Version 1..n,
picked per hemisphere, arms revealed afterwards; figures were an occipital close-up (white
surface + curvature, posterior/ventral/lateral), occipital axial and sagittal slices with white
and pial outlines, and the pipeline's own two QC figures. One rater (the pipeline author).
Both hemispheres of a subject always got the same pick.

### 6.1 Rounds (hard set, `dataset_surf` hard half, 24 subjects then)

| Round | Arms | Picks (hemispheres) |
|---|---|---|
| 1 | A v3.0.0 · B template start, all fitted · C template start, V1 held | C 30, B 10, A 8 |
| 2 | A · AN (A, fix off) · C · CN (C, fix off) | CN 24, C 10, A 14, AN 0 |
| 3 | CN · BN · SN1/SN2 soft V1 prior (032116, 032121) | CN 4/4 |
| 4 | CN · RN/RWN local occipital re-registration (032116, 032121, 1224) | CN 4, tie 2 |

The template-V1 family won 17/24 subjects in round 2 and every strong-bias subject in every
round. A won 032155, 032165, 032172, 032194, 032197, 032206, 032212 in round 2.

### 6.2 Normal-quality data (`dataset_surf` normal half)

24 PRIME-DE subjects without a `_badQC` tag, 13 sites (seeded random pick per site; list in
`dataset_surf/normal_subjects.tsv`). v3.0.0 run CPU-only (`dataset_surf_normal_v3.0.0_cpu`),
CN built from it.

| | A (v3.0.0) better | tie | CN better |
|---|---|---|---|
| subjects | 3 (032288 ecnuChen, 032119 rockefeller, 032308 sbri) | 7 | 14 |

No site pattern in A's three wins (each of those sites also has a CN win or tie). 032177 and
032288 were marked "both bad" — an upstream problem, not this design.

V1 median thickness (median over hemispheres):

| set | A | AN | C | CN | template |
|---|---|---|---|---|---|
| hard (48 hemis) | 1.42 | 1.57 | 1.77 | 1.77 | 1.87 |
| normal (48 hemis) | 1.50 | — | — | 1.81 | 1.87 |

CN's V1 thickness is partly by construction — its white surface is the template's.

### 6.3 Implementation vs the study arm

The pipeline step, on each subject's own surface-task inputs with the pre-fix segmentation
(`preproc/tplinit_impl_check/`, `scripts/impl_check.py`, `impl_compare.py`):

| case | V1 white vs CN | rest of white, median / p90 | V1 pial median | V1 thickness new / CN |
|---|---|---|---|---|
| 032116 (hard), reused transform | 0.000 mm | 0.15–0.18 / 0.45–0.54 | 0.11–0.12 | 1.75/1.78, 1.71/1.72 |
| 032125 (normal), reused transform | 0.000 mm | 0.12–0.14 / 0.35–0.39 | 0.09–0.18 | 1.61/1.73, 1.65/1.69 |
| 032116, registered (option 2) | 0.10–0.17 (max 0.8) | 0.25–0.27 / 0.67–0.69 | 0.22–0.29 | 1.76/1.78, 1.71/1.72 |

Study material: `preproc/tplinit_study/` (hard set: arms `A B C AN BN CN SN1 SN2 RN RWN`,
blind pages `index.html`, `index_nofix.html`, `index_soft.html`, `index_reg.html`, picks
`tplinit_study_*picks.json`, `approaches_summary.html`), `preproc/tplinit_normal/` (normal set,
`index_normal.html`, picks). Scripts: `preproc/tplinit_study/scripts/` (`study.py` builds the
template arms from a run, `run_nofix.py` re-runs a run's surface task on the pre-fix
segmentation, `soft.py`, `reg_local.py`, `render_study.py` + `build_page.py` +
`page_template.html` make the blind pages, `e2e.js` checks every revealed arm name against the
image it labels).

## 7. Known limits

- **Seam at the V1 border.** Where this animal's V1 white matter differs in shape from the
  template's — typically a finger reaching into the pole tip — the held template sheet and the
  image-fitted surface around it meet across grey matter (a false white-matter connection at
  axial z ≈ −7/−8 in 032116, 032118, 032121; part of the sheet in grey matter on 1224).
  Neither a soft hold nor a better registration fixes it (§8): a smooth warp cannot create a
  fold the template does not have. Not yet tried: holding a larger region (V1+V2, or the pole)
  so the seam falls where the image contrast is better.
- **Individual V1 variation is suppressed.** V1's white surface is the template's, so V1
  thickness and shape vary across subjects mainly through the pial surface and the
  registration. Analyses of V1 thickness differences between animals should know this.
- **Mesh resolution.** ico6, 40962 vertices per hemisphere; tessellated meshes had 51–66k at
  0.5 mm. Enough for the placement, coarser for high-resolution (e.g. 0.27 mm) data.
- **Registration quality is inherited.** A failed or locally poor registration misplaces V1
  directly (a linear-only one is never used, §3.1). Gross failures fall back to tessellation before surface reconstruction starts (§3.1): below
  `TEMPLATE_SURFACE_MIN_IN_MASK = 0.80` of the warped template white vertices inside the brain
  mask (`steps/anatomical.py`). Between 0.80 and 0.95, s12b runs but measures the share again
  inside `mask.mgz` (`fraction_in_mask`; a fitted white surface is at 1.0 on every old-devtest
  reconstruction), logs a warning below `MIN_FRACTION_IN_MASK = 0.95` and records
  `registration_suspect` in `scripts/?h.template_init.json`; it does not fall back itself. A
  share-in-mask check cannot see a registration that is locally wrong (e.g. at the occipital
  pole) but keeps the surface inside the mask; the 0.80 cut was set from one start 25 mm off.
- **Surface registration (s17) with the shipped template** would need
  `atlas/?h.folding.atlas.tif`, which is not shipped. s17 is off by default; before this
  change `registration_template` pointed to a directory that did not exist at all. So
  tessellated subjects have no template correspondence (§3.8); MSM is being evaluated (§9).

## 8. What was tried and removed

- **Template start, everything fitted (B/BN).** Fixes the tessellation-stage outliers
  (round-1 arm B, monkeyB-lh: 10.3% → 1.7% of V1 > 1.5 mm from the template) but not V1: thickness stays at
  v3.0.0's level and the fold shape still follows a poor image. Lost to C in round 1 (10 vs
  30). Available as `template_freeze_label: null` in the library.
- **Capping V1 travel with `--max-cbv-dist 1`.** It limits the per-iteration intensity search,
  not total travel: V1 moved up to 2.6 mm. Dropped before any comparison.
- **Soft V1 prior (SN1, SN2).** Free fit, then each V1 vertex pulled back to ≤ 1 or 2 mm of
  the template (tapering to 4 mm over 2 mm at the V1 border), then a seam pass. The free fit
  already sits within ~1 mm, so SN1 clamped 2–7% of V1 and SN2 almost nothing; V1 thickness
  stayed at BN's 1.27–1.39 mm (CN 1.70–1.83): the image-fitted white surface is systematically
  ~0.4 mm out, inside any cap. Lost 0/4. The author's verdict: on these images a soft prior
  cannot help.
- **Local occipital re-registration (RN intensity, RWN white-matter masks).** ANTs SyN on a
  box around V1 before warping; RWN raised the white-matter agreement at the pole (0.94–0.98
  → 0.98–1.00) but did not change the seam. Lost (CN 4, tie 2, RN/RWN 0).
- **Tessellation without the V1 fill (AN).** Never picked.

## 9. MSM: evaluation and plan

Status: under evaluation; nothing is in the pipeline. MSM is FSL `msm` / `msmresample`, already
in FSL. Whether the docker image (FSL 6.0.5.1, `data/src/doc` pruned) keeps `msm` has not been
checked.

**Template path: no MSM by default.** Correspondence already exists (§3.8) and agrees with the
volume warp. MSM would add:
- one resampling (blur);
- minutes to tens of minutes of CPU per hemisphere (human_mac's cross-species pair took 29 min,
  10.7 GB, a heavier setup);
- a runtime FSL dependency;
- a fight with the V1 hold.

Revisit only if Phase 0b shows a residual fold misalignment that matters.

**Tessellation path: MSM is the candidate replacement for s17.** It is the only way to put
tessellated subjects (fallback or `template_surface.enabled: false`) on ico6. It also needs no
folding atlas: the target is a `sulc` map on the template sphere. Worth building only if
tess+MSM lands close to the template-path correspondence for the same subject (Phase 0c).
Otherwise mixing the two paths in one cohort is unsafe whichever is used.

**Phases**, each gated on a user ruling. Work lives in `preproc/msm_eval/`.

| Phase | What | Gate |
|---|---|---|
| 0a | MSM target: group-mean `sulc` on ico6 over PRIME-DE v3.1.0 template-path subjects (same index, so no registration needed); medial-wall mask; the template's own `sulc` as a second candidate | — |
| 0b | `dataset_surf` template-path subjects: sulc-driven MSM from the identity. Displacement in mm (cortex / V1 / pole), sulc correlation to the target and across-subject sulc SD, before vs after | G1: is a refinement worth it? |
| 0c | Same subjects tessellated (`mris_sphere` sphere) + MSM to the same target. Per-vertex 3D distance between the two correspondences | G2: build MSM into s17? |
| 1 | (G2) s17 on MSM: a `wrappers/msm.py`; ship `?h.sulc` + cortex mask in `template_zoo/fastsurfer/sub-NMT2Sym/`; `?h.sphere.reg` (identity on template meshes); `msm` in docker | — |
| 2 | (G1) optional template-path refinement, off by default | — |

**Phase 0a** (PRIME-DE v3.1.0, 2026-12-14): the target is the group-mean z-scored `sulc` of 172
template-path subjects (9 excluded: badQC, or not on the template mesh). The cortex mask is
vertices labelled cortex in ≥ 90% of subjects (37.8k per hemisphere). Each subject's `sulc` vs
the mean of the others: r = 0.99 median (p5 0.95). The template's own `sulc` (default
`mris_inflate` of its white) correlates only 0.80 with the group mean; it is not used.

**This is circular.** A template-path subject's folds are the warped template, so agreement in
`sulc` is largely built in. A sulc-driven MSM can only chase a residual that is small by
construction. Its displacement is a lower bound on the template path's correspondence error,
not a check that it is right.

**Phase 0b** (same date): MSM_HOCR (`~/.local/bin/msm_hocr`) with FSL
`MSMSulcStrainFinalconf` minus its AFFINE level, starting from the identity, cortex-weighted.
"Move" is the 3D distance, on the subject's midthickness, between the point matched to each
template vertex before and after MSM.

| subject | hemi | move median / p95 (mm) | V1 median | cortex > 1 mm | sulc r before → after |
|---|---|---|---|---|---|
| 032125 (normal) | lh / rh | 0.29 / 0.85, 0.31 / 0.83 | 0.28, 0.38 | 2.7%, 2.1% | 0.956 → 0.962, 0.955 → 0.961 |
| 032120 (normal) | lh / rh | 0.23 / 0.67, 0.25 / 0.73 | 0.22, 0.31 | 0.8%, 1.5% | 0.992 → 0.994, 0.992 → 0.994 |
| 032116 (hard) | lh / rh | 0.30 / 0.90, 0.29 / 1.06 | 0.21, 0.26 | 3.4%, 6.2% | 0.990 → 0.993, 0.991 → 0.993 |
| 032121 (hard) | lh / rh | 0.25 / 0.75, 0.20 / 0.63 | 0.27, 0.28 | 1.4%, 0.5% | 0.991 → 0.994, 0.994 → 0.995 |

- **Size:** the moves are about the size of the SyN residual (§1, 0.25–0.5 mm) and below the
  run-to-run placement variation (0.6 mm p90, §3.4). The sulc fit gains 0.002–0.006.
- **Largest:** 032116-rh, the hemisphere where placement added the most damage (§1).
- **V1:** MSM moves the V1 correspondence about 0.2–0.4 mm. Nothing in V1 calls for this; the
  regulariser spreads moves from the surrounding cortex into V1.
- **Safety:** spheres stay at radius 100, with 0 folded triangles.
- **Cost:** 15–16 min per hemisphere, single-threaded despite `numthreads=4`, 450 MB peak.
  That is about 31 min per subject, compared with 8–18 min for the whole surface task.

Gate G1: open. Scripts and outputs are in `preproc/msm_eval/` (`scripts/0a_target.py`,
`scripts/0b_msm_template_path.py`).
