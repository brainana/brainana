# Template and atlas zoo (developer notes)

What is in `template_zoo/`, how the pipeline finds it, and how the newer templates and
atlas × space volumes were made. For maintainers; the user-facing list is
`docs/template_atlas_zoo.rst`.

Code: `src/nhp_mri_prep/utils/templates.py` (`TemplateManager`, `resolve_template`,
`discover_atlases_in_space`), `src/nhp_mri_prep/operations/nmt2sym_frame.py` (the rigid
`xfm/` table). Build scripts live outside brainana: `macaque/propogate_atlases_across_space/`
(atlas warps, 112RM-SL), `macaque/monkey_unet_prep/tools/build_t2w_template.py` (T2w templates).

## Layout

| Path | Contents |
|---|---|
| `template/<Space>/` | `tpl-<Space>_res-<r>_{T1w,T2w}[_brain].nii.gz`, `_brainmask`, other masks; NMT2Sym, NMT2Asym, MEBRAINS, D99, Yerkes19, 112RMSL |
| `template/xfm/` | `from-<Space>_to-NMT2Sym_mode-image_desc-rigid_xfm.{txt,json}` for MEBRAINS, D99, Yerkes19, 112RMSL (see `cnn_segmentation_design.md` 3.7) |
| `atlas/<Family>/` | `atlas-<Name>_space-<Space>_res-<r>.nii.gz`, `atlas-<Name>.tsv` for label atlases, `references.bib` |
| `fastsurfer/sub-NMT2Sym/` | the template surfaces used by surface reconstruction (`surf_recon_design.md`) |

## Resolution

- `resolve_template(spec, contrast="T1w")`: `spec` is `Space[:res-X][:brain]` (default
  `NMT2Sym:res-05:brain`, so a bare spec gives the `_brain` image). Templates are catalogued
  by their T1w files. `contrast="T2w"` swaps the `_T1w` token and raises, listing what ships,
  when that file does not exist; it never falls back to the T1w. A custom template path is
  returned as given.
- `discover_atlases_in_space(space, res)`: every `atlas-*_space-<space>_*.nii.gz` under
  `atlas/`, one file per atlas, the resolution closest to `res`. An atlas with
  `atlas-<Name>.tsv` is a label atlas; without one it is a continuous map (retinotopy,
  somatotopy, CortHierarchy, FuncConnGrad). New files are picked up with no code change.

Known gap: the zoo overview figure `docs/_static/pipeline_details/template_atlas_zoo.png`
(last changed 2026-07) was not regenerated for any of the additions below.

## Zoo atlases in every template space (3.2.0)

Before 3.2.0 most atlases existed in only one or two zoo spaces. Missing atlas × space
volumes were warped with `macaque/propogate_atlases_across_space/1_warp_atlases.py`:
NMT2Sym zoo volume → `from-NMT2Sym_to-<T>_desc-syn_xfm` (`atlas/macaque/xfm`), nearest
neighbour, onto `tpl-<T>_res-05_T1w_brain`; FuncConnGrad from Yerkes19 through NMT2Sym in one
resampling. Volumes already in the zoo were kept (D99 res-025 in D99, D99 res-04 and
retinotopy res-1 in MEBRAINS, MacBNA in NMT2Asym). xfm direction checked by warping the
NMT2Sym T1w: r ≈ 0.95 as named vs ≈ 0 reversed. On the template surfaces, label area shares
match NMT2Sym (r ≥ 0.985 for D99, MacBNA, FuncNetwork).

## 112RM-SL template + UWPaxinos atlas (4.0.0)

- **Template `112RMSL`** (display name 112RM-SL; hyphen dropped for a BIDS-valid label):
  McLaren et al. 2009, NeuroDebian `mclaren-rhesus-macaque-atlas` 0.20081212 (GPL-3). It sits in
  Saleem & Logothetis space but is a 112-monkey average, not the D99 specimen (brainana's D99 is
  D99 v2.0, voxel-identical to the AFNI `D99_v2.0_dist`). The distributed T1 is already skull-stripped;
  `brainmask` = GM+WM+CSF priors > 0.5 (114 cm³). Reoriented LAS→RAS and cropped to brain + 6 vox,
  no resampling. Built by `macaque/propogate_atlases_across_space/make_112rmsl_template_and_atlas.py`;
  originals + NOTE in `atlas/macaque/template/112RMSL/`.
- **Rigid frame** `template/xfm/from-112RMSL_to-NMT2Sym_*`: brain-mask Dice with NMT2Sym 0.876
  identity / 0.89 rigid / 0.962 affine. 112RM-SL is already near the NMT2Sym frame (1.7 mm), so
  `test_table_places_the_template_brain_on_nmt2sym` checks rigid > identity > inverse for it instead
  of the "inverse is far off" check used for D99/MEBRAINS/Yerkes19.
- **SyN to/from NMT2Sym** via brainana's `ants_register` (`make_syn_xfm.py`): FireANTs (GPU) used;
  stored as `.nii.gz` warps in `atlas/macaque/xfm/`. Direction check: NMT2Sym→112RMSL r=0.912
  (reversed 0.265), 112RMSL→NMT2Sym r=0.800 (reversed 0.256). ANTs SyN run for comparison gave
  0.884 / 0.807, so FireANTs kept; the lower forward r is the image pair (112RM-SL contrast,
  CSF-inclusive mask), not the engine.
- **UWPaxinos atlas**: Wisconsin Rhesus Brain Parcellation (NITRC `rhesusROIs_20180830`, public
  domain), indexed `Paxinos_to_112RM-SL_20121014` on the original (non-symmetrized) template.
  290 codes = 286 Paxinos elementary + 992 Cb, 997 VTA, 998 DR, 999 SN (997–999 identified by voxel
  overlap with `ROIs/In_house/*`; names from `Rhesus_ROIs.xls`). The `.img` header origin differs
  from the T1's on the same voxel grid; the T1 affine is used (99.8% of labelled voxels in the brainmask).
  Bilateral labels. Volume only (not projected onto template surfaces).
- **Propagation**: `1_warp_atlases.py` warped every zoo atlas (incl. ARM1–6, added to `ATLASES` with
  `surface=False`) into 112RMSL, and UWPaxinos into the other five spaces; all 290 labels survive in
  every space. 112RMSL has no `sub-112RMSL` surfaces, so steps 2–3 (`2_project_atlases.py`,
  `3_plot_qc.py`) default to `SURFACE_TEMPLATES` / `SURFACE_ATLASES` and skip it.
- Docs: the D99 row in `template_atlas_zoo.rst` used to cite McLaren 2009 (the 112RM-SL paper);
  it now cites Saleem et al. 2021.

## T2w templates (4.0.0)

Used by T2w-only subjects (registration target and segmentation template prior; see
`cnn_segmentation_design.md` 3.3). Built by `macaque/monkey_unet_prep/tools/build_t2w_template.py`.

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
* NMT2Sym `res-05_desc-MEBRAINS_CT` (made by the user): the MEBRAINS CT warped to NMT2Sym. It has
  its own 168×196×140 grid, larger than the T1w's 128×156×100, so it is not voxel-aligned with the
  T1w. Re-saved float64 → float32 (max change 3e-5). Not read by the pipeline.

Only NMT2Sym and MEBRAINS ship a T2w, so T2w-only subjects need one of those output spaces.
