# docs_temp: maintainer notes

Developer notes for brainana maintainers: design decisions, measurements, fix records and
how-to guides. Not shipped (`.dockerignore`) and not on Read the Docs. User-facing docs are
`docs/*.rst` and `CHANGELOG.md`; keep those short and put rationale and evidence here.

Last full review against the code: 2026-12-14 (4.0.0 + Unreleased).

## Layout

| Folder | What goes there |
|---|---|
| `architecture/` | How the pipeline is built and run: Nextflow/Docker, devices, work dir, logging, resources |
| `methods/` | What each processing step does and why; the methods reference and paper draft |
| `fixes/` | Dated incident records: field report → cause → fix → regression |
| `guides/` | Maintainer how-tos: release, version, config, parameters, naming, smoke test, design system |
| `archive/` | Superseded plans and decisions, kept for history; each opens with what replaced it |

## Index

**architecture/**
- `pipeline_and_docker.md`: Nextflow and Docker roles, launch path, image build, entrypoint.
- `device_management.md`: CPU/GPU rules, GPU slots, recipes for new steps, FireANTs vs ANTs engine choice.
- `work_dir_file_management.md`: symlink staging, scratch pruning, moving output trees; rules for new processes.
- `logging.md`: where a run's messages end up and how to trace a failed task.
- `resource_calibration.md`: per-process CPU/memory/maxForks, measured peaks, profiles.

**methods/**
- `cnn_segmentation_design.md`: two-pass anatomical CNN segmentation, template prior, T2w path.
- `segmentation_training.md`: CNN training stack, 2026-11 review fixes, T1w v4 and T2w models.
- `surf_recon_design.md`: template-surface start with V1 held, fallback, `?h.sphere`.
- `atlas_surface_projection.md`: multi-depth atlas sampling onto fsnative surfaces.
- `template_zoo.md`: templates and atlases in the zoo, how they were built.
- `methods_reference.md`: per-step methods with citations; source for the QC report's Methods references.
- `paper_draft.md`: manuscript outline and architecture section.

**fixes/**
- `conform_registration_crop.md`: conform registers the brain, not the scan; full-FOV output (fixed 3.2.0).
- `skullstrip_empty_mask.md`: confident-component selection; an empty mask stops the subject (fixed 3.2.0).
- `func_skullstrip_bias_field.md`: two-pass func skull strip under a coil bias field; `--anat_from` (fixed 3.3.0).

**guides/**
- `release.md`: dev → PR → release → publish; the release checklist.
- `version.md`: where the version lives, how it resolves, `scripts/bump_version.py`.
- `config.md`: adding, changing or removing a config parameter.
- `parameters.md`: inventory of flags, params and env vars; resolution order.
- `naming.md`: output filename contract (BIDS entities, spaces, deviations).
- `smoke_test.md`: smoke runner, devtest dataset, run checker, thresholds.
- `design_system/`: brand tokens (QC report, notebook) and the RTD style guide (`styleguide_doc.html`).

**archive/**
- `fireants_registration_plan.md`, `fireants_execution_cases.md` → `architecture/device_management.md`.
- `license_and_copyright.md`: decided AGPL-3.0 for the whole project.
- `logging_command_log.md` → `architecture/logging.md`.

## Conventions

- Backticked paths are relative to the repo root for code (`src/...`, `modules/...`) and to
  `docs_temp/` for other notes (`architecture/device_management.md`). Markdown links
  (`[x](../guides/x.md)`) are relative to the file, so they stay clickable.
- Each doc has a single owner for each topic; others link to it instead of copying.
  The release checklist is only in `guides/release.md`, the flag inventory only in
  `guides/parameters.md`, and the add-a-parameter checklist only in `guides/config.md`.
- Fix records open with `Field report: vX · Fixed in: vY`.
- Write current behaviour. When something changes, update the text and keep at most one line
  of history; don't append dated "(2026-xx-xx)" sections. Label measurements with what they
  were measured on (version, dataset, date).
- After a code change, grep `docs_temp/` for the touched module, config key or process and
  update the matching note in the same change.
- When a note is superseded, move it to `archive/` with a header naming what replaced it, and
  fold anything still true into the living doc.
- Code, tests and config cite some of these files by path (`nextflow.config`,
  `scripts/bump_version.py`, `scripts/check_output_naming.py`, `src/nhp_mri_prep/utils/bids.py`,
  `src/nhp_mri_prep/quality_control/reports.py`, `scripts/smoke/thresholds.yaml`, tests,
  `CONTRIBUTING.md`, `docs/_static/`). Moving a file means updating them.
