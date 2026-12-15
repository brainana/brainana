# Work directory and file management: design notes

Developer record. The RTD docs were deliberately left out of this change; the CHANGELOG
has a short entry (stage mode, `general.keep_intermediates`). The details live here.

Code:
- `nextflow.config`: the stage-in probe at the top and `process.stageInMode`.
- `src/nhp_mri_prep/utils/nextflow.py`: `create_output_link`, `move_into_task_output`,
  `prune_task_scratch`.
- `scripts/smoke/check_run.py`: `check_staged_writes` (integrity section).
- `modules/*.nf`: the `prune_task_scratch(...)` calls at the end of each heavy process.

Tests: `tests/test_work_dir_storage.py`.

## How files move through a run

```
BIDS input ──stage──▶ task dir ──script──▶ work/<files> ◀──link── <BIDS-named output>
                         │                                            │
                         │                       publishDir (copy) ───┴──▶ output dir
                         └──stage (next task) ◀── declared output ────┘
```

1. **Staging.** Nextflow puts each `path` input into the task dir.
   `process.stageInMode` decides how (see below). Inputs come from the BIDS dir or
   from an upstream task's declared output.
2. **Step code** writes everything to `work/` (`StepInput.working_dir = Path('work')`).
3. **Outputs.** `create_output_link(src, bids_name)` creates the BIDS-named output in the
   task root. It is a relative symlink into `work/`, or a copy where symlinks fail.
   The source is resolved first, so a pass-through output links straight to the original
   file, which may be an upstream task's file or the BIDS file.
   `.nii.gz` names whose data is not gzip-compressed get a gzipped copy instead of a link.
4. **Publishing.** `publishDir mode: 'copy'` follows the links, so the output dir holds
   real files and never depends on the work dir.
5. **Resume.** `.nextflow/` (in the launch dir; the work dir in Docker) plus the task dirs.
   A task is reused when its hash (script text, inputs, container, ...) is unchanged.

## Measurement (before this change)

`preproc/dataset_devtest_local_v4.0.0_seslong`: work dir 3.0 GB, output 894 MB. The Docker
`_sub` run was 2.0 GB vs 636 MB. Work-dir bytes by kind:

| share | what | cause |
|---|---|---|
| 34% | copies of files that are also published | `publishDir mode: 'copy'` |
| 32% | staged input copies | `stageInMode = 'copy'`: every task deep-copied every input (`cp -fRL`), so each 4D BOLD step held its own copy |
| 25% | outputs that later tasks read | needed for `-resume` |
| 9% | scratch under `work/` that nothing reads or publishes | warps, bias fields, N4 images, registration previews |

Plus one duplicate subject tree per cross-sectional surface recon: `copytree` from
`work/fastsurfer/<id>` to `fastsurfer/<id>`.

## What changed

### 1. Stage inputs by symlink where the work dir supports it

`stageInMode = 'copy'` had been chosen for filesystems without symlinks (some Docker
bind mounts from Windows, NFS with nosymlink, FAT32). Rather than assume, `nextflow.config`
now probes at config-parse time:

- It creates the work dir, writes a small file, symlinks to it, and reads through the link.
  On success it uses `'symlink'`. Any exception gives `'copy'`, the old behaviour.
- The probe runs where the tasks run. In the Docker image, Nextflow runs inside the
  container (entrypoint sets `NXF_NO_DOCKER=1`), so the probe sees the same bind mounts the
  tasks do. For `--no_docker` it runs on the host.
- `BRAINANA_STAGE_IN_MODE=copy|symlink` overrides the probe. Other values are ignored.
- The result is exported as `params.stage_in_mode` (listed in `known_flags.txt`, so the
  unknown-param guard accepts it) and printed by `main.nf`: `Work dir: inputs staged by symlink`.
- Nextflow 26 strict config syntax has no `finally`, so the probe files are removed in a
  second `try`. The rest of `nextflow.config` does not parse on 26.04 anyway (an existing
  `(int)` cast); brainana pins 25.10.2 in `run_brainana.sh` and in the Dockerfile.

Checked on NF 25.10.2:
- probe gives `symlink`;
- the env override gives `copy`;
- an unwritable work dir: the probe falls back quietly, then Nextflow refuses the dir as before;
- no probe file is left behind.

`stageInMode` is not part of the task hash (checked in `TaskHasher` in the 26.04 jar), so
switching modes does not by itself invalidate a work dir.

**Safety audit.** Under symlink staging, a process that writes through a staged input
would corrupt an upstream task (or the user's BIDS data). Every process in
`modules/{anatomical,functional,qc}.nf` was audited, including the Python it calls. None
does. What makes it safe:

- Staged directories are copied before being written into:
  `shutil.copytree(staged, local, symlinks=False)` at the base recon, the long recon and
  the change stats.
- `create_output_link` only deletes the link at the target name.
- `_reject_in_place` in `mri.py` refuses same-path writes.
- The repo contains no in-place tools (fslorient, fslcpgeom, 3drefit, `sed -i`).

One guard was added. In FUNC_COMPUTE_TSNR the output name is derived from the input name
and would equal it if the input did not end in `_bold.nii.gz`; the step now exits instead
of overwriting the input.

### 2. Prune task scratch at the end of heavy steps

`prune_task_scratch(config, patterns, scratch_dir='work')`:

- It deletes the files under `work/` that match the globs. A folder pattern removes the
  files inside it, then any folders left empty.
- It never removes a file that any symlink elsewhere in the task dir leads to. It follows
  each link chain hop by hop, and a link to a folder protects the whole folder. So an
  output made by `create_output_link` survives even if a pattern matches it.
- It never leaves `work/`, lexically or physically. A glob through a symlinked folder is
  ignored. Links are removed, never followed.
- It is skipped when `general.keep_intermediates: true`. The key is in `defaults.yaml`,
  the validator (bool) and the config generator.
- It never fails a task. It is called after outputs and `metadata.json` are written. Any
  error is logged as a warning and pruning stops. If the task dir could not be fully read
  (an unreadable subfolder could hide an output link), nothing is removed. A link hop whose
  type cannot be read (e.g. an unreadable upstream folder) is kept as a file and does not
  stop pruning.

Patterns, from the measurement:

| process | patterns (under `work/`) |
|---|---|
| ANAT_SYNTHESIS (+ `_T2W`) | `*_coreg_registered.nii.gz` |
| ANAT_CONFORM | `template_padded*.nii.gz`, `brain_for_conform.nii.gz`, `brain_for_reg.nii.gz` |
| ANAT_BIAS_CORRECTION (+ `_T2W`) | `*_bias_field.nii.gz`, `input_n4_prepared.nii.gz` |
| ANAT_SKULLSTRIPPING | `template_prior/`, `pre_inference_n4/` |
| ANAT_SURFACE_RECONSTRUCTION | `surface_prior_registration/*.nii.gz` |
| ANAT_SURFACE_BASE_ATLAS | `base_segmentation/template_prior/`, `base_segmentation/pre_inference_n4/`, `base_registration/*_inverse_warp.nii.gz`, `base_registration/*_registered.nii.gz` |
| ANAT_SURFACE_BASE_RECON | `surface_prior_registration/*.nii.gz` |
| ANAT_REGISTRATION | `anat_registered_tmean.nii.gz`, `anat2template_registered.nii.gz` |
| ANAT_APPLY_TRANSFORMATION | `t2w_registered_tmean.nii.gz` |
| FUNC_BIAS_CORRECTION | `*_bias_field.nii.gz`, `input_n4_prepared.nii.gz` |
| FUNC_COMPUTE_CONFORM | `template_padded*.nii.gz`, `brain_for_conform.nii.gz` |
| FUNC_COMPUTE_BRAIN_MASK | `pass1/`, `pass2/`, `pass2_n4/` |

None of these names is read by any later step or QC process (grep of `modules/`, `src/`,
`bin/`, `workflows/`). The surface-prior affine `.txt` files are kept; only the images go.

### 3. Move, not copy, the cross-sectional subject tree out of `work/`

ANAT_SURFACE_RECONSTRUCTION now moves the tree (a rename in the same task dir), as the
long and base reconstructions already did. All four surface processes (cross-sectional,
base template, base recon, long) call `move_into_task_output(src, dest)`. It replaces an
existing `dest` instead of nesting into it. It refuses a `src` that is a symlink, is not a
directory, or does not resolve inside the task dir. The old cross-sectional code moved
`result.output_file.resolve()`. When surface recon is disabled, that is the staged T1w,
and under symlink staging it resolves to an upstream task's or the BIDS dataset's file,
which a move would take away. The workflow does not run the process when recon is
disabled, so this was latent, but the helper makes it impossible.

## Options considered and not taken

- **`publishDir mode: 'link'`** (hard links). Nextflow's `link` mode has no copy fallback
  (`FilesEx.mklink(hard: true)` in 26.04). In Docker, `/output` and `/output_wd` are
  separate bind mounts, so `link()` fails with EXDEV and so does the publish. Hard-linking
  a symlink also publishes the symlink itself, and most outputs are symlinks into `work/`,
  so the output dir would hold dangling links.
- **Automatic cleanup** (`cleanup = true` / a `--cleanup_work` flag). Prototyped, then
  dropped at the user's request. For reference: Nextflow's cleanup runs only after a
  successful run, deletes task dirs without following links (checked with symlink staging:
  inputs and published files intact), and makes a later `-resume` start over.
- **Hard-link copies** of staged dirs (`copytree(copy_function=os.link)`) for the long and
  change-stats steps. A step that rewrites an existing file in place would then modify the
  upstream file. Not worth the risk.

## Rules for new or changed processes

- Never write, rename, delete or `touch` through a staged input, a file inside a staged
  dir, or a sibling of a `.resolve()`d input. Copy a staged dir before writing into it
  (`copytree(..., symlinks=False)`). Derive output names so they can never equal an input name.
- Write to `work/` and emit outputs with `create_output_link`.
- When a step makes large intermediates, end the script with
  `prune_task_scratch(config, [patterns])`, and add the patterns to the table above.
- To bring a folder out of `work/`, use `move_into_task_output`; don't copy it, and never
  `shutil.move` a resolved path.
- If a process ever must see real files, give it `stageInMode = 'copy'` in its
  `nextflow.config` block, and record why here.

## Resume across versions

The stage mode does not change task hashes. Changing a process's script text does, so
after this change the 12 pruning processes, ANAT_SURFACE_RECONSTRUCTION and
FUNC_COMPUTE_TSNR rerun when an older work dir is resumed.

## Verification

- `pytest tests`: 1147 passed, 3 skipped. `tests/test_work_dir_storage.py` covers pruning
  (outputs and link chains kept, the opt-out, no escape through links, emptied dirs
  removed), the validator and the config wiring.
- Review follow-up (2026-12-15: `move_into_task_output`, fail-safe pruning,
  `check_staged_writes`). `pytest tests`: 1156 passed, 3 skipped. Quick-tier smoke with
  the default (symlink) staging, written to `preproc/smoke_workdir/quick_session_longitudinal/`:
  `check_run.py` PASS 64/64, including the two new checks (206 tasks: no file changed after
  its task finished; the input dataset unchanged). All 7 surface tasks (3 cross-sectional,
  base template, base recon, 2 long) moved their trees with the helper: nothing nested,
  nothing left in the cross-sectional or base `work/` (each long task keeps its
  work-local copies of the staged base and cross trees, by design). Work dir 1061 MB,
  output 707 MB, no symlinks published.
- Smoke comparison, 2026-12-11 (run folders since deleted), quick tier (session_longitudinal; subjects noSesT1T2,
  T2only, funcOnly, long3Ses; NMT2Sym:res-1; GPU on), under
  `/mnt/DataDrive3/xliu/prep_test/brainana_test/preproc/smoke_workdir/`:
  `copy/` (new code, `BRAINANA_STAGE_IN_MODE=copy`), a `-resume` of `copy/` in symlink
  mode, and `symlink/` (new defaults). The baseline is the 2026-12-01 run of the same tier
  with the old code (`preproc/smoke/quick_session_longitudinal/`).
  - `check_run.py`: PASS (62/62) for all three steps.
  - The resume in symlink mode reran nothing: every process reported "N of N, cached: N".
    So switching the stage mode keeps existing caches.
  - Work-dir size, counting the 206 finished tasks of the final run in each case:

    | run | work dir | vs old |
    |---|---|---|
    | old code (copy staging, no pruning) | 2485 MB | |
    | new code, forced copy (pruning + move only) | 2176 MB | −12% |
    | new code, defaults (symlink + pruning + move) | 1058 MB | −57% |

    Published output is 707 MB, so the work dir went from 3.5× to 1.5× the output.
    The largest pruning gains were ANAT_SURFACE_RECONSTRUCTION (297 → 153 MB, the move)
    and ANAT_SKULLSTRIPPING (71 → 7 MB). The largest staging gains were
    ANAT_SURFACE_RECONSTRUCTION_LONG, ANAT_PROJECT_ATLASES_TO_SURFACE and
    ANAT_SURFACE_LONG_CHANGE_STATS (subject trees no longer copied), and FUNC_COMPUTE_TSNR
    and FUNC_COMPUTE_CONFOUNDS (BOLD no longer copied).
  - Published outputs: both runs published the same file list (1000 files, apart from
    the Nextflow report names), with no symlinks. 976 files are byte-identical. The
    rest differ by run-to-run nondeterminism, not by the stage mode:
    - Every task whose image data differ between the two runs with the same inputs is
      a registration step: ANAT_SYNTHESIS(_T2W) coregistration, ANAT_REGISTRATION,
      FUNC_COMPUTE_REGISTRATION, FUNC_WITHIN_SES_COREG, and FUNC_AVERAGE_TMEAN after
      coregistration. Everything downstream inherits the difference.
    - ANAT_SYNTHESIS (noSesT1T2) was rerun twice by hand from the copy run's own staged
      inputs (copy staging, single thread, CPU). All four results differ: two reruns,
      copy run, symlink run. They disagree by up to 6% of the intensity range on every
      voxel. Copy vs symlink falls inside that spread.
    - This is pre-existing and was not investigated further. Note that any
      copy-vs-copy rerun would show the same differences.
  - Integrity: in both work dirs, no regular file changed after its task's `.exitcode`
    was written (symlink: 206 tasks, 5315 files; copy: 210 tasks, 8070 files). No task wrote
    through a staged link into an upstream task. No file in the input dataset changed
    during the runs.
  - Staging sometimes points at a resolved file under an upstream task's `work/` folder,
    for example `work/pass2/brain_mask.nii.gz` from FUNC_COMPUTE_BRAIN_MASK, whose `pass2`
    folder is pruned. Pruning keeps every file a task link leads to, so the file was
    still there for every downstream task in both runs.
