# Smoke test: design notes

Code: `scripts/smoke/` (`run_smoke.sh`, `build_devtest.py`, `devtest_spec.yaml`,
`check_run.py`, `thresholds.yaml`). Tests: `tests/test_smoke_check.py`.
How to run it: `CONTRIBUTING.md`, section "Smoke-testing a dev build".

## How to run it

One-time setup: put the paths for this machine in `scripts/smoke/local.env` (not
tracked), or export the same variables. A variable set in the environment wins over
`local.env`, e.g. `BRAINANA_SMOKE_OUT=/elsewhere scripts/smoke/run_smoke.sh quick` to keep
an earlier run.

```bash
BRAINANA_SMOKE_SRC=/mnt/DataDrive3/xliu/prep_test/brainana_test/dataset_devtest_bak    # source data
BRAINANA_SMOKE_BIDS=/mnt/DataDrive3/xliu/prep_test/brainana_test/dataset_devtest        # built from SRC
BRAINANA_SMOKE_OUT=/mnt/DataDrive3/xliu/prep_test/brainana_test/preproc/smoke          # runs go here
BRAINANA_FS_LICENSE=/mnt/DataDrive3/xliu/prep_test/freesurfer_license.txt              # docker only
```

Then, from the repo root:

```bash
scripts/smoke/run_smoke.sh unit                 # pytest + discovery dry run (~2 min)
scripts/smoke/run_smoke.sh quick                # unit + one session_longitudinal run (~25 min)
scripts/smoke/run_smoke.sh full                 # unit + all subjects at 3 levels (~1h45)

# long runs: detach so they outlive the terminal
setsid nohup scripts/smoke/run_smoke.sh full > smoke_full.log 2>&1 < /dev/null &
```

Options and variants:

- `--clean`: delete the previous run of the same tier/level first. It only deletes a
  directory marked `.brainana_smoke`. Without `--clean` or `--resume`, an existing run
  dir is refused.
- `--resume`: continue a run with Nextflow `-resume`. Use it for debugging only; see
  Tiers below for why.
- `ENABLE_GPU=0 scripts/smoke/run_smoke.sh quick`: run on the CPU (sets
  `general.gpu_device=-1`).
- `BRAINANA_IMAGE=liuxingyu987/brainana:4.0.0 scripts/smoke/run_smoke.sh quick`: test a
  Docker image instead of the local venv.
- `NXF_MAX_CPUS` / `NXF_MAX_MEMORY`: default to 4 / "40 GB" (the shared box's slice).

Reading the result:

- Each run lives in `$BRAINANA_SMOKE_OUT/<tier>_<level>/`, with `config.yaml`, `run.log`,
  `preprocessed/` and `preprocessed_wd/`.
- The verdict is `preprocessed/smoke_report.md`, FAIL rows first; there is also a
  `.json` version. The terminal shows the FAIL/WARN rows and a one-line verdict. The
  script exits 1 if any run fails.
- A failed task's row includes the tail of its `.command.err`.
- `$BRAINANA_SMOKE_OUT/summary.tsv` keeps one line per run: date, tier, level, minutes,
  verdict.

Check an existing run without re-running it:

```bash
scripts/smoke/run_smoke.sh check $BRAINANA_SMOKE_OUT/quick_session_longitudinal
# any brainana output, e.g. an old release run (reports to a separate dir)
python scripts/smoke/check_run.py <output_dir> [--work-dir <wd>] [--bids-dir <input on host>] \
    [--report-dir <dir>] [--only integrity contract sanity quality truth resources]
```

Pass `--bids-dir` for Docker runs: their job files record `/input/...` paths.

Change the dataset by editing `scripts/smoke/devtest_spec.yaml`. The runner rebuilds the
dataset when the spec or the builder is newer than `smoke_truth.json`. To rebuild by hand:

```bash
python scripts/smoke/build_devtest.py --source $BRAINANA_SMOKE_SRC --dest $BRAINANA_SMOKE_BIDS
```

Change the floors in `scripts/smoke/thresholds.yaml`, then rerun
`pytest tests/test_smoke_check.py`. The tests use the real thresholds file.

## Why

The old dev test (`scripts/scratch/test_brainana_local_levels.sh` on the original `dataset_devtest`, now `dataset_devtest_bak`)
judged a run only by `run_status.json`'s `success` field. That field stays true when:

- one of the 26 processes with `errorStrategy 'ignore'` fails;
- two outputs collide on one name (`publishDir` does not overwrite, so the result is a
  missing file);
- a mask or registration is wrong but the process exits 0.

On top of that, `run_brainana.sh` exits 0 even when Nextflow refuses its arguments.

## Tiers

| tier | what | wall time |
|---|---|---|
| unit | pytest (~1.5 min) + discovery dry run on the smoke dataset | ~2 min |
| quick | unit + `session_longitudinal`, subjects noSesT1T2, T2only, funcOnly, long3Ses | ~25 min (measure) |
| full | unit + all 5 subjects at `subject`, `session`, `session_longitudinal` | ~1h45 |

`quick` uses `session_longitudinal` because it runs the session path and adds the base
and long surface streams. The cross-session (`subject`) synthesis path runs only in
`full`. Configs are generated from `defaults.yaml` with three overrides:
`output_space=NMT2Sym:res-1`, `synthesis_level`, and `bids_filtering.subjects`.

`--resume` is off by default. The Nextflow task hash does not cover the Python package
that the task scripts import, so a resumed run can reuse a result from before a code change.

## Dataset (dataset_devtest)

Built from the original devtest data (`dataset_devtest_bak`, the pre-2026-12 `dataset_devtest`) by `build_devtest.py`, deterministically: the noise is
seeded and gzip is written with mtime 0, so two builds are byte-identical. Subjects are
renamed after the cases they cover:

| subject | was | cases |
|---|---|---|
| noSesT1T2 | sub-01 | no sessions, no sidecars, q0/s0 T1w, **2 T1w runs** (run-2 = run-1 moved 3/-2/1.5 deg, 2/-1.5/1 mm, 2% noise), **T2w stored RAS with a 10 deg oblique header** |
| T2only | sub-T2w | T2w-only subject, q0/s0 header |
| funcOnly | sub-032183 | func-only, acq-, .nii float32, no SliceTiming, PE k, decoy copy under derivatives/ |
| twoSes | sub-032309 | T1w+T2w in one session, func-only session, **T1w qform shifted 15 mm from its sform** |
| long3Ses | sub-032309m | 3 sessions, identical T1w in ses-001/003 (zero longitudinal rates are correct), T2w-only session with 2 runs of different FOV, 3D bold with test-xxx |

Bold = new cases. The qform/sform case sits on an anatomical because only anatomicals
go through `normalize_anat_input` → `reconcile_qform_sform`.

Left out on purpose:
- PET: it takes the same 3D-bold path that long3Ses already covers.
- 0.27 mm anat: slow and memory-heavy.
- Hard anatomy: belongs in `dataset_surf`.
- Wrongly labelled orientation: belongs in `dataset_misorient`.

## Checks

The checker reads what was asked for from the discovery output (`anatomical_jobs.json`,
`functional_jobs.json`), so it follows the synthesis level and the subject filter by
itself. It works on old runs too: v3.3.0 runs pass.

- **Alignment without a reference.** "At a local optimum" means the NMI at the published
  alignment beats the NMI after every ±2-voxel integer shift. Integer shifts mean no
  interpolation blur favours either side. This is checked for anat→template, T2w→T1w,
  and func→anat (or func→template for func-only subjects).
- **No writes through staged inputs** (integrity section, needs the work dir). Under
  symlink staging a task's inputs are links to upstream task files or to the input
  dataset. No regular file in a task dir of this run may be newer than that task's
  `.exitcode`. A FAIL names the owning task and the tasks that link to the file. No file
  in the input dataset may be newer than the run's first `.command.sh`. Both use file
  mtimes only, so the trace's timezone (container vs host) does not matter.
- **Synthesis ground truth.** The synthesized image sits on the run-1 grid. Its
  correlation with the run-1 input must recover at least 75% of the gap between
  "run-2 not registered" (0.889) and "perfectly registered" (0.994). Both reference
  values are computed at build time and stored in `smoke_truth.json`.

## Threshold calibration (2026-12-01)

Ranges over the v4.0.0 devtest runs (sub, ses, seslong; local), all PASS:

| metric | observed | floor |
|---|---|---|
| anat brain mask vs template Dice | 0.944–0.969 | 0.90 |
| anat T1w vs template corr | 0.838–0.952 | 0.75 |
| anat T2w vs template corr | 0.850 | 0.75 |
| NMI margin over best 2-voxel shift (anat→tpl / T2w→T1w / func→anat / func→tpl) | ≥0.084 / ≥0.030 / ≥0.029 / ≥0.055 | > 0 |
| func mask inside dilated template brain | ≥0.9998 | 0.95 |
| tSNR median | 33–110 | 15–300 |
| peak RSS of one task | ≤2.3 GiB | warn > 30 |

Fault injection on a symlinked copy of the v4.0.0 sub run: all six faults were reported
as FAIL. The faults: a deleted bold output, a zeroed template mask, a FAILED trace row,
the T2w and a boldref rolled by 3 voxels, and confounds columns dropped.
