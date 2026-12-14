# Logging: where a run's messages end up

What exists today, layer by layer, and how to trace a failed task. Replaces
`archive/logging_command_log.md`, whose `commands.log` system was never in the code.

## 1. Python logging (`nhp_mri_prep`)

- `src/nhp_mri_prep/utils/logger.py` holds the package logger `nhp_mri_prep`, pinned to
  `WARNING` at import. Format `LOG_FORMAT` (`time | LEVEL | message`, no milliseconds).
- `general.verbose` (`defaults.yaml`, default `2`) is normalized to 0/1/2 by
  `normalize_verbose()` and mapped to ERROR/INFO/DEBUG by `verbose_to_log_level()`
  (`Config.get_log_level()`). Nothing in the pipeline applies that level to a logger.
  Its one effect is `antsRegistration --verbose 1|0` in `ants_cpu_register()`.
- `setup_logging()` (attaches handlers, clears root handlers and quiets the sibling
  packages `nhp_skullstrip_nn`, `fastsurfer_nn`, `fastsurfer_surfrecon`, `fireants`) is
  exported but called only by dev scripts. `setup_step_logging()`,
  `setup_workflow_logging()` and the `log_step_*` / `log_workflow_*` helpers are
  exported and have no callers.
- Steps use `logging.getLogger(__name__)`, i.e. children of `nhp_mri_prep`, so inside a
  task their effective level is `WARNING`: warnings and errors reach `.command.err`,
  `logger.info` does not.
- `ensure_stderr_logging_if_unconfigured()` (`utils/nextflow.py`) adds a root stderr
  handler when the root has none. Called by `steps/qc.py` (at import) and
  `steps/tsnr.py`. It does not lift the `WARNING` pin on `nhp_mri_prep.*`.
- Some third-party code configures the root logger itself: FireANTs calls
  `logging.basicConfig(level=INFO)` on import, so `INFO:fireants...` lines do show up in
  `.command.err`. A few module heredocs (`modules/functional.nf`) set up their own
  `__main__` logger at INFO.
- `quiet_external_output(logger)` redirects raw stdout/stderr to `logger.debug` and sets
  `TQDM_DISABLE=1` when `logger` is not enabled for INFO. Used around the segmentation
  network (`operations/preprocessing.py`) and FireANTs (`operations/fireants_registration.py`).
  In a task that is always the case, so their prints and progress bars are dropped.
- `utils/system.py` `run_command()` logs the command line and duration at INFO, the first
  500 characters of stdout/stderr at DEBUG, and on failure the command, exit code and full
  stderr/stdout at ERROR. ERROR passes the `WARNING` pin, so a failing
  external command shows up in `.command.err` with its stderr, followed by the traceback.

Facts you need after the run (device, CPU fallback, engine) go in the step's
`metadata.json` via `save_metadata()`, not in a log line.

## 2. Nextflow

Per-task files, in the task dir `<workDir>/<xx>/<hash>/`:

| File | Content |
|---|---|
| `.command.sh` | The task script as run (heredoc Python included) |
| `.command.run` | Nextflow wrapper: `beforeScript`, staging, env |
| `.command.out` / `.command.err` | Task stdout / stderr |
| `.command.log` | Combined output as seen by Nextflow |
| `.exitcode` | Exit status |
| `.command.trace`, `.command.begin` | Metrics for the trace file; start marker |

`workDir`: local runs use `--work_dir`, else `NXF_WORK`, else `~/.nextflow/work`
(`nextflow.config`). Docker uses `<work_root>/work`, `<work_root>` being `--work_dir`
or `<output>_wd` (`entrypoint.sh`).

`PYTHONFAULTHANDLER=1` (`beforeScript`) puts the Python stack of a native abort (exit 134)
in `.command.err`.

The run log is `$NXF_HOME/logs/nextflow.log` (`run_brainana.sh` sets `NXF_LOG` and passes
`-log`). Locally `NXF_HOME` defaults to `~/.nextflow`; in Docker it is `<work_root>`.
Resume metadata (`.nextflow/`) sits in the launch dir: `--work_dir` or the project dir
locally, `<work_root>` in Docker.

`<output>/nextflow_reports/`:

| File | Written by |
|---|---|
| `nextflow_report_<timestamp>.html`, `nextflow_timeline_<timestamp>.html` | `nextflow.config` (new file per run) |
| `nextflow_trace.txt`, `nextflow_dag.svg` | `nextflow.config` (overwritten each run) |
| `config.yaml` | effective config, `param_resolver.groovy` |
| `anatomical_jobs.json`, `functional_jobs.json` | discovery |
| `reused_anat.json` | `collect_reused_anat.py`, only with `--anat_from` |
| `run_status.json` | `workflow.onComplete` in `main.nf`: success, exit status, error message/report, duration, task counts |

QC HTML reports (`<output>/sub-*.html`) are also built in `workflow.onComplete`, so a
run that aborts still gets one, with the error in its run-status section.

## 3. Surface reconstruction

`fastsurfer_surfrecon` keeps FreeSurfer-style logs in `<subjects_dir>/<subject>/scripts/`
(published under `<output>/fastsurfer/<subject>/scripts/`):

- `fastsurfer_recon.cmd`: every FreeSurfer command with stage id, timestamp and `cd`
  (`wrappers/base.py` `run_fs_command`; path from `config.py` `cmd_log_file`).
- `recon-surf.log`: the `fastsurfer_surfrecon` logger at INFO (`pipeline.py`
  `_setup_logging`, path from `io/subjects_dir.py`).

## 4. Tracing a failed task

1. `<output>/nextflow_reports/run_status.json`: did the run fail, and the error report.
2. `grep -E 'FAILED|ABORTED' <output>/nextflow_reports/nextflow_trace.txt`: `name`
   (process and tag, e.g. `ANAT_WF:ANAT_CONFORM (<sub>_<ses>)`), `hash`, `exit`,
   `peak_rss`. Exit 137 is usually an OOM kill (the heavy processes retry on 137–140);
   exit 3 from ANAT_SKULLSTRIPPING is an empty brain mask (ignored, the subject is
   skipped).
3. The `hash` (e.g. `02/7017c4`) is the start of the task dir under `workDir`; complete it
   with a glob.
4. In that dir: `.command.err` first, then `.command.out`, `.exitcode`, and
   `.command.sh` to see what ran. To rerun by hand: `bash .command.run` in the dir.
5. For a surface task, also read `scripts/recon-surf.log` and the tail of
   `scripts/fastsurfer_recon.cmd` in the subject tree.
6. Nothing in the task dir: look in `nextflow.log` (staging, scheduling, config errors).
