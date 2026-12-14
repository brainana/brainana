# Brainana workflow manager and Docker implementation

This note explains **two layers** in brainana: **Docker** supplies a fixed runtime (tools + Python + Nextflow binary), and **Nextflow** supplies dataset-scale orchestration (DAG, parallelism, resume, resources). It then walks through how they connect in practice and where the code lives.

---

## How Nextflow and Docker each work—and work together

### Roles in one sentence

| Layer | Responsibility |
|-------|----------------|
| **Docker** | Ship and run **one known environment**: neuroimaging CLIs, Python deps, Java/Nextflow, GPU/Xvfb bits, and host-friendly defaults (mounts, UID, work dirs). |
| **Nextflow** | Turn a BIDS study into a **DAG of processes**: discover jobs, wire channels, run tasks in parallel, cache/resume, allocate CPUs/RAM, and coordinate GPU concurrency inside the workflow logic. |

They are **not duplicates** of each other: Docker answers “*what machine are we on?*”; Nextflow answers “*what runs when, on which inputs, with what resources?*”.

### What Docker does (in brainana)

- **Build** (`Dockerfile`): multi-stage image with ANTs (prebuilt zip), FSL, AFNI, slim FreeSurfer, Python venv via frozen `uv sync --extra full`, FireANTs CUDA fused ops (always built, pinned to v1.5.0), pinned Nextflow, and `/etc/profile.d/neuroenv.sh` for tool variables.
- **Run** (`entrypoint.sh`): handle `--help` and reject unknown flags, default and clamp the executor limits to the container, validate bind mounts, map **Nextflow state** (`NXF_HOME`, `NXF_WORK`, `NXF_LAUNCH_DIR`) onto a **persistent work directory** (default beside output), align **container UID** with mounted output owner via `gosu` when possible, probe FreeSurfer license if surf recon is on, start **Xvfb** for headless QC, then exec **`./run_brainana.sh run main.nf ...`**.
- **Policy:** sets **`NXF_NO_DOCKER=1`** inside the image so Nextflow does **not** spawn a *second* container per task—the brainana container **is** already the full runtime.

### What Nextflow does (in brainana)

- **`run_brainana.sh`**: CLI normalization and unknown-flag rejection, **BIDS discovery** before `main.nf`, then invokes Nextflow with project `nextflow.config`.
- **`main.nf` + `workflows/*.nf` + `modules/*.nf`**: declare processes (Python + external tools), connect outputs to downstream inputs, branch anat vs func, nested surf recon, and **GPU slots** (`bin/brainana_gpu_slot.sh`, an `flock` per slot under `<work_dir>/.gpu_slots`) shared by every GPU step. See [device_management.md](device_management.md). QC reports are built in `workflow.onComplete`, not as DAG nodes.
- **`workflows/param_resolver.groovy`**: merge **CLI → YAML → defaults**, emit **effective config** for every task.
- **`nextflow.config`**: `workDir`, stage-in mode, retries, per-process CPU/RAM, thread env from `task.cpus`, optional **`process.container`** when *not* inside the all-in-one image (see modes below).

Flags and environment variables are listed in [../guides/parameters.md](../guides/parameters.md); this note does not repeat them.

### How they work together (recommended path)

Typical user flow: **`docker run ... image /input /output --work_dir ...`**.

```mermaid
flowchart TB
  subgraph host["Host"]
    IN["BIDS volume"]
    OUT["Output volume"]
    WD["Work volume optional"]
  end

  subgraph container["brainana container"]
    EP["entrypoint.sh<br/>mounts, UID, GPU, Xvfb, NXF_*"]
    RB["run_brainana.sh"]
    DISC["discover_bids_for_nextflow.py"]
    NF["Nextflow main.nf"]
    P["Processes<br/>Python, FSL, ANTs, AFNI, FS, …"]
  end

  IN --> EP
  OUT --> EP
  WD --> EP
  EP --> RB
  RB --> DISC
  DISC --> NF
  NF --> P
  P --> OUT
  P --> WD
```

1. **Host** bind-mounts BIDS, output, and (strongly recommended) a persistent work directory.
2. **Docker** starts the container; **entrypoint** prepares identity, env, and Nextflow home on writable mounts.
3. **`run_brainana.sh`** runs **discovery** → JSON job lists for channels.
4. **Nextflow** executes the DAG; each **process** runs *inside the same container filesystem* (no nested Docker in this mode).
5. **Outputs and cache** land on host mounts, so reruns **resume** and are inspectable after the container exits.

### Two execution modes (same workflow, different outer shell)

| Mode | Who runs Docker | `NXF_NO_DOCKER` | Typical use |
|------|-----------------|-----------------|-------------|
| **A. Single-container (recommended)** | You `docker run` once; entrypoint sets `NXF_NO_DOCKER=1` | **Set** (inside container) | Production, CI, laptops: one image = full stack. |
| **B. Nextflow-spawned containers** | Nextflow executor pulls/runs `brainana:latest` per process | **Unset** on the host | Dev / clusters where each task should be its own container. |

Mode A avoids **double containerization** (container-in-container) and matches the published Docker UX: **the image is the computer**, Nextflow is the **scheduler on that computer**.

---

## Pipeline architecture (Nextflow detail)

### 1. Entry point and launcher

- **`run_brainana.sh`** wraps the Nextflow CLI: resolves `main.nf` (or another `.nf`), sets `NXF_HOME`, `NXF_VER`, the log path (`NXF_LOG`) and the **launch directory** (so `.nextflow/` metadata can live on a persistent volume—important for **resume** in Docker), then `exec`s Nextflow.
- Flags are **underscore-canonical** (`--work_dir`, `--config_file`, `--freesurfer_license`, `--no_resume`). `flags.sh` (shared with `entrypoint.sh`, allowlist in `known_flags.txt`) maps hyphen aliases such as `--work-dir` to the underscore form. For `main.nf` the wrapper rejects unknown flags (exit 2, usage from `USAGE.txt`), folds `--config` into `--config_file`, turns `--freesurfer_license` into `FS_LICENSE` and `--no_docker` into `NXF_NO_DOCKER=1`.
- For `run` on the main pipeline, it invokes **BIDS discovery** before starting Nextflow (see below). `BRAINANA_DRY_RUN=1` skips discovery and prints the Nextflow command instead.

### 2. Top-level Nextflow workflow

- **`main.nf`** (DSL 2) composes sub-workflows, notably:
  - **`ANAT_WF`** – anatomical path (including nested surface reconstruction where configured).
  - **`FUNC_WF`** – functional path, fed outputs from anatomical registration when not `anat_only`; with `--anat_from` it runs alone on an earlier run's anatomical outputs.
- Before the sub-workflows, `main.nf` rejects unknown params (backstop for direct `nextflow run`), checks a custom template path, writes the effective config and `dataset_description.json`.
- **QC reports** are generated in **`workflow.onComplete`**, so they are written on success and after an early abort. The handler also writes `nextflow_reports/run_status.json` and prints a failure summary.
- **`workflows/param_resolver.groovy`** merges configuration with priority **CLI → user YAML → `defaults.yaml`**, and generates an **effective config** file (`<output>/nextflow_reports/config.yaml`) so every process reads the same resolved settings.
- **GPU slots** replace the former token queue: a GPU step sources `bin/brainana_gpu_slot.sh` at run time and holds an `flock` on one of `gpuCount × maxJobsPerGpu` slot files under `<work_dir>/.gpu_slots`, so concurrent GPU jobs respect `max_jobs_per_gpu` across the whole run. The GPU is not a task input, so `-resume` does not depend on which GPU a task drew. Details in [device_management.md](device_management.md).

### 3. Pre-flight BIDS discovery (Python)

- **`src/nhp_mri_prep/nextflow_scripts/discover_bids_for_nextflow.py`** runs **before** Nextflow when the wrapper runs the main pipeline with `bids_dir` / `output_dir` (and related args).
- Responsibilities:
  - Validate the config (`validate_config`), so bad values fail before any compute.
  - Built-in structural BIDS checks (`validate_bids`; always on, no way to skip). It does not run `bids-validator`.
  - Discover anatomical and functional **jobs** from the dataset (and optional filters: subjects, sessions, tasks, runs).
  - Print a **summary** of what will run.
  - Write `anatomical_jobs.json` and `functional_jobs.json` under `<output>/nextflow_reports/` for Nextflow to turn into **channels**.
- A non-zero exit aborts the wrapper before Nextflow starts.

This separates **validation and planning** from execution so failures are obvious early and progress reporting can reflect the full job set.

### 4. Sub-workflows and modules

- **`workflows/anatomical_workflow.nf`**, **`workflows/functional_workflow.nf`**, **`workflows/surfrecon_workflow.nf`**, etc., chain **processes** defined in **`modules/*.nf`**.
- Each process typically invokes **`${PYTHON}`** or external tools with paths into `src/` (via `PYTHONPATH` in `nextflow.config`).
- **Groovy helpers** (`channel_helpers.groovy`, `config_helpers.groovy`, etc.) keep channel construction and config paths consistent.

### 5. `nextflow.config` (global execution policy)

- **`workDir`** – centralized intermediate files (CLI `--work_dir`, `NXF_WORK`, or default under home).
- **Docker toggle** – `nextflow.config` treats **`NXF_NO_DOCKER`** as “disable Nextflow’s Docker integration”; when Docker is enabled, `process.container` can point at `brainana:latest` and add `--gpus all` when GPUs exist (host-side Nextflow-container mode).
- **GPU hints** – `nvidia-smi` at config parse time for GPU count and a heuristic for concurrent jobs per GPU from free VRAM.
- **`stageInMode`** – chosen at parse time by a probe at the top of the file: create a symlink in the work dir and read through it. Success gives `'symlink'`, any failure `'copy'`. `BRAINANA_STAGE_IN_MODE=copy|symlink` overrides the probe. `main.nf` logs the mode in use. Design in [work_dir_file_management.md](work_dir_file_management.md).
- **`beforeScript`** – sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS`, etc., from **`task.cpus`**, hides every GPU (`CUDA_VISIBLE_DEVICES=""`, `BRAINANA_DEVICE=cpu`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`) and exports the GPU slot table. It runs on the host before `docker run`, so with per-task Docker these variables reach the container only through `docker.envWhitelist`.
- **Retries** – default `errorStrategy = 'retry'`, `maxRetries = 1`, with overrides per process where needed.
- **Resources** – set per process by `withName` blocks (cpus, memory, maxForks, time), wrapped in `capCpus` / `capMemory` / `retryMemory` so no request exceeds the executor limits (`NXF_MAX_CPUS` / `NXF_MAX_MEMORY`, default 8 / 20 GB). Labels (`'cpu'`, `'gpu'`) only feed `withLabel: 'gpu'` `maxForks`. Calibration: [resource_calibration.md](resource_calibration.md).

### 6. Python “workflows” inside packages

Some subpackages (e.g. **fastsurfer_surfrecon**) expose a **Python class pipeline** for their own multi-step logic. That is **in-process** orchestration for that component. It complements—but does not replace—the **Nextflow** layer that scales across a full BIDS dataset.

---

## Docker container implementation (`Dockerfile` + `entrypoint.sh`)

Brainana ships a **single runtime image** (Debian Bookworm–based) built by a **multi-stage** `Dockerfile` so heavy compile steps and large downloads stay out of the final layer where possible.

### Image build (`Dockerfile`)

| Stage / concern | What it does |
|-----------------|----------------|
| **`ants-builder`** | Downloads a **pre-built ANTs** release zip (generic x86-64) into `/opt/ants` instead of compiling on the build host—avoids CPU-feature binaries that break under QEMU/Rosetta on Apple Silicon. |
| **`python-builder`** | Installs **`uv`**, creates **`/opt/venv`**, runs **`uv sync --extra full --frozen`** twice: dependencies from `pyproject.toml` / `uv.lock` alone (cacheable layer), then the project tree on top. No editable pip fallback: it was removed on purpose, because a failed sync silently became an unpinned resolve that also dropped the `[tool.uv]` simpleitk override. Strips caches/tests from the venv to shrink the image. |
| **`fireants-fused-ops-builder`** | Always built. Adds **CUDA toolkit 12.3** and builds **FireANTs `fused_ops`** from the `v1.5.0` tag (matches `fireants==1.5.0` in `uv.lock`) into the same venv, with a fixed **`TORCH_CUDA_ARCH_LIST`** so the extension compiles without a GPU at build time; fused ops load with `--gpus all` at runtime. |
| **`freesurfer-download`** | Fetches FreeSurfer tarball and extracts with an **exclude list** (`docker/files/freesurfer7.4.1-exclude.txt`) for a slimmer install (e.g. no bundled subject data for NHP-focused use). |
| **Final runtime image** | Installs OS packages (OpenGL/X11 stack for AFNI/FSL/FS, **Xvfb**, **Java 17**, **graphviz** for Nextflow DAG SVG, **procps** for metrics, **gosu**, locales, etc.). Copies **ANTs**, **FSL** (with pruning of unused dirs), **AFNI** tarball, **FreeSurfer** from prior stages, and the **Python venv** from builders. |

**Runtime layout and environment**

- **Project root:** `/opt/brainana` (repo copy from builder); **`PYTHONPATH=/opt/brainana/src`** so `nhp_mri_prep` and other packages import without extra installs.
- **Python:** `PATH` prefers **`/opt/venv/bin`**; caches like **`MPLCONFIGDIR`** / **`PYTHONPYCACHEPREFIX`** point under **`/tmp`** so arbitrary UIDs (after `gosu`) can write.
- **Tool paths:** image `ENV` sets the tool homes, `PATH` and **`LD_LIBRARY_PATH`** (`/opt/ants/lib` + `$FSLDIR/lib`). `/etc/profile.d/neuroenv.sh` re-exports **`FSLDIR`**, **`AFNI_HOME`**, **`ANTSPATH`**, **`FREESURFER_HOME`**, **`FS_LICENSE`**, **`FSLOUTPUTTYPE`** and **`PATH`**, and a later build step appends the **venv CUDA runtime / torch lib** dirs to `LD_LIBRARY_PATH` and sets **`LD_PRELOAD`** to the venv `libcudart.so.12` for the fused ops. `entrypoint.sh` sources it; the `beforeScript` unsets `LD_PRELOAD` in CPU-mode runs.
- **Nextflow:** Pinned **`NXF_VER`**, **`NXF_HOME=/opt/nextflow`** with framework pre-downloaded at build time so cold starts avoid network fetches.
- **Process identity:** Image does **not** `USER neuro` by default; the **entrypoint** runs as root first, then drops privileges (see below).
- **Container interface:** **`ENTRYPOINT`** → `/opt/brainana/entrypoint.sh`; **`CMD`** → `/input` `/output` as positional BIDS/output mounts.

### Runtime entrypoint (`entrypoint.sh`)

The entrypoint is the **Docker-specific policy layer** between bind mounts and Nextflow:

1. **Sources `neuroenv.sh`** so non-interactive Nextflow subprocesses inherit the same tool and library paths as an interactive shell.
2. **Run-wide environment:** **`NXF_NO_DOCKER=1`** (no nested task containers—already inside the brainana image), `NXF_ANSI_LOG` (default `true`), `NXF_MAX_CPUS` / `NXF_MAX_MEMORY` (default `8` / `20g`), then `clamp_executor_limits` lowers them to the container's cgroup CPU quota and ~90% of its memory, with a warning. Sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
3. **`-h` / `--help`** anywhere in the args prints `USAGE.txt` and exits, unless the first arg is `bash`/`sh`.
4. **Parses arguments:** optional positional input/output dirs (default `/input` `/output`; a leading flag is never taken as a dir), `--config` / `--config_file`, `--work_dir` (or `-w`), `--freesurfer_license`, **`--no_resume`**, each normalized by `flags.sh` so hyphen aliases work. The rest is passed through. **Unknown flags** among the rest exit 2 before any heavy setup. `bash` / `sh` as first arg execs a shell. Default config is **`/opt/brainana/src/nhp_mri_prep/config/defaults.yaml`**.
5. **Validates mounts:** requires an existing **`INPUT_DIR`**; creates **`OUTPUT_DIR`** if needed and requires it writable.
6. **Work / Nextflow state:** default work root **`${OUTPUT_DIR}_wd`** if `--work_dir` omitted; sets **`NXF_HOME`** and **`NXF_LAUNCH_DIR`** to it and **`NXF_WORK`** to `<work_root>/work`, and symlinks the pre-cached Nextflow framework from `/opt/nextflow`—so **resume metadata lives on the mounted work volume**, not only inside ephemeral container layers. `--work_dir` is not forwarded to Nextflow; `NXF_WORK` carries it.
7. **User mapping (root → host UID):** if running as root, **`stat`** the mounted output owner; **`chown -R`** the work dir to that UID/GID, skipped when the work dir root already has that owner (every resume after the first); uses **`useradd`** / **`groupadd`** to create matching passwd/group entries when the container lacks that UID, adds the pipeline user to **GPU device GID** and **`render`** for `/dev/nvidia*` / DRM access, then **`exec gosu <username> ./run_brainana.sh run main.nf ...`** so files on the host are not root-owned. Falls back to root with warnings if user creation fails (e.g. restrictive environments). A root-owned output dir keeps the run as root.
8. **FreeSurfer:** if surface reconstruction is enabled (defaults + user YAML), requires **`--freesurfer_license`**, checks the file exists, and runs a lightweight **`mri_convert`** license probe before starting the pipeline.
9. **GPUs:** counts them with `nvidia-smi --list-gpus`. With none (e.g. no `--gpus all`) it exports `CUDA_VISIBLE_DEVICES=""` unless the user set it. Prints a banner (input, output, config, work, user, GPUs).
10. **Headless display:** starts **Xvfb** on a default **`DISPLAY`** (`:99`) for QC / OpenGL paths that expect an X server.
11. **Launches the same path as bare metal:** **`./run_brainana.sh run main.nf`** with `--bids_dir`, `--output_dir`, `--config_file`; appends **`-resume`** by default unless **`--no_resume`**.

Together, **`Dockerfile`** answers “what software is in the box,” and **`entrypoint.sh`** answers “how that box behaves on real clusters and laptops” (mounts, users, GPUs, resume, licenses, Nextflow home).

---

## Benefits

| Area | Benefit |
|------|--------|
| **Parallelism** | Many independent jobs (subjects, sessions, runs) run concurrently subject to executor and resource limits. |
| **Caching and resume** | Nextflow skips completed tasks when inputs and parameters are unchanged; persistent `work_dir` and metadata enable long runs to recover after interruption. |
| **Resource control** | Declared CPU/RAM per process type; shared **GPU slots** (`flock`) cap GPU concurrency across anatomical and functional GPU steps. |
| **Reproducibility** | Pinned image + merged **effective config** + versioned scripts reduce environment drift versus ad hoc shell loops. |
| **Fail-fast planning** | Unknown-flag rejection, config validation and built-in BIDS checks run before the expensive DAG, surfacing typos, bad layouts or filters early. |
| **Cross-tool consistency** | Single parameter resolution path and process `env` (threads, `PYTHONPATH`, Python executable) align behavior across heterogeneous tools. |
| **Operations** | Nextflow’s DAG, logs, and reports suit monitoring and debugging better than unstructured bash-only pipelines. |

### Docker-specific benefits

| Area | Benefit |
|------|--------|
| **Dependency stability** | One image bundles FSL, ANTs, AFNI, FreeSurfer, Nextflow, Python env, and supporting runtime libs. |
| **User/permissions behavior** | `entrypoint.sh` starts as root, then drops to output-owner UID/GID with `gosu` when possible so host-mounted outputs are not root-owned. |
| **GPU compatibility** | Container runtime supports `--gpus all`; entrypoint handles GPU device-group access for the runtime user and starts Xvfb for headless QC rendering. |
| **Resume robustness** | Entrypoint maps Nextflow state (`NXF_HOME`, `NXF_WORK`, `NXF_LAUNCH_DIR`) into persistent work dirs under output/work mounts to keep resume metadata. |
| **Reproducible runtime behavior** | Nextflow version is pinned (`NXF_VER`), framework is pre-cached, and image `ENV` plus `neuroenv.sh` standardize PATH/LD_LIBRARY_PATH/tool vars. |
| **Fits the host** | Executor limits default to 8 CPUs / 20 GB and are clamped to what the container actually has, so a small Docker Desktop VM does not get tasks it cannot hold. |

---

## Key file map

| Path | Role |
|------|------|
| `run_brainana.sh` | Launcher, discovery hook, arg normalization |
| `flags.sh`, `known_flags.txt`, `USAGE.txt` | Shared flag allowlist, hyphen→underscore normalization, unknown-flag check, `--help` text |
| `main.nf` | Top-level Nextflow workflow, unknown-param backstop, effective config, `onComplete` QC reports + `run_status.json` |
| `nextflow.config` | Executor limits, stage-in probe, GPU detection + slot table, optional per-task Docker, resources, threading, reports |
| `bin/brainana_gpu_slot.sh` | GPU slot acquisition (`flock`), sourced by GPU steps |
| `Dockerfile` | Multi-stage build of the brainana runtime image (neuroimaging stack + Python env + Nextflow) |
| `entrypoint.sh` | Container runtime policy (flag check, executor clamp, UID/GID mapping, resume dirs, license checks, Xvfb, handoff to `run_brainana.sh`) |
| `workflows/*.nf` | Sub-workflows (anat, func, surf recon, …) |
| `modules/*.nf` | Process definitions calling Python/CLI |
| `workflows/param_resolver.groovy` | CLI + YAML merge, effective config |
| `src/nhp_mri_prep/nextflow_scripts/discover_bids_for_nextflow.py` | Pre-Nextflow BIDS job discovery and JSON for channels |
| `src/nhp_mri_prep/...` | Step implementations used by modules |

---

## Bottom line

- **Docker** implements the **reproducible runtime**: what is installed, how the process user matches mounted data, where Nextflow keeps its metadata on disk, and how GPUs and headless graphics behave in a container.
- **Nextflow** implements the **reproducible workflow**: job graph, parallelism, caching/resume, per-process resources, and configuration merging across the full BIDS study.
- **Together (recommended):** you run **one** brainana container; **entrypoint** prepares the host-facing details; **Nextflow** runs **inside** that container with **`NXF_NO_DOCKER=1`**, so orchestration is layered cleanly without nesting containers per task.
