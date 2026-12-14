# brainana Resource Calibration

Resource requirements calibrated from actual Nextflow trace data from **five datasets** (Dataset 1: PRIME-DE site-newcastle; Dataset 2: ElectrodeLocalization; Datasets 3–5: three separate nextflow report files). Allocations in `nextflow.config` started from the **maximum peak_rss across all five datasets** plus headroom. Comparison with fMRIPrep and DeepPrep included.

The traces predate several changes (template prior in skull stripping, v4 segmentation models, res-05 as the default output space, the two-pass skull strip, longitudinal surfaces). Treat the numbers as a floor, not as current measurements.

---

## 1. Reference Benchmarks

### fMRIPrep
- **Minimal**: 16 GB RAM, 4+ CPUs
- **Recommended**: 32 GB+ for recon-all

### DeepPrep
- **RAM + Swap**: ≥ 12 GB
- **Disk**: ≥ 20 GB
- **CPUs**: ≥ 4 logical cores
- **GPU (optional)**: ≥ 10 GB VRAM, NVIDIA driver ≥ 520.61.05, CUDA ≥ 11.8

### brainana (calibrated)
- **Minimal** (anat-only, single subject, no surface): 16 GB RAM, 4 CPUs
- **Recommended** (full anat+func, multiple subjects): 20 GB RAM, 8 CPUs
- **Surface reconstruction**: +2–8 GB per subject (ANAT_SURFACE_RECONSTRUCTION)
- **Heavy functional** (FUNC_APPLY_TRANSFORMS): up to ~15 GB peak per task (max 14.6 GB across D1–D5)

---

## 2. Trace Data Summary

### Dataset 1: PRIME-DE site-newcastle
- **Type**: Full anat+func, 10 subjects, multiple sessions, resting fMRI
- **Pipeline**: Anatomical + functional + QC + surface reconstruction

### Dataset 2: ElectrodeLocalization bids_preproc
- **Type**: Anatomical only, 9 subjects, single session
- **Pipeline**: Anatomical + surface reconstruction, no functional

### Dataset 3: nextflow_report.html
- **Type**: Full anat+func
- **Pipeline**: Anatomical + functional + QC + surface reconstruction

### Dataset 4: nextflow_report (1).html
- **Type**: Full anat+func (separate run/site)
- **Pipeline**: Anatomical + functional + QC + surface reconstruction

### Dataset 5: nextflow_report (2).html
- **Type**: Full anat+func (separate run/site)
- **Pipeline**: Anatomical + functional + QC + surface reconstruction

### Peak memory (peak_rss) by process — all five datasets

Values in GB. **Max** = maximum across D1–D5. The config column is the current base request (§3).

| Process | D1 | D2 | D3 | D4 | D5 | Max | Notes |
|---------|----|----|----|----|----|-----|-------|
| ANAT_CONFORM | 2.1 | 2.1–6.7 | 3.1 | 2.1 | 3.5 | **6.7** | D2 outlier; config 8 GB |
| ANAT_SKULLSTRIPPING | 1.9–2 | 2–2.2 | 2.2 | 2.0 | 2.1 | 2.2 | GPU; config 6 GB |
| ANAT_SURFACE_RECONSTRUCTION | 1.9–2 | 2.1–2.3 | 2.2 | 2.0 | 2.2 | 2.3 | config 8 GB |
| ANAT_REGISTRATION | 2.5–2.6 | 2.6 | 2.7 | 2.6 | 2.6 | 2.7 | config 5 GB |
| ANAT_BIAS_CORRECTION | 1.2–1.5 | 1.3–1.8 | 2.0 | 1.5 | 1.9 | 2.0 | config 8 GB |
| ANAT_SYNTHESIS | 1.7–5.2 | – | 2.6 | – | 3.7 | **5.2** | CPU (`label 'cpu'`, no GPU slot); config 6 GB |
| FUNC_APPLY_TRANSFORMS | 6.9 | – | **14.6** | 7.0 | 9.4 | **14.6** | config 16 GB |
| FUNC_COMPUTE_CONFORM | 2.0 | – | 1.9 | 2.0 | 2.0 | 2.0 | peak_vmem 16.7 GB |
| FUNC_APPLY_CONFORM | 3.2 | – | 5.5 | 3.2 | 4.5 | **5.5** | config 8 GB |
| FUNC_COMPUTE_BRAIN_MASK | 1.9–2 | – | 2.0 | 2.0 | 1.9 | 2.0 | GPU; config 4 GB |
| FUNC_COMPUTE_REGISTRATION | 1.3–1.4 | – | 1.3 | 1.4 | 1.1 | 1.4 | CPU-heavy; config 8 GB |
| **FUNC_MOTION_CORRECTION** | – | – | 1.6 | 1.7 | **3.1** | **3.1** | mcflirt 4D BOLD; config 6 GB |
| QC_SURF_RECON_TISSUE_SEG | 2.0 | 1.9–2 | 1.8 | 2.0 | 1.8 | 2.0 | measured with Workbench; now matplotlib, ~1 GB; config 2 GB |
| QC_CORTICAL_SURF_AND_MEASURES | 1.3–1.5 | 1.4–1.5 | 1.4 | 1.3 | 1.4 | 1.5 | config 4 GB |

### Peak virtual memory (peak_vmem)

Several processes have much higher peak_vmem than peak_rss due to mapped libraries and FSL/FreeSurfer patterns:

- ANAT_CONFORM: up to 20 GB vmem
- FUNC_COMPUTE_CONFORM: 16.7 GB vmem
- FUNC_COMPUTE_BRAIN_MASK: 12.6 GB vmem
- QC_SURF_RECON_TISSUE_SEG: 11.5 GB vmem (Workbench era)
- QC_CORTICAL_SURF_AND_MEASURES: up to 60 GB vmem (surfplot / VTK under Xvfb)

Physical RAM is better reflected by peak_rss; vmem is mainly for reference.

### Ranges in `nextflow.config` comments

The comments above some `withName` blocks quote wider RAM ranges than the table, from
other runs. They are not traced back to D1–D5. Where they differ:

| Process | Table max (GB) | Comment range (GB) |
|---|---|---|
| ANAT_SURFACE_RECONSTRUCTION | 2.3 | 2.1–10 |
| ANAT_SKULLSTRIPPING | 2.2 | 2–6.1 |
| ANAT_REGISTRATION | 2.7 | 2.6–4.6 |
| ANAT_BIAS_CORRECTION | 2.0 | 1.8–7.3 |
| FUNC_COMPUTE_REGISTRATION | 1.4 | 1–9.6 |
| FUNC_APPLY_CONFORM | 5.5 | 1–7.1 |
| FUNC_COMPUTE_BRAIN_MASK | 2.0 | 1.8–3.4 (before the two-pass skull strip) |
| QC_CORTICAL_SURF_AND_MEASURES | 1.5 | 2–4 |

---

## 3. Resource Allocation

### Per-process (`nextflow.config`)

Every block is a `withName` selector. `withName` matches the full process name, so an
alias (`FOO_LONG`, `FOO_T2W`) needs its own pattern. Notation:

- `cap(n)`: `capCpus` / `capMemory`, the fixed request clamped to the executor limits.
- `retry(m)`: `retryMemory`, `m × attempt^1.5`, clamped to the executor memory.
- `slotForks2`: `min(2, gpuSlotCount)` when GPU scheduling is on, else 2.
- `slotForksConform`: `gpuSlotCount` when GPU scheduling is on, else the executor CPU count.
- Retry 137–140: retries only on exit 137–140 (OOM / signals), `maxRetries = 3`.

| Process | cpus | memory | maxForks | time | On failure | Measured max (GB) |
|---|---|---|---|---|---|---|
| ANAT_SURFACE_RECONSTRUCTION(_LONG)?, ANAT_SURFACE_BASE_RECON | 1 | retry(8 GB) | 1 | 8h | retry 137–140 up to attempt 3, then ignore | 2.3 |
| ANAT_SURFACE_BASE_TEMPLATE | cap(2) | retry(8 GB) | 1 | 4h | retry 137–140 up to attempt 3, then ignore | – |
| ANAT_SURFACE_BASE_ATLAS | cap(2) | retry(8 GB) | slotForks2 | 8h | retry 137–140, else terminate | – |
| ANAT_SURFACE_LONG_CHANGE_STATS | 1 | retry(4 GB) | – | – | retry 137–140 up to attempt 3, then ignore | – |
| FUNC_APPLY_TRANSFORMS | cap(2) | retry(16 GB) | 1 | – | retry 137–140, else terminate | 14.6 |
| FUNC_WITHIN_SES_COREG | cap(3) | retry(16 GB) | 1 | – | retry 137–140, else terminate | – |
| ANAT_SKULLSTRIPPING | cap(2) | retry(6 GB) | slotForks2 | – | retry 137–140; exit 3 (empty mask) ignore; else terminate | 2.2 |
| ANAT_REGISTRATION | cap(2) | retry(5 GB) | slotForks2 | – | retry 137–140, else terminate | 2.7 |
| FUNC_COMPUTE_REGISTRATION | cap(3) | retry(8 GB) | slotForks2 | – | retry 137–140, else terminate | 1.4 |
| ANAT_T2W_TO_T1W_REGISTRATION | 1 | cap(6 GB) | – | – | default | – |
| ANAT_CONFORM | 1 | cap(8 GB) | slotForksConform | – | default | 6.7 |
| ANAT_BIAS_CORRECTION | 1 | cap(8 GB) | – | – | default | 2.0 |
| ANAT_SYNTHESIS | 1 | cap(6 GB) | – | – | default | 5.2 |
| FUNC_COMPUTE_CONFORM | 1 | cap(6 GB) | slotForksConform | – | default | 2.0 |
| FUNC_APPLY_CONFORM | 1 | cap(8 GB) | – | – | default | 5.5 |
| FUNC_COMPUTE_BRAIN_MASK | 2 | cap(4 GB) | from `withLabel: 'gpu'` | – | default | 2.0 |
| FUNC_BIAS_CORRECTION | 1 | cap(2 GB) | – | – | default | 1.1 (D4) |
| FUNC_MOTION_CORRECTION | 1 | cap(6 GB) | – | – | default | 3.1 |
| QC_SURF_RECON_TISSUE_SEG(_LONG)? | 1 | cap(2 GB) | – | – | default | ~1 (matplotlib) |
| QC_CORTICAL_SURF_AND_MEASURES(_LONG)? | 1 | cap(4 GB) | – | – | default | 1.5 |
| Everything else | 1 | 2 GB | – | – | default | |

"default" is the process default: `errorStrategy = 'retry'`, `maxRetries = 1`, any exit code.

`withLabel: 'gpu'` sets `maxForks = gpuSlotCount` when GPU scheduling is on, else 1. Only
ANAT_SKULLSTRIPPING, ANAT_SURFACE_BASE_ATLAS and FUNC_COMPUTE_BRAIN_MASK carry that label,
and `withName` wins over `withLabel`, so in practice it only sets FUNC_COMPUTE_BRAIN_MASK.
GPU slots, not `maxForks`, enforce the per-GPU limit; see
[device_management.md](device_management.md).

Gaps seen while re-reading the config (not changed):

- FUNC_COMPUTE_BRAIN_MASK has `cpus = 2` unwrapped, so `NXF_MAX_CPUS=1` would leave it
  unschedulable. In CPU mode it also runs one task at a time (`withLabel: 'gpu'` → 1).
- `ANAT_SYNTHESIS_T2W` and `ANAT_BIAS_CORRECTION_T2W` are aliases that match no selector,
  so they run on the 1 CPU / 2 GB defaults instead of 6 / 8 GB. Not measured.
- `tests/test_process_resources.py` guards only the surface family against this; it
  lists other unconfigured heavy-looking processes (e.g. ANAT_REGISTRATION_PASSTHROUGH,
  FUNC_APPLY_TRANSFORMS_MASK) as a separate audit.

### Global executor (scheduling pool)

`executor { name = 'local' }` with `cpus = NXF_MAX_CPUS` and `memory = NXF_MAX_MEMORY`,
default **8 CPUs / 20 GB** when neither is set. Profiles (`-profile <name>`):

| Profile | cpus | memory | Use case |
|---------|------|--------|----------|
| (none) | 8 | 20 GB | Default; or `NXF_MAX_CPUS` / `NXF_MAX_MEMORY` |
| **minimal** | 4 | 16 GB | Anat-only, 1–2 subjects |
| **local** | – | – | Only sets `process.executor = 'local'`; limits as without a profile |
| **recommended** | 8 | 32 GB | Full pipeline, multiple subjects |

A profile changes `executor.cpus` / `executor.memory` only. `capCpus`, `capMemory` and
`retryMemory` still clamp to `NXF_MAX_CPUS` / `NXF_MAX_MEMORY` (or 8 / 20 GB), and the
entrypoint does not lower profile values to the container size.

---

## 4. brainana System Requirements

Matches the table in `docs/installation.rst`.

| Tier | RAM + swap | CPUs | Disk | GPU (optional, NVIDIA) |
|------|-----|------|------|-----|
| **Minimal** | 16 GB | 4 | 20 GB | 6 GB VRAM |
| **Recommended** | 20 GB+ | 8 | 50 GB+ | 1× with ≥6 GB VRAM |
| **Production** | 32 GB | 8+ | 100 GB+ | 1× with ≥10 GB VRAM |

Without a GPU everything runs on the CPU, slower.

---

## 5. Where it's implemented

All items of the former implementation plan are done.

- `nextflow.config`: `executorCpus` / `executorMemory` from `NXF_MAX_CPUS` /
  `NXF_MAX_MEMORY` (default 8 / `'20 GB'`); `capCpus`, `capMemory`, `retryMemory`;
  `slotForks2`, `slotForksConform`; the `withName` blocks; `executor`; `profiles`.
- `entrypoint.sh`: defaults `NXF_MAX_CPUS=8`, `NXF_MAX_MEMORY=20g`, then
  `clamp_executor_limits` lowers them to the container's cgroup CPU quota and ~90% of its
  memory (Docker Desktop VM or `docker run --cpus/--memory`), with a warning.
- `tests/test_process_resources.py`: every surface-family process matches a selector.
- Flag and env-var reference: [../guides/parameters.md](../guides/parameters.md) (§3.5).
- User docs: `docs/installation.rst` (system requirements), `docs/usage_notes.rst`
  (`-profile`, `NXF_MAX_*`), `docs/faq.rst` (changing limits, memory errors).

---

## 6. Data Sources

| Dataset | Path / source | Type |
|---------|----------------|------|
| Dataset 1: PRIME-DE site-newcastle | `/mnt/DataDrive2/macaque/data_preproc/macaque_mri/PRIME-DE_brainana/site-newcastle/nextflow_reports` | Full anat+func |
| Dataset 2: ElectrodeLocalization | `/mnt/DataDrive2/macaque/data_raw/macaque_mri/ElectrodeLocalization/bids_preproc/nextflow_reports` | Anat-only |
| Dataset 3 | `nextflow_report.html` | Full anat+func |
| Dataset 4 | `nextflow_report (1).html` | Full anat+func |
| Dataset 5 | `nextflow_report (2).html` | Full anat+func |

Trace columns used: `peak_rss` (actual RAM), `peak_vmem` (virtual), `%cpu`, `realtime` (duration). Recommended config is derived from the **maximum peak_rss across all five datasets**.
