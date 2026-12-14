# Configuration System — Reference & Update Guide

A single place to understand how config works in brainana and exactly what to
touch when you add, change, or remove a parameter. Read Part 1 once; use the
checklists in Part 3 every time you make a change.

> **Golden rule:** `src/nhp_mri_prep/config/defaults.yaml` is the source of truth.
> Every other surface (validator, generator UI, docs) must agree with it, and
> `tests/test_config_consistency.py` fails the build if they drift.

---

## Part 1 — The full picture

### Two config layers

| Layer | Source of truth | Holds | Read by |
|---|---|---|---|
| **Runner / Nextflow** | `nextflow.config` `params { }` block | I/O paths, CLI-overridable options, GPU & executor tuning | `main.nf`, `workflows/*.nf`, `run_brainana.sh`, `entrypoint.sh` |
| **Scientific / pipeline** | `src/nhp_mri_prep/config/defaults.yaml` | every processing parameter (anat/func/registration/…) | the Python ops + the Groovy resolver |

### The five surfaces that must stay in sync

1. **Definition** — `src/nhp_mri_prep/config/defaults.yaml` (value + inline `# type: …` comment).
2. **Validation (Python)** — `src/nhp_mri_prep/config/config_validation.py` (allowed values / types / ranges).
3. **Resolution (Groovy)** — `workflows/param_resolver.groovy`, `workflows/config_helpers.groovy` (priority merge + effective-config generation).
4. **Generation UI** — `docs/_static/config_generator.html` (interactive form users download a YAML from).
5. **Docs** — `docs/usage_notes.rst` (CLI args), `docs/processing.rst` (prose), and this `docs_temp/` reference.

Plus the **drift guard**: `tests/test_config_consistency.py`.

A CLI-overridable parameter also touches the flag surfaces — `nextflow.config` `params{}`,
`known_flags.txt` and `USAGE.txt` (see Part 3 and [parameters.md](parameters.md)).

> There is intentionally **no `nextflow_schema.json` / nf-schema plugin** today.
> The "schema" role is the five surfaces above kept in sync by hand + the test.
> (Adopting nf-schema is the long-term way to collapse surfaces 1–4 into one —
> see "Future direction" at the end.)

### How a parameter flows at runtime

```
CLI  --output_space X          nextflow.config params{}  (declares CLI params, default null)
user --config_file my.yaml            │
defaults.yaml  ────────────────┐      │
                               ▼      ▼
        workflows/param_resolver.groovy
          generateEffectiveConfig()  =  defaults.yaml  ◀ user YAML ◀ CLI --param
                               │   (priority: CLI > user YAML > defaults.yaml)
                               ▼
        <output_dir>/nextflow_reports/config.yaml   ← the single "effective config"
                               │
   ┌───────────────────────────┼───────────────────────────┐
   ▼                           ▼                            ▼
discover_bids_for_nextflow.py  each Nextflow process        (reports)
  validate_config(effective)   load_config('${config_file}')
  → HARD FAIL on bad values     → passes config= into the op functions
```

The priority order and the CLI → YAML mapping are owned by
[parameters.md §2–3](parameters.md#2-parameter-resolution-priority).

Key facts that follow from this diagram:

- **Validation runs once, early**, in `discover_bids_for_nextflow.py` (right after
  the config is loaded), and hard-fails with a friendly message. This is the only
  place bad user values are caught before compute.
- **Every process passes `config=` explicitly** into the operation functions, so
  user overrides always take effect. `get_config()` returns **defaults only** and
  is just a fallback for direct Python API use — never rely on it inside the
  pipeline; pass the loaded config.
- The **effective config** written to `nextflow_reports/config.yaml` is the exact,
  fully-resolved settings a run used (good for debugging / reproducibility).

### CLI-overridable vs YAML-only parameters

Most parameters are **YAML-only** (set them in a config file). A small set are also
**CLI-overridable**, wired through `PARAM_MAPPING` in `param_resolver.groovy` — the list is
the CLI → YAML table in [parameters.md §3.4](parameters.md#34-cli--yaml-mapping).

Workflow-only params (not in YAML) live only in `nextflow.config`:
`bids_dir`, `output_dir`, `config_file`, `work_dir`, `anat_from`,
`gpu_count`, `max_jobs_per_gpu` in the `params{}` block; `stage_in_mode` (the work-dir
symlink probe, `symlink` | `copy`; the env var `BRAINANA_STAGE_IN_MODE` overrides it) and
`python_exe` (the detected venv/conda `python3`) are assigned **outside** `params{}`
(`params.X = …` near the top of the file).
(Executor limits are **env vars**, not params: `NXF_MAX_CPUS`, `NXF_MAX_MEMORY`.)

---

## Part 2 — Key files at a glance

| File | Role |
|---|---|
| `src/nhp_mri_prep/config/defaults.yaml` | **Source of truth.** Every YAML param + inline doc. |
| `src/nhp_mri_prep/config/config_validation.py` | Allowed-value/type/range checks. `validate_config()` dispatches to per-section validators. |
| `src/nhp_mri_prep/config/config_io.py` | Load/merge/save YAML+JSON; `get_default_config()`, `load_config()`, `_deep_merge()`. |
| `src/nhp_mri_prep/config/config.py` | `Config` class; `get_config()` (defaults-only global), `set_config()` (seed user config for direct API use). |
| `src/nhp_mri_prep/config/bids_adapter.py` | `update_config_from_bids_metadata()` — per-run override of `func.slice_timing_correction` from the BOLD sidecar (disables it without valid `SliceTiming`/`RepetitionTime`; otherwise enables it and fills slice times, `tzero`, TR and the slice encoding direction); called from `modules/functional.nf`. |
| `src/nhp_mri_prep/utils/nextflow.py` | `load_config()` used inside every process (raw YAML load). |
| `workflows/param_resolver.groovy` | Priority merge, type coercion, `generateEffectiveConfig()`, `PARAM_MAPPING`. |
| `nextflow.config` | `params{}`, executor/profiles, process resources. |
| `known_flags.txt` / `USAGE.txt` | Accepted CLI flag names (read by `flags.sh` and `main.nf`) / the human `--help` text. See [parameters.md §5](parameters.md#5-unknown-flag-behavior). |
| `src/nhp_mri_prep/nextflow_scripts/discover_bids_for_nextflow.py` | Pre-flight: BIDS structure check + `validate_config()` + job discovery. |
| `docs/_static/config_generator.html` | Interactive config builder (mirrors `defaults.yaml`). |
| `docs/config_generator.rst` | RTD page introducing the builder (screenshot `docs/_static/pipeline_details/config_generator.png` + feature list); refresh both when the builder's groups or features change. |
| `docs/usage_notes.rst` / `docs/processing.rst` | User-facing CLI + processing docs. |
| `tests/test_config_consistency.py` | Drift guard: defaults validate, generator covers every default key with a path-named field, enum options, validator rejections (Part 5). |

---

## Part 3 — Update checklists

### ➕ Add a new YAML parameter (`section.subsection.key`)

1. **`defaults.yaml`** — add the key with a value and an inline comment stating
   type/range, e.g. `dof: 6  # int: degrees of freedom (6, 9, or 12)`.
2. **`config_validation.py`** — add a check in the matching `validate_*` function
   (create one and register it in `validate_config()` if the section is new).
   Enum-like or typed params **must** be validated (that's what the audit's F5 was).
3. **`config_generator.html`** — update **all three** sync points (or deliberately
   skip; see "internal parameters" below):
   - the **form field** (an `<input>`/`<select>`) whose `id` is the **full dotted path with
     dots → underscores** — `anat.skullstripping_segmentation.fastSurferCNN.model` →
     `id="anat_skullstripping_segmentation_fastSurferCNN_model"`. A key with deliberately
     no control of its own goes in `GENERATOR_FIELDLESS_KEYS` in the consistency test, with
     the reason (`test_generator_field_ids_mirror_config_paths`).
   - the **embedded default object** (the `const defaults = {` literal in the page's script),
   - the **JS field-collection** block (`config.section.key = document.getElementById('…').…`).
   - For an **enum**, one `<option value="…">` per allowed value, and add the `<select>` id
     to the `test_generator_offers_every_enum_value` parametrize list (and its
     `validate_config` branch) so a value the validator accepts cannot be missing from the UI.
4. **Consumer code** — read it defensively: `config.get("section.key", <default>)`
   (Python `Config`) or `reg_config.get("key", <default>)` (plain dict in a process).
5. **Docs** — if user-facing, mention it in `docs/processing.rst` (prose) and, if
   CLI-overridable, in `docs/usage_notes.rst`.
6. **Run the guard:** `pytest tests/test_config_consistency.py`.

### ➕ Also make it CLI-overridable (`--my_param`)

Do everything above, **plus**:

7. **`nextflow.config`** — declare it in `params { }` (default `null`).
8. **`known_flags.txt`** — add `my_param`. **Required:** `main.nf` rejects every `params.X`
   not listed there, and a param declared in `params{}` is always present — so a declared
   param missing from `known_flags.txt` aborts **every** run, not just ones that pass it.
   The wrappers (`entrypoint.sh`, `run_brainana.sh`) also reject the flag without it.
9. **`USAGE.txt`** — add it to the `--help` listing (also printed by the unknown-flag error).
10. **`param_resolver.groovy`** — add `'my_param': 'section.key'` to `PARAM_MAPPING`.
11. **Workflow `.nf`** — read it via the resolver: `getParam(params,'my_param')`,
    `getParamBool(...)`, `getParamList(...)`, etc.
12. **`run_brainana.sh` / `entrypoint.sh`** — only for entrypoint-level handling. Hyphen
    aliases (`--my-param`) need nothing: `normalize_flag` in `flags.sh` rewrites them for
    every name in `known_flags.txt`.
13. **`docs/usage_notes.rst`** — add it to the Command-line arguments section, and the
    inventory in [parameters.md §3.1](parameters.md#31-nextflow-pipeline-params-canonical-underscore).

### ✏️ Change an existing parameter

- **New default value:** edit `defaults.yaml` **and** the generator's embedded
  default + the field's shown value. (Consumer `.get(key, X)` fallbacks should
  match the new default too.)
- **New allowed values / range:** edit the enum/range in `config_validation.py`
  **and** the generator control (`<select>` options, `min`/`max`). Confirm
  `defaults.yaml`'s value still validates (`test_defaults_validate_clean`).
- **Rename a key:** treat as remove-old + add-new across all surfaces, and grep
  consumers: `grep -rn "old_key" src/ modules/ workflows/ docs*/`.

### ➖ Remove a parameter

Delete it from: `defaults.yaml`, its validator block, the generator's three sync
points (and `GENERATOR_FIELDLESS_KEYS` / the enum parametrize list if it is there), the
docs, and every consumer (`grep -rn "the_key"`). For a CLI param also: `params{}`,
`PARAM_MAPPING`, `USAGE.txt`, and `known_flags.txt` last (keeping it there a release longer
lets old command lines run, as with `use_gpu`). Run the guard test.

### 🔒 Internal parameter (advanced, **not** user-exposed)

Some knobs should exist for developers but not be advertised (e.g.
`registration.fireants_allow_cpu`). Convention:

- **Do NOT** put it in `defaults.yaml`, the generator, or user docs.
- Give it a hardcoded default at the read site: `reg_config.get("key", <default>)`.
- Optionally keep a defensive check in `config_validation.py` so a power user who
  sets it in raw YAML still gets validated.

This keeps `test_config_consistency.py` green (it only requires *defaults.yaml*
keys to appear in the generator) while leaving an escape hatch.

---

## Part 4 — The validation model

- `validate_config(config)` (in `config_validation.py`) merges the user config
  over defaults, then dispatches to per-section validators
  (`validate_func_config`, `validate_anat_config`, `validate_registration_config`,
  `validate_motion_correction_config`, …). Each raises `ValueError`/`TypeError`
  with the house-style message ending in *"Please fix this in your configuration file."*
- It is invoked **hard-fail** in `discover_bids_for_nextflow.py` (pre-flight) and
  also inside the `Config` class (`__init__`/`update`/`validate`) for direct API use.
- Unknown/optional sections (`quality_control`, `orientation_mismatch_correction`)
  are only validated **if present** — validators never reject unknown keys, so
  adding a new section to defaults is safe.
- The Groovy resolver (`getYamlBool/Int/Float/List`) validates **soft** (warns +
  falls back to default). That's fine because Python validation already hard-failed
  on the same effective config upstream. Don't rely on Groovy for hard validation.

**To add a new allowed-value check:** find/create the section's `validate_*`
function, raise with the standard message, and add a rejection case to the
`test_validators_reject_bad_values` parametrize list in the consistency test.

---

## Part 5 — The drift guard (`tests/test_config_consistency.py`)

Run it after any config change:

```bash
source .venv/bin/activate            # env with torchio etc.
pytest tests/test_config_consistency.py -q
```

It asserts:

- **`test_defaults_validate_clean`** — `defaults.yaml` passes its own validator.
- **`test_generator_covers_every_default_key`** — every leaf key in `defaults.yaml`
  appears somewhere in `config_generator.html`. (This is what would have caught the
  missing `func.confounds` and `fireants_allow_cpu` fields.)
- **`test_generator_field_ids_mirror_config_paths`** — every leaf has a field whose `id`
  is its full path with dots → underscores, unless listed in `GENERATOR_FIELDLESS_KEYS`.
- **`test_every_synthesis_level_validates`** / **`test_generator_offers_every_synthesis_level`**
  — every `VALID_SYNTHESIS_LEVELS` value validates and has an `<option>`.
- **`test_generator_offers_every_enum_value`** — same for the other enums in its parametrize
  list (`anat_primary_modality`, the fastSurferCNN `model`); **add a new enum here**.
- **`test_longitudinal_*`** (three tests) — `session_longitudinal` requires surface
  reconstruction; the `longitudinal` subsection rejects bad values and accepts an empty key.
- **`test_validators_reject_bad_values`** — enum/typed params actually get rejected.
- **`test_confounds_*`** (four tests) — the `func.confounds` numeric keys accept valid
  values, reject bad ones and bools, and absent keys are ignored.

**When it fails:**
- *"generator is missing … X"* → either add X to the generator (all 3 sync points),
  or, if X is intentionally internal, remove it from `defaults.yaml` and give it a
  code default (see Part 3, "internal parameter").
- *"has no field whose id is the config path for … X"* → rename the field's `id` (and its
  `getElementById` in the collection block) to the path form, or add X to
  `GENERATOR_FIELDLESS_KEYS` with the reason it has no control.
- *"defaults … validate"* → your new validator is stricter than the shipped default,
  or the default value is wrong. Fix one of them.

---

## Part 6 — Gotchas & conventions

- **`build/` and `docs/_build/` are gitignored** — they're regenerated artifacts.
  Never edit config there; a stale copy under `build/lib/.../defaults.yaml` is just
  a local build output, not repo state.
- **`gpu_device` has two scopes.** `general.gpu_device` is the **global** policy
  (`main.nf` reads it to decide if GPU scheduling is on at all; set `-1`/`"cpu"` to
  force CPU everywhere). Per-model knobs like
  `anat.skullstripping_segmentation.fastSurferCNN.gpu_device` pick a device *within*
  that policy.
- **`output_space` is validated twice, differently:** Groovy `validateOutputSpace`
  checks **format** (regex), while `utils/templates.py` checks **existence** against
  the actual template zoo at resolve time. A value can pass the format check and
  still fail later if that template isn't installed.
- **Unknown flag names are rejected**, not silently ignored: `entrypoint.sh` (Docker,
  before any setup), `run_brainana.sh` (before BIDS discovery) and `main.nf` (backstop for
  direct `nextflow run`) all check against `known_flags.txt`. A misspelled `--anat_ony`
  aborts with the `USAGE.txt` listing. The flip side: a new param must be added there
  (Part 3, step 8). Details: [parameters.md §5](parameters.md#5-unknown-flag-behavior).
  YAML keys are different — validators never reject *unknown* YAML keys (Part 4).
- **Effective config** is at `<output_dir>/nextflow_reports/config.yaml` — inspect
  it to see exactly what a run resolved to.

---

## Future direction (optional, larger change)

To eliminate hand-syncing entirely, promote `defaults.yaml` to a real schema (typed
comments or a sibling `nextflow_schema.json`) and **generate** the other surfaces
from it: the generator fields, a published "Parameters" doc page, and the validator's
allowed-values. nf-schema is **still not adopted**. Unknown-parameter detection no longer
needs it — `known_flags.txt` + the three guards already do that — so what adopting
**nf-schema** (`validateParameters()`) would add is typed validation of CLI params at the
Nextflow boundary, and it could replace `known_flags.txt` as the allowlist. Until then, the
checklists above + the drift test are the contract.
