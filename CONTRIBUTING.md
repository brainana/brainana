# Contributing to Brainana

Thanks for contributing to Brainana.

## Local setup

1. Create and activate a Python 3.11+ environment.
2. Install Brainana with development and docs dependencies:

```bash
uv pip install -e ".[dev,docs]"
```

## Common developer commands

Run lint/format checks:

```bash
ruff check .
black --check .
```

Build docs locally:

```bash
sphinx-build -b html -W --keep-going -c docs docs docs/_build
```

## Smoke-testing a dev build

`scripts/smoke/run_smoke.sh` runs the pipeline on a small dataset made for this
purpose and then checks what it published:

```bash
scripts/smoke/run_smoke.sh unit     # pytest + BIDS discovery dry run          (~2 min)
scripts/smoke/run_smoke.sh quick    # + one session_longitudinal run, 4 subjects (~25 min)
scripts/smoke/run_smoke.sh full     # + all 5 subjects at all 3 synthesis levels (~1h45)
scripts/smoke/run_smoke.sh check <run_dir>   # re-check a finished run
```

Run `quick` before you open a PR that touches the pipeline, and `full` before a release.
Set `BRAINANA_SMOKE_SRC`, `BRAINANA_SMOKE_BIDS` and `BRAINANA_SMOKE_OUT` in the
environment or in `scripts/smoke/local.env` (not tracked). Set `ENABLE_GPU=0` to test on
the CPU, and `BRAINANA_IMAGE=<image>` (plus `BRAINANA_FS_LICENSE`) to test a Docker image.

- **Dataset.** `scripts/smoke/build_devtest.py` builds it from `devtest_spec.yaml`, and the
  runner rebuilds it when the spec changes. Each subject is named for the cases it covers:
  `noSesT1T2`, `T2only`, `funcOnly`, `twoSes`, `long3Ses`. The dataset's `README.md` lists
  them all.
- **Verdict.** Never trust the exit code of `run_brainana.sh`. Each run is judged by
  `scripts/smoke/check_run.py`, which writes `preprocessed/smoke_report.md` (FAIL rows first).
  A FAIL means a task failed, an expected output is missing, an image is broken, or a
  quality floor in `scripts/smoke/thresholds.yaml` was missed.

## Pull request expectations

- Keep changes scoped and reviewable.
- Add or update tests when behavior changes.
- Update docs for user-facing changes.
- Add a changelog entry in `CHANGELOG.md` (or explain why none is needed).
- Ensure docs build passes before requesting review.
- For dependency changes, ensure the `Dependencies` workflow passes — not just `Docs`.
- Do **not** bump the version in a feature PR. Edit `CHANGELOG.md` under `[Unreleased]` only;
  the version bump is the last commit of the release PR (see `docs_temp/guides/release.md`).

## Bumping the version

Run `python scripts/bump_version.py X.Y.Z` — never edit the version by hand. It updates
every site the release touches (`pyproject.toml`, `uv.lock`, the `CHANGELOG.md` heading, the
Brainana Lite `BRAINANA_REF`, the `docs/*.rst` example Docker tags and the scratch runners),
then reports anything still on the old version. `--dry-run` previews without writing.

`tests/test_version.py` enforces the one site where staleness breaks users: a
`BRAINANA_REF` pinned to a `vX.Y.Z` tag must match `pyproject.toml`, because Colab clones
that ref. Dev refs (`main`, a SHA, `feat/<topic>`) are skipped, so the Brainana Lite smoke
workflow is unaffected.

Full reference: `docs_temp/guides/version.md`.

## Removing or moving a dependency

`grep "import <pkg>" src/` is **not** sufficient evidence that a dependency is unused.
A dependency can be needed *transitively, at call time*. On 2026-06-02 `pyvista` was
dropped on exactly that evidence and silently broke surface topology repair for 55 days,
because `pymeshfix.MeshFix.__init__` probes for pyvista rather than brainana importing it.
`tensorboard` was removed in the same commit for the same reason (reached via
`torch.utils.tensorboard`) and had to be hotfixed 20 minutes later.

Before removing a dependency:

1. Run the `Dependencies` workflow. It installs for real; `docs.yml` uses
   `pip install --no-deps` and can never see a missing dependency.
2. If the dependency is only reachable at call time, add a test that *calls* it —
   see `tests/surfrecon/test_topology_fix.py` for the pattern.
3. If a module legitimately needs an extra, register it in both
   `tests/tools/import_all.py::OPTIONAL` and
   `tests/test_dependency_declarations.py::OPTIONAL` (a test asserts they agree).

## Documentation update checklist

Use this checklist for PRs that change behavior:

- [ ] `README.md` links/instructions are still accurate.
- [ ] Relevant pages under `docs/` are updated.
- [ ] `CHANGELOG.md` is updated (or marked as not applicable).
- [ ] Docs build succeeds locally.
