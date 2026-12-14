# Development and release workflow: code changes, docs, GitHub, Docker publish

This guide is a practical end-to-end workflow you can follow after making changes in `brainana`.
It owns the dev → PR → release → publish workflow and the release checklist. Version
resolution, stamping and what `scripts/bump_version.py` edits are in [version.md](version.md).

## 0) One-time setup (local machine)

Make sure these are installed and authenticated:

- `git`
- `python` (3.11+)
- `uv`
- `docker`
- GitHub CLI (`gh`) logged in (`gh auth login`)

For Docker Hub publish, you also need a Docker Hub account and `docker login` before `docker push`.

For the smoke runs, set `BRAINANA_SMOKE_SRC`, `BRAINANA_SMOKE_BIDS`, `BRAINANA_SMOKE_OUT`
(and `BRAINANA_FS_LICENSE` for Docker) in `scripts/smoke/local.env` — see
[smoke_test.md](smoke_test.md).

## Workflow overview

### Feature / PR path

1. Dev on a feature branch: checks, `scripts/smoke/run_smoke.sh quick` if you touched the pipeline, optional **Brainana Lite** with `BRAINANA_REF = feat/<topic>` (pushed).
2. Open PR; merge to `main` when CI is green.
3. During feature PRs: only `CHANGELOG.md` → `[Unreleased]` (do not bump `pyproject.toml` version). The release PR carries the bump, under the conditions in [version.md — Release PR](version.md#4-what-to-update-on-release).

**What CI checks.** Two workflows:

- `.github/workflows/deps.yml` (the "Dependencies" workflow) — `uv lock --check`, an
  import-every-module walk on core deps, and `pytest -q` on the full dependency set. Runs on
  PRs (path-filtered: `pyproject.toml`, `uv.lock`, `src/**`, `tests/**`, `modules/**`,
  `workflows/**`, `main.nf`, `nextflow.config`, `docs/_static/config_generator.html`, the
  workflow itself), on every push to `main`, and weekly (Mondays; the weekly run also imports
  the `lite` extra on Python 3.11 and 3.13).
- `.github/workflows/docs.yml` — the Sphinx PR check, `sphinx-build -W --keep-going` (warnings
  are errors). Runs on every PR.

There is no black/ruff CI.

### Release path (the release PR)

Release work happens in **four phases**. The bump is the **last commit of the release PR**
(4.0.0 shipped this way: bump `73ec987`, merged via PR #8 as `09120a0`). **Tag** the merged
commit on `main` only after the pre-tag gates pass; **Colab/cloud Lite** with `v${VERSION}`
only **after** the tag is pushed to GitHub.


| Phase                     | What you prove                                  | When                                                        |
| ------------------------- | ----------------------------------------------- | ----------------------------------------------------------- |
| **A. Release prep**       | Version + docs + notebook ref aligned           | On the release branch, uncommitted until gates pass         |
| **B. Pre-tag gates**      | Tests, docs, smoke on venv + Docker image, Lite | On the release branch, before the bump is committed/merged |
| **C. Merge + tag + push** | Immutable `v${VERSION}` on GitHub               | After B passes and PR CI is green                           |
| **D. Post-tag + publish** | Colab/users, GitHub Release, Docker Hub, RTD    | After C                                                     |


```mermaid
flowchart TB
  dev["Dev + checks"]
  liteDev["Lite smoke feat branch"]
  pr["Feature PRs merged"]
  versionEdit["Release branch: bump_version.py + CHANGELOG body + docs"]
  localChecks["pytest + sphinx -W"]
  smokeVenv["run_smoke.sh full (venv)"]
  dockerBuild["docker build --build-arg BRAINANA_VERSION"]
  dockerTest["BRAINANA_IMAGE=... run_smoke.sh full"]
  liteLocal["Lite local BRAINANA_REF=branch/main/SHA"]
  releaseCommit["commit bump as last commit; push; PR CI green"]
  merge["merge release PR (no squash)"]
  tagPush["git tag -a vVERSION on merged commit; push tag"]
  liteCloud["Lite Colab BRAINANA_REF=vVERSION"]
  ghRelease["gh release create"]
  dockerPush["docker push"]
  verify["Verify RTD Docker Hub"]
  fix["Fix and rebuild"]

  dev --> liteDev
  liteDev --> pr
  pr --> versionEdit
  versionEdit --> localChecks
  localChecks --> smokeVenv
  smokeVenv --> dockerBuild
  dockerBuild --> dockerTest
  dockerTest -->|pass| liteLocal
  dockerTest -->|fail| fix
  fix --> dockerBuild
  liteLocal --> releaseCommit
  releaseCommit --> merge
  merge --> tagPush
  tagPush --> liteCloud
  liteCloud --> ghRelease
  liteCloud --> dockerPush
  ghRelease --> verify
  dockerPush --> verify
```



**Rules:**

- Run **Brainana Lite** when you touch the notebook, `brainana[lite]` install path, or lite preprocessing/QC code (see [Brainana Lite testing](#brainana-lite-testing)).
- **On release:** run `python scripts/bump_version.py ${VERSION}` (never hand-edit version strings), then sync README + RTD docs in the same uncommitted pass. The script also sets `BRAINANA_REF = "v${VERSION}"` in the notebook (the shipped default).
- Do not **commit the bump**, **merge**, **tag**, or **docker push** until pre-tag gates pass (pytest, sphinx, smoke on venv and Docker image, Lite local).
- The bump is the **last commit** on the release branch; review fixes go in before it (see [version.md — Release PR](version.md#4-what-to-update-on-release)).
- **Post-tag Colab smoke** is required for releases that ship Brainana Lite (`BRAINANA_REF=v${VERSION}` needs the tag on GitHub).
- **Git tag vs GitHub Release:** push the annotated tag `v${VERSION}` first, then `gh release create`. **Docker push** can use an image built in the pre-tag phase — the image version comes from the `BRAINANA_VERSION` build-arg, not from the git tag or `pyproject.toml`, and the build fails without it.

**Direct push to `main` (fallback).** With no release PR to carry the bump, it can be
committed directly on `main` with `[skip ci]` in the message (allowed by
[version.md](version.md#4-what-to-update-on-release), but the bump then never runs through CI).
Same gates, same tag step.

**When to tag:** After the release PR is merged and you trust the merged commit (pre-tag gates). Before Colab clone at `v${VERSION}`, RTD **stable**, and `gh release create`. You cannot test Colab with `BRAINANA_REF=v${VERSION}` until that tag exists on GitHub — use the pushed release branch, `main` or a commit SHA pre-tag instead.

**Tag already pushed with wrong notebook ref:** fix on `main`; if the tag is public and consumed, prefer a patch release (`v1.1.1`) rather than moving the tag. If the tag is local-only, fix the commit and re-tag before first push.

---

## Version & docs sync (release prep)

Use one `VERSION` (e.g. `1.1.0`), on the release branch, before pre-tag gates (leave
changes uncommitted until they pass).

1. `python scripts/bump_version.py ${VERSION}` (`--dry-run` to preview, `--date` for a
   CHANGELOG date other than today). What it edits and why — `pyproject.toml`, `uv.lock`,
   the CHANGELOG heading, the example Docker tags in three `docs/*.rst` pages, the notebook
   `BRAINANA_REF`, the scratch runners — is in
   [version.md §4](version.md#4-what-to-update-on-release), together with the manual
   leftover grep.
2. Then by hand:


| File / area                    | What to update                                                         | Notes                                                                                                                                                                 |
| ------------------------------ | ---------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`.venv` editable install**   | `uv pip install -e .`                                                  | Refreshes dist-info so `importlib.metadata` matches; `get_version()` reads `pyproject.toml` directly in the source tree, but pytest still checks dist-info alignment. |
| **CHANGELOG.md**               | Review the body now under `[${VERSION}] - YYYY-MM-DD`                  | The script already moved the `[Unreleased]` entries under the new heading. Copy the section into `gh release create --notes-file`.                                   |
| **README.md**                  | New features, links, status, Brainana Lite, install pointers           | No pinned version required (uses RTD `stable` / `latest`), but README should describe what ships in this release.                                                     |
| **docs/** (RTD)                | New/changed behavior; any version mention the script's sweep reported | Add or edit RST pages so **stable** matches the release.                                                                                                             |
| **RTD build (local)**          | `sphinx-build -b html -W --keep-going -c docs docs docs/_build`        | Run **after** the bump so built HTML shows the new `release` version.                                                                                                |
| **RTD (hosted)**               | No manual upload                                                       | After you push tag `v${VERSION}`, RTD builds **stable** from that tag; confirm green on [RTD builds](https://readthedocs.org/projects/brainana/builds/).              |


**Docs / RTD gotchas:**

- **Sphinx extensions are pinned in FOUR places.** When you add or bump one, update all of them or CI/RTD fail with `No module named ...`: `.readthedocs.yaml`, `.github/workflows/docs.yml` (the PR check), `docs/build_rtd_local.sh`, and the `[docs]` extra in `pyproject.toml`.
- **`docs/build_rtd_local.sh` is not the PR check.** It replicates the hosted RTD build, which runs `sphinx-build` **without** `-W` (`.readthedocs.yaml` has `fail_on_warning: false`). The PR check in `docs.yml` adds `-W --keep-going`, so a warning that the local script shows as a warning fails CI. Use the `sphinx-build -W` command above as the gate.
- **Docs only reach `stable` via a release tag.** RTD `stable` = highest semver tag; edits merged to `main` appear on `latest`/`dev` immediately but **not** on `stable` until you cut a new `v${VERSION}` tag. (This is why a docs-only change may still warrant a patch/minor release.)
- **Google Search Console** ownership is verified by the static file `docs/google49dbcea2a2cad90f.html`, copied to each version's site root via `html_extra_path` in `docs/conf.py`. It is reachable at `/en/<version>/google…html` and only appears under `/en/stable/` after a release tag — do **not** delete or rename it. SEO metadata (canonical, Open Graph, JSON-LD) lives in `docs/conf.py` + `docs/_templates/layout.html`; preserve them when editing docs config.

**Dev PRs (before release):** only edit `CHANGELOG.md` under `[Unreleased]` for anything users should see in the next release. Do not change the version in a feature PR; the bump belongs to the release PR (see [version.md — Release PR](version.md#4-what-to-update-on-release): branch on `main`'s tip, all gates on the branch, bump as the last commit, no squash, tag the merged commit).

---

## Pre-tag test gates

All must pass on the release branch **before** the bump is committed and merged, and
**before** `git tag`. The version-specific checks among them are listed in
[version.md §5](version.md#5-pre-tag-gates-version-specific).

1. After bumping, refresh the editable install: `uv pip install -e .` (from repo root, in `.venv`). Sidecar stamping uses `get_version()` which reads `pyproject.toml` directly, but `pytest tests/test_version.py` also asserts dist-info alignment.
2. `pytest` — the same suite CI's `deps.yml` runs. Optionally `black --check . && ruff check .`:
   - `ruff check .` is expected to pass — dev/scratch helpers are excluded via `[tool.ruff] extend-exclude` + per-file `E402/F401/F541` ignores in `pyproject.toml`; keep new throwaway scripts under `scripts/scratch/`. (On 2026-12-14 it reported one E741 in `scripts/smoke/check_run.py`.)
   - `black --check .` reports **pre-existing formatting drift** across many files (76 with black 23.11 on 2026-12-14; the count depends on the black version). Green it with a **dedicated** `chore: black format` commit (`black .`), kept **out of** the release commit — never fold a repo-wide reformat into a release. No CI enforces black/ruff, so this gate is self-discipline.
3. `sphinx-build -b html -W --keep-going -c docs docs docs/_build` (matches the `docs.yml` PR check; `bash docs/build_rtd_local.sh` does not use `-W`, see above).
4. **Pipeline smoke** — `scripts/smoke/run_smoke.sh full`, once on the venv and once on the release image (`docker build --build-arg BRAINANA_VERSION=${VERSION} …`, then `BRAINANA_IMAGE=${IMAGE}:${VERSION} scripts/smoke/run_smoke.sh full`). Each `full` run starts with the `unit` tier (pytest + BIDS discovery dry run) and then runs every smoke subject at all three synthesis levels (~1h45). Judge by `preprocessed/smoke_report.md`, never the exit code of `run_brainana.sh`. Use a separate `BRAINANA_SMOKE_OUT` (or `--clean`) for the second run, since run dirs are per tier/level. See [smoke_test.md](smoke_test.md) and `CONTRIBUTING.md` "Smoke-testing a dev build".
5. **Lite local** — `examples/test_BrainanaLite_local_instruction.sh`:
  - The notebook always clones `BRAINANA_REF` from `https://github.com/brainana/brainana.git` (it reuses an existing clone only when that clone already sits at the same commit) and puts the clone's `src/` first on `sys.path`. A local editable install is **not** used, so only pushed code is tested.
  - Pre-tag, set `BRAINANA_REF` to the pushed release branch, `"main"` or a **commit SHA** — not `v${VERSION}` until the tag is on GitHub (`bump_version.py --pre-tag` writes `"main"`). Set it back to `v${VERSION}` before committing the bump.

---

## Post-tag validation and publish

After `git push origin v${VERSION}`:

1. **Lite Colab/cloud** — open notebook from GitHub; confirm `BRAINANA_REF=v${VERSION}`; **Run All** (two-pass rule).
2. Optional: `docker pull ${IMAGE}:${VERSION}` and re-run pipeline smoke on the pulled image.
3. `gh release create v${VERSION} ...`
4. `docker push ${IMAGE}:${VERSION}` (and optionally `:latest`).
5. [Verify release artifacts](#verify-release-artifacts) (RTD stable, Docker Hub, etc.).

**Cloud before tag (optional):** push the release branch, smoke Colab with `BRAINANA_REF` set to that branch (or its commit SHA), then set the notebook back to `v${VERSION}`, merge, tag, and re-run Colab once.

---

## Brainana Lite testing

Lightweight volumetric T1w workflow in [examples/BrainanaLite.ipynb](../../examples/BrainanaLite.ipynb). Use it to validate `brainana[lite]` outside Docker (Colab or local Jupyter). Whatever the environment, it tests the code at `BRAINANA_REF` on GitHub, not your working tree.

**Colab:** upload or open from GitHub, set `WORKING_DIR` (e.g. Drive path), enable GPU runtime, then **Run All** (same two-pass rule as local).

### When to run


| Stage                          | Run Lite?                                  | `BRAINANA_REF`                                                         |
| ------------------------------ | ------------------------------------------ | ---------------------------------------------------------------------- |
| Feature dev touching lite path | Yes — before PR                            | `feat/<topic>` (pushed)                                                |
| Release pre-tag (release PR)   | Yes — with the smoke runs                  | release branch / `main` / commit SHA (not `v${VERSION}` until pushed) |
| Release post-tag               | Yes — Colab required                       | `v${VERSION}`                                                          |
| Docs-only change               | Skip unless notebook/docs for Lite changed | —                                                                      |


If a previous run left `WORKING_DIR/brainana_lite_env/` at an old ref, set `FORCE_REINSTALL=True` in the notebook.

---

## Minimal command cheat sheet

### Dev workflow

```bash
cd ~/github/brainana
export IMAGE=liuxingyu987/brainana

# branch
git checkout main && git pull origin main

# create a new branch, e.g.
git checkout -b feat/<topic>

# setup
uv pip install -e ".[dev,docs]"

# checks (pytest is what CI runs; black = format, ruff = lint, both optional)
pytest
# black --check . && ruff check .

# pipeline smoke before a PR that touches the pipeline (~25 min)
scripts/smoke/run_smoke.sh quick

# user-facing notes for the *next* release (do not bump pyproject version here)
# edit CHANGELOG.md → [Unreleased]

sphinx-build -b html -W --keep-going -c docs docs docs/_build

# Brainana Lite smoke (when touching lite notebook / brainana[lite] / lite QC)
# push the branch first — the notebook clones BRAINANA_REF from GitHub
# cd examples
#   edit BrainanaLite.ipynb: WORKING_DIR, BRAINANA_REF=feat/<topic>
#   bash test_BrainanaLite_local_instruction.sh

# commit + push (feature branch)
git add <files>
git commit -m "Your message"
git push -u origin HEAD

# PR (edit body after --fill if needed; then edit description on GitHub)
gh pr create --fill

# merge the PR on GitHub when CI is green
```

### Release workflow

```bash
# release PR — phases A–D (see Workflow overview)
cd ~/github/brainana
git checkout main && git pull origin main

export VERSION=1.3.0          # set to your release
export IMAGE=liuxingyu987/brainana

git ls-remote --tags origin v${VERSION}   # must print nothing (tag not taken)

# the release branch: the last feature branch, or a dedicated one on main's tip
git checkout -b release/v${VERSION}       # or stay on the last feature branch
git merge-base --is-ancestor origin/main HEAD && echo "on main's tip"
git status   # working tree should be clean before the bump

# --- Phase A: release prep (uncommitted) ---
python scripts/bump_version.py ${VERSION} --dry-run
python scripts/bump_version.py ${VERSION}   # pyproject, uv.lock, CHANGELOG heading, docs tags, notebook ref, scratch runners
uv pip install -e .
#   CHANGELOG.md   → review the body now under [${VERSION}]
#   README.md      → release highlights / new links if needed
#   docs/*.rst     → new pages, behavior changes, leftovers the script reported

# --- Phase B: pre-tag gates ---
pytest
sphinx-build -b html -W --keep-going -c docs docs docs/_build

scripts/smoke/run_smoke.sh full                       # venv (~1h45; detach, see smoke_test.md)

docker build --build-arg BRAINANA_VERSION=${VERSION} \
  -t ${IMAGE}:${VERSION} -t brainana:latest .
BRAINANA_IMAGE=${IMAGE}:${VERSION} BRAINANA_SMOKE_OUT=<other dir> \
  scripts/smoke/run_smoke.sh full                     # the release image

# Lite local (pre-tag): BRAINANA_REF = pushed release branch / main / SHA; back to v${VERSION} after
# cd examples && bash test_BrainanaLite_local_instruction.sh

# --- Phase C: commit the bump (last commit), merge, tag ---
git add pyproject.toml uv.lock CHANGELOG.md README.md docs/ \
  examples/BrainanaLite.ipynb scripts/scratch/test_brainana_*.sh
git commit -m "chore(release): bump version to ${VERSION}"
git push -u origin HEAD
gh pr create --fill          # or update the open PR; wait for CI
# merge on GitHub WITHOUT squashing (merge commit or fast-forward)

git checkout main && git pull origin main
git tag -a v${VERSION} -m "$(cat <<EOF
chore(release): bump version to ${VERSION}

Key changes since $(git describe --tags --abbrev=0 HEAD^):
- <bullet key changes here>
EOF
)"
git push origin v${VERSION}

# --- Phase D: post-tag + publish ---
# Colab: open notebook from GitHub at v${VERSION}, confirm BRAINANA_REF=v${VERSION}, Run All
gh release create v${VERSION} --title "v${VERSION}" --notes-file <changelog-snippet.md>

docker login   # once per session if needed
docker push ${IMAGE}:${VERSION}
docker push ${IMAGE}:latest   # optional; versioned tag is what users pin
```

---

## Verify release artifacts

After publishing, confirm each artifact (the checks that read the version itself are also in
[version.md §9](version.md#9-verify-release-artifacts)):


| Artifact               | Where to check                                                                                         | Expected                                                     |
| ---------------------- | ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------ |
| Version in repo        | `git show v${VERSION}:pyproject.toml \| grep '^version'`                                               | `${VERSION}`                                                 |
| Brainana Lite notebook | `examples/BrainanaLite.ipynb` on tag `v${VERSION}`                                                     | `BRAINANA_REF = "v${VERSION}"`                               |
| README                 | GitHub `main` at release commit                                                                        | Matches release (features, links)                            |
| CHANGELOG              | `CHANGELOG.md` on tag                                                                                  | Section `[${VERSION}]` present                               |
| Git tag                | `git ls-remote --tags origin v${VERSION}`                                                              | prints the tag ref (and its `^{}` peeled commit)             |
| GitHub Release         | [https://github.com/brainana/brainana/releases](https://github.com/brainana/brainana/releases)         | `v${VERSION}` listed with notes from CHANGELOG               |
| Docker Hub             | [https://hub.docker.com/r/liuxingyu987/brainana/tags](https://hub.docker.com/r/liuxingyu987/brainana/tags) | `${VERSION}` (no `v`) and optionally `latest`                |
| RTD builds             | [https://readthedocs.org/projects/brainana/builds/](https://readthedocs.org/projects/brainana/builds/) | build for tag `v${VERSION}` is green                         |
| RTD stable             | [https://brainana.readthedocs.io/en/stable/](https://brainana.readthedocs.io/en/stable/)               | `${VERSION}` in built docs; install examples use current tag |
| RTD latest             | [https://brainana.readthedocs.io/en/latest/](https://brainana.readthedocs.io/en/latest/)               | tracks `main` after release merge                            |


Additional checks:

- On RTD: **stable** = release tag `v${VERSION}`; **latest** = `main` (may be ahead until the next release).
- Local RTD parity: `bash docs/build_rtd_local.sh` (same as hosted RTD, no `-W`); the PR-check equivalent is `sphinx-build -b html -W --keep-going -c docs docs docs/_build` (after the bump).
- Spot-check key docs pages (installation, usage, outputs, Brainana Lite if documented).
- User pull: `docker pull liuxingyu987/brainana:${VERSION}` succeeds.
