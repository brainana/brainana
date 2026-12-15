#!/usr/bin/env python3
"""Check a brainana output tree: did the run really work?

``run_status.json`` saying success is not enough. 26 processes use
``errorStrategy 'ignore'``, ``publishDir`` does not overwrite (a name collision is
a missing file, not an error), and ``run_brainana.sh`` exits 0 even when Nextflow
refuses its arguments. This script reads what the run was asked to do (the
discovery output ``anatomical_jobs.json`` / ``functional_jobs.json``) and checks
what it published. It needs no earlier run to compare against:

1. integrity   run status, failed/retried tasks (with the tail of .command.err);
               nothing wrote through a staged input (no task file changed after
               its task finished; the input dataset unchanged during the run)
2. contract    every job's key outputs exist; no unexpected subjects; names valid
3. sanity      every NIfTI loads, is finite and not constant; masks are binary;
               qform == sform; template-space anat is on the template grid;
               preproc bold keeps the input's volume count
4. quality     floors from thresholds.yaml: brain-mask Dice and correlation with
               the template, alignment at a local optimum of mutual information
               (shifting by 2 voxels must make it worse), func mask inside the
               brain, tSNR, confounds, surface QC
5. truth       when the dataset has smoke_truth.json (build_devtest.py): known
               transforms recovered and declared outcomes met
6. resources   peak memory and the slowest processes (warnings only)

Usage::

    python scripts/smoke/check_run.py <output_dir> [--work-dir <wd>] [--truth <json>]

Writes <output_dir>/smoke_report.md and smoke_report.json, prints a summary, and
exits 1 when any check FAILs.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import stat
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import nibabel as nib
import numpy as np
import yaml
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "src"))

DEFAULT_THRESHOLDS = HERE / "thresholds.yaml"

PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "INFO"
ORDER = {FAIL: 0, WARN: 1, PASS: 2, INFO: 3}


@dataclass
class Result:
    section: str
    check: str
    status: str
    subject: str = ""
    detail: str = ""
    value: Optional[float] = None


@dataclass
class Report:
    results: list = field(default_factory=list)

    def add(self, section, check, status, subject="", detail="", value=None):
        if value is not None:
            value = round(float(value), 4)
        self.results.append(Result(section, check, status, subject, detail, value))

    def count(self, status):
        return sum(r.status == status for r in self.results)


# ---------------------------------------------------------------------------
# small helpers


def strip_nii(name: str) -> str:
    return re.sub(r"\.nii(\.gz)?$", "", name)


def bold_stem(path: str) -> str:
    return re.sub(r"_bold$", "", strip_nii(Path(path).name))


def load(path: Path):
    img = nib.load(str(path))
    return img, np.asanyarray(img.dataobj)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else 0.0


def corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    x, y = a[mask].astype(float).ravel(), b[mask].astype(float).ravel()
    if x.size < 10 or x.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def nmi(a: np.ndarray, b: np.ndarray, mask: np.ndarray, bins: int = 32) -> float:
    """Normalized mutual information (H(a)+H(b))/H(a,b), in [1, 2]."""
    x, y = a[mask].astype(float).ravel(), b[mask].astype(float).ravel()
    if x.size < 100:
        return 0.0
    h, _, _ = np.histogram2d(x, y, bins=bins)
    p = h / h.sum()
    px, py = p.sum(1), p.sum(0)

    def ent(q):
        q = q[q > 0]
        return -(q * np.log(q)).sum()

    hj = ent(p)
    return float((ent(px) + ent(py)) / hj) if hj > 0 else 0.0


def local_optimum(fixed: np.ndarray, moving: np.ndarray, mask: np.ndarray, step: int = 2):
    """NMI at the published alignment vs the best of the six +/-step voxel shifts.

    Integer shifts, so no interpolation blur favours either side. A correct
    alignment is a local optimum: every shift makes the match worse.
    """
    at0 = nmi(fixed, moving, mask)
    shifted = []
    for axis in range(3):
        for s in (-step, step):
            sh = [0, 0, 0]
            sh[axis] = s
            shifted.append(nmi(fixed, ndimage.shift(moving, sh, order=0, mode="constant"), mask))
    return at0, max(shifted)


def resample_to(src_img, ref_img, order=1) -> np.ndarray:
    from nibabel.processing import resample_from_to

    if src_img.ndim > 3:
        src_img = src_img.slicer[..., 0]
    ref = ref_img.slicer[..., 0] if ref_img.ndim > 3 else ref_img
    return np.asanyarray(resample_from_to(src_img, ref, order=order).dataobj)


def first_vol(img) -> np.ndarray:
    d = np.asanyarray(img.dataobj)
    return d[..., 0] if d.ndim > 3 else d


def parse_mem(s: str) -> float:
    """Trace memory like '947.1 MB' -> GiB."""
    m = re.match(r"([\d.]+)\s*([KMGT]?B)", s or "")
    if not m:
        return 0.0
    scale = {"B": 1 / 1024**3, "KB": 1 / 1024**2, "MB": 1 / 1024, "GB": 1.0, "TB": 1024.0}[m.group(2)]
    return float(m.group(1)) * scale


def parse_duration(s: str) -> float:
    t = 0.0
    for v, u in re.findall(r"([\d.]+)(ms|s|m|h|d)", s or ""):
        t += float(v) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600, "d": 86400}[u]
    return t


# ---------------------------------------------------------------------------
# the run under test


class Run:
    def __init__(self, out: Path, work_dir: Optional[Path], thresholds: dict, truth_path: Optional[Path],
                 bids_dir: Optional[Path] = None):
        self.out = out
        self.bids_dir = bids_dir
        self.reports = out / "nextflow_reports"
        self.work_dir = work_dir
        self.thr = thresholds
        self.anat_jobs = self._json(self.reports / "anatomical_jobs.json") or []
        self.func_jobs = self._json(self.reports / "functional_jobs.json") or []
        if bids_dir:
            self._remap_inputs(bids_dir)
        cfg_path = self.reports / "config.yaml"
        self.config = yaml.safe_load(cfg_path.read_text()) if cfg_path.is_file() else {}
        space = (self.config.get("template") or {}).get("output_space") or "NMT2Sym:res-05"
        self.output_space = space
        self.tpl = space.split(":")[0] if ":" in space or "/" not in space else None
        anat = self.config.get("anat") or {}
        self.level = anat.get("synthesis_level", "subject")
        self.surface_enabled = bool((anat.get("surface_reconstruction") or {}).get("enabled", False))
        self.truth_path = truth_path or self._find_truth()
        self.truth = self._json(self.truth_path) if self.truth_path else None
        self._templates: dict = {}

    def _remap_inputs(self, bids_dir: Path) -> None:
        """Point job input paths at ``bids_dir`` (a docker run records /input/...)."""
        def remap(p: str) -> str:
            m = re.search(r"/(sub-[^/]+/.*)$", p)
            if Path(p).exists() or not m or "/derivatives/" in p:
                return p
            return str(bids_dir / m.group(1))

        for job in self.anat_jobs + self.func_jobs:
            if job.get("file_path"):
                job["file_path"] = remap(job["file_path"])
            if job.get("file_paths"):
                job["file_paths"] = [remap(x) for x in job["file_paths"]]

    @staticmethod
    def _json(path: Optional[Path]):
        if path and path.is_file():
            return json.loads(path.read_text())
        return None

    def _job_paths(self, job) -> list[str]:
        return job.get("file_paths") or ([job["file_path"]] if job.get("file_path") else [])

    def _find_truth(self) -> Optional[Path]:
        for job in self.anat_jobs + self.func_jobs:
            for p in self._job_paths(job):
                m = re.match(r"(.*?)/sub-[^/]+/", p)
                if m:
                    cand = Path(m.group(1)) / "smoke_truth.json"
                    return cand if cand.is_file() else None
        return None

    @property
    def subjects(self) -> list[str]:
        return sorted({j["subject_id"] for j in self.anat_jobs + self.func_jobs})

    def primary_anat(self, sub: str) -> list[dict]:
        return [j for j in self.anat_jobs if j["subject_id"] == sub and j.get("anat_role") != "secondary"]

    def secondary_anat(self, sub: str) -> list[dict]:
        return [j for j in self.anat_jobs if j["subject_id"] == sub and j.get("anat_role") == "secondary"]

    def modality(self, sub: str) -> Optional[str]:
        prim = self.primary_anat(sub)
        if not prim:
            return None
        return "T1w" if any(j["suffix"] == "T1w" for j in prim) else prim[0]["suffix"]

    def anat_units(self, sub: str) -> list:
        # Only jobs of the primary contrast make units (older runs did not mark a
        # T2w-only session of a T1w subject as secondary).
        M = self.modality(sub)
        return sorted({j.get("session_id") or "" for j in self.primary_anat(sub) if j["suffix"] == M})

    def files(self, sub: str, pattern: str) -> list[Path]:
        root = self.out / f"sub-{sub}"
        return sorted(p for p in root.rglob(pattern) if "figures" not in p.parts)

    def template(self, contrast: str = "T1w"):
        """(image, data, mask) of the output template, or None for a custom one."""
        if contrast in self._templates:
            return self._templates[contrast]
        result = None
        try:
            from nhp_mri_prep.utils.templates import resolve_template

            path = Path(resolve_template(self.output_space, contrast=contrast))
            brain = path if "_brain" in path.name else path.with_name(path.name.replace(f"_{contrast}.", f"_{contrast}_brain."))
            if not brain.is_file():
                brain = path
            img, data = load(brain)
            result = (img, data, data > 0)
        except Exception:
            result = None
        self._templates[contrast] = result
        return result


# ---------------------------------------------------------------------------
# 1. integrity


def check_integrity(run: Run, rep: Report) -> None:
    S = "integrity"
    status = run._json(run.reports / "run_status.json")
    if status is None:
        rep.add(S, "run_status.json", FAIL, detail="missing: the pipeline did not finish (or never started)")
    elif not status.get("success"):
        rep.add(S, "run_status.json", FAIL, detail=f"success=false: {status.get('error_message')}")
    else:
        rep.add(S, "run_status.json", PASS, detail=f"duration {status.get('duration')}, {status.get('succeeded_count')} tasks")

    trace = run.reports / "nextflow_trace.txt"
    if not trace.is_file():
        rep.add(S, "trace", FAIL, detail="nextflow_trace.txt missing")
        return
    rows = list(csv.DictReader(trace.open(), delimiter="\t"))
    by_name = defaultdict(list)
    for r in rows:
        by_name[r["name"]].append(r)
    failed = {n: rs[-1] for n, rs in by_name.items() if rs[-1]["status"] in ("FAILED", "ABORTED")}
    retried = [n for n, rs in by_name.items() if len(rs) > 1 and n not in failed]
    if failed:
        for name, r in sorted(failed.items()):
            rep.add(S, "failed task", FAIL, subject=_tag(name), detail=f"{name} [{r['status']} exit {r['exit']}]{_err_tail(run, r['hash'])}")
    else:
        rep.add(S, "failed tasks", PASS, detail=f"{len(by_name)} tasks, none failed on their last attempt")
    for name in retried:
        rep.add(S, "retried task", WARN, subject=_tag(name), detail=f"{name}: {len(by_name[name])} attempts, last COMPLETED")
    check_staged_writes(run, rep, rows)


# Seconds of slack for filesystem timestamp granularity.
MTIME_SLACK = 1.0


def _task_dirs(run: Run, rows: list[dict]) -> dict[Path, str]:
    """Finished task dirs of this run (from the trace), mapped to their task names."""
    dirs: dict[Path, str] = {}
    for r in rows:
        if "/" not in r.get("hash", ""):
            continue
        prefix, rest = r["hash"].split("/")
        for d in (run.work_dir / prefix).glob(f"{rest}*"):
            if (d / ".exitcode").is_file():
                dirs[d] = r["name"]
    return dirs


def _late_files(root: Path, since: float) -> list[Path]:
    """Regular files under ``root`` modified after ``since`` (links are not followed)."""
    late = []
    for r, _, files in os.walk(root):
        for f in files:
            p = Path(r) / f
            try:
                st = p.lstat()
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode) and st.st_mtime > since + MTIME_SLACK:
                late.append(p)
    return late


def _linkers(task_dirs: dict[Path, str], targets: set[Path]) -> dict[Path, set[str]]:
    """For each target file, the tasks holding a link that leads to it."""
    found: dict[Path, set[str]] = defaultdict(set)
    for d, name in task_dirs.items():
        for r, dirs, files in os.walk(d):
            for f in dirs + files:
                p = Path(r) / f
                if p.is_symlink():
                    real = Path(os.path.realpath(p))
                    if real in targets:
                        found[real].add(name)
    return found


def check_staged_writes(run: Run, rep: Report, rows: list[dict]) -> None:
    """Nothing wrote through a staged input: into an earlier task, or into the BIDS input.

    Under symlink staging a task's inputs are links to upstream task files (or to the
    BIDS dataset), so a step that writes onto an input changes someone else's file.
    Each task's files must be older than its own ``.exitcode``, and no input file may
    be newer than the run's first task.
    """
    S = "integrity"
    if not run.work_dir or not run.work_dir.is_dir():
        rep.add(S, "staged writes", WARN, detail="work dir not available: writes through staged inputs not checked")
        return
    task_dirs = _task_dirs(run, rows)
    if not task_dirs:
        rep.add(S, "staged writes", WARN, detail=f"no finished task dirs of this run under {run.work_dir}")
        return
    late: dict[Path, str] = {}
    for d, name in task_dirs.items():
        for p in _late_files(d, (d / ".exitcode").stat().st_mtime):
            late[Path(os.path.realpath(p))] = name
    if late:
        writers = _linkers(task_dirs, set(late))
        for p, owner in sorted(late.items()):
            via = ", ".join(sorted(writers.get(p, ()))) or "unknown"
            rep.add(S, "write into finished task", FAIL, subject=_tag(owner),
                    detail=f"{p} (owned by {owner}) changed after the task finished; linked from: {via}")
    else:
        rep.add(S, "staged writes", PASS, detail=f"{len(task_dirs)} tasks: no file changed after its task finished")

    root = _input_root(run)
    if root is None:
        rep.add(S, "input dataset unchanged", WARN, detail="input dataset not found (pass --bids-dir)")
        return
    starts = [(d / ".command.sh").stat().st_mtime for d in task_dirs if (d / ".command.sh").is_file()]
    if not starts:
        return
    changed = _late_files(root, min(starts))
    if changed:
        shown = ", ".join(str(p.relative_to(root)) for p in sorted(changed)[:10])
        rep.add(S, "input dataset unchanged", FAIL,
                detail=f"{len(changed)} file(s) in {root} changed during or after the run: {shown}")
    else:
        rep.add(S, "input dataset unchanged", PASS, detail=f"no file in {root} changed since the run started")


def _input_root(run: Run) -> Optional[Path]:
    """The BIDS dataset the run read: ``--bids-dir``, else the root of the job inputs."""
    if run.bids_dir and run.bids_dir.is_dir():
        return run.bids_dir
    for job in run.anat_jobs + run.func_jobs:
        for p in run._job_paths(job):
            m = re.match(r"(.*?)/sub-[^/]+/", p)
            if m and Path(m.group(1)).is_dir():
                return Path(m.group(1))
    return None


def _tag(task_name: str) -> str:
    m = re.search(r"\(([^)]*)\)", task_name)
    return m.group(1) if m else ""


def _err_tail(run: Run, hash_: str, n: int = 12) -> str:
    if not run.work_dir:
        return ""
    prefix, rest = hash_.split("/")
    for d in (run.work_dir / prefix).glob(f"{rest}*"):
        err = d / ".command.err"
        if err.is_file():
            lines = [l for l in err.read_text(errors="replace").splitlines() if l.strip()]
            return f"\n    .command.err ({d}):\n      " + "\n      ".join(lines[-n:])
    return ""


# ---------------------------------------------------------------------------
# 2. contract


def check_contract(run: Run, rep: Report) -> None:
    S = "contract"
    if not run.anat_jobs and not run.func_jobs:
        rep.add(S, "discovery", FAIL, detail="no anatomical_jobs.json / functional_jobs.json (or both empty)")
        return

    leaked = [p for j in run.anat_jobs + run.func_jobs for p in run._job_paths(j) if "/derivatives/" in p]
    rep.add(S, "derivatives ignored", FAIL if leaked else PASS, detail="; ".join(leaked[:5]))

    expected = set(run.subjects)
    found = {p.name[4:] for p in run.out.glob("sub-*") if p.is_dir()}
    if expected - found:
        rep.add(S, "subject outputs", FAIL, detail=f"no output for: {sorted(expected - found)}")
    if found - expected:
        rep.add(S, "subject outputs", FAIL, detail=f"outputs for subjects not discovered: {sorted(found - expected)}")
    if expected == found:
        rep.add(S, "subject outputs", PASS, detail=f"{len(found)} subjects")

    missing_html = [s for s in expected if not (run.out / f"sub-{s}.html").is_file()]
    if not (run.out / "all_subjects_report.html").is_file():
        missing_html.append("all_subjects_report")
    rep.add(S, "html reports", FAIL if missing_html else PASS, detail=f"missing: {missing_html}" if missing_html else "")

    tpl = run.tpl
    for sub in run.subjects:
        missing: list[str] = []
        M = run.modality(sub)
        if M:
            units = run.anat_units(sub)
            preproc = [p for p in run.files(sub, f"*_space-{M}_desc-preproc_{M}.nii.gz")]
            if len(preproc) != len(units):
                rep.add(S, "anat units", FAIL, sub, f"{len(units)} {M} unit(s) discovered ({units}), {len(preproc)} preproc {M} published: {[p.name for p in preproc]}")
            for p in preproc:
                pre = p.name.split(f"_space-{M}_desc-preproc")[0]
                need = [f"{pre}_space-{M}_desc-brain_mask.nii.gz", f"{pre}_space-{M}_desc-brain_atlasARM2.nii.gz"]
                if tpl:
                    need += [f"{pre}_space-{tpl}_desc-preproc_{M}.nii.gz", f"{pre}_space-{tpl}_desc-brain_mask.nii.gz",
                             f"{pre}_from-{M}_to-{tpl}_mode-image_xfm.nii.gz"]
                missing += [n for n in need if not (p.parent / n).is_file()]
            sec_units = sorted({j.get("session_id") or "" for j in run.secondary_anat(sub)})
            if sec_units:
                t2 = run.files(sub, "*_space-T1w_desc-preproc_T2w.nii.gz")
                if len(t2) != len(sec_units):
                    rep.add(S, "T2w to T1w", FAIL, sub, f"{len(sec_units)} secondary T2w unit(s), {len(t2)} space-T1w T2w published")
                if tpl:
                    for p in t2:
                        n = p.name.replace("_space-T1w_", f"_space-{tpl}_")
                        if not (p.parent / n).is_file():
                            missing.append(n)
            if run.surface_enabled and M == "T1w":
                missing += _check_surface_dirs(run, sub, units)

        has_anat = M is not None
        for job in [j for j in run.func_jobs if j["subject_id"] == sub]:
            stem = bold_stem(job["file_path"])
            need = []
            if tpl:
                need += [f"{stem}_space-{tpl}_desc-preproc_bold.nii.gz", f"{stem}_space-{tpl}_desc-brain_mask.nii.gz"]
            if has_anat:
                need += [f"{stem}_space-{M}_desc-preproc_bold.nii.gz", f"{stem}_space-{M}_desc-brain_mask.nii.gz"]
            if not _is_3d(job["file_path"]):
                need.append(f"{stem}_desc-confounds_timeseries.tsv")
                if not run.files(sub, f"{stem}_space-*_desc-preproc_stat-tsnr_boldmap.nii.gz"):
                    missing.append(f"{stem}_space-*_desc-preproc_stat-tsnr_boldmap.nii.gz")
            missing += [n for n in need if not run.files(sub, n)]

        if missing:
            rep.add(S, "outputs", FAIL, sub, f"{len(missing)} missing: " + ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else ""))
        else:
            rep.add(S, "outputs", PASS, sub)

    _check_names(run, rep)


def _is_3d(path: str) -> bool:
    try:
        img = nib.load(path)
        return img.ndim == 3 or img.shape[3] == 1
    except Exception:
        return False


def _check_surface_dirs(run: Run, sub: str, units: list) -> list[str]:
    fs = run.out / "fastsurfer"
    if len(units) <= 1:
        names = [f"sub-{sub}"]
    else:
        names = [f"sub-{sub}_ses-{u}" for u in units]
        if run.level == "session_longitudinal":
            names += [f"sub-{sub}_base"] + [f"sub-{sub}_ses-{u}_long" for u in units]
    return [f"fastsurfer/{n}" for n in names if not (fs / n).is_dir()]


def _check_names(run: Run, rep: Report) -> None:
    try:
        from nhp_mri_prep.utils.bids import validate_output_name
    except Exception as e:  # pragma: no cover
        rep.add("contract", "naming", WARN, detail=f"naming validator unavailable: {e}")
        return
    bad = []
    n = 0
    for p in sorted(run.out.rglob("*")):
        rel = p.relative_to(run.out)
        # Only per-subject products are BIDS names; top-level reports are not.
        if not p.is_file() or len(rel.parts) < 2 or {"fastsurfer", "nextflow_reports"} & set(rel.parts):
            continue
        if p.name in ("dataset_description.json",) or p.name.startswith("smoke_report"):
            continue
        n += 1
        for v in validate_output_name(p.name):
            bad.append(f"{p.relative_to(run.out)}: {v}")
    rep.add("contract", "naming", FAIL if bad else PASS, detail=(f"{len(bad)} violation(s): " + "; ".join(bad[:5])) if bad else f"{n} names valid")


# ---------------------------------------------------------------------------
# 3. sanity


def check_sanity(run: Run, rep: Report) -> None:
    S = "sanity"
    thr = run.thr["sanity"]
    tpl_t1 = run.template("T1w")
    nvols_in = {bold_stem(j["file_path"]): _nvols(j["file_path"]) for j in run.func_jobs}
    problems = defaultdict(list)
    checked = 0
    for sub in run.subjects:
        for p in run.files(sub, "*.nii.gz"):
            if "atlas_space-scanner" in p.parts:
                continue
            checked += 1
            try:
                img, data = load(p)
            except Exception as e:
                problems[sub].append(f"{p.name}: unreadable ({e})")
                continue
            name = p.name
            if not np.isfinite(data).all():
                problems[sub].append(f"{name}: non-finite values")
            if data.size and data.max() == data.min():
                problems[sub].append(f"{name}: constant ({data.max()})")
            h = img.header
            if h["qform_code"] > 0 and h["sform_code"] > 0 and not np.allclose(img.get_qform(), img.get_sform(), atol=1e-3):
                problems[sub].append(f"{name}: qform != sform")
            if name.endswith("_mask.nii.gz") and "hemimask" not in name:
                vals = np.unique(data)
                if not set(vals.tolist()) <= {0, 1}:
                    problems[sub].append(f"{name}: not binary ({vals[:5]})")
                if "/anat/" in str(p) and f"_space-{run.modality(sub)}_desc-brain_mask" in name:
                    vol = float((data > 0).sum() * np.prod(img.header.get_zooms()[:3]) / 1000.0)
                    lo, hi = thr["brain_volume_cm3"]
                    if not lo <= vol <= hi:
                        problems[sub].append(f"{name}: brain volume {vol:.0f} cm3 outside [{lo}, {hi}]")
            if run.tpl and tpl_t1 and "/anat/" in str(p) and f"_space-{run.tpl}_" in name:
                timg = tpl_t1[0]
                if img.shape[:3] != timg.shape[:3] or not np.allclose(img.affine, timg.affine, atol=1e-3):
                    problems[sub].append(f"{name}: not on the {run.tpl} template grid")
            if name.endswith("_desc-preproc_bold.nii.gz"):
                stem = name.split("_space-")[0]
                n_in = nvols_in.get(stem)
                n_out = img.shape[3] if img.ndim == 4 else 1
                if n_in is not None and n_in != n_out:
                    problems[sub].append(f"{name}: {n_out} volumes, input has {n_in}")
    for sub in run.subjects:
        if problems[sub]:
            rep.add(S, "images", FAIL, sub, f"{len(problems[sub])} problem(s): " + "; ".join(problems[sub][:6]))
        else:
            rep.add(S, "images", PASS, sub)
    rep.add(S, "images checked", INFO, detail=f"{checked} NIfTI files")


def _nvols(path: str) -> Optional[int]:
    try:
        img = nib.load(path)
        return img.shape[3] if img.ndim == 4 else 1
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 4. quality


def check_quality(run: Run, rep: Report) -> None:
    S = "quality"
    q = run.thr["quality"]
    for sub in run.subjects:
        M = run.modality(sub)
        if M and run.tpl:
            tpl = run.template(M)
            for p in run.files(sub, f"*_space-{run.tpl}_desc-preproc_{M}.nii.gz"):
                pre = p.name.split(f"_space-{run.tpl}_")[0]
                if "/anat/" not in str(p) or tpl is None:
                    continue
                timg, tdata, tmask = tpl
                mask_p = p.parent / f"{pre}_space-{run.tpl}_desc-brain_mask.nii.gz"
                if mask_p.is_file():
                    d = dice(load(mask_p)[1], tmask)
                    rep.add(S, "anat mask vs template (Dice)", _floor(d, q["dice_anat_template"]), sub, pre, d)
                img, data = load(p)
                c = corr(data, tdata, tmask)
                rep.add(S, f"anat {M} vs template (corr)", _floor(c, q["corr_anat_template"]), sub, pre, c)
                at0, best = local_optimum(tdata, data, tmask)
                rep.add(S, "anat to template at optimum", PASS if at0 >= best else FAIL, sub,
                        f"{pre}: NMI {at0:.4f}, best 2-voxel shift {best:.4f}", at0 - best)

            for p in run.files(sub, "*_space-T1w_desc-preproc_T2w.nii.gz"):
                rep.results.append(_t2w_alignment(p, sub, S))

        for job in [j for j in run.func_jobs if j["subject_id"] == sub]:
            _func_quality(run, rep, sub, job, M, q)

    _surface_quality(run, rep)


def _floor(v: float, lo: float) -> str:
    return PASS if v >= lo else FAIL


def _t2w_alignment(p: Path, sub: str, section: str) -> Result:
    pre = p.name.split("_space-T1w_")[0]
    cands = sorted(p.parent.glob("*_space-T1w_desc-preproc_T1w.nii.gz")) or sorted(
        (p.parent.parent.parent / "anat").glob("*_space-T1w_desc-preproc_T1w.nii.gz")
    ) or sorted(p.parents[2].rglob("*_space-T1w_desc-preproc_T1w.nii.gz"))
    if not cands:
        return Result(section, "T2w to T1w at optimum", WARN, sub, f"{pre}: no T1w in the same space to compare")
    t1_img, t1 = load(cands[0])
    t2_img, t2 = load(p)
    if t2.shape != t1.shape:
        t2 = resample_to(t2_img, t1_img)
    masks = sorted(cands[0].parent.glob("*_space-T1w_desc-brain_mask.nii.gz"))
    mask = ndimage.binary_dilation(load(masks[0])[1] > 0, iterations=2) if masks else t1 > np.percentile(t1, 50)
    at0, best = local_optimum(t1, t2, mask)
    return Result(section, "T2w to T1w at optimum", PASS if at0 >= best else FAIL, sub,
                  f"{pre}: NMI {at0:.4f}, best 2-voxel shift {best:.4f}", round(at0 - best, 4))


def _func_quality(run: Run, rep: Report, sub: str, job: dict, M: Optional[str], q: dict) -> None:
    S = "quality"
    stem = bold_stem(job["file_path"])
    # Alignment: boldref against the anat (or the template for func-only subjects).
    space = M if M else run.tpl
    refs = run.files(sub, f"{stem}_space-{space}_desc-preproc_boldref.nii.gz")
    target = None
    if M:
        anat = [p for p in run.files(sub, f"*_space-{M}_desc-preproc_{M}.nii.gz") if "/anat/" in str(p)]
        ses = job.get("session_id")
        same = [p for p in anat if ses and f"_ses-{ses}_" in p.name]
        if same or anat:
            a = (same or anat)[0]
            mask_p = a.parent / a.name.replace(f"_desc-preproc_{M}", "_desc-brain_mask")
            target = (load(a), load(mask_p) if mask_p.is_file() else None)
    elif run.tpl and run.template("T1w"):
        timg, tdata, tmask = run.template("T1w")
        target = ((timg, tdata), (timg, tmask.astype(np.uint8)))
    if refs and target:
        (aimg, adata), m = target
        rimg, rdata = load(refs[0])
        a_on_ref = resample_to(aimg, rimg)
        mask = resample_to(m[0], rimg, order=0) > 0 if m else a_on_ref > np.percentile(a_on_ref, 50)
        mask = ndimage.binary_dilation(mask, iterations=1)
        at0, best = local_optimum(a_on_ref, first_vol(rimg), mask)
        rep.add(S, "func to anat at optimum" if M else "func to template at optimum", PASS if at0 >= best else FAIL,
                sub, f"{stem}: NMI {at0:.4f}, best 2-voxel shift {best:.4f}", at0 - best)

    # The func brain mask should sit inside the template brain.
    if run.tpl and run.template("T1w"):
        fm = run.files(sub, f"{stem}_space-{run.tpl}_desc-brain_mask.nii.gz")
        if fm:
            fimg, fdata = load(fm[0])
            timg, _, tmask = run.template("T1w")
            t_on_f = resample_to(nib.Nifti1Image(tmask.astype(np.uint8), timg.affine), fimg, order=0) > 0
            t_on_f = ndimage.binary_dilation(t_on_f, iterations=1)
            f = first_vol(fimg) > 0
            frac = float((f & t_on_f).sum() / f.sum()) if f.sum() else 0.0
            rep.add(S, "func mask inside template brain", _floor(frac, q["func_mask_in_template"]), sub, stem, frac)

    if _is_3d(job["file_path"]):
        return
    tsnr = run.files(sub, f"{stem}_space-*_desc-preproc_stat-tsnr_boldmap.nii.gz")
    if tsnr:
        d = load(tsnr[0])[1]
        d = d[np.isfinite(d) & (d > 0)]
        med = float(np.median(d)) if d.size else 0.0
        lo, hi = q["tsnr_median"]
        rep.add(S, "tSNR median", PASS if lo <= med <= hi else FAIL, sub, stem, med)
    conf = run.files(sub, f"{stem}_desc-confounds_timeseries.tsv")
    if conf:
        required = q["confounds_required"] + (q["confounds_required_with_anat"] if M else [])
        _confounds(rep, sub, stem, conf[0], _nvols(job["file_path"]), required)


def _confounds(rep: Report, sub: str, stem: str, path: Path, nvols: Optional[int], required: list) -> None:
    S = "quality"
    rows = list(csv.reader(path.open(), delimiter="\t"))
    header, body = rows[0], rows[1:]
    problems = []
    missing = [c for c in required if c not in header]
    if missing:
        problems.append(f"missing columns {missing}")
    if nvols and len(body) != nvols:
        problems.append(f"{len(body)} rows, bold has {nvols} volumes")
    cols = list(zip(*body)) if body else []
    all_nan = [h for h, col in zip(header, cols) if all(v in ("n/a", "nan", "NaN", "") for v in col)]
    if all_nan:
        problems.append(f"all-n/a columns {all_nan[:5]}")
    rep.add(S, "confounds", FAIL if problems else PASS, sub, f"{stem}: " + "; ".join(problems) if problems else stem)
    if "framewise_displacement" in header and cols:
        fd = [v for v in cols[header.index("framewise_displacement")] if v not in ("n/a", "nan", "")]
        if fd and all(float(v) == 0 for v in fd):
            rep.add(S, "confounds FD", WARN, sub, f"{stem}: framewise displacement is all zero")


def _surface_quality(run: Run, rep: Report) -> None:
    S = "quality"
    fs = run.out / "fastsurfer"
    if not fs.is_dir():
        return
    for qc in sorted(fs.glob("*/scripts/surface_qc.json")):
        name = qc.parent.parent.name
        d = json.loads(qc.read_text())
        problems, warns = [], []
        for surf in ("lh.white", "rh.white", "lh.pial", "rh.pial"):
            s = (d.get("surfaces") or {}).get(surf)
            if s is None:
                problems.append(f"{surf} not in surface_qc")
                continue
            if not s.get("exists") or s.get("error"):
                problems.append(f"{surf}: {s.get('error') or 'missing'}")
                continue
            for key, want in (("is_closed", True), ("is_oriented", True), ("is_outward", True), ("euler", 2)):
                if key in s and s[key] != want:
                    problems.append(f"{surf}: {key}={s[key]}")
        for hemi, t in (d.get("thickness") or {}).items():
            if t.get("collapsed"):
                problems.append(f"{hemi} thickness collapsed (median {t.get('median_mm')} mm)")
        for hemi, t in (d.get("template_init") or {}).items():
            if isinstance(t, dict) and t.get("registration_suspect"):
                warns.append(f"{hemi} template_init registration_suspect")
        rep.add(S, "surfaces", FAIL if problems else PASS, name, "; ".join(problems))
        if warns:
            rep.add(S, "surfaces", WARN, name, "; ".join(warns))


# ---------------------------------------------------------------------------
# 5. ground truth


def check_truth(run: Run, rep: Report) -> None:
    S = "truth"
    if not run.truth:
        rep.add(S, "smoke_truth.json", INFO, detail="not found next to the input dataset: ground-truth checks skipped")
        return
    root = run.truth_path.parent
    present = set(run.subjects)
    t = run.thr["truth"]
    for case in run.truth["cases"]:
        sub = case["subject"]
        if sub not in present and case["kind"] != "ignored_derivatives":
            continue  # subject filtered out of this run (quick tier)
        kind = case["kind"]
        if kind == "synthesis":
            _truth_synthesis(run, rep, case, root, t)
        elif kind == "oblique":
            hits = [p for p in run.files(sub, "*_space-T1w_desc-preproc_T2w.nii.gz")]
            if not hits:
                rep.add(S, "oblique T2w registered", FAIL, sub, "no space-T1w T2w published")
            for p in hits:
                r = _t2w_alignment(p, sub, S)
                r.check = f"oblique {case.get('axcodes')} T2w registered"
                rep.results.append(r)
        elif kind == "qform_sform":
            stem = strip_nii(Path(case["file"]).name)
            stem = re.sub(r"_T1w$", "", stem)
            outs = run.files(sub, f"{stem}_space-scanner_T1w.nii.gz") or run.files(sub, "*_space-scanner_T1w.nii.gz")
            if not outs:
                rep.add(S, "qform/sform reconciled to sform", FAIL, sub, "no space-scanner T1w published")
                continue
            img = nib.load(str(outs[0]))
            ok = np.allclose(img.get_qform(), img.get_sform(), atol=1e-3) and np.allclose(img.affine, np.array(case["sform"]), atol=1e-3)
            rep.add(S, "qform/sform reconciled to sform", PASS if ok else FAIL, sub,
                    outs[0].name if ok else f"{outs[0].name}: affine does not match the input sform")
        elif kind == "ignored_derivatives":
            leaked = [p for j in run.anat_jobs + run.func_jobs for p in run._job_paths(j) if case["path_fragment"] in p]
            rep.add(S, "derivatives/ ignored", FAIL if leaked else PASS, sub, "; ".join(leaked[:3]))
        elif kind == "3d_bold":
            stem = bold_stem(case["file"])
            jobs = [j for j in run.func_jobs if bold_stem(j["file_path"]) == stem]
            if not jobs:
                rep.add(S, "3D bold", FAIL, sub, f"{stem}: not discovered (dropped)")
                continue
            tpl_ok = bool(run.files(sub, f"{stem}_space-{run.tpl}_desc-preproc_bold.nii.gz"))
            conf = bool(run.files(sub, f"{stem}_desc-confounds_timeseries.tsv"))
            ok = tpl_ok and not conf if case["expect"] == "processed_no_confounds" else False
            rep.add(S, "3D bold", PASS if ok else FAIL, sub,
                    f"{stem}: expected {case['expect']}; template bold {'yes' if tpl_ok else 'no'}, confounds {'yes' if conf else 'no'}")
        else:
            rep.add(S, kind, WARN, sub, "unknown case kind")


def _truth_synthesis(run: Run, rep: Report, case: dict, root: Path, t: dict) -> None:
    S = "truth"
    sub, ses, M = case["subject"], case.get("session"), case["modality"]
    space = "scanner" if M == "T1w" else "T2wScanner"
    cands = [p for p in run.files(sub, f"*_space-{space}_{M}.nii.gz") if "_run-" not in p.name]
    if ses:
        cands = [p for p in cands if f"_ses-{ses}_" in p.name] or cands
    label = f"{M}{' ses-' + ses if ses else ''}"
    if not cands:
        rep.add(S, f"{M} synthesis", FAIL, sub, f"{label}: no synthesized space-{space} {M} (runs not merged?)")
        return
    ref_img, ref = load(root / case["reference"])
    out_img, out = load(cands[0])
    if out.shape != ref.shape:
        rep.add(S, f"{M} synthesis", FAIL, sub, f"{label}: {cands[0].name} is not on the run-1 grid")
        return
    m = ref > 0.1 * np.percentile(ref, 99)
    c = corr(ref, out, m)
    floor = t["synthesis_corr_floor"]
    if "corr_ideal" in case:
        u, i = case["corr_unregistered"], case["corr_ideal"]
        floor = max(floor, u + t["synthesis_recovery_frac"] * (i - u))
        detail = f"{label}: corr with run-1 {c:.4f} (unregistered {u}, perfect {i}, need {floor:.4f})"
    else:
        detail = f"{label}: corr with run-1 {c:.4f} (need {floor})"
    rep.add(S, f"{M} synthesis", PASS if c >= floor else FAIL, sub, detail, c)


# ---------------------------------------------------------------------------
# 6. resources


def check_resources(run: Run, rep: Report) -> None:
    S = "resources"
    trace = run.reports / "nextflow_trace.txt"
    if not trace.is_file():
        return
    rows = list(csv.DictReader(trace.open(), delimiter="\t"))
    cap = run.thr["resources"]["peak_rss_warn_gib"]
    big = [(parse_mem(r.get("peak_rss", "")), r["name"]) for r in rows]
    worst = max(big, default=(0.0, ""))
    rep.add(S, "peak memory", WARN if worst[0] > cap else PASS, _tag(worst[1]), f"max {worst[0]:.1f} GiB ({worst[1]})", worst[0])
    per = defaultdict(lambda: [0, 0.0])
    for r in rows:
        p = r["name"].split(" (")[0]
        per[p][0] += 1
        per[p][1] += parse_duration(r.get("realtime", ""))
    total = sum(v[1] for v in per.values())
    top = sorted(per.items(), key=lambda kv: -kv[1][1])[:5]
    rep.add(S, "task time", INFO, detail=f"{total / 60:.0f} min over {len(rows)} tasks; slowest: "
            + ", ".join(f"{p.split(':')[-1]} {s / 60:.1f} min (n={n})" for p, (n, s) in top))


# ---------------------------------------------------------------------------
# report


def write_reports(run: Run, rep: Report, report_dir: Optional[Path] = None) -> tuple[Path, Path]:
    results = sorted(rep.results, key=lambda r: (ORDER[r.status],))
    counts = {s: rep.count(s) for s in (FAIL, WARN, PASS)}
    verdict = FAIL if counts[FAIL] else PASS
    md = [
        f"# brainana smoke check: {verdict}",
        "",
        f"- output: `{run.out}`",
        f"- level: `{run.level}`, space: `{run.output_space}`, surfaces: {run.surface_enabled}",
        f"- ground truth: `{run.truth_path}`" if run.truth else "- ground truth: none",
        f"- {counts[FAIL]} FAIL, {counts[WARN]} WARN, {counts[PASS]} PASS",
        "",
        "| status | section | check | subject | detail |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        detail = r.detail.replace("|", "\\|").replace("\n", "<br>")
        md.append(f"| {r.status} | {r.section} | {r.check} | {r.subject} | {detail} |")
    report_dir = report_dir or run.out
    report_dir.mkdir(parents=True, exist_ok=True)
    md_path = report_dir / "smoke_report.md"
    json_path = report_dir / "smoke_report.json"
    md_path.write_text("\n".join(md) + "\n")
    json_path.write_text(json.dumps({"verdict": verdict, "counts": counts, "results": [asdict(r) for r in results]}, indent=2) + "\n")
    return md_path, json_path


def print_summary(rep: Report, md_path: Path) -> None:
    for r in sorted(rep.results, key=lambda r: ORDER[r.status]):
        if r.status in (FAIL, WARN):
            print(f"{r.status}  [{r.section}] {r.check}  {r.subject}  {r.detail}")
    info = [r for r in rep.results if r.status == INFO]
    for r in info:
        print(f"INFO  [{r.section}] {r.check}  {r.detail}")
    c = {s: rep.count(s) for s in (FAIL, WARN, PASS)}
    verdict = FAIL if c[FAIL] else PASS
    print(f"\n{verdict}: {c[FAIL]} fail, {c[WARN]} warn, {c[PASS]} pass  ->  {md_path}")


def run_checks(out: Path, work_dir: Optional[Path] = None, thresholds: Optional[Path] = None,
               truth: Optional[Path] = None, sections: Iterable[str] = (),
               bids_dir: Optional[Path] = None) -> tuple[Run, Report]:
    thr = yaml.safe_load((thresholds or DEFAULT_THRESHOLDS).read_text())
    if work_dir is None and out.name == "preprocessed" and (out.parent / "preprocessed_wd").is_dir():
        work_dir = out.parent / "preprocessed_wd"
    if truth is None and bids_dir and (bids_dir / "smoke_truth.json").is_file():
        truth = bids_dir / "smoke_truth.json"
    run = Run(out, work_dir, thr, truth, bids_dir)
    rep = Report()
    steps = {
        "integrity": check_integrity, "contract": check_contract, "sanity": check_sanity,
        "quality": check_quality, "truth": check_truth, "resources": check_resources,
    }
    for name, fn in steps.items():
        if sections and name not in sections:
            continue
        try:
            fn(run, rep)
        except Exception as e:  # a checker bug must not look like a pass
            rep.add(name, "checker error", FAIL, detail=f"{type(e).__name__}: {e}")
    return run, rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("output_dir", type=Path, help="brainana output directory (the one with nextflow_reports/)")
    ap.add_argument("--work-dir", type=Path, help="Nextflow work dir, for .command.err of failed tasks")
    ap.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS)
    ap.add_argument("--truth", type=Path, help="smoke_truth.json (default: found next to the input dataset)")
    ap.add_argument("--bids-dir", type=Path, help="the input dataset on this host, when the run saw another path (docker /input)")
    ap.add_argument("--only", nargs="*", default=[], help="run only these sections")
    ap.add_argument("--report-dir", type=Path, help="where to write smoke_report.{md,json} (default: output_dir)")
    args = ap.parse_args()
    out = args.output_dir.resolve()
    if not out.is_dir():
        ap.error(f"not a directory: {out}")
    run, rep = run_checks(out, args.work_dir, args.thresholds, args.truth, args.only,
                          args.bids_dir.resolve() if args.bids_dir else None)
    md_path, _ = write_reports(run, rep, args.report_dir)
    print_summary(rep, md_path)
    return 1 if rep.count(FAIL) else 0


if __name__ == "__main__":
    sys.exit(main())
