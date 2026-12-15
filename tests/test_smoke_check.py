"""The smoke checker (scripts/smoke/check_run.py) must turn silent failures into FAILs.

Each test builds a tiny synthetic output tree that passes, breaks one thing, and
asserts the checker reports exactly that. The thresholds file is the real one,
so a change to it that would let these faults through fails here.
"""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("check_run", REPO / "scripts" / "smoke" / "check_run.py")
check_run = importlib.util.module_from_spec(_spec)
sys.modules["check_run"] = check_run
_spec.loader.exec_module(check_run)

TRACE_HEADER = ["task_id", "hash", "native_id", "name", "status", "exit", "submit", "duration",
                "realtime", "%cpu", "peak_rss", "peak_vmem", "rchar", "wchar"]


def _blob(shape=(24, 24, 24), seed=0):
    """A smooth 'brain': a bright ellipsoid with texture, zero outside."""
    rng = np.random.default_rng(seed)
    z, y, x = np.mgrid[: shape[0], : shape[1], : shape[2]]
    c = (np.asarray(shape) - 1) / 2
    r = ((z - c[0]) / 9) ** 2 + ((y - c[1]) / 8) ** 2 + ((x - c[2]) / 7) ** 2
    tex = np.sin(z / 2.0) + np.cos(y / 1.7) + np.sin(x / 1.3)
    img = np.where(r < 1, 100 + 20 * tex + rng.normal(0, 1, shape), 0)
    return img.astype(np.float32), (r < 1).astype(np.uint8)


def _save(path: Path, data, affine=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, np.eye(4) * [3, 3, 3, 1] if affine is None else affine), str(path))


@pytest.fixture
def run_tree(tmp_path):
    """A passing output tree: one T1w subject with one 4D bold, no template checks."""
    bids = tmp_path / "bids"
    out = tmp_path / "out"
    brain, mask = _blob()
    bold_in = bids / "sub-a" / "func" / "sub-a_task-rest_bold.nii.gz"
    _save(bold_in, np.repeat(brain[..., None], 5, axis=3))
    t1_in = bids / "sub-a" / "anat" / "sub-a_T1w.nii.gz"
    _save(t1_in, brain)

    rep = out / "nextflow_reports"
    rep.mkdir(parents=True)
    (rep / "anatomical_jobs.json").write_text(json.dumps([
        {"subject_id": "a", "session_id": None, "file_path": str(t1_in), "suffix": "T1w", "needs_synthesis": False}]))
    (rep / "functional_jobs.json").write_text(json.dumps([
        {"subject_id": "a", "session_id": None, "file_path": str(bold_in), "suffix": "bold"}]))
    # A custom-path output space: no template, so only the template-free checks run.
    (rep / "config.yaml").write_text("template:\n  output_space: /x/custom.nii.gz\nanat:\n  synthesis_level: subject\n")
    (rep / "run_status.json").write_text(json.dumps({"success": True, "duration": "1m", "succeeded_count": 1}))
    with (rep / "nextflow_trace.txt").open("w") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(TRACE_HEADER)
        w.writerow(["1", "ab/cdef12", "1", "ANAT_WF:ANAT_CONFORM (a)", "COMPLETED", "0", "", "1s", "1s", "", "1 GB", "", "", ""])

    anat = out / "sub-a" / "anat"
    _save(anat / "sub-a_space-T1w_desc-preproc_T1w.nii.gz", brain)
    _save(anat / "sub-a_space-T1w_desc-brain_mask.nii.gz", mask)
    _save(anat / "sub-a_space-T1w_desc-brain_atlasARM2.nii.gz", mask * 3)
    func = out / "sub-a" / "func"
    _save(func / "sub-a_task-rest_space-T1w_desc-preproc_bold.nii.gz", np.repeat(brain[..., None], 5, axis=3))
    _save(func / "sub-a_task-rest_space-T1w_desc-preproc_boldref.nii.gz", brain)
    _save(func / "sub-a_task-rest_space-T1w_desc-brain_mask.nii.gz", mask)
    _save(func / "sub-a_task-rest_space-T1w_desc-preproc_stat-tsnr_boldmap.nii.gz", mask * 50.0)
    cols = ["framewise_displacement", "trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z",
            "global_signal", "csf", "white_matter"]
    with (func / "sub-a_task-rest_desc-confounds_timeseries.tsv").open("w") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(cols)
        w.writerow(["n/a"] + ["0.1"] * (len(cols) - 1))
        for _ in range(4):
            w.writerow(["0.05"] + ["0.1"] * (len(cols) - 1))
    (out / "sub-a.html").write_text("x")
    (out / "all_subjects_report.html").write_text("x")
    return out


def _fails(out, **kw):
    _, rep = check_run.run_checks(out, **kw)
    return [r for r in rep.results if r.status == "FAIL"]


def test_clean_tree_passes(run_tree):
    assert _fails(run_tree) == []


def test_missing_output_fails(run_tree):
    (run_tree / "sub-a/func/sub-a_task-rest_space-T1w_desc-preproc_bold.nii.gz").unlink()
    fails = _fails(run_tree)
    assert [(f.section, f.check) for f in fails] == [("contract", "outputs")]
    assert "space-T1w_desc-preproc_bold" in fails[0].detail


def test_empty_mask_fails(run_tree):
    p = run_tree / "sub-a/anat/sub-a_space-T1w_desc-brain_mask.nii.gz"
    _save(p, np.zeros((24, 24, 24), np.uint8))
    fails = _fails(run_tree)
    assert any(f.section == "sanity" and "constant" in f.detail for f in fails)


def test_failed_task_fails(run_tree):
    trace = run_tree / "nextflow_reports/nextflow_trace.txt"
    with trace.open("a") as f:
        csv.writer(f, delimiter="\t").writerow(
            ["2", "12/345678", "2", "QC_WF:QC_X (a)", "FAILED", "1", "", "1s", "1s", "", "1 GB", "", "", ""])
    fails = _fails(run_tree)
    assert [(f.section, f.check) for f in fails] == [("integrity", "failed task")]


def test_retried_then_completed_is_only_a_warning(run_tree):
    trace = run_tree / "nextflow_reports/nextflow_trace.txt"
    with trace.open("a") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["2", "12/345678", "2", "QC_WF:QC_X (a)", "FAILED", "1", "", "1s", "1s", "", "1 GB", "", "", ""])
        w.writerow(["3", "34/567890", "3", "QC_WF:QC_X (a)", "COMPLETED", "0", "", "1s", "1s", "", "1 GB", "", "", ""])
    _, rep = check_run.run_checks(run_tree)
    assert not [r for r in rep.results if r.status == "FAIL"]
    assert any(r.check == "retried task" and r.status == "WARN" for r in rep.results)


def test_misaligned_func_fails(run_tree):
    p = run_tree / "sub-a/func/sub-a_task-rest_space-T1w_desc-preproc_boldref.nii.gz"
    brain, _ = _blob()
    _save(p, np.roll(brain, 3, axis=1))
    fails = _fails(run_tree)
    assert any(f.check == "func to anat at optimum" for f in fails)


def test_missing_confound_column_fails(run_tree):
    p = run_tree / "sub-a/func/sub-a_task-rest_desc-confounds_timeseries.tsv"
    rows = [r.split("\t")[1:] for r in p.read_text().splitlines()]  # drop framewise_displacement
    p.write_text("\n".join("\t".join(r) for r in rows) + "\n")
    fails = _fails(run_tree)
    assert any(f.check == "confounds" and "framewise_displacement" in f.detail for f in fails)


def test_broken_surface_qc_fails(run_tree):
    qc = run_tree / "fastsurfer/sub-a/scripts/surface_qc.json"
    qc.parent.mkdir(parents=True)
    good = {"exists": True, "is_closed": True, "is_oriented": True, "is_outward": True, "euler": 2, "error": None}
    surfaces = {s: dict(good) for s in ("lh.white", "rh.white", "lh.pial", "rh.pial")}
    surfaces["lh.pial"]["euler"] = -4
    qc.write_text(json.dumps({"surfaces": surfaces, "thickness": {"lh": {"collapsed": False}}}))
    fails = _fails(run_tree)
    assert [(f.check, f.subject) for f in fails] == [("surfaces", "sub-a")]
    assert "euler=-4" in fails[0].detail


def test_derivatives_leak_fails(run_tree):
    jobs = run_tree / "nextflow_reports/functional_jobs.json"
    data = json.loads(jobs.read_text())
    data[0]["file_path"] = data[0]["file_path"].replace("/bids/", "/bids/derivatives/")
    jobs.write_text(json.dumps(data))
    fails = _fails(run_tree)
    assert any(f.check == "derivatives ignored" for f in fails)


def test_missing_run_status_fails(run_tree):
    (run_tree / "nextflow_reports/run_status.json").unlink()
    fails = _fails(run_tree)
    assert any(f.check == "run_status.json" for f in fails)


def test_local_optimum_detects_shift():
    brain, mask = _blob()
    m = mask > 0
    at0, best = check_run.local_optimum(brain, brain, m)
    assert at0 > best
    at0, best = check_run.local_optimum(brain, np.roll(brain, 3, axis=0), m)
    assert at0 < best


def _work_dir(run_tree, t0: float) -> Path:
    """Two finished tasks: CONFORM (ab/cdef12) and QC_X (12/345678), which stages
    CONFORM's output by symlink, as under symlink staging. All files predate .exitcode."""
    import os

    wd = run_tree.parent / "wd"
    up = wd / "ab" / "cdef12aa"
    down = wd / "12" / "345678bb"
    (up / "work").mkdir(parents=True)
    (down).mkdir(parents=True)
    (up / "work" / "brain.nii.gz").write_bytes(b"x")
    os.symlink(up / "work" / "brain.nii.gz", down / "brain.nii.gz")
    for d in (up, down):
        (d / ".command.sh").write_text("true")
        (d / ".exitcode").write_text("0")
        for p in d.rglob("*"):
            if not p.is_symlink():
                os.utime(p, (t0, t0))
        os.utime(d / ".exitcode", (t0 + 10, t0 + 10))
    with (run_tree / "nextflow_reports/nextflow_trace.txt").open("a") as f:
        csv.writer(f, delimiter="\t").writerow(
            ["2", "12/345678", "2", "QC_WF:QC_X (a)", "COMPLETED", "0", "", "1s", "1s", "", "1 GB", "", "", ""])
    for p in (run_tree.parent / "bids").rglob("*"):
        os.utime(p, (t0 - 100, t0 - 100))
    return wd


def _integrity(run_tree, wd):
    _, rep = check_run.run_checks(run_tree, work_dir=wd, sections=["integrity"])
    return {(r.check, r.status): r for r in rep.results}


def test_untouched_work_dir_and_inputs_pass(run_tree):
    import time

    wd = _work_dir(run_tree, time.time() - 1000)
    res = _integrity(run_tree, wd)
    assert ("staged writes", "PASS") in res
    assert ("input dataset unchanged", "PASS") in res


def test_write_through_a_staged_link_fails(run_tree):
    """QC_X writes onto its staged input: CONFORM's file changes after CONFORM finished."""
    import time

    t0 = time.time() - 1000
    wd = _work_dir(run_tree, t0)
    (wd / "12" / "345678bb" / "brain.nii.gz").write_bytes(b"overwritten")
    res = _integrity(run_tree, wd)
    fail = res[("write into finished task", "FAIL")]
    assert "ANAT_CONFORM" in fail.detail and "QC_WF:QC_X (a)" in fail.detail


def test_changed_input_dataset_fails(run_tree):
    import time

    wd = _work_dir(run_tree, time.time() - 1000)
    (run_tree.parent / "bids" / "sub-a" / "anat" / "sub-a_T1w.nii.gz").write_bytes(b"x")
    res = _integrity(run_tree, wd)
    assert "sub-a_T1w.nii.gz" in res[("input dataset unchanged", "FAIL")].detail


def test_missing_work_dir_only_warns(run_tree):
    res = _integrity(run_tree, run_tree.parent / "nope")
    assert ("staged writes", "WARN") in res
