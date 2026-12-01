"""Discovery selects only magnitude anatomicals.

BIDS lets T1w/T2w carry ``part-<mag|phase|real|imag>``. A correctly named
``..._run-2_part-phase_T1w`` used to be picked up as a T1w: its distinct ``run``
flipped the session into multi-run synthesis, and the phase image was averaged
into the subject's T1w. Discovery (and the validator that mirrors it) must keep
only the magnitude image.

Neither discovery nor the validator opens a NIfTI, so the fixtures are empty
files.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import pytest

from nhp_mri_prep.nextflow_scripts.discover_bids_for_nextflow import (
    _scan_bids_layout,
)
from nhp_mri_prep.steps.bids_discovery import discover_bids_dataset


def _make(root: Path, rel_paths: List[str]) -> Path:
    for rel in rel_paths:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (root / "dataset_description.json").write_text(
        '{"Name": "t", "BIDSVersion": "1.9.0"}'
    )
    return root


def _discover(root: Path, synthesis_level: str = "session"):
    return discover_bids_dataset(root, {"anat": {"synthesis_level": synthesis_level}})


def _t1w_jobs(anat_jobs):
    return [j for j in anat_jobs if j["suffix"] == "T1w"]


def _paths(job):
    return sorted(Path(p).name for p in job.get("file_paths") or [job["file_path"]])


def test_annexed_symlinked_niftis_are_discovered(tmp_path):
    """DataLad/git-annex datasets store every NIfTI as a symlink into .git/annex."""
    files = [
        "sub-01/ses-01/anat/sub-01_ses-01_run-1_T1w.nii.gz",
        "sub-01/ses-02/func/sub-01_ses-02_task-rest_run-1_bold.nii.gz",
    ]
    for i, rel in enumerate(files):
        obj = tmp_path / ".git" / "annex" / "objects" / f"MD5E-{i}.nii.gz"
        obj.parent.mkdir(parents=True, exist_ok=True)
        obj.touch()
        link = tmp_path / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(Path("../../..") / obj.relative_to(tmp_path))
    _make(tmp_path, [])

    anat, func = _discover(tmp_path)
    assert [_paths(j) for j in _t1w_jobs(anat)] == [
        ["sub-01_ses-01_run-1_T1w.nii.gz"]
    ]
    assert [Path(j["file_path"]).name for j in func] == [
        "sub-01_ses-02_task-rest_run-1_bold.nii.gz"
    ]


def test_symlinked_bids_root_is_discovered(tmp_path):
    real = _make(tmp_path / "real", ["sub-01/anat/sub-01_T1w.nii.gz"])
    link = tmp_path / "link"
    link.symlink_to(real)
    anat, _ = _discover(link)
    assert [_paths(j) for j in _t1w_jobs(anat)] == [["sub-01_T1w.nii.gz"]]


def test_phase_run_does_not_trigger_synthesis(tmp_path):
    _make(
        tmp_path,
        [
            "sub-01/ses-01/anat/sub-01_ses-01_acq-mp2rage_run-1_T1w.nii.gz",
            "sub-01/ses-01/anat/sub-01_ses-01_acq-mp2rage_run-2_part-phase_T1w.nii.gz",
        ],
    )
    anat, _ = _discover(tmp_path)
    t1w = _t1w_jobs(anat)
    assert len(t1w) == 1
    assert t1w[0]["needs_synthesis"] is False
    assert _paths(t1w[0]) == ["sub-01_ses-01_acq-mp2rage_run-1_T1w.nii.gz"]


def test_part_mag_kept_part_phase_dropped(tmp_path):
    _make(
        tmp_path,
        [
            "sub-01/ses-01/anat/sub-01_ses-01_run-1_part-mag_T1w.nii.gz",
            "sub-01/ses-01/anat/sub-01_ses-01_run-1_part-phase_T1w.nii.gz",
            "sub-01/ses-01/anat/sub-01_ses-01_run-1_part-real_T2w.nii.gz",
        ],
    )
    anat, _ = _discover(tmp_path)
    assert [_paths(j) for j in anat] == [["sub-01_ses-01_run-1_part-mag_T1w.nii.gz"]]


def test_phase_only_session_not_counted_for_cross_session_synthesis(tmp_path):
    _make(
        tmp_path,
        [
            "sub-01/ses-01/anat/sub-01_ses-01_run-1_T1w.nii.gz",
            "sub-01/ses-02/anat/sub-01_ses-02_run-1_part-phase_T1w.nii.gz",
        ],
    )
    anat, _ = _discover(tmp_path, synthesis_level="subject")
    t1w = _t1w_jobs(anat)
    assert len(t1w) == 1
    assert t1w[0].get("synthesis_scope") != "cross_session"
    assert _paths(t1w[0]) == ["sub-01_ses-01_run-1_T1w.nii.gz"]


def test_mp2rage_collection_and_unit1_not_selected(tmp_path):
    _make(
        tmp_path,
        [
            "sub-01/ses-01/anat/sub-01_ses-01_run-1_T1w.nii.gz",
            "sub-01/ses-01/anat/sub-01_ses-01_run-1_inv-1_MP2RAGE.nii.gz",
            "sub-01/ses-01/anat/sub-01_ses-01_run-1_inv-2_MP2RAGE.nii.gz",
            "sub-01/ses-01/anat/sub-01_ses-01_run-1_UNIT1.nii.gz",
        ],
    )
    anat, _ = _discover(tmp_path)
    assert [_paths(j) for j in anat] == [["sub-01_ses-01_run-1_T1w.nii.gz"]]


def test_single_frame_bold_is_still_selected(tmp_path):
    # A 1-frame bold can be a legitimate acquisition; discovery must not drop it.
    _make(tmp_path, ["sub-01/ses-01/func/sub-01_ses-01_task-rest_run-4_bold.nii.gz"])
    _, func = _discover(tmp_path)
    assert [Path(j["file_path"]).name for j in func] == [
        "sub-01_ses-01_task-rest_run-4_bold.nii.gz"
    ]


def test_validator_reports_non_magnitude_anat_as_not_processed(tmp_path):
    phase = "sub-01/ses-01/anat/sub-01_ses-01_run-2_part-phase_T1w.nii.gz"
    _make(
        tmp_path,
        [
            "sub-01/ses-01/anat/sub-01_ses-01_run-1_T1w.nii.gz",
            "sub-01/ses-01/anat/sub-01_ses-01_run-1_part-mag_T2w.nii.gz",
            phase,
            "sub-01/ses-01/func/sub-01_ses-01_task-rest_run-1_bold.nii.gz",
        ],
    )
    findings = _scan_bids_layout(tmp_path)
    skipped = [p for f in findings if f.code == "BIDS202" for p in f.paths]
    assert skipped == [phase]
    assert any("part-phase" in f.detail for f in findings if f.code == "BIDS202")


# --------------------------------------------------------------------------- #
# anat_role: a T2w-only subject's T2w is the primary anatomical
# --------------------------------------------------------------------------- #


def _roles(anat_jobs):
    return {
        (j["subject_id"], j["session_id"]): j["anat_role"]
        for j in anat_jobs
        if j["suffix"] == "T2w"
    }


def test_t2w_only_subject_is_primary(tmp_path):
    _make(
        tmp_path,
        [
            "sub-01/ses-a/anat/sub-01_ses-a_T2w.nii.gz",
            "sub-02/ses-a/anat/sub-02_ses-a_T1w.nii.gz",
            "sub-02/ses-a/anat/sub-02_ses-a_T2w.nii.gz",
        ],
    )
    for level in ("session", "subject"):
        anat, _ = _discover(tmp_path, level)
        assert _roles(anat) == {("01", "a"): "primary", ("02", "a"): "secondary"}
        t2w_01 = next(j for j in anat if j["subject_id"] == "01")
        assert not t2w_01.get("needs_t1w_registration")
        assert next(j for j in anat if j["suffix"] == "T1w")["anat_role"] == "primary"


def test_t2w_only_session_of_a_subject_with_t1w_stays_secondary(tmp_path):
    """Per subject, not per session: the T2w-only session registers to the T1w."""
    _make(
        tmp_path,
        [
            "sub-01/ses-a/anat/sub-01_ses-a_T1w.nii.gz",
            "sub-01/ses-b/anat/sub-01_ses-b_T2w.nii.gz",
        ],
    )
    anat, _ = _discover(tmp_path, "session")
    assert _roles(anat) == {("01", "b"): "secondary"}


def test_session_filter_decides_the_role(tmp_path):
    """Roles are decided after filtering: the T1w session is not in this run."""
    _make(
        tmp_path,
        [
            "sub-01/ses-a/anat/sub-01_ses-a_T1w.nii.gz",
            "sub-01/ses-b/anat/sub-01_ses-b_T2w.nii.gz",
        ],
    )
    anat, _ = discover_bids_dataset(
        tmp_path, {"anat": {"synthesis_level": "session"}}, sessions=["b"]
    )
    assert _roles(anat) == {("01", "b"): "primary"}


def test_primary_modality_t1w_keeps_t2w_secondary(tmp_path):
    _make(tmp_path, ["sub-01/ses-a/anat/sub-01_ses-a_T2w.nii.gz"])
    anat, _ = discover_bids_dataset(
        tmp_path,
        {"anat": {"synthesis_level": "session", "primary_modality": "t1w"}},
    )
    assert _roles(anat) == {("01", "a"): "secondary"}


def test_t2w_only_subject_needs_a_t2w_template(tmp_path):
    _make(tmp_path, ["sub-07/ses-a/anat/sub-07_ses-a_T2w.nii.gz"])
    with pytest.raises(ValueError, match=r"sub-07.*T2w template"):
        discover_bids_dataset(
            tmp_path,
            {
                "anat": {"synthesis_level": "session"},
                "template": {"output_space": "Yerkes19:res-05"},  # no T2w template
            },
        )
    # Not an error when no subject needs the T2w template
    _make(tmp_path, ["sub-07/ses-a/anat/sub-07_ses-a_T1w.nii.gz"])
    discover_bids_dataset(
        tmp_path,
        {
            "anat": {"synthesis_level": "session"},
            "template": {"output_space": "MEBRAINS:res-05"},
        },
    )


# --------------------------------------------------------------------------- #
# --output_space reaches discovery's T2w-template guard (CLI over YAML)
# --------------------------------------------------------------------------- #


def _run_discovery_main(tmp_path, dataset, argv_extra=(), config_body="general:\n  verbose: 1\n"):
    import io
    import sys
    from contextlib import redirect_stderr, redirect_stdout
    from unittest import mock

    from nhp_mri_prep.nextflow_scripts.discover_bids_for_nextflow import main

    config = tmp_path / "config.yaml"
    config.write_text(config_body)
    argv = [
        "discover_bids_for_nextflow.py",
        "--bids_dir", str(dataset),
        "--output_dir", str(tmp_path / "out"),
        "--config_file", str(config),
        *argv_extra,
    ]  # fmt: skip
    err = io.StringIO()
    with mock.patch.object(sys, "argv", argv):
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            try:
                main()
            except SystemExit as exc:
                return exc.code, err.getvalue()
    return 0, err.getvalue()


_T2W_ONLY = ["sub-01/ses-a/anat/sub-01_ses-a_T2w.nii.gz"]


def test_cli_output_space_without_t2w_template_refuses_t2w_only(tmp_path):
    dataset = _make(tmp_path / "bids", _T2W_ONLY)
    code, err = _run_discovery_main(tmp_path, dataset, ["--output_space", "D99:res-05"])
    assert code, "a T2w-only subject on D99 must be refused"
    assert "sub-01" in err and "T2w" in err


def test_cli_output_space_custom_file_refuses_t2w_only(tmp_path):
    dataset = _make(tmp_path / "bids", _T2W_ONLY)
    tpl = tmp_path / "my_template.nii.gz"
    tpl.write_bytes(b"")
    code, err = _run_discovery_main(tmp_path, dataset, ["--output_space", str(tpl)])
    assert code
    assert "custom file" in err


def test_cli_output_space_overrides_yaml(tmp_path):
    """CLI wins over YAML: a YAML D99 is overridden by --output_space MEBRAINS."""
    dataset = _make(tmp_path / "bids", _T2W_ONLY)
    yaml_d99 = "template:\n  output_space: D99:res-05\n"
    code, _ = _run_discovery_main(tmp_path, dataset, config_body=yaml_d99)
    assert code
    code, err = _run_discovery_main(
        tmp_path, dataset, ["--output_space", "MEBRAINS:res-05"], config_body=yaml_d99
    )
    assert not code, err
