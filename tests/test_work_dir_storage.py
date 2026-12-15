"""Work-dir storage: symlink staging where it works, and pruning of task scratch.

nextflow.config stages inputs by symlink when a probe in the work dir shows links
work, else by copy. Processes free their large intermediates with
prune_task_scratch() once their outputs exist. Neither may ever remove or alter
something a later step or the published output still needs.
"""

import os
import re
from pathlib import Path

import pytest

from nhp_mri_prep.config.config_validation import validate_config
from nhp_mri_prep.utils.nextflow import (
    create_output_link,
    move_into_task_output,
    prune_task_scratch,
)

REPO = Path(__file__).resolve().parent.parent
CONFIG_TEXT = (REPO / "nextflow.config").read_text()


def _write(path: Path, size: int = 100) -> Path:
    # gzip magic first: create_output_link gzips (copies) a .nii.gz that lacks it.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_payload(size))
    return path


def _payload(size: int) -> bytes:
    return b"\x1f\x8b" + b"x" * (size - 2)


@pytest.fixture
def task(tmp_path, monkeypatch):
    """A task dir laid out like a brainana process: outputs at the root link into work/."""
    monkeypatch.chdir(tmp_path)
    work = tmp_path / "work"
    _write(work / "brain.nii.gz")
    _write(work / "brain_bias_field.nii.gz", 1000)
    _write(work / "input_n4_prepared.nii.gz", 1000)
    _write(work / "template_prior" / "template_to_subject_warp.nii.gz", 5000)
    _write(work / "template_prior" / "template_atlas_in_subject.nii.gz")
    create_output_link(work / "brain.nii.gz", "sub-01_desc-brain_T1w.nii.gz")
    # An output reached through a chain: root link -> work/alias -> work/template_prior/...
    os.symlink("template_prior/template_atlas_in_subject.nii.gz", work / "alias.nii.gz")
    os.symlink("work/alias.nii.gz", tmp_path / "sub-01_atlas.nii.gz")
    return tmp_path


def test_prunes_matches_and_keeps_outputs(task):
    freed = prune_task_scratch(
        {}, ["*_bias_field.nii.gz", "input_n4_prepared.nii.gz", "template_prior", "*.nii.gz"]
    )
    work = task / "work"
    assert not (work / "brain_bias_field.nii.gz").exists()
    assert not (work / "input_n4_prepared.nii.gz").exists()
    assert not (work / "template_prior" / "template_to_subject_warp.nii.gz").exists()
    # Linked outputs survive even though "*.nii.gz" matches them.
    assert (work / "brain.nii.gz").is_file()
    assert (work / "template_prior" / "template_atlas_in_subject.nii.gz").is_file()
    assert (work / "alias.nii.gz").is_symlink()
    assert (task / "sub-01_desc-brain_T1w.nii.gz").read_bytes() == _payload(100)
    assert (task / "sub-01_atlas.nii.gz").read_bytes() == _payload(100)
    assert freed == 7000


def test_removes_emptied_dirs_only(task):
    _write(task / "work" / "pass1" / "func_brain.nii.gz")
    prune_task_scratch({}, ["pass1", "template_prior/template_to_subject_warp.nii.gz"])
    assert not (task / "work" / "pass1").exists()
    assert (task / "work" / "template_prior").is_dir()  # still holds a kept output


@pytest.mark.parametrize("keep", [True, "true", "True"])
def test_keep_intermediates_disables_pruning(task, keep):
    config = {"general": {"keep_intermediates": keep}}
    assert prune_task_scratch(config, ["*_bias_field.nii.gz", "template_prior"]) == 0
    assert (task / "work" / "brain_bias_field.nii.gz").exists()
    assert (task / "work" / "template_prior" / "template_to_subject_warp.nii.gz").exists()


def test_false_or_missing_keep_intermediates_prunes(task):
    prune_task_scratch({"general": {"keep_intermediates": False}}, ["*_bias_field.nii.gz"])
    assert not (task / "work" / "brain_bias_field.nii.gz").exists()


def test_never_reaches_outside_scratch_through_a_link(task, tmp_path_factory):
    """A symlinked folder in work/ (e.g. pointing at an upstream task) is never emptied."""
    upstream = tmp_path_factory.mktemp("upstream")
    precious = _write(upstream / "warp.nii.gz")
    os.symlink(upstream, task / "work" / "staged_dir", target_is_directory=True)
    prune_task_scratch({}, ["staged_dir", "staged_dir/*.nii.gz", "../*.nii.gz", "**/*.nii.gz"])
    assert precious.is_file()
    assert (task / "sub-01_desc-brain_T1w.nii.gz").exists()


def test_staged_input_links_are_never_followed_into_upstream(task, tmp_path_factory):
    """Under symlink staging an input is a link to an upstream file; pruning ignores it."""
    upstream = tmp_path_factory.mktemp("upstream_task")
    upstream_file = _write(upstream / "work" / "input_n4_prepared.nii.gz")
    os.symlink(upstream_file, task / "staged_input.nii.gz")
    prune_task_scratch({}, ["input_n4_prepared.nii.gz"])
    assert upstream_file.is_file()


def test_missing_or_linked_scratch_dir_is_a_no_op(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert prune_task_scratch({}, ["*"]) == 0
    elsewhere = tmp_path / "elsewhere"
    _write(elsewhere / "a.nii.gz")
    os.symlink(elsewhere, tmp_path / "work", target_is_directory=True)
    assert prune_task_scratch({}, ["*"]) == 0
    assert (elsewhere / "a.nii.gz").is_file()


def test_pruning_never_fails_the_task(task, monkeypatch, tmp_path_factory):
    """An unreadable hop is kept, not fatal; any other error stops pruning quietly."""
    # A staged input whose upstream target sits behind an unreadable folder.
    unreadable = tmp_path_factory.mktemp("upstream") / "locked" / "input.nii.gz"
    os.symlink(unreadable, task / "staged_input.nii.gz")
    real_is_dir = Path.is_dir

    def flaky_is_dir(self):
        if self == unreadable:
            raise PermissionError(13, "Permission denied", str(self))
        return real_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", flaky_is_dir)
    assert prune_task_scratch({}, ["*.nii.gz", "template_prior"]) == 7000
    assert (task / "sub-01_desc-brain_T1w.nii.gz").read_bytes() == _payload(100)

    monkeypatch.setattr(
        "nhp_mri_prep.utils.nextflow._prune_scratch",
        lambda *a, **k: (_ for _ in ()).throw(OSError("boom")),
    )
    assert prune_task_scratch({}, ["*"]) == 0


def test_unreadable_task_subdir_prunes_nothing(task):
    """If a link could hide in a folder we cannot read, nothing is safe to remove."""
    locked = task / "locked"
    locked.mkdir()
    os.symlink("../work/input_n4_prepared.nii.gz", locked / "out.nii.gz")
    locked.chmod(0)
    try:
        if os.access(locked, os.R_OK):
            pytest.skip("running as root: permissions are not enforced")
        assert prune_task_scratch({}, ["*_bias_field.nii.gz", "input_n4_prepared.nii.gz"]) == 0
        assert (task / "work" / "input_n4_prepared.nii.gz").exists()
        assert (task / "work" / "brain_bias_field.nii.gz").exists()
    finally:
        locked.chmod(0o755)


def test_move_into_task_output_moves_and_replaces(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = _write(tmp_path / "work" / "fastsurfer" / "sub-01" / "surf" / "lh.white").parent.parent
    stale = _write(tmp_path / "fastsurfer" / "sub-01" / "old.txt")
    dest = move_into_task_output(Path("work/fastsurfer/sub-01"), Path("fastsurfer/sub-01"))
    assert dest == Path("fastsurfer/sub-01")
    assert (tmp_path / "fastsurfer" / "sub-01" / "surf" / "lh.white").is_file()
    assert not stale.exists()  # replaced, not merged
    assert not (tmp_path / "fastsurfer" / "sub-01" / "sub-01").exists()  # not nested
    assert not src.exists()
    # Moving onto itself is a no-op.
    assert move_into_task_output(dest, dest) == dest
    assert (tmp_path / "fastsurfer" / "sub-01" / "surf" / "lh.white").is_file()


def test_move_into_task_output_refuses_what_the_task_does_not_own(tmp_path_factory, monkeypatch):
    """A staged input resolves into an upstream task or the BIDS dataset: never move it."""
    task = tmp_path_factory.mktemp("task")
    upstream = tmp_path_factory.mktemp("upstream")
    monkeypatch.chdir(task)
    upstream_dir = _write(upstream / "sub-01" / "mri" / "T1.mgz").parent.parent
    upstream_file = _write(upstream / "sub-01_T1w.nii.gz")
    os.symlink(upstream_dir, task / "staged_dir", target_is_directory=True)
    os.symlink(upstream_file, task / "staged_T1w.nii.gz")
    for src in (task / "staged_dir", task / "staged_T1w.nii.gz", upstream_dir, task / "missing", task):
        with pytest.raises(ValueError):
            move_into_task_output(src, Path("fastsurfer/sub-01"))
    assert (upstream_dir / "mri" / "T1.mgz").is_file()
    assert upstream_file.is_file()
    assert not (task / "fastsurfer" / "sub-01").exists()


def test_surface_processes_move_with_the_helper():
    text = (REPO / "modules" / "anatomical.nf").read_text()
    assert text.count("move_into_task_output(") == 4  # the 4 surface reconstructions
    assert "shutil.move(" not in text


def test_keep_intermediates_validates():
    validate_config({"general": {"keep_intermediates": True}})
    with pytest.raises(ValueError, match="keep_intermediates"):
        validate_config({"general": {"keep_intermediates": "yes"}})


def test_stage_in_mode_comes_from_the_probe():
    """Every task uses the probed mode, and the probe's only fallback is today's 'copy'."""
    assert re.search(r"^\s*stageInMode\s*=\s*stageInModeAuto\s*$", CONFIG_TEXT, re.M)
    assert "stageInMode = 'copy'" not in CONFIG_TEXT
    assert "def stageInModeAuto = 'copy'" in CONFIG_TEXT
    assert "BRAINANA_STAGE_IN_MODE" in CONFIG_TEXT
    # Strict config syntax (Nextflow 26) has no `finally`.
    assert not re.search(r"\bfinally\s*\{", CONFIG_TEXT)


def test_heavy_processes_prune_their_scratch():
    modules = (REPO / "modules" / "anatomical.nf").read_text() + (
        REPO / "modules" / "functional.nf"
    ).read_text()
    assert modules.count("prune_task_scratch(config, [") >= 12
