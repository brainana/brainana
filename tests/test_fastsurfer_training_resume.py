"""Run-folder safety, exact resume, HDF5 resume cleanup and shipped checkpoints (fastsurfer_nn).

Pins the fixes of the 2026-11 second review (docs_temp/methods/segmentation_training.md): a fresh
run into an old OUTPUT_DIR pruned its own checkpoint and overwrote the old best; step2 skipped
stale/split cleanup when every subject was already in the file; resume restarted the
augmentation/sampler RNG streams; train/val could overlap after a split change.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from fastsurfer_nn.config.defaults import get_cfg_defaults
from fastsurfer_nn.utils import checkpoint as cp


def _cfg(tmp_path: Path | None = None):
    cfg = get_cfg_defaults()
    cfg.MODEL.NUM_CLASSES = 71
    cfg.DATA.CLASS_OPTIONS = ["ARM2"]
    cfg.DATA.PLANE = "coronal"
    if tmp_path is not None:
        cfg.LOG_DIR = str(tmp_path)
    return cfg


def _touch_epochs(log_dir: Path, epochs) -> Path:
    d = log_dir / "checkpoints"
    d.mkdir(parents=True, exist_ok=True)
    for e in epochs:
        (d / f"Epoch_{e:05d}_training_state.pkl").write_bytes(b"x")
    return d


def _epochs(log_dir: Path) -> list[int]:
    return [int(p.name.split("_")[1]) for p in cp.get_checkpoint_path(log_dir)]


# ----------------------------------------------------------------------------- run folder
def test_fresh_run_refuses_folder_with_checkpoints(tmp_path):
    cp.check_fresh_output_dir(tmp_path, resume=False)  # empty: fine
    _touch_epochs(tmp_path, [38, 39, 40])
    with pytest.raises(FileExistsError, match="--resume"):
        cp.check_fresh_output_dir(tmp_path, resume=False)
    cp.check_fresh_output_dir(tmp_path, resume=True)


def test_pruning_never_removes_the_current_or_later_epochs(tmp_path):
    _touch_epochs(tmp_path, [1, 38, 39, 40])
    cp.prune_checkpoints(tmp_path, current_epoch=1, keep_last=3)  # the old [:-3] removed epoch 1
    assert _epochs(tmp_path) == [1, 38, 39, 40]
    _touch_epochs(tmp_path, [2, 3, 4])
    cp.prune_checkpoints(tmp_path, current_epoch=4, keep_last=3)
    assert _epochs(tmp_path) == [2, 3, 4, 38, 39, 40]


def test_checkpoint_order_is_numeric(tmp_path):
    _touch_epochs(tmp_path, [100000, 99999, 5])
    assert _epochs(tmp_path) == [5, 99999, 100000]


# ----------------------------------------------------------------------------- trainer
def _bare_trainer(cfg, **attrs):
    """Trainer without __init__ (no atlas/model build); enough for the run() guards."""
    from fastsurfer_nn.training.trainer import Trainer

    tr = Trainer.__new__(Trainer)
    tr.cfg = cfg
    tr.profile_iters = 0
    tr.gpu_aug = None
    tr.scaler = None
    tr.__dict__.update(attrs)
    return tr


def test_train_val_overlap_is_refused(tmp_path, monkeypatch):
    from fastsurfer_nn.training import trainer as trainer_mod

    subjects = {"train": ["site-a_sub-1_T2w", "site-a_sub-2_T2w"],
                "val": ["site-a_sub-2_T2w", "site-b_sub-3_T2w"]}
    monkeypatch.setattr(trainer_mod.loader, "get_dataloader", lambda cfg, mode: SimpleNamespace(
        dataset=SimpleNamespace(subjects=subjects[mode])))
    tr = _bare_trainer(_cfg(tmp_path))
    with pytest.raises(ValueError, match="both the train and the val"):
        tr.run()


def test_fresh_run_guard_in_trainer(tmp_path, monkeypatch):
    from fastsurfer_nn.training import trainer as trainer_mod

    _touch_epochs(tmp_path, [40])
    monkeypatch.setattr(trainer_mod.loader, "get_dataloader",
                        lambda cfg, mode: pytest.fail("data must not be touched"))
    with pytest.raises(FileExistsError):
        _bare_trainer(_cfg(tmp_path)).run()


def test_rng_state_round_trip_through_checkpoint(tmp_path):
    from torch.utils.data import WeightedRandomSampler

    from fastsurfer_nn.data_loader.gpu_augment import GpuAugment

    cfg = _cfg(tmp_path)
    cfg.DATA.AUG = ["Scaling", "BiasField"]
    aug = GpuAugment(cfg, generator=torch.Generator().manual_seed(7))
    sampler = WeightedRandomSampler(torch.ones(50), num_samples=20, replacement=True,
                                    generator=torch.Generator().manual_seed(8))
    train_loader = SimpleNamespace(sampler=sampler)
    tr = _bare_trainer(cfg, gpu_aug=aug)

    def draw():
        import random

        return (random.random(), float(np.random.rand()), float(torch.rand(1)),
                aug._rand(3).tolist(), list(iter(sampler)))

    model = torch.nn.Conv2d(1, 2, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    state = {"best_epoch": 1, "wait_count": 0, "rng": tr._rng_state(train_loader)}
    cp.save_checkpoint(tmp_path, 3, 0.5, cfg, model, opt, extra_state=state)
    want = draw()
    draw()  # advance every stream
    _, _, st = cp.restore_model_state_from_checkpoint(next(tmp_path.glob("Epoch_*")), model, opt)
    tr._restore_rng(st["rng"], train_loader)
    assert draw() == want
    tr._restore_rng(None, train_loader)  # old checkpoints without RNG state: no error


def test_resume_of_early_stopped_run_trains_nothing(tmp_path, monkeypatch):
    from fastsurfer_nn.training import trainer as trainer_mod

    cfg = _cfg(tmp_path)
    cfg.TRAIN.RESUME = True
    cfg.TRAIN.EARLY_STOPPING_PATIENCE = 3
    cfg.TRAIN.MONITOR = False
    model = torch.nn.Conv2d(1, 2, 1)
    opt = trainer_mod.get_optimizer(model, cfg)
    sched = trainer_mod.get_lr_scheduler(opt, cfg)
    cp.save_checkpoint(tmp_path / "checkpoints", 12, 0.7, cfg, model, opt, sched,
                       extra_state={"best_epoch": 9, "wait_count": 3, "history": []})
    class Loader:
        sampler = None

        def __init__(self, mode):
            self.dataset = type("DS", (list,), {})()  # len() 0, plus the attributes run() reads
            self.dataset.subjects = [f"site-a_sub-{mode}"]
            self.dataset.subject_of = np.array([], dtype=int)

        def __len__(self):
            return 1

    monkeypatch.setattr(trainer_mod.loader, "get_dataloader", lambda c, mode: Loader(mode))
    tr = _bare_trainer(cfg, model=model, device=torch.device("cpu"), log_dir=tmp_path,
                       checkpoint_dir=tmp_path / "checkpoints", metric="val_dice",
                       higher_is_better=True, num_classes=2, pretrained_path=None,
                       amp_dtype=None, accum=1)
    tr._log_summary = lambda *a: None
    tr._provenance = lambda *a: {}
    tr.train_epoch = lambda *a: pytest.fail("an early-stopped run must not train again")
    tr.run()
    assert _epochs(tmp_path) == [12]


# ----------------------------------------------------------------------------- shipped
def test_make_shipped_checkpoint_round_trip(tmp_path):
    cfg = _cfg()
    cfg.DATA.CONTRAST = "T2w"
    model = torch.nn.Conv2d(1, 2, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    src = cp.save_checkpoint(tmp_path, 5, 0.8, cfg, model, opt,
                             extra_state={"wait_count": 1}, provenance={"git_commit": "abc"})
    dst = cp.make_shipped_checkpoint(src, tmp_path / "shipped.pkl")
    ck = cp.read_checkpoint_file(dst)
    assert set(ck) == {"model_state", "config", "atlas_metadata"}
    assert dst.stat().st_size < src.stat().st_size
    meta = cp.extract_atlas_metadata(dst)  # inference path
    assert meta["contrast"] == "T2w" and meta["provenance"]["git_commit"] == "abc"
    icfg = cp.extract_training_config(dst)
    assert icfg.MODEL.NUM_CLASSES == 71 and icfg.DATA.PLANE == "coronal"
    fresh = torch.nn.Conv2d(1, 2, 1)
    epoch, best, st = cp.restore_model_state_from_checkpoint(dst, fresh, fine_tune=True)
    assert (epoch, best, st) == (0, None, {})
    assert torch.equal(fresh.weight, model.weight)
    with pytest.raises(ValueError):
        cp.make_shipped_checkpoint(dst, dst)


# ----------------------------------------------------------------------------- step2 resume
@pytest.fixture
def step2(monkeypatch):
    """step2 with process_subject faked: 2 slices per subject, records who was processed."""
    from fastsurfer_nn.training import step2_create_hdf5 as s2

    calls = []

    def fake(image_file, label_file, plane, thick, size, am, pp, nc, verbose=False):
        calls.append(Path(image_file).name.replace(".nii.gz", ""))
        version = Path(label_file).stat().st_size  # changes when the label file changes
        n = 2
        return {"images": np.full((n, size, size, 2 * thick + 1), version % 250, np.float32),
                "labels": np.zeros((n, size, size), np.uint8),
                "weights": np.ones((n, size, size), np.float32),
                "zooms": np.ones((n, 2), np.float32), "num_slices": n}

    monkeypatch.setattr(s2, "process_subject", fake)
    return s2, calls


def _make_data(root: Path, names):
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    for n in names:
        (root / "images" / f"{n}.nii.gz").write_bytes(b"img")
        (root / "labels" / f"{n}_atlas-ARM2.nii.gz").write_bytes(b"lab")


def _content(out: Path):
    with h5py.File(out, "r") as hf:
        grp = hf["8"]
        subj = [s.decode() if isinstance(s, bytes) else s for s in grp["subject"][:]]
        img = grp["orig_dataset"][:, 0, 0, 0]
        sources = json.loads(grp.attrs["sources"])
    counts = {s: subj.count(s) for s in set(subj)}
    first = {s: int(img[subj.index(s)]) for s in counts}
    return counts, first, set(sources)


def _run(s2, data, out, subjects):
    s2.create_hdf5_dataset(data, out, plane="coronal", target_size=8, slice_thickness=1,
                           preprocess_params={"ORIENTATION": "lia"}, num_classes=71,
                           subject_filter=set(subjects))


def test_step2_resume_handles_changed_split_and_labels(tmp_path, step2):
    s2, calls = step2
    data, out = tmp_path / "data", tmp_path / "train.hdf5"
    _make_data(data, ["A", "B", "C"])
    _run(s2, data, out, ["A", "B", "C"])
    assert sorted(calls) == ["A", "B", "C"]

    # every subject already written, but C moved to val: the old early return kept C
    calls.clear()
    _run(s2, data, out, ["A", "B"])
    counts, _, sources = _content(out)
    assert calls == [] and counts == {"A": 2, "B": 2} and sources == {"A", "B"}

    # B's label changed -> B reprocessed once (no duplicate slices); a changed subject that is
    # no longer in the split (C) is not processed again
    (data / "labels" / "B_atlas-ARM2.nii.gz").write_bytes(b"new label")
    (data / "labels" / "C_atlas-ARM2.nii.gz").write_bytes(b"new label too")
    _run(s2, data, out, ["A", "B"])
    counts, first, sources = _content(out)
    assert calls == ["B"]
    assert counts == {"A": 2, "B": 2} and sources == {"A", "B"}
    assert first["B"] == len(b"new label") and first["A"] == len(b"lab")


# ----------------------------------------------------------------------------- data loading
def test_cpu_bias_field_is_symmetric_like_gpu():
    from fastsurfer_nn.data_loader.loader import build_cpu_transform

    cfg = _cfg()
    cfg.DATA.AUG = ["BiasField"]
    cfg.DATA.AUG_DEVICE = "cpu"
    cfg.DATA.AUG_BIASFIELD.COEFFICIENTS = (0.3, 0.7)
    (tf,) = build_cpu_transform(cfg).transforms
    assert tuple(tf.coefficients_range) == (-0.7, 0.7)


def test_hdf5_handle_is_reopened_after_fork(tmp_path):
    from fastsurfer_nn.data_loader.dataset import SliceDataset

    path = tmp_path / "d.hdf5"
    with h5py.File(path, "w") as hf:
        g = hf.create_group("8")
        g["orig_dataset"] = np.zeros((2, 8, 8, 3), np.uint8)
        g["aseg_dataset"] = np.zeros((2, 8, 8), np.uint8)
        g["weight_dataset"] = np.ones((2, 8, 8), np.float16)
        g["zoom_dataset"] = np.ones((2, 2), np.float32)
        g["subject"] = np.array([b"s1", b"s2"])
    cfg = _cfg()
    cfg.DATA.SIZES = [8]
    cfg.DATA.PADDED_SIZE = 8
    cfg.DATA.AUG_PROBABILITIES.Gaussian = 0.0
    ds = SliceDataset(path, cfg)
    first = ds._file()
    assert ds._file() is first
    ds._hdf5_pid = -1  # as if this object had been inherited by a forked worker
    assert ds._file() is not first and ds[1]["subject"] == 1
    assert SliceDataset(path, cfg, cpu_transform=object()).scale_jitter_p == 0.0  # no "Gaussian"
