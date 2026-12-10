"""The final ?h.sphere: FreeSurfer mris_sphere with local unfolding, and its QC.

The spectral projection used to be the final sphere. It has no area term and
squeezed the frontal and occipital poles more than 10x. s12 now runs mris_sphere
(as recon-all -sphere does), and folded patches that mris_sphere can leave (the
D99 template had 0.5-1.3% of triangles folded) are relaxed locally. FreeSurfer is
mocked.
"""

import json
import shutil

import nibabel.freesurfer.io as fsio
import numpy as np
import pytest

from fastsurfer_surfrecon.processing.spherical import (
    folded_faces,
    sphere_distortion,
    unfold_sphere,
    unfold_sphere_file,
)
from fastsurfer_surfrecon.stages import s12_topology_fix as s12

from test_s12_topology_fix import _icosphere, stage  # noqa: F401  (fixture)


def _folded_icosphere():
    """Icosphere with one vertex pushed across its neighbours: a local fold."""
    v, f = _icosphere()
    v = v / np.linalg.norm(v, axis=1)[:, None] * 100.0
    k = 500
    nbrs = np.unique(f[(f == k).any(1)])
    nbrs = nbrs[nbrs != k]
    far = nbrs[0]
    # move k past one neighbour, staying on the sphere
    p = 2.5 * v[far] - 1.5 * v[k]
    v[k] = 100.0 * p / np.linalg.norm(p)
    return v, f, k


def test_unfold_removes_a_local_fold_and_leaves_the_rest():
    v, f, k = _folded_icosphere()
    assert folded_faces(v, f).sum() > 0
    out, moved, rounds = unfold_sphere(v, f)
    assert folded_faces(out, f).sum() == 0
    assert 0 < moved < len(v) // 4
    # far from the fold nothing moves, and the radius is kept
    d = np.linalg.norm(v - v[k], axis=1)
    far = d > 60
    assert np.allclose(out[far], v[far])
    assert np.allclose(np.linalg.norm(out, axis=1), 100.0, atol=0.1)


def test_unfold_sphere_file_is_a_no_op_on_a_clean_sphere(tmp_path):
    v, f = _icosphere()
    p = tmp_path / "lh.sphere"
    fsio.write_geometry(str(p), v, f)
    before = p.read_bytes()
    assert unfold_sphere_file(p) == {"folded_triangles": 0, "vertices_moved": 0}
    assert p.read_bytes() == before


def test_sphere_distortion_is_zero_for_a_faithful_sphere(tmp_path):
    v, f = _icosphere()
    for name, scale in (("sphere", 100.0 / 30), ("white", 0.95), ("pial", 1.05)):
        fsio.write_geometry(str(tmp_path / f"lh.{name}"), v * scale, f)
    q = sphere_distortion(tmp_path / "lh.sphere", tmp_path / "lh.white", tmp_path / "lh.pial")
    assert abs(q["area_log2_p5"]) < 1e-6 and abs(q["area_log2_p95"]) < 1e-6
    assert q["cortex_squeezed_gt2x"] == 0 and q["folded_triangles"] == 0


def test_sphere_distortion_sees_squeezed_poles(tmp_path):
    v, f = _icosphere()
    fsio.write_geometry(str(tmp_path / "lh.sphere"), v, f)
    long = v * np.array([4.0, 1.0, 1.0])  # elongated cortex, round sphere:
    # its flanks get too little sphere, its x-ends too much
    for name in ("white", "pial"):
        fsio.write_geometry(str(tmp_path / f"lh.{name}"), long, f)
    q = sphere_distortion(tmp_path / "lh.sphere", tmp_path / "lh.white", tmp_path / "lh.pial")
    assert q["area_log2_p5"] < -0.2 and q["area_log2_p95"] > 0.5


def _premesh(stage):  # noqa: F811
    v, f = _icosphere()
    fsio.write_geometry(str(stage.hemi_path("orig.premesh")), v, f)


def test_mris_sphere_makes_the_final_sphere_by_default(stage, monkeypatch):  # noqa: F811
    assert stage.config.processing.final_sphere == "fs"
    calls = {}

    def fake_sphere(input_surf, output_surf, **_):
        calls["input"] = input_surf
        v, f, _k = _folded_icosphere()  # mris_sphere leaving a fold
        fsio.write_geometry(str(output_surf), v, f)
        return output_surf

    monkeypatch.setattr(s12, "mris_sphere", fake_sphere)
    monkeypatch.setattr(
        s12, "spherically_project_surface", lambda **_: pytest.fail("spectral ran")
    )
    _premesh(stage)
    stage._run()

    assert calls["input"] == stage.hemi_path("inflated")
    v, f = fsio.read_geometry(str(stage.hemi_path("sphere")))
    assert folded_faces(v, f).sum() == 0
    assert stage.hemi_path("qsphere").read_bytes() == stage.hemi_path("sphere").read_bytes()
    record = json.loads((stage.sd.scripts_dir / "lh.topology_fix.json").read_text())
    assert record["final_sphere"]["method"] == "fs"
    assert record["final_sphere"]["folded_triangles"] > 0
    assert record["final_sphere"]["vertices_moved"] > 0


def test_spectral_final_sphere_is_selectable(stage, monkeypatch):  # noqa: F811
    stage.config.processing.final_sphere = "spectral"
    calls = {}

    def fake_spectral(input_path, output_path, **_):
        calls["input"] = input_path
        shutil.copy(input_path, output_path)

    monkeypatch.setattr(s12, "spherically_project_surface", fake_spectral)
    monkeypatch.setattr(s12, "mris_sphere", lambda **_: pytest.fail("mris_sphere ran"))
    _premesh(stage)
    stage._run()

    assert calls["input"] == stage.hemi_path("smoothwm")
    record = json.loads((stage.sd.scripts_dir / "lh.topology_fix.json").read_text())
    assert record["final_sphere"] == {"method": "spectral"}
