"""Surface-reconstruction QC snapshot: mesh/plane slicing and figure smoke test."""

import nibabel as nib
import numpy as np
from scipy.spatial import ConvexHull

from nhp_mri_prep.quality_control.snapshots import (
    _mesh_plane_segments,
    create_surf_recon_tissue_seg_qc,
)


def _sphere(radius: float, center=(0.0, 0.0, 0.0), n: int = 2000, seed: int = 0):
    """Triangulated sphere: random points on the unit sphere, hull faces."""
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    faces = ConvexHull(p).simplices.astype(np.int32)
    return p * radius + np.asarray(center), faces


def test_plane_through_sphere_gives_circle():
    r, z = 10.0, 4.0
    verts, faces = _sphere(r)
    segs = _mesh_plane_segments(verts, faces, axis=2, pos=z)
    assert segs.shape[1:] == (2, 2) and len(segs) > 20
    radii = np.linalg.norm(segs.reshape(-1, 2), axis=1)
    # Chords of the faceted sphere sit slightly inside the true circle.
    expected = np.sqrt(r**2 - z**2)
    assert np.all(radii <= expected + 1e-6)
    assert np.all(radii > expected - 0.5)


def test_in_plane_axes_follow_slice_axis():
    verts, faces = _sphere(5.0, center=(100.0, 200.0, 300.0))
    segs = _mesh_plane_segments(verts, faces, axis=1, pos=200.0)
    # Slicing normal to y keeps (x, z).
    assert np.allclose(segs.reshape(-1, 2).mean(0), (100.0, 300.0), atol=0.5)


def test_plane_missing_mesh_gives_no_segments():
    verts, faces = _sphere(10.0)
    assert _mesh_plane_segments(verts, faces, axis=0, pos=50.0).shape == (0, 2, 2)


def _fake_subject(root):
    """norm.mgz ball plus white/pial spheres in its tkr RAS space."""
    (root / "mri").mkdir(parents=True)
    (root / "surf").mkdir()
    n = 64
    ijk = np.indices((n, n, n)).reshape(3, -1).T
    vol = np.where(np.linalg.norm(ijk - n / 2, axis=1) < 22, 100.0, 0.0)
    img = nib.MGHImage(
        vol.reshape(n, n, n).astype(np.float32), np.diag([-1, 1, 1, 1.0])
    )
    nib.save(img, str(root / "mri" / "norm.mgz"))
    for name, radius in (("white", 14.0), ("pial", 20.0)):
        for hemi, x in (("lh", -1.0), ("rh", 1.0)):
            v, f = _sphere(radius, center=(x, 0.0, 0.0))
            nib.freesurfer.write_geometry(str(root / "surf" / f"{hemi}.{name}"), v, f)


def test_figure_is_written(tmp_path):
    subj = tmp_path / "sub-01"
    _fake_subject(subj)
    out = tmp_path / "figures" / "sub-01_desc-surfReconTissueSeg_T1w.png"
    result = create_surf_recon_tissue_seg_qc(subj, out, num_slices=3)
    assert result == {"anat_surf_recon_tissue_seg_overlay": str(out)}
    assert out.stat().st_size > 0


def test_missing_surface_returns_empty(tmp_path):
    subj = tmp_path / "sub-01"
    _fake_subject(subj)
    (subj / "surf" / "lh.pial").unlink()
    assert create_surf_recon_tissue_seg_qc(subj, tmp_path / "out.png") == {}
