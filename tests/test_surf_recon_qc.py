"""Surface-reconstruction QC snapshot: mesh/plane slicing and figure smoke test."""

import nibabel as nib
import numpy as np
from scipy.spatial import ConvexHull

from nhp_mri_prep.quality_control.snapshots import (
    _mesh_plane_segments,
    _tkr_to_canonical_vox,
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


# Fake norm.mgz geometry: LIA like a FreeSurfer conform, 0.5 mm voxels, nonzero c_ras, and
# the brain off the volume centre, so a wrong tkr -> voxel transform (scanner instead of tkr
# RAS, native instead of canonical voxels) lands the outlines far from the brain.
_N = 64
_ZOOM = 0.5
_C_RAS = np.array([3.0, -12.0, 7.0])
_BALL_VOX = np.array([24, 38, 30])  # native (LIA) voxel index of the ball centre
_HEMI_DX = 1.0  # mm; lh/rh spheres sit at -/+ this x around the ball centre


def _lia_affine() -> np.ndarray:
    aff = np.eye(4)
    # i -> Left, j -> Inferior, k -> Anterior
    aff[:3, :3] = np.array([[-1, 0, 0], [0, 0, 1], [0, -1, 0]]) * _ZOOM
    aff[:3, 3] = _C_RAS - aff[:3, :3] @ np.full(3, _N / 2)
    return aff


def _fake_subject(root):
    """norm.mgz ball plus white/pial spheres in its tkr RAS space, as FreeSurfer writes them."""
    (root / "mri").mkdir(parents=True)
    (root / "surf").mkdir()
    ijk = np.indices((_N, _N, _N)).reshape(3, -1).T
    vol = np.where(np.linalg.norm(ijk - _BALL_VOX, axis=1) < 20, 100.0, 0.0)
    img = nib.MGHImage(vol.reshape(_N, _N, _N).astype(np.float32), _lia_affine())
    assert np.allclose(img.header["Pxyz_c"], _C_RAS)
    nib.save(img, str(root / "mri" / "norm.mgz"))
    center_tkr = nib.affines.apply_affine(img.header.get_vox2ras_tkr(), _BALL_VOX)
    for name, radius in (("white", 5.0), ("pial", 8.0)):
        for hemi, dx in (("lh", -_HEMI_DX), ("rh", _HEMI_DX)):
            v, f = _sphere(radius, center=center_tkr + (dx, 0.0, 0.0))
            nib.freesurfer.write_geometry(str(root / "surf" / f"{hemi}.{name}"), v, f)
    return img


def test_surfaces_land_on_the_brain_in_canonical_voxels(tmp_path):
    """tkr RAS surfaces, mapped to the displayed (canonical RAS) voxels, are centred on the
    ball in every slicing direction."""
    img = _fake_subject(tmp_path / "sub-01")
    canon = nib.as_closest_canonical(img)
    tkr_to_vox = _tkr_to_canonical_vox(img, canon)
    # Ball centre in canonical voxels, via scanner RAS (independent of the tkr matrix).
    center = nib.affines.apply_affine(
        np.linalg.inv(canon.affine), nib.affines.apply_affine(img.affine, _BALL_VOX)
    )
    surfs = [
        nib.freesurfer.read_geometry(str(tmp_path / "sub-01" / "surf" / f"{h}.white"))
        for h in ("lh", "rh")
    ]
    for axis, in_plane in enumerate(((1, 2), (0, 2), (0, 1))):
        segs = np.concatenate(
            [
                _mesh_plane_segments(
                    nib.affines.apply_affine(tkr_to_vox, v),
                    f,
                    axis,
                    round(center[axis]),
                )
                for v, f in surfs
            ]
        )
        assert len(segs) > 20, (
            f"axis {axis}: the plane through the ball misses the surfaces"
        )
        # lh/rh are offset symmetrically in x, so their pooled outline centres on the ball.
        assert np.allclose(
            segs.reshape(-1, 2).mean(0), center[list(in_plane)], atol=1.0
        ), (
            axis,
            segs.reshape(-1, 2).mean(0),
            center[list(in_plane)],
        )


def test_figure_is_written(tmp_path):
    subj = tmp_path / "sub-01"
    _fake_subject(subj)
    out = tmp_path / "figures" / "sub-01_desc-surfReconTissueSeg_T1w.png"
    result = create_surf_recon_tissue_seg_qc(subj, out, num_slices=3)
    assert result == {"anat_surf_recon_tissue_seg_overlay": str(out)}
    assert out.stat().st_size > 0


def test_rows_are_axial_sagittal_coronal(tmp_path, monkeypatch):
    """Same row order as the other 3-row QC figures (create_overlay_grid_3xN)."""
    from matplotlib.figure import Figure

    saved = {}
    monkeypatch.setattr(Figure, "savefig", lambda fig, *a, **k: saved.setdefault("fig", fig))
    subj = tmp_path / "sub-01"
    _fake_subject(subj)
    create_surf_recon_tissue_seg_qc(subj, tmp_path / "out.png", num_slices=2)
    axes = saved["fig"].axes
    first_col = [axes[r * 2] for r in range(3)]
    labels = [ax.texts[-1].get_text()[0] for ax in first_col]
    assert labels == ["Z", "X", "Y"]


def test_panels_share_one_mm_scale(tmp_path, monkeypatch):
    """A mm of brain is the same size on screen in every row (axial was drawn smaller)."""
    from matplotlib.figure import Figure

    saved = {}
    monkeypatch.setattr(Figure, "savefig", lambda fig, *a, **k: saved.setdefault("fig", fig))
    subj = tmp_path / "sub-01"
    _fake_subject(subj)
    create_surf_recon_tissue_seg_qc(subj, tmp_path / "out.png", num_slices=2)
    fig = saved["fig"]
    fig.canvas.draw()
    scales = []
    for ax in fig.axes[::2]:  # first column, one per row
        bbox = ax.get_window_extent()
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        aspect = ax.get_aspect()  # vertical mm per horizontal mm of one voxel step
        # Pixels per horizontal voxel; the displayed box is the smaller fit of width/height.
        scales.append(min(bbox.width / (x1 - x0), bbox.height / ((y1 - y0) * aspect)))
    assert max(scales) / min(scales) < 1.03, scales


def test_missing_surface_returns_empty(tmp_path):
    subj = tmp_path / "sub-01"
    _fake_subject(subj)
    (subj / "surf" / "lh.pial").unlink()
    assert create_surf_recon_tissue_seg_qc(subj, tmp_path / "out.png") == {}
