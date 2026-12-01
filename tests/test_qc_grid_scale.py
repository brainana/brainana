"""Volume QC grids: every row of a multi-row figure is drawn at one mm scale."""

import matplotlib

matplotlib.use("Agg")

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from nhp_mri_prep.quality_control.mri_plotting import (  # noqa: E402
    create_grid_mri_image,
    create_overlay_grid_3xN,
)


def _px_per_mm(fig, vox_mm_h, vox_mm_v):
    """Pixels per mm of the image drawn in each axes (first column of each row)."""
    fig.canvas.draw()
    ncols = len(fig.axes) // 3
    out = []
    for ax, (dh, dv) in zip(fig.axes[::ncols], zip(vox_mm_h, vox_mm_v)):
        im = ax.get_images()[0]
        rows, cols = im.get_array().shape
        bbox = ax.get_window_extent()
        # imshow with aspect keeps the image's mm aspect; it fills the tighter dimension.
        out.append(min(bbox.width / (cols * dh), bbox.height / (rows * dv)))
    return out


@pytest.mark.parametrize("path_input", [False, True])
def test_rows_share_one_mm_scale(tmp_path, path_input):
    # Non-cubic, anisotropic volume: 60 x 90 x 40 voxels of 1 x 0.8 x 1.5 mm (RAS).
    shape, zooms = (60, 90, 40), (1.0, 0.8, 1.5)
    data = np.random.default_rng(0).random(shape).astype(np.float32)
    underlay = data
    if path_input:
        img = nib.Nifti1Image(data, np.diag([*zooms, 1.0]))
        underlay = tmp_path / "t1w.nii.gz"
        nib.save(img, underlay)
    fig = create_overlay_grid_3xN(underlay, None, num_cols=4, show_title=False)
    if path_input:
        # Rows axial, sagittal, coronal, RAS: axial shows A-P (y) high x L-R (x) wide, etc.
        h = [zooms[0], zooms[1], zooms[0]]
        v = [zooms[1], zooms[2], zooms[2]]
    else:
        h = v = [1.0, 1.0, 1.0]  # arrays carry no voxel size: treated as 1 mm
    scales = _px_per_mm(fig, h, v)
    assert max(scales) / min(scales) < 1.05, scales


def test_single_row_keeps_its_size():
    data = np.random.default_rng(0).random((60, 90, 40)).astype(np.float32)
    fig = create_grid_mri_image(data, num_cols=5, perspectives=["axial"], figsize_per_col=(3, 3))
    assert tuple(fig.get_size_inches()) == (15, 3)
