"""A subject with no T1w is processed from its T2w (anat.primary_modality: auto).

Covers the Python side of the T2w-primary chain: which file name is which contrast,
which CNN/template/skull-strip model each contrast gets, and the space labels its
outputs carry. Discovery (anat_role) is in test_bids_discovery_filters.py.
"""

from pathlib import Path

import pytest

from nhp_mri_prep.utils.nextflow import detect_modality


# --------------------------------------------------------------------------- #
# detect_modality: the BIDS suffix decides, not any T1w/T2w substring
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "name,expected",
    [
        ("sub-01_ses-a_T1w.nii.gz", "T1w"),
        ("sub-01_ses-a_T2w.nii.gz", "T2w"),
        ("sub-01_ses-a_acq-T2w_T1w.nii.gz", "T1w"),
        ("sub-01_ses-a_acq-T1w_T2w.nii.gz", "T2w"),
        ("sub-01_space-T1w_desc-preproc_T2w.nii.gz", "T2w"),
        ("sub-01_desc-biascorrect_T2w_brain.nii.gz", "T2w"),
        ("sub-01_space-T2w_desc-preproc_T2w_brain.nii.gz", "T2w"),
        # derived name: neither token is the suffix -> default
        ("sub-01_space-T1w_desc-preproc_T1wT2wCombined.nii.gz", "T1w"),
        ("sub-01_bold.nii.gz", "T1w"),
    ],
)
def test_detect_modality(name, expected):
    assert detect_modality(name) == expected


# --------------------------------------------------------------------------- #
# Templates by contrast
# --------------------------------------------------------------------------- #
def test_resolve_template_t2w_for_nmt2sym():
    from nhp_mri_prep.utils.templates import resolve_template

    t1w = Path(resolve_template("NMT2Sym:res-05"))
    t2w = Path(resolve_template("NMT2Sym:res-05", contrast="T2w"))
    assert t1w.name == "tpl-NMT2Sym_res-05_T1w_brain.nii.gz"
    assert t2w.name == "tpl-NMT2Sym_res-05_T2w_brain.nii.gz"
    assert t2w.is_file()


def test_t2w_brain_template_matches_the_t1w_grid():
    import nibabel as nib
    import numpy as np

    from nhp_mri_prep.utils.templates import resolve_template

    t1w = nib.load(resolve_template("NMT2Sym:res-05"))
    t2w = nib.load(resolve_template("NMT2Sym:res-05", contrast="T2w"))
    assert t1w.shape == t2w.shape
    assert np.allclose(t1w.affine, t2w.affine)


T2W_SPECS = ["NMT2Sym:res-05", "NMT2Sym:res-1", "NMT2Sym:res-025", "MEBRAINS:res-04", "MEBRAINS:res-05"]


@pytest.mark.parametrize("spec", T2W_SPECS)
def test_t2w_template_ships_for_nmt2sym_and_mebrains(spec):
    """Each has a T2w on the T1w grid, with a provenance sidecar."""
    import json

    import nibabel as nib
    import numpy as np

    from nhp_mri_prep.utils.templates import resolve_template

    t1w = nib.load(resolve_template(spec))
    t2w_path = Path(resolve_template(spec, contrast="T2w"))
    t2w = nib.load(t2w_path)
    assert t1w.shape == t2w.shape and np.allclose(t1w.affine, t2w.affine, atol=1e-4)
    sidecar = json.loads(t2w_path.with_name(t2w_path.name.replace(".nii.gz", ".json")).read_text())
    assert sidecar["Description"]
    if spec.startswith("NMT2Sym"):
        assert "Synthetic" in sidecar["Description"]


@pytest.mark.parametrize("spec", ["D99:res-05", "Yerkes19:res-05", "112RMSL:res-05", "NMT2Asym:res-05"])
def test_resolve_template_t2w_missing_is_an_error(spec):
    from nhp_mri_prep.utils.templates import resolve_template

    with pytest.raises(ValueError, match="No T2w template"):
        resolve_template(spec, contrast="T2w")


def test_t2w_only_subject_with_custom_template_is_refused(tmp_path):
    from nhp_mri_prep.steps.bids_discovery import _assign_anat_roles

    tpl = tmp_path / "my_template.nii.gz"
    tpl.write_bytes(b"")
    jobs = [{"subject_id": "01", "suffix": "T2w"}]
    config = {"anat": {"primary_modality": "auto"}, "template": {"output_space": str(tpl)}}
    with pytest.raises(ValueError, match="custom file"):
        _assign_anat_roles(jobs, config)


def test_t2w_only_subject_on_mebrains_is_accepted():
    from nhp_mri_prep.steps.bids_discovery import _assign_anat_roles

    jobs = [{"subject_id": "01", "suffix": "T2w"}]
    _assign_anat_roles(jobs, {"anat": {"primary_modality": "auto"}, "template": {"output_space": "MEBRAINS:res-05"}})
    assert jobs[0]["anat_role"] == "primary"


def test_resolve_template_custom_file_is_used_for_any_contrast(tmp_path):
    from nhp_mri_prep.utils.templates import resolve_template

    tpl = tmp_path / "my_tpl.nii.gz"
    tpl.write_bytes(b"")
    assert resolve_template(str(tpl), contrast="T2w") == str(tpl.resolve())


def test_segmentation_prior_registers_the_template_of_the_contrast(monkeypatch, tmp_path):
    import logging

    import nhp_mri_prep.operations.registration as reg
    from nhp_mri_prep.operations.segmentation_prior import register_template_prior

    seen = []

    class _Stop(Exception):
        pass

    def fake_register(**kw):
        seen.append(Path(kw["movingf"]).name)
        raise _Stop

    monkeypatch.setattr(reg, "ants_register", fake_register)
    for contrast in ("T1w", "T2w"):
        with pytest.raises(_Stop):
            register_template_prior(
                tmp_path / "img.nii.gz", tmp_path / contrast, "ARM2", {},
                logging.getLogger("t"), contrast=contrast,
            )
    assert seen == [
        "tpl-NMT2Sym_res-05_T1w.nii.gz",
        "tpl-NMT2Sym_res-05_T2w.nii.gz",
    ]
    # contrast is the image's (T1w/T2w), never a model name; anything else is an error,
    # not a silent T1w template.
    with pytest.raises(ValueError, match="Unknown template contrast 'T2wExvivo'"):
        register_template_prior(
            tmp_path / "img.nii.gz", tmp_path / "x", "ARM2", {},
            logging.getLogger("t"), contrast="T2wExvivo",
        )


# --------------------------------------------------------------------------- #
# Segmentation CNN by contrast
# --------------------------------------------------------------------------- #
def _nifti(path):
    import nibabel as nib
    import numpy as np

    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), np.eye(4)), str(path))
    return path


def test_seg_models_registry():
    seg = pytest.importorskip("fastsurfer_nn.inference.segmentation")
    assert seg.SEG_MODELS == {
        "T1w": "T1w_seg-ARM2_planexxx.pkl",
        "T2w": "T2w_seg-ARM2_planexxx.pkl",
        "T2wExvivo": "T2wExvivo_seg-ARM2_planexxx.pkl",
    }


@pytest.mark.parametrize(
    "contrast,model,expected",
    [
        ("T2w", None, "T2w"),
        ("T2w", "auto", "T2w"),
        ("T2w", "T2wExvivo", "T2wExvivo"),
    ],
)
def test_missing_checkpoint_is_an_error_not_a_fallback(
    monkeypatch, tmp_path, contrast, model, expected
):
    seg = pytest.importorskip("fastsurfer_nn.inference.segmentation")
    # Only the T1w model is present: a T2w request must not silently use it.
    (tmp_path / "T1w_seg-ARM2_axial.pkl").write_bytes(b"")
    monkeypatch.setattr(seg, "PRETRAINED_MODEL_DIR", tmp_path)
    image = _nifti(tmp_path / "img.nii.gz")
    with pytest.raises(FileNotFoundError, match=f"the {expected} segmentation model"):
        seg.run_segmentation(
            input_image=str(image), modal="anat", output_dir=str(tmp_path / "out"),
            contrast=contrast, model=model,
        )


def test_unknown_model_is_an_error(tmp_path):
    seg = pytest.importorskip("fastsurfer_nn.inference.segmentation")
    image = _nifti(tmp_path / "img.nii.gz")
    with pytest.raises(ValueError, match="No segmentation model for 'PD'"):
        seg.run_segmentation(
            input_image=str(image), modal="anat", output_dir=str(tmp_path / "out"),
            contrast="PD",
        )


# --------------------------------------------------------------------------- #
# Conform-step skull strip model by contrast
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "modal,contrast,model",
    [
        ("anat", "T1w", "T1w_brainmask.pth"),
        ("anat", "T2w", "T2w_brainmask.pth"),
        ("func", "T2w", "EPI_brainmask.pth"),
    ],
)
def test_skullstrip_model_by_contrast(monkeypatch, tmp_path, modal, contrast, model):
    pred = pytest.importorskip("nhp_skullstrip_nn.inference.prediction")
    loaded = []

    class _Stop(Exception):
        pass

    def fake_load(model_path, **kw):
        loaded.append(Path(model_path).name)
        raise _Stop

    monkeypatch.setattr(pred.ModelLoader, "load_model_from_file", staticmethod(fake_load))
    image = _nifti(tmp_path / "img.nii.gz")
    with pytest.raises(RuntimeError):
        pred.skullstripping(
            input_image=image, modal=modal, output_path=tmp_path / "mask.nii.gz",
            contrast=contrast,
        )
    assert loaded == [model]


# --------------------------------------------------------------------------- #
# Output space labels
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "bids_name,expected",
    [
        ("sub-01_ses-a_space-scanner_T1w.nii.gz", "T1w"),
        ("sub-01_ses-a_space-scanner_T2w.nii.gz", "T2w"),
        ("sub-01_space-base_T1w.nii.gz", "base"),
    ],
)
def test_backprojection_space_label(bids_name, expected):
    from nhp_mri_prep.steps.anatomical import _backprojection_space_label

    assert _backprojection_space_label(bids_name) == expected


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "config",
    [
        {"anat": {"primary_modality": "t2w"}},
        {"anat": {"skullstripping_segmentation": {"fastSurferCNN": {"model": "PD"}}}},
    ],
)
def test_config_rejects_bad_values(config):
    from nhp_mri_prep.config.config_validation import validate_config

    with pytest.raises(ValueError):
        validate_config(config)


@pytest.mark.parametrize("model", ["auto", "T1w", "T2w", "T2wExvivo"])
def test_config_accepts_every_model(model):
    from nhp_mri_prep.config.config_validation import validate_config

    validate_config({"anat": {"skullstripping_segmentation": {"fastSurferCNN": {"model": model}}}})


def test_config_validation_models_mirror_the_registry():
    seg = pytest.importorskip("fastsurfer_nn.inference.segmentation")
    from nhp_mri_prep.config.config_validation import VALID_SEG_MODELS

    assert set(VALID_SEG_MODELS) == {"auto", *seg.SEG_MODELS}


# --------------------------------------------------------------------------- #
# QC report methods text
# --------------------------------------------------------------------------- #
def _methods(counts, config, **context):
    from nhp_mri_prep.quality_control.reports import HtmlGenerator

    return HtmlGenerator.create_methods_section(
        {
            "metadata": {"version": "x"},
            "configuration": config,
            "dataset_context": {"subject_file_counts": counts, **context},
        }
    )


def test_report_says_a_t2w_only_subject_was_processed_from_its_t2w():
    html = _methods({"t1w": 0, "t2w": 1}, {"anat": {}})
    assert "No T1w was available for this subject" in html
    assert "T2w images were preprocessed as follows" in html
    # One anatomical paragraph: no T1w heading, no surface sentence, no T1w coregistration.
    assert "T1w preprocessing" not in html
    assert "T2w preprocessing" not in html
    assert "surface" not in html.lower()
    assert "coregistered to the T1w space" not in html
    assert "template&#x27;s T2w image" in html


def test_report_t2w_primary_comes_from_anat_role_not_counts():
    # Counts say "T1w present", but discovery made the T2w primary (anat_role).
    html = _methods({"t1w": 1, "t2w": 1}, {"anat": {}}, t2w_primary=True)
    assert "T2w images were preprocessed as follows" in html
    assert "surface" not in html.lower()
    # And the reverse: counts look T2w-only but discovery kept the T2w secondary.
    html = _methods({"t1w": 0, "t2w": 1}, {"anat": {}}, t2w_primary=False)
    assert "No T1w was available" not in html
    assert "coregistered to the T1w space" in html


def test_subject_t2w_is_primary_reads_anat_role():
    from nhp_mri_prep.quality_control.reports import _subject_t2w_is_primary

    jobs = [
        {"subject_id": "01", "suffix": "T2w", "anat_role": "primary"},
        {"subject_id": "02", "suffix": "T1w", "anat_role": "primary"},
        {"subject_id": "02", "suffix": "T2w", "anat_role": "secondary"},
        {"subject_id": "03", "suffix": "T1w"},
    ]
    assert _subject_t2w_is_primary(jobs, "01") is True
    assert _subject_t2w_is_primary(jobs, "02") is False
    assert _subject_t2w_is_primary(jobs, "03") is None  # older jobs JSON: fall back


def test_report_keeps_the_secondary_t2w_text_when_there_is_a_t1w():
    html = _methods({"t1w": 1, "t2w": 1}, {"anat": {}})
    assert "No T1w was available" not in html
    assert "coregistered to the T1w space" in html


@pytest.mark.parametrize(
    "contrast,model,expected",
    [
        # auto / unset -> the image's contrast
        ("T1w", None, "T1w"),
        ("T1w", "auto", "T1w"),
        ("T2w", None, "T2w"),
        ("T2w", "auto", "T2w"),
        # an explicit model applies to images of its contrast ...
        ("T1w", "T1w", "T1w"),
        ("T2w", "T2w", "T2w"),
        ("T2w", "T2wExvivo", "T2wExvivo"),
        # ... and an image of the other contrast keeps its own model
        ("T2w", "T1w", "T2w"),
        ("T1w", "T2w", "T1w"),
        ("T1w", "T2wExvivo", "T1w"),
    ],
)
def test_resolve_seg_model_matrix(contrast, model, expected, caplog):
    seg = pytest.importorskip("fastsurfer_nn.inference.segmentation")
    import logging

    with caplog.at_level(logging.INFO, logger=seg.logger.name):
        assert seg.resolve_seg_model(contrast, model) == expected
    mismatch = model not in (None, "auto") and model != expected
    assert ("is for" in caplog.text) == mismatch


@pytest.mark.parametrize("contrast,model", [("T1w", "PD"), ("PD", None), ("PD", "T1w")])
def test_resolve_seg_model_unknown_is_an_error(contrast, model):
    seg = pytest.importorskip("fastsurfer_nn.inference.segmentation")
    with pytest.raises(ValueError, match="No segmentation model for 'PD'"):
        seg.resolve_seg_model(contrast, model)
