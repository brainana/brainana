"""
Standalone anatomical processing step functions.

These functions wrap the existing operations to provide standardized
inputs/outputs for Nextflow integration.
"""

import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Any, NamedTuple, Optional, List, Sequence

import nibabel as nib
import numpy as np

from .types import StepInput, StepOutput
from ..operations.preprocessing import (
    conform_to_template,
    bias_correction,
    apply_segmentation,
    generate_t1wt2wcombined,
)
from ..operations.registration import (
    ants_register,
    ants_apply_transforms,
    flirt_apply_transforms,
)
from ..operations.sitk_rigid_registration import (
    apply_sitk_affine,
    conform_world_mat_path,
)
import SimpleITK as sitk
from ..utils.bids import get_bids_prefix, parse_bids_entities
from ..utils.nextflow import config_value
from ..utils.templates import (
    discover_atlases_in_space,
    get_template_manager,
    space_label_for,
)
from ..utils.mri import (
    normalize_anat_input,
    get_image_shape,
    shape_to_ants_input_type,
)
from fastsurfer_surfrecon.config import AtlasConfig, ReconSurfConfig
from fastsurfer_surfrecon.pipeline import ReconSurfPipeline

logger = logging.getLogger(__name__)


def anat_synthesis(
    anat_files: List[Path], working_dir: Path, config: Dict[str, Any]
) -> StepOutput:
    """
    Synthesize multiple anatomical runs (T1w, T2w, etc.) into a single image.

    This function coregisters and averages multiple anatomical runs from the same
    subject/session to create a single synthesized image for processing.

    Args:
        anat_files: List of anatomical file paths to synthesize (all same modality)
        working_dir: Working directory for intermediate files
        config: Configuration dictionary

    Returns:
        StepOutput with synthesized anatomical file
    """
    if not anat_files:
        return StepOutput(
            output_file=None,
            metadata={
                "step": "anat_synthesis",
                "synthesized": False,
                "num_runs": 0,
                "input_normalization": [],
            },
        )

    # ------------------------------------------------------------------
    # Normalize every input before anything else touches it. This is the single
    # process every anatomical passes through (T1w and T2w, subject- and
    # session-level, synthesis needed or not), so repairing here means no
    # downstream step has to know about malformed anatomical headers.
    # normalize_anat_input covers dimensionality, missing orientation, qform/sform
    # disagreement and container format in one read/write, and reports the header
    # defects that have no safe automatic repair.
    #
    # Basenames are preserved because the synthesis branch below parses BIDS
    # entities out of them. The destination MUST stay under working_dir: the
    # ANAT_SYNTHESIS process declares `path("*.nii.gz")` as its output and
    # publishes on the same pattern, both non-recursive over the task dir root,
    # so a stray file there would become a second channel element and a spurious
    # published derivative.
    norm_dir = Path(working_dir) / "input_normalized"
    normalized_files = []
    normalization_reports = []
    for anat_file in anat_files:
        normalized, report = normalize_anat_input(
            anat_file, norm_dir / Path(anat_file).name, logger=logger
        )
        normalized_files.append(normalized)
        normalization_reports.append({"source": str(anat_file), **report})
    anat_files = normalized_files

    if len(anat_files) <= 1:
        # No synthesis needed
        return StepOutput(
            output_file=anat_files[0],
            metadata={
                "step": "anat_synthesis",
                "synthesized": False,
                "num_runs": len(anat_files),
                "input_normalization": normalization_reports,
            },
        )

    # Determine modality from the first file's BIDS suffix
    from ..utils.bids import parse_bids_entities
    from ..utils.nextflow import detect_modality

    modality = detect_modality(anat_files[0])

    logger.info(f"Step: synthesizing {len(anat_files)} {modality} runs")

    # Import synthesis function and BIDSFile
    from ..operations.synthesis_multiple_anat import synthesize_multiple_anatomical
    from ..utils.bids import BIDSFile

    bids_files = []
    for anat_file in anat_files:
        entities = parse_bids_entities(anat_file.name)
        bids_files.append(
            BIDSFile(
                path=str(anat_file),
                sub=entities.get("sub", "unknown"),
                ses=entities.get("ses"),
                modality="anat",
                suffix=modality,
                entities=entities,
                run=entities.get("run"),
            )
        )

    # Call synthesis function
    # The synthesis function now handles all file management internally using working_dir
    synthesized_file = synthesize_multiple_anatomical(
        anat_files=bids_files, working_dir=working_dir, logger=logger, config=config
    )

    if not synthesized_file:
        raise RuntimeError(f"Anatomical synthesis failed for {len(anat_files)} files")

    return StepOutput(
        output_file=Path(synthesized_file),
        metadata={
            "step": "anat_synthesis",
            "synthesized": True,
            "num_runs": len(anat_files),
            "input_normalization": normalization_reports,
        },
    )


def anat_conform(input: StepInput, template_file: Path) -> StepOutput:
    """
    Conform anatomical image to template space.

    Args:
        input: StepInput with input_file, working_dir, config, metadata
        template_file: Template file for conforming

    Returns:
        StepOutput with conformed file and transform files
    """
    if not input.config.get("anat.conform.enabled", True):
        logger.info("Step: conform skipped (disabled in configuration)")
        return StepOutput(
            output_file=input.input_file, metadata={"step": "conform", "skipped": True}
        )

    # Check if skullstripping is disabled - if so, skip internal skullstripping in conform
    skip_skullstripping = not input.config.get(
        "anat.skullstripping_segmentation.enabled", True
    )

    # Rigid backend: 'flirt' (FSL, default) or 'sitk' (FSL- and AFNI-free). The lite
    # pipeline sets this to 'sitk'. Resolve from either a dotted Config or a plain nested
    # dict (the lite notebook passes a plain dict, where dotted-string .get falls through).
    rigid_method = input.config.get("anat.conform.rigid_method") or input.config.get(
        "anat", {}
    ).get("conform", {}).get("rigid_method", "flirt")

    # Image contrast picks the conform skull-strip model (T1w / T2w)
    from ..utils.nextflow import detect_modality

    contrast = (input.metadata or {}).get("contrast") or detect_modality(input.input_file)

    # Call operation
    result = conform_to_template(
        imagef=str(input.input_file),
        template_file=str(template_file),
        working_dir=str(input.working_dir),
        output_name=input.output_name or "anat_conformed.nii.gz",
        logger=logger,
        modal="anat",
        skip_skullstripping=skip_skullstripping,
        config=input.config,
        rigid_method=rigid_method,
        # Anatomical only: also emit the conform on a grid large enough to keep every
        # scanner-space voxel (recording chamber, head-post, neck). Leaf output.
        emit_full_fov=True,
        contrast=contrast,
    )

    output_file = (
        Path(result["imagef_conformed"])
        if result.get("imagef_conformed")
        else input.input_file
    )
    additional_files = {}

    if result.get("forward_xfm"):
        additional_files["forward_transform"] = Path(result["forward_xfm"])
    if result.get("inverse_xfm"):
        additional_files["inverse_transform"] = Path(result["inverse_xfm"])
    if result.get("template_f"):
        additional_files["template_resampled"] = Path(
            result["template_f"]
        )  # template_f is already the resampled template
    if result.get("imagef_conformed_full_fov"):
        additional_files["conformed_full_fov"] = Path(
            result["imagef_conformed_full_fov"]
        )
    if result.get("template_f_full_fov"):
        additional_files["template_resampled_full_fov"] = Path(
            result["template_f_full_fov"]
        )
    if result.get("fov_box"):
        additional_files["fov_box"] = Path(result["fov_box"])

    return StepOutput(
        output_file=output_file,
        metadata={
            "step": "conform",
            "modality": "anat",
            "template_file": str(template_file),
            "rigid_method": rigid_method,
            # Real backend that produced the transform (for the xfm sidecar GeneratedBy).
            "engine": result.get("engine", rigid_method),
            # Padding that turned the target FOV into the uncropped one (QC + sidecar).
            "full_fov_pad": result.get("full_fov_pad"),
        },
        additional_files=additional_files,
    )


def anat_bias_correction(
    input: StepInput, brain_mask: Optional[Path] = None
) -> StepOutput:
    """
    Perform bias field correction on anatomical image.

    Args:
        input: StepInput with input_file, working_dir, config, metadata
        brain_mask: Optional brain mask file (if provided and not dummy, will be used for bias correction)

    Returns:
        StepOutput with bias-corrected file and optionally brain-only file
    """
    if not input.config.get("anat.bias_correction.enabled", True):
        logger.info("Step: bias correction skipped (disabled in configuration)")
        return StepOutput(
            output_file=input.input_file,
            metadata={"step": "bias_correction", "skipped": True},
        )

    # Use mask if provided (mask is already validated as real in workflow)
    mask_path = brain_mask if brain_mask else None
    if mask_path:
        logger.info(f"Step: using brain mask for bias correction - {brain_mask.name}")

    # Call operation
    result = bias_correction(
        imagef=str(input.input_file),
        working_dir=str(input.working_dir),
        modal="anat",
        output_name=input.output_name or "anat_bias_corrected.nii.gz",
        config=input.config,
        logger=logger,
        maskf=str(mask_path) if mask_path else None,
    )

    output_file = Path(result["imagef_bias_corrected"])
    additional_files = {}

    # Add brain-only file if generated
    if result.get("imagef_brain"):
        additional_files["brain"] = Path(result["imagef_brain"])

    return StepOutput(
        output_file=output_file,
        metadata={
            "step": "bias_correction",
            "modality": "anat",
            "algorithm": input.config.get("anat", {})
            .get("bias_correction", {})
            .get("algorithm", "N4BiasFieldCorrection"),
            "mask_used": str(mask_path) if mask_path else None,
        },
        additional_files=additional_files,
    )


def anat_skullstripping(input: StepInput) -> StepOutput:
    """
    Perform skull stripping on anatomical image using fastsurfer_nn.

    Args:
        input: StepInput with input_file, working_dir, config, metadata

    Returns:
        StepOutput with skull-stripped file, brain mask, segmentation,
        atlas LUT (ColorLUT TSV, same base as segmentation), and optional hemimask
    """
    if not input.config.get("anat.skullstripping_segmentation.enabled", True):
        logger.info("Step: skull stripping skipped (disabled in configuration)")
        return StepOutput(
            output_file=input.input_file,
            metadata={"step": "skullstripping", "skipped": True},
        )

    # Image contrast picks the CNN model (T1w / T2w): from the caller, else the file name
    from ..utils.nextflow import detect_modality

    contrast = (input.metadata or {}).get("contrast") or detect_modality(input.input_file)

    # Call operation
    result = apply_segmentation(
        imagef=str(input.input_file),
        modal="anat",
        working_dir=str(input.working_dir),
        output_name=input.output_name or "anat_brain.nii.gz",
        config=input.config,
        logger=logger,
        contrast=contrast,
    )

    output_file = Path(result["imagef_skullstripped"])
    additional_files = {}

    if result.get("brain_mask"):
        additional_files["brain_mask"] = Path(result["brain_mask"])
    if result.get("segmentation"):
        additional_files["segmentation"] = Path(result["segmentation"])
    if result.get("hemimask"):
        additional_files["hemimask"] = Path(result["hemimask"])
    if result.get("input_cropped"):
        additional_files["input_cropped"] = Path(result["input_cropped"])
    if result.get("atlas_lut"):
        additional_files["atlas_lut"] = Path(result["atlas_lut"])

    return StepOutput(
        output_file=output_file,
        metadata={
            "step": "skullstripping",
            "modality": "anat",
            "method": "fastSurferCNN",
            "atlas_name": result.get("atlas_name"),
            "segmentation_qc": result.get("segmentation_qc") or {},
        },
        additional_files=additional_files,
    )


def anat_registration(
    input: StepInput, template_file: Path, template_name: str
) -> StepOutput:
    """
    Register anatomical image to template space.

    Args:
        input: StepInput with input_file, working_dir, config, metadata
        template_file: Template file for registration
        template_name: Template name (e.g., "NMT2Sym")

    Returns:
        StepOutput with registered file and transform files
    """
    if not input.config.get("registration.enabled", True):
        logger.info("Step: registration skipped (disabled in configuration)")
        return StepOutput(
            output_file=input.input_file,
            metadata={"step": "registration", "skipped": True},
        )

    # Get registration behavior from config
    reg_config = input.config.get("registration", {})
    xfm_type = reg_config.get("anat2template_xfm_type", "syn")
    enable_fireants = reg_config.get("enable_fireants", True)
    fireants_allow_cpu = reg_config.get("fireants_allow_cpu", True)

    logger.info(
        f"Step: registering anatomical image to template {template_name} "
        f"(xfm_type={xfm_type})"
    )

    # Call operation
    result = ants_register(
        movingf=str(input.input_file),
        fixedf=str(template_file),
        working_dir=str(input.working_dir),
        output_prefix="anat2template",
        config=input.config,
        logger=logger,
        xfm_type=xfm_type,
        enable_fireants=enable_fireants,
        fireants_allow_cpu=fireants_allow_cpu,
    )

    output_file = Path(result["imagef_registered"])
    additional_files = {}

    if result.get("forward_transform"):
        additional_files["forward_transform"] = Path(result["forward_transform"])
    if result.get("inverse_transform"):
        additional_files["inverse_transform"] = Path(result["inverse_transform"])

    return StepOutput(
        output_file=output_file,
        metadata={
            "step": "registration",
            "modality": "anat",
            "target": template_name,
            "xfm_type": xfm_type,
            "fireants_requested": enable_fireants,
            # Real backend used (fireants/ants/antspyx) after any runtime fallback.
            "engine": result.get("engine"),
        },
        additional_files=additional_files,
    )


def copy_atlas_sidecars(
    atlas_name: str,
    dest_dir: Path,
    source_dir: Optional[Path] = None,
) -> List[Path]:
    """Copy an atlas's associated sidecar files into dest_dir alongside its image.

    Copies the template-zoo files that share the ``atlas-{name}`` prefix — the label
    lookup table ``atlas-{name}.tsv`` and any docs ``atlas-{name}.md`` — verbatim, and
    the family bibliography ``references.bib`` renamed to ``atlas-{name}.bib``. These
    sidecars are space- and subject-independent, so the same set is copied into every
    output space (T1w / scanner / fsnative). Image and provenance files (``.nii.gz``,
    ``.json``) are skipped, and existing destination files are left untouched.

    Args:
        atlas_name: Atlas label, e.g. ``ARM2`` (the ``{name}`` in ``atlas-{name}``).
        dest_dir: Directory to copy sidecars into (the step's ``atlas/`` work dir).
        source_dir: Template-zoo family directory (parent of the atlas ``.nii.gz``).
            When None, it is located by globbing the atlas zoo for
            ``atlas-{name}_space-*.nii.gz`` — the same zoo atlas discovery uses.

    Returns:
        List of newly created destination paths (empty when nothing was copied).
    """
    if source_dir is None:
        atlas_root = get_template_manager().template_dir / "atlas"
        matches = sorted(atlas_root.glob(f"**/atlas-{atlas_name}_space-*.nii.gz"))
        if not matches:
            logger.debug(
                f"System: no template-zoo source for atlas {atlas_name}; no sidecars copied"
            )
            return []
        source_dir = matches[0].parent

    dest_dir.mkdir(parents=True, exist_ok=True)
    copied: List[Path] = []

    # Prefix-shared sidecars (atlas-{name}.tsv / .md), copied verbatim. The '.' after the
    # name excludes the label images, whose next character is '_' (atlas-{name}_space-...).
    for sidecar in sorted(source_dir.glob(f"atlas-{atlas_name}.*")):
        if sidecar.name.endswith(".nii.gz") or sidecar.suffix == ".json":
            continue
        dest = dest_dir / sidecar.name
        if dest.exists():
            continue
        shutil.copy2(sidecar, dest)
        copied.append(dest)

    # Family bibliography, renamed to carry the atlas- prefix so it travels with the atlas.
    bib = source_dir / "references.bib"
    if bib.is_file():
        dest = dest_dir / f"atlas-{atlas_name}.bib"
        if not dest.exists():
            shutil.copy2(bib, dest)
            copied.append(dest)

    return copied


# No '.' in the value class: a space label is alphanumeric, and admitting a dot
# lets the token swallow the '.nii.gz' it is followed by. Same class as
# utils.bids._BIDS_SPACE_RE.
_FRAME_TOKEN = re.compile(r"_space-[A-Za-z0-9-]+")


def _rename_to_scanner_space(in_name: str) -> str:
    """Point an atlas filename at scanner space, keeping the frame token in place.

    ``atlas-ARM1_space-T1w_sub-01.nii.gz`` -> ``atlas-ARM1_space-scanner_sub-01.nii.gz``.

    Position matters: atlas names lead with ``atlas-`` and carry ``sub-`` last (a
    declared deviation -- every atlas consumer, brainana-viewer included, matches on
    ``atlas-<name>_space-*``). ``replace_bids_space`` cannot be used here: it
    re-inserts at a BIDS anchor, and an atlas name has neither a ``_desc-`` nor a
    trailing modality suffix, so it appends -- moving ``space-`` to the end and
    breaking discovery.

    Every existing frame token is dropped and one is put back where the first one
    was, so a name that somehow carried two loses the extra rather than keeping both.
    """
    match = _FRAME_TOKEN.search(in_name)
    if not match:
        stem = in_name[: -len(".nii.gz")] if in_name.endswith(".nii.gz") else in_name
        return f"{stem}_space-scanner.nii.gz"
    head = in_name[: match.start()]
    tail = _FRAME_TOKEN.sub("", in_name[match.start() :])
    return f"{head}_space-scanner{tail}"


def _backprojection_space_label(bids_name: str) -> str:
    """The ``space`` label an atlas backprojected from template space gets.

    Atlas output names carry exactly one ``space`` entity, and ``get_bids_prefix``
    drops ``space`` from the stem -- so the frame has to be recovered here. A
    session's atlases land on its own conformed anatomical grid, hence ``space-T1w``
    (``space-T2w`` for a T2w-only subject, whose anatomical is its T2w). The
    longitudinal base arrives as ``sub-X_space-base_T1w`` and its atlases are on
    the base's grid, which is not any session's; stamping ``space-T1w`` on them
    would name two different grids identically.

    The fsnative projection needs no equivalent: ``space-fsnative`` is the frame's
    own name whichever subject directory produced it, the base's and a session's
    are separated by publish directory (``sub-X/anat/`` vs ``sub-X/ses-Y/anat/``),
    and the label has to keep matching the ``atlas_space-fsnative/`` directory it
    lands in, which is what brainana-viewer resolves against.
    """
    from ..utils.nextflow import detect_modality

    source_space = parse_bids_entities(Path(str(bids_name)).name).get("space")
    return "base" if source_space == "base" else detect_modality(Path(str(bids_name)).name)


def anat_backproject_atlases(
    inverse_xfm: Path,
    t1w_reference: Path,
    bids_name: Path,
    working_dir: Path,
    config: Dict[str, Any],
) -> StepOutput:
    """
    Backproject atlases from template space to T1w space using inverse transform.

    Discovers atlases in the template space (from config output_space), applies
    the inverse T1w->template transform to each, and writes outputs to
    working_dir/atlas/ with naming:
    atlas-{atlas_name}_space-{frame}_{ses_prefix}.nii.gz.
    ses_prefix is sub (+ ses when present), derived from bids_name via
    get_bids_prefix (space/desc/modality entities are stripped). {frame} is T1w
    for a session's own grid, or the frame bids_name declares -- the longitudinal
    base arrives as space-base, and its atlases are in base space, not in any
    session's T1w grid.

    Args:
        inverse_xfm: Inverse transform (template -> T1w)
        t1w_reference: T1w image defining output grid (anat_after_bias)
        bids_name: BIDS filename of T1w output (e.g. sub-X_ses-Y_run-Z_desc-preproc_T1w.nii.gz)
        working_dir: Working directory; atlas outputs go to working_dir/atlas/
        config: Configuration dict (uses template.output_space)

    Returns:
        StepOutput with output_file=atlas_dir, additional_files={atlas_name: path}
    """
    effective_output_space = config.get("template", {}).get(
        "output_space", "NMT2Sym:res-05"
    )
    # A custom template file path resolves to the literal 'template' space, which has no
    # bundled atlases (discover_atlases_in_space returns [] below and the step no-ops).
    space_name = space_label_for(effective_output_space)
    parts = effective_output_space.split(":")
    template_res = parts[1] if len(parts) > 1 else None

    atlases = discover_atlases_in_space(
        space_name=space_name,
        template_res=template_res,
    )
    if not atlases:
        logger.info(
            f"Step: no atlases found in space {space_name}, skipping backproject"
        )
        atlas_dir = working_dir / "atlas"
        atlas_dir.mkdir(parents=True, exist_ok=True)
        return StepOutput(
            output_file=atlas_dir,
            metadata={
                "step": "backproject_atlases",
                "atlases_found": 0,
                "space": space_name,
            },
            additional_files={},
        )

    output_stem = get_bids_prefix(bids_name)
    volume_space = _backprojection_space_label(bids_name)

    atlas_dir = working_dir / "atlas"
    atlas_dir.mkdir(parents=True, exist_ok=True)

    additional_files: Dict[str, Path] = {}
    sidecars: List[Path] = []
    for atlas_name, atlas_path in atlases:
        output_name = f"atlas-{atlas_name}_space-{volume_space}_{output_stem}.nii.gz"
        shape = get_image_shape(str(atlas_path), logger=logger)
        moving_type = shape_to_ants_input_type(shape)

        result = ants_apply_transforms(
            movingf=str(atlas_path),
            moving_type=moving_type,
            interpolation="NearestNeighbor",
            outputf_name=output_name,
            fixedf=str(t1w_reference),
            working_dir=str(atlas_dir),
            transformf=[str(inverse_xfm)],
            logger=logger,
            reff=str(t1w_reference),
            generate_tmean=False,
        )
        out_path = Path(result["imagef_registered"])
        additional_files[atlas_name] = out_path

        # Copy the atlas's associated sidecars (LUT/docs/refs) next to the image so they
        # travel with the backprojected label volume. atlas_path is the template-zoo
        # source, so its parent is the family dir holding the sidecars.
        sidecars.extend(
            copy_atlas_sidecars(atlas_name, atlas_dir, source_dir=atlas_path.parent)
        )

    return StepOutput(
        output_file=atlas_dir,
        metadata={
            "step": "backproject_atlases",
            "atlases_found": len(additional_files),
            "space": space_name,
            "sidecars": [str(p) for p in sidecars],
        },
        additional_files=additional_files,
    )


def anat_reproject_atlases_to_scanner(
    atlas_files: List[Path],
    conform_inverse_xfm: Path,
    scanner_reference: Path,
    working_dir: Path,
    rigid_method: str = "flirt",
) -> StepOutput:
    """
    Reproject T1w-space atlases to scanner space using conform inverse transform.

    Args:
        atlas_files: Paths to already backprojected T1w-space atlas images
        conform_inverse_xfm: Inverse conform transform (T1w -> scanner)
        scanner_reference: Scanner-space reference image defining output grid
        working_dir: Working directory; atlas outputs go to working_dir/atlas/
        rigid_method: Conform backend that produced the transform — 'flirt' (FSL, default)
            applies via ``flirt -applyxfm``; 'sitk' applies the world-space affine via
            SimpleITK (FSL-free), matching ``conform_to_template(rigid_method=...)``.

    Returns:
        StepOutput with output_file=atlas_dir, additional_files={atlas_name: path}
    """
    atlas_dir = working_dir / "atlas"
    atlas_dir.mkdir(parents=True, exist_ok=True)

    # For the sitk backend, the conform inverse is applied by inverting the stored
    # world-space affine (forward maps template->scanner, so scanner->template = inverse).
    sitk_world_mat = (
        conform_world_mat_path(conform_inverse_xfm) if rigid_method == "sitk" else None
    )

    additional_files: Dict[str, Path] = {}
    sidecars: List[Path] = []
    seen_atlas_names: set = set()
    for atlas_path in atlas_files:
        # Input: atlas-{name}_space-T1w_{stem}.nii.gz -> scanner: atlas-{name}_space-scanner_{stem}.nii.gz
        in_name = atlas_path.name
        out_name = _rename_to_scanner_space(in_name)
        if rigid_method == "sitk":
            result = apply_sitk_affine(
                movingf=str(atlas_path),
                outputf_name=out_name,
                reff=str(scanner_reference),
                working_dir=str(atlas_dir),
                world_mat=sitk_world_mat,
                interpolation=sitk.sitkNearestNeighbor,
                invert=True,
            )
        else:
            result = flirt_apply_transforms(
                movingf=str(atlas_path),
                outputf_name=out_name,
                reff=str(scanner_reference),
                working_dir=str(atlas_dir),
                transformf=str(conform_inverse_xfm),
                logger=logger,
                interpolation="nearestneighbour",
                generate_tmean=False,
            )
        out_path = Path(result["imagef_registered"])
        additional_files[out_name] = out_path

        # The sidecars (LUT/docs/refs) are space-independent, so carry the same set into
        # scanner space. Re-discover them from the template zoo by atlas name (this step
        # receives only projected .nii.gz files, not the zoo source). Copy once per atlas.
        atlas_name = _atlas_name_from_filename(in_name)
        if atlas_name not in seen_atlas_names:
            seen_atlas_names.add(atlas_name)
            sidecars.extend(copy_atlas_sidecars(atlas_name, atlas_dir))

    return StepOutput(
        output_file=atlas_dir,
        metadata={
            "step": "reproject_atlases_to_scanner",
            "atlases_found": len(additional_files),
            "sidecars": [str(p) for p in sidecars],
        },
        additional_files=additional_files,
    )


# lh/rh only appear as the FreeSurfer CLI --hemi value; filenames use _hemi-L/_hemi-R.
_SURF_HEMI_MAP = {"L": "lh", "R": "rh"}


def _atlas_name_from_filename(filename: str) -> str:
    """Extract the atlas label from 'atlas-{name}_space-...' -> '{name}'.

    Atlas backprojection writes ``atlas-{name}_space-{frame}_{stem}.nii.gz``; we
    recover ``{name}`` to build the fsnative/surface output names. Any frame label
    works -- the split is on the ``_space-`` token, not on its value.
    """
    stem = filename
    if stem.startswith("atlas-"):
        stem = stem[len("atlas-") :]
    idx = stem.find("_space-")
    if idx != -1:
        return stem[:idx]
    idx = stem.find("_")
    return stem[:idx] if idx != -1 else stem


# Cortical depths sampled per vertex (0 = white, 1 = pial).
_SURF_PROJFRACS = tuple(round(0.1 * i, 1) for i in range(11))
# A hemisphere is filled only if at least this fraction of its cortex is labelled
# after sampling; below it the atlas does not cover that hemisphere (e.g. lh-only
# atlases), and filling would spread a few midline samples over the whole surface.
_SURF_FILL_MIN_COVERAGE = 0.5


def _combine_depth_samples(
    samples: np.ndarray, projfracs: Sequence[float], is_label: bool
) -> np.ndarray:
    """Collapse per-depth surface samples to one value per vertex.

    Only nonzero, finite samples count; for label atlases only positive ids do
    (negative ids mark non-cortical tissue such as white matter or CSF in ARM).
    Label atlases take the most common label across depths, ties going to the depth nearest mid-thickness. Continuous maps
    take the sample nearest mid-thickness (never an average, so values such as
    polar angle are not blended); frame 0 picks the depth and every frame is read
    from that depth, so paired frames (e.g. estimate and statistic) stay paired.

    Args:
        samples: Array of shape (n_vert, n_depth, n_frame).
        projfracs: Depth of each sample, length n_depth.
        is_label: True for a label atlas, False for a continuous map.

    Returns:
        Array of shape (n_vert, n_frame); 0 where no depth had a value.
    """
    order = np.argsort(np.abs(np.asarray(projfracs, dtype=float) - 0.5), kind="stable")
    ordered = samples[:, order, :]
    out = np.zeros((ordered.shape[0], ordered.shape[2]), dtype=samples.dtype)

    if not is_label:
        valid = np.isfinite(ordered[:, :, 0]) & (ordered[:, :, 0] != 0)
        has_value = valid.any(axis=1)
        first = np.argmax(valid, axis=1)
        out[has_value] = ordered[has_value, first[has_value], :]
        return out

    for frame in range(ordered.shape[2]):
        values = ordered[:, :, frame]
        valid = np.isfinite(values) & (values > 0)
        for vertex in np.flatnonzero(valid.any(axis=1)):
            vals = values[vertex, valid[vertex]]
            uniq, counts = np.unique(vals, return_counts=True)
            tied = uniq[counts == counts.max()]
            # vals is ordered by distance to mid-thickness, so the first tied label wins
            out[vertex, frame] = vals[np.isin(vals, tied)][0]
    return out


def _fill_label_holes_in_cortex(
    faces: np.ndarray, labels: np.ndarray, cortex_mask: np.ndarray
) -> np.ndarray:
    """Fill unlabelled cortex vertices from their labelled neighbours.

    Repeats a 1-ring mode filter on label-0 vertices until nothing changes, then
    zeroes everything outside cortex. Labelled vertices are never changed.
    """
    from scipy import sparse
    from fastsurfer_surfrecon.processing.parcellation import (
        get_adjacency_matrix,
        mode_filter,
    )

    n_vertices = len(labels)
    adj = get_adjacency_matrix(faces, n_vertices) + sparse.eye(n_vertices, dtype=bool)
    adj = adj.tocsr()
    filled = labels.copy()
    filled[~cortex_mask] = 0
    n_unknown = int(np.sum((filled == 0) & cortex_mask))
    while n_unknown:
        filled = mode_filter(adj, filled, fill_label=0, no_vote_labels=[0])
        filled[~cortex_mask] = 0
        n_now = int(np.sum((filled == 0) & cortex_mask))
        if n_now == n_unknown:
            break  # what is left has no labelled neighbour path within cortex
        n_unknown = n_now
    return filled


def _project_volume_to_hemi(
    volume: Path,
    out_gii: Path,
    fs_subject_directory: Path,
    hemi: str,
    is_label: bool,
    env: Dict[str, str],
) -> float:
    """Sample a volume onto one hemisphere at several depths and write a .func.gii.

    Each depth is one ``mri_vol2surf --interp nearest`` call; the samples are
    combined by :func:`_combine_depth_samples`, masked to ``label/{hemi}.cortex.label``
    and, for label atlases covering the hemisphere, holes inside cortex are filled
    from neighbouring labels on the white surface.

    Returns the fraction of cortex vertices labelled before filling (NaN when the
    cortex label is missing). Raises FileNotFoundError / CalledProcessError from
    ``mri_vol2surf`` for the caller to handle.
    """
    with tempfile.TemporaryDirectory(prefix="atlas_surf_") as tmp:
        depth_samples = []
        ref_img = None
        for frac in _SURF_PROJFRACS:
            depth_gii = Path(tmp) / f"projfrac-{frac:.1f}.func.gii"
            subprocess.run(
                [
                    "mri_vol2surf",
                    "--mov",
                    str(volume),
                    "--regheader",
                    fs_subject_directory.name,
                    "--hemi",
                    hemi,
                    "--projfrac",
                    str(frac),
                    "--interp",
                    "nearest",
                    "--out_type",
                    "gii",
                    "--o",
                    str(depth_gii),
                ],
                check=True,
                env=env,
                capture_output=True,
                text=True,
            )
            img = nib.load(str(depth_gii))
            depth_samples.append(
                np.stack([np.asarray(da.data).ravel() for da in img.darrays], axis=1)
            )
            if frac == 0.5:
                ref_img = img
        samples = np.stack(depth_samples, axis=1)  # (n_vert, n_depth, n_frame)

    combined = _combine_depth_samples(samples, _SURF_PROJFRACS, is_label)

    coverage = float("nan")
    cortex_label = fs_subject_directory / "label" / f"{hemi}.cortex.label"
    if cortex_label.is_file():
        cortex_mask = np.zeros(combined.shape[0], dtype=bool)
        cortex_mask[nib.freesurfer.read_label(str(cortex_label))] = True
        combined[~cortex_mask] = 0
        coverage = float(np.mean(combined[cortex_mask, 0] != 0))
        if is_label and combined.shape[1] == 1:
            if coverage < _SURF_FILL_MIN_COVERAGE:
                logger.info(
                    f"atlas surf: {out_gii.name} covers {coverage:.0%} of {hemi} cortex; "
                    "not filling holes"
                )
            else:
                faces = nib.freesurfer.read_geometry(
                    str(fs_subject_directory / "surf" / f"{hemi}.white")
                )[1]
                labels = np.rint(combined[:, 0]).astype(np.int64)
                combined[:, 0] = _fill_label_holes_in_cortex(faces, labels, cortex_mask)
    else:
        logger.warning(
            f"atlas surf: {cortex_label} missing; {out_gii.name} not masked or filled"
        )

    for frame, da in enumerate(ref_img.darrays):
        da.data = combined[:, frame].astype(da.data.dtype)
    ref_img.to_filename(str(out_gii))
    return coverage


def anat_project_atlases_to_surface(
    atlas_files: List[Path],
    fs_subject_dir: Path,
    bids_name: Path,
    working_dir: Path,
) -> StepOutput:
    """
    Project T1w-space atlases onto FastSurfer cortical surfaces (nearest-neighbor).

    Two sub-steps per atlas; labels must never be interpolated or smoothed:
      1. Resample the T1w-space label volume onto the FastSurfer conformed grid
         (``mri/T1.mgz``) with ``mri_vol2vol --regheader --interp nearest``. T1w and
         FastSurfer-conformed space share the same scanner-RAS frame, so this is a
         grid-only resample with no transform file.
      2. Sample the FastSurfer-space volume onto the lh/rh surfaces at 11 depths
         (projfrac 0.0-1.0) with ``mri_vol2surf --interp nearest`` and combine them
         per vertex (:func:`_combine_depth_samples`): the most common label for label
         atlases (those with an ``atlas-{name}.tsv``), the value nearest mid-thickness
         for continuous maps. The result is masked to ``label/{hemi}.cortex.label``;
         for label atlases that cover the hemisphere, remaining holes inside cortex
         are filled from neighbouring labels. One ``.func.gii`` per hemisphere.

    ``fs_subject_dir`` is the FastSurfer subject folder (``SUBJECTS_DIR`` is its parent;
    FreeSurfer subject id is ``fs_subject_dir.name``). The directory existing is how
    "surface reconstruction succeeded" is detected.

    Outputs go to ``working_dir/atlas/`` with naming:
      ``atlas-{name}_space-fsnative_{stem}.nii.gz``
      ``atlas-{name}_space-fsnative_hemi-{L,R}_{stem}.func.gii``

    On missing tool / missing FastSurfer tree / a failed atlas: logs a warning and
    returns whatever completed, with ``skipped``/``reason`` in metadata (mirrors
    ``project_tsnr_to_surface``).
    """
    atlas_dir = working_dir / "atlas"
    atlas_dir.mkdir(parents=True, exist_ok=True)

    additional_files: Dict[str, Path] = {}
    metadata: Dict[str, Any] = {
        "step": "project_atlases_to_surface",
        "space": "fsnative",
        "depths": list(_SURF_PROJFRACS),
        "surface_fill": "label atlases: cortex holes filled from neighbouring labels",
        # Fraction of cortex vertices labelled before hole filling, per atlas/hemi.
        "cortex_coverage": {},
    }

    fs_subject_directory = Path(fs_subject_dir)
    if not fs_subject_directory.is_dir():
        logger.warning(
            f"atlas surf: FastSurfer subject dir missing: {fs_subject_directory}"
        )
        metadata.update(
            {
                "skipped": True,
                "reason": "missing_fs_subject_dir",
                "atlases_projected": 0,
            }
        )
        return StepOutput(
            output_file=atlas_dir, metadata=metadata, additional_files=additional_files
        )

    # Target grid: prefer the conformed T1.mgz, fall back to orig.mgz.
    target_grid = fs_subject_directory / "mri" / "T1.mgz"
    if not target_grid.exists():
        target_grid = fs_subject_directory / "mri" / "orig.mgz"
    if not target_grid.exists():
        logger.warning(
            f"atlas surf: no target grid (T1.mgz/orig.mgz) under {fs_subject_directory}/mri"
        )
        metadata.update(
            {"skipped": True, "reason": "missing_target_grid", "atlases_projected": 0}
        )
        return StepOutput(
            output_file=atlas_dir, metadata=metadata, additional_files=additional_files
        )

    # Record the grid actually used so callers (e.g. sidecar provenance) need not
    # re-derive the T1.mgz/orig.mgz fallback and risk drifting from this choice.
    metadata["target_grid"] = str(target_grid)

    output_stem = get_bids_prefix(bids_name)
    env = os.environ.copy()
    # Absolute SUBJECTS_DIR (resolving the staged symlink) matches project_tsnr_to_surface
    # and avoids FreeSurfer tools mis-resolving a relative '.' if they canonicalize the path.
    env["SUBJECTS_DIR"] = str(fs_subject_directory.resolve().parent)

    projected = 0
    sidecars: List[Path] = []
    seen_atlas_names: set = set()
    for atlas_path in atlas_files:
        atlas_path = Path(atlas_path)
        atlas_name = _atlas_name_from_filename(atlas_path.name)

        # Step 1: T1w -> FastSurfer grid (nearest neighbor, header-based resample).
        fsnative_vol = (
            atlas_dir / f"atlas-{atlas_name}_space-fsnative_{output_stem}.nii.gz"
        )
        vol2vol_cmd = [
            "mri_vol2vol",
            "--mov",
            str(atlas_path),
            "--targ",
            str(target_grid),
            "--regheader",
            "--interp",
            "nearest",
            "--o",
            str(fsnative_vol),
        ]
        try:
            subprocess.run(
                vol2vol_cmd, check=True, env=env, capture_output=True, text=True
            )
        except FileNotFoundError:
            logger.warning(
                "atlas surf: mri_vol2vol not found; skip surface projection."
            )
            metadata.update(
                {
                    "skipped": True,
                    "reason": "mri_vol2vol_not_found",
                    "atlases_projected": projected,
                }
            )
            return StepOutput(
                output_file=atlas_dir,
                metadata=metadata,
                additional_files=additional_files,
            )
        except subprocess.CalledProcessError as exc:
            logger.warning(
                f"atlas surf: mri_vol2vol failed for {atlas_path.name}: {exc.stderr}"
            )
            fsnative_vol.unlink(missing_ok=True)
            continue
        additional_files[fsnative_vol.name] = fsnative_vol

        # The sidecars (LUT/docs/refs) are space-independent; carry the same set into
        # fsnative space. Re-discover from the template zoo by atlas name (this step gets
        # only projected .nii.gz files, not the zoo source). Copy once per atlas.
        if atlas_name not in seen_atlas_names:
            seen_atlas_names.add(atlas_name)
            sidecars.extend(copy_atlas_sidecars(atlas_name, atlas_dir))

        # Step 2: FastSurfer volume -> lh/rh surfaces (nearest neighbor at several
        # depths, masked to cortex; label atlases get their cortex holes filled).
        # A label atlas is one with a LUT sidecar; anything else is a continuous map.
        is_label = (atlas_dir / f"atlas-{atlas_name}.tsv").is_file()
        hemi_projected = False
        for hemi_code in ("L", "R"):
            surf_gii = (
                atlas_dir
                / f"atlas-{atlas_name}_space-fsnative_hemi-{hemi_code}_{output_stem}.func.gii"
            )
            try:
                coverage = _project_volume_to_hemi(
                    fsnative_vol,
                    surf_gii,
                    fs_subject_directory,
                    _SURF_HEMI_MAP[hemi_code],
                    is_label,
                    env,
                )
            except FileNotFoundError:
                logger.warning(
                    "atlas surf: mri_vol2surf not found; skip surface projection."
                )
                metadata.update(
                    {
                        "skipped": True,
                        "reason": "mri_vol2surf_not_found",
                        "atlases_projected": projected,
                    }
                )
                return StepOutput(
                    output_file=atlas_dir,
                    metadata=metadata,
                    additional_files=additional_files,
                )
            except subprocess.CalledProcessError as exc:
                logger.warning(
                    f"atlas surf: mri_vol2surf failed for {surf_gii.name}: {exc.stderr}"
                )
                surf_gii.unlink(missing_ok=True)
                continue
            metadata["cortex_coverage"][f"{atlas_name}_hemi-{hemi_code}"] = (
                None if np.isnan(coverage) else round(coverage, 4)
            )
            additional_files[surf_gii.name] = surf_gii
            hemi_projected = True
        # Count the atlas only if at least one hemisphere surface was produced; both
        # vol2surf calls can fail (each hits `continue`) while vol2vol succeeded.
        if hemi_projected:
            projected += 1

    metadata["atlases_projected"] = projected
    metadata["sidecars"] = [str(p) for p in sidecars]
    return StepOutput(
        output_file=atlas_dir, metadata=metadata, additional_files=additional_files
    )


def anat_t2w_to_t1w_registration(input: StepInput, t1w_reference: Path) -> StepOutput:
    """
    Register T2w image to T1w space.

    Args:
        input: StepInput with input_file (reoriented T2w), working_dir, config, metadata
        t1w_reference: Path to T1w reference

    Returns:
        StepOutput with registered T2w file and transform files
    """
    # Step 1: ANTs rigid registration from T2w to T1w
    try:
        registration_result = ants_register(
            fixedf=str(t1w_reference),
            movingf=str(input.input_file),
            working_dir=str(input.working_dir),
            output_prefix="t2w_to_t1w_coreg",
            logger=logger,
            xfm_type="rigid",
        )
        forward_transform = registration_result.get("forward_transform")
        if not forward_transform:
            raise RuntimeError("ANTs registration did not produce a forward transform")
        xfm_forward_f = Path(forward_transform)
        xfm_inverse_f = (
            Path(registration_result.get("inverse_transform"))
            if registration_result.get("inverse_transform")
            else None
        )
    except Exception as e:
        logger.error(f"Error during ANTs registration: {e}")
        raise RuntimeError(
            f"T2w to T1w registration failed during ANTs registration: {e}"
        )

    # Step 2: Apply the transform (interpolation from config)
    interpolation = input.config.get("registration", {}).get("interpolation", "BSpline")
    try:
        apply_result = ants_apply_transforms(
            movingf=str(input.input_file),
            outputf_name="t2w_to_t1w_coreg_registered.nii.gz",
            fixedf=str(t1w_reference),
            working_dir=str(input.working_dir),
            transformf=[str(xfm_forward_f)],
            logger=logger,
            moving_type=0,
            interpolation=interpolation,
            reff=str(t1w_reference),
            generate_tmean=False,
        )
        output_file = Path(apply_result["imagef_registered"])
    except Exception as e:
        logger.error(f"Error during ANTs transformation application: {e}")
        raise RuntimeError(
            f"T2w to T1w registration failed when applying transformation: {e}"
        )

    additional_files = {}
    if xfm_forward_f.exists():
        additional_files["forward_transform"] = xfm_forward_f
    if xfm_inverse_f is not None and xfm_inverse_f.exists():
        additional_files["inverse_transform"] = xfm_inverse_f

    return StepOutput(
        output_file=output_file,
        metadata={
            "step": "t2w_to_t1w_registration",
            "modality": "T2w",
            "target": "T1w",
            "xfm_type": "rigid",
            # Real backend used (ants/antspyx; rigid never uses FireANTs).
            "engine": registration_result.get("engine"),
        },
        additional_files=additional_files,
    )


# The surface prior is always this template, whatever template.output_space is:
# surface reconstruction runs in the subject's own space, and only the mesh and its
# frozen label come from the template (template_zoo/fastsurfer/sub-NMT2Sym).
SURFACE_PRIOR_TEMPLATE = "NMT2Sym"
SURFACE_PRIOR_TEMPLATE_SPEC = "NMT2Sym:res-05"
# V1 is held at the warped template, so the prior always needs a nonlinear warp: a
# rigid/affine anatomical registration is not reused, and the prior registers with SyN.
SURFACE_PRIOR_XFM_TYPE = "syn"
# Below this share of warped template white-surface vertices inside the brain mask
# the template surface is not used and the run tessellates instead. A correct
# registration puts 99.95-99.98% inside (devtest); one that started 25 mm off put
# the surface largely outside. s12b separately warns below 95%: a mask that missed
# part of the brain also lowers the share, and the template surface is still the
# better start there.
TEMPLATE_SURFACE_MIN_IN_MASK = 0.80


class SurfacePriorTransform(NamedTuple):
    """How the NMT2Sym template surface is carried into the subject."""

    xfm: Path  # ANTs image transform; as a point map, NMT2Sym -> (placed) subject
    source: str  # "reused" | "registered"
    post: Optional[Path] = None  # ITK point map, placed subject world -> T1w world
    frame: Optional[Dict[str, Any]] = None  # Nmt2SymFrame provenance when not identity


def surface_prior_transform(
    input: StepInput,
    t1w_file: Path,
    brain_mask: Path,
    template_xfm: Optional[Path],
    work_dir: Path,
) -> SurfacePriorTransform:
    """The subject-to-NMT2Sym image transform the template surface prior is warped with.

    Reuses the run's own anatomical registration when it targeted NMT2Sym with
    SyN and the subject was conformed to NMT2Sym world (the default). Otherwise
    registers the skull-stripped T1w to the NMT2Sym brain here, always with SyN
    (``SURFACE_PRIOR_XFM_TYPE``) and otherwise the run's registration settings,
    so the prior depends on neither the output space nor
    ``anat2template_xfm_type``.

    FireANTs needs that pair roughly aligned first. When the subject is not in
    NMT2Sym world (another output template, a custom template, conform off),
    the T1w is first placed there by its header (``nmt2sym_frame``), and
    ``post`` takes the warped points from that placed copy back to the T1w.
    """
    from ..operations.nmt2sym_frame import nmt2sym_frame, ras_to_lps, reframe, write_itk_affine

    reg_config = config_value(input.config, "registration", {}) or {}
    xfm_type = reg_config.get("anat2template_xfm_type", "syn")
    work_dir.mkdir(parents=True, exist_ok=True)
    t1 = nib.load(str(t1w_file))
    mask = np.asarray(nib.load(str(brain_mask)).dataobj) > 0
    brain = np.asarray(t1.dataobj, dtype=np.float32) * mask
    brain_file = work_dir / "surface_prior_moving_brain.nii.gz"
    nib.save(nib.Nifti1Image(brain, t1.affine, t1.header), str(brain_file))
    frame = nmt2sym_frame(input.config, work_dir / "nmt2sym_frame", brain_file, logger)

    # With registration off, the passthrough still names its identity transform
    # _to-<output space>_, so the name alone cannot tell a real registration.
    registration_ran = config_value(input.config, "registration.enabled", True)
    if (
        frame.is_identity
        and registration_ran
        and template_xfm is not None
        and template_xfm.exists()
        and template_xfm.stat().st_size > 0
    ):
        if f"_to-{SURFACE_PRIOR_TEMPLATE}_" not in template_xfm.name:
            logger.info(
                "Step: anatomical registration targets another space (%s); registering "
                "to %s with SyN for the template surface prior",
                template_xfm.name,
                SURFACE_PRIOR_TEMPLATE,
            )
        elif xfm_type != SURFACE_PRIOR_XFM_TYPE:
            logger.info(
                "Step: anatomical registration is %s-only (%s); registering to %s with "
                "SyN for the template surface prior",
                xfm_type,
                template_xfm.name,
                SURFACE_PRIOR_TEMPLATE,
            )
        else:
            return SurfacePriorTransform(template_xfm, "reused")

    moving = reframe(brain_file, frame, work_dir / "surface_prior_moving_brain_in_nmt2sym_world.nii.gz")
    result = ants_register(
        movingf=str(moving),
        fixedf=get_template_manager().resolve_template(SURFACE_PRIOR_TEMPLATE_SPEC),
        working_dir=str(work_dir),
        output_prefix="surface_prior_to_NMT2Sym",
        config=input.config,
        logger=logger,
        xfm_type=SURFACE_PRIOR_XFM_TYPE,
        compute_inverse=False,
        enable_fireants=reg_config.get("enable_fireants", True),
        fireants_allow_cpu=reg_config.get("fireants_allow_cpu", True),
    )
    xfm = result.get("forward_transform")
    if not xfm or not Path(xfm).exists():
        raise RuntimeError("Registration for the template surface prior produced no transform")
    if frame.is_identity:
        return SurfacePriorTransform(Path(xfm), "registered")
    # Points come out in the placed copy's world (NMT2Sym world); back to the T1w's.
    post = write_itk_affine(
        work_dir / "nmt2sym_world_to_t1w_world.txt",
        ras_to_lps(np.linalg.inv(frame.to_nmt2sym)),
    )
    return SurfacePriorTransform(Path(xfm), "registered", post, frame.provenance())


def _template_surface_prior(
    input: StepInput,
    t1w_file: Path,
    brain_mask: Path,
    template_xfm: Optional[Path],
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """ReconSurfConfig fields and step metadata for the template surface prior.

    Falls back to tessellation (empty fields) when the transform cannot be
    computed or puts the template surface largely outside the brain: holding V1
    at a misplaced template is worse than tessellating.
    """
    from fastsurfer_surfrecon.config import _BRAINANA_ROOT
    from fastsurfer_surfrecon.processing.template_init import warped_fraction_in_mask

    work_dir = Path(input.working_dir) / "surface_prior_registration"
    try:
        prior = surface_prior_transform(
            input,
            t1w_file=t1w_file,
            brain_mask=brain_mask,
            template_xfm=template_xfm,
            work_dir=work_dir,
        )
        tpl_dir = _BRAINANA_ROOT / "template_zoo" / "fastsurfer" / "sub-NMT2Sym"
        in_mask = min(
            warped_fraction_in_mask(tpl_dir / "surf" / f"{h}.white", prior.xfm, brain_mask, prior.post)
            for h in ("lh", "rh")
        )
    except Exception as e:  # noqa: BLE001 - tessellation is the fallback, not a failure
        logger.warning(
            f"Step: template surface prior unavailable ({e}); tessellating instead"
        )
        return {}, {"template_surface": False, "template_surface_fallback": str(e)}

    metadata: Dict[str, Any] = {
        "template_surface_transform": prior.source,
        "template_surface_in_mask": round(in_mask, 4),
    }
    if prior.frame:
        metadata["template_surface_nmt2sym_frame"] = prior.frame
    if in_mask < TEMPLATE_SURFACE_MIN_IN_MASK:
        logger.warning(
            f"Step: only {100 * in_mask:.1f}% of the warped template white surface lies in "
            f"the brain mask (need {100 * TEMPLATE_SURFACE_MIN_IN_MASK:.0f}%); the "
            f"subject-to-NMT2Sym registration ({prior.xfm.name}) looks wrong, tessellating instead"
        )
        metadata.update(template_surface=False, template_surface_fallback="registration")
        return {}, metadata

    logger.info(
        f"Step: template surface prior on ({prior.source} transform {prior.xfm.name}; "
        f"{100 * in_mask:.2f}% inside the brain mask)"
    )
    fields: Dict[str, Any] = {"template_init": True, "template_xfm": str(prior.xfm)}
    if prior.post:
        fields["template_xfm_post"] = str(prior.post)
    metadata["template_surface"] = True
    return fields, metadata


def anat_surface_reconstruction(
    input: StepInput,
    t1w_file: Path,
    segmentation_file: Path,
    brain_mask: Optional[Path] = None,
    arm6_atlas: Optional[Path] = None,
    template_xfm: Optional[Path] = None,
) -> StepOutput:
    """
    Perform surface reconstruction using fastsurfer_surfrecon.

    Args:
        input: StepInput with input_file, working_dir, config, metadata
        t1w_file: T1w image file (any T1w file, independent of preprocessing pipeline)
        segmentation_file: Segmentation file (from skullstripping step)
        brain_mask: Brain mask file (required for surface reconstruction)
        arm6_atlas: Optional ARM6 atlas for claustrum fix (stage s07b)
        template_xfm: Optional subject-to-template image transform from the
            anatomical registration (from-T1w_to-<space>). Reused for the
            template surface prior when it targets NMT2Sym; otherwise, or when
            absent, the prior registers to NMT2Sym itself.

    Returns:
        StepOutput with surface reconstruction directory path
    """
    if not input.config.get("anat.surface_reconstruction.enabled", True):
        logger.info("Step: surface reconstruction skipped (disabled in configuration)")
        return StepOutput(
            output_file=input.input_file,
            metadata={"step": "surface_reconstruction", "skipped": True},
        )

    # Validate required inputs
    if not brain_mask:
        raise ValueError("brain_mask is required for surface reconstruction")

    # Get subject ID from metadata or derive from input
    base_subject_id = input.metadata.get("subject_id") or "unknown"
    if not base_subject_id.startswith("sub-"):
        base_subject_id = f"sub-{base_subject_id}"

    # Get session information from metadata
    session_id = input.metadata.get("session_id")
    session_count = input.metadata.get("session_count", 1)

    # Determine subject ID for FastSurfer based on session count and session_id
    # Logic:
    # - If session_id is None/empty: subject-level synthesis → use sub-XXX
    # - If session_id is not empty:
    #   - If session_count > 1: multiple sessions exist → use sub-XXX_ses-XXX
    #   - If session_count == 1: only one session → use sub-XXX
    if not session_id or session_id == "":
        # Subject-level synthesis (no session identifier)
        subject_id = base_subject_id
    elif session_count > 1:
        # Multiple sessions exist: use session identifier to avoid collisions
        # Extract session ID without 'ses-' prefix if present
        ses_id = session_id if not session_id.startswith("ses-") else session_id[4:]
        subject_id = f"{base_subject_id}_ses-{ses_id}"
    else:
        # Only one session: no need for session identifier
        subject_id = base_subject_id

    # Get atlas name from config (default to ARM2 for macaque)
    atlas_name = (
        input.config.get("anat", {})
        .get("skullstripping_segmentation", {})
        .get("atlas_name", "ARM2")
    )

    # Create subjects directory structure
    subjects_dir = Path(input.working_dir) / "fastsurfer"
    subject_dir = subjects_dir / subject_id

    logger.info(f"Step: Surface reconstruction for {subject_id}")
    logger.info(f"Step: Atlas = {atlas_name}")
    logger.info(f"Step: Subjects directory = {subjects_dir}")

    # Get LUT path using fastsurfer_surfrecon's AtlasConfig (has built-in fallbacks)
    atlas_config = AtlasConfig(name=atlas_name)
    lut_path = atlas_config.colorlut_path

    if lut_path is None or not lut_path.exists():
        raise FileNotFoundError(
            f"LUT file not found for atlas {atlas_name}. "
            f"AtlasConfig searched but could not locate ColorLUT file."
        )

    logger.info(f"Step: LUT path = {lut_path}")

    if arm6_atlas is not None:
        logger.info(f"Step: Optional ARM6 atlas detected: {arm6_atlas}")
        if not arm6_atlas.exists():
            raise FileNotFoundError(
                f"Step: Optional ARM6 atlas file not found at {arm6_atlas}"
            )
    else:
        logger.info(
            "Step: Optional ARM6 atlas not found; claustrum fix will be skipped"
        )

    # Validate required files exist before processing
    for path, name in [
        (t1w_file, "T1w image"),
        (segmentation_file, "segmentation"),
        (brain_mask, "mask"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Step: Required file not found: {name} at {path}")

    logger.info("Step: All required files validated")

    # Step 1: Prepare files for FreeSurfer using postprocess_for_freesurfer
    logger.info("Step: Preparing files for FreeSurfer format")
    try:
        from fastsurfer_nn.postprocessing.prepping_for_surfrecon import (
            postprocess_for_freesurfer,
        )

        prep_result = postprocess_for_freesurfer(
            t1w_image=str(t1w_file),
            segmentation=str(segmentation_file),
            mask=str(brain_mask),
            lut_path=str(lut_path),
            subject_dir=str(subject_dir),
            vox_size="min",
            orientation="lia",
            arm6_atlas=str(arm6_atlas) if arm6_atlas is not None else None,
        )

        if prep_result != 0:
            raise RuntimeError(f"File preparation failed: {prep_result}")

        logger.info("Step: File preparation completed successfully")
    except ImportError as e:
        logger.error(f"Step: Failed to import postprocess_for_freesurfer - {e}")
        raise
    except Exception as e:
        logger.error(f"Step: File preparation failed - {e}")
        raise

    # Step 2: Run surface reconstruction pipeline
    logger.info("Step: Running surface reconstruction pipeline")
    try:
        # Get thread count from config
        threads = input.config.get("processing", {}).get("threads", 1)

        # Template surface prior: start from the NMT2Sym white surface and hold
        # its V1 at the template (see template_zoo/fastsurfer/sub-NMT2Sym/README.md).
        template_prior = {}
        if config_value(
            input.config, "anat.surface_reconstruction.template_surface.enabled", True
        ):
            template_prior, prior_metadata = _template_surface_prior(
                input, t1w_file, brain_mask, template_xfm
            )
        else:
            prior_metadata = {"template_surface": False}

        # Create configuration using defaults from YAML, only override non-default values
        recon_config = ReconSurfConfig.with_defaults(
            subject_id=subject_id,
            subjects_dir=str(subjects_dir),
            atlas={"name": atlas_name},
            processing={
                "threads": threads,
                "skip_cc": True,
                "skip_talairach": True,
            },  # Default for macaque
            verbose=1,
            **template_prior,
        )

        # Run pipeline
        pipeline = ReconSurfPipeline(recon_config)
        pipeline.run()

        logger.info("Step: Surface reconstruction completed successfully")

    except Exception as e:
        logger.error(f"Step: Pipeline execution failed - {e}")
        raise

    return StepOutput(
        output_file=subject_dir,  # Return subject directory as output
        metadata={
            "step": "surface_reconstruction",
            "modality": "anat",
            "subject_id": subject_id,
            "atlas_name": atlas_name,
            "subjects_dir": str(subjects_dir),
            **prior_metadata,
        },
    )


def anat_t1wt2wcombined(
    t1w_file: Path,
    t2w_file: Path,
    segmentation_file: Path,
    segmentation_lut_file: Path,
    output_file: Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> StepOutput:
    """
    Generate T1wT2wCombined image from T1w, T2w, and segmentation.

    This is a step-level wrapper around generate_t1wt2wcombined() that provides
    standardized input/output for Nextflow integration.

    Args:
        t1w_file: Path to T1w image file
        t2w_file: Path to T2w image file (must be in same space as T1w)
        segmentation_file: Path to segmentation file (e.g., aparc+aseg.orig.nii.gz)
        segmentation_lut_file: Path to segmentation LUT TSV file
        output_file: Path for output combined image
        config: Configuration dictionary
        metadata: Optional metadata dictionary (subject_id, session_id, etc.)

    Returns:
        StepOutput with combined image file and metadata
    """
    if metadata is None:
        metadata = {}

    logger.info("Step: generating T1wT2wCombined image")
    logger.info(f"  T1w: {t1w_file.name}")
    logger.info(f"  T2w: {t2w_file.name}")
    logger.info(f"  Segmentation: {segmentation_file.name}")

    # Call the preprocessing function
    result = generate_t1wt2wcombined(
        t1w_file=t1w_file,
        t2w_file=t2w_file,
        segmentation_file=segmentation_file,
        segmentation_lut_file=segmentation_lut_file,
        output_file=output_file,
        logger=logger,
    )

    output_path = Path(result["combined_image"])

    return StepOutput(
        output_file=output_path,
        metadata={
            "step": "t1wt2w_combined",
            "modality": "anat",
            "t1w_file": str(t1w_file),
            "t2w_file": str(t2w_file),
            "segmentation_file": str(segmentation_file),
            "t1w_gm_intensity": result.get("t1w_gm_intensity"),
            "t2w_gm_intensity": result.get("t2w_gm_intensity"),
            **metadata,
        },
    )
