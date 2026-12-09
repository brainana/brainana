#!/usr/bin/env python3
"""Build the smoke-test dataset (dataset_devtest) from the original devtest data (dataset_devtest_bak).

Reads ``devtest_spec.yaml`` next to this script. For each subject it copies the
source subject's files under the new, descriptive label, then applies the spec's
``changes``. Those changes are known transforms, and the parameters plus the
reference values the checker needs go into ``smoke_truth.json``:

- ``rigid``: a new run made from an existing one, moved by a known rigid transform
  plus noise. Synthesis has to undo the transform before averaging.
- ``reorient_oblique``: the voxel array is re-ordered to other axis codes (lossless)
  and the header is rotated about the image centre.
- ``qform_shift``: the qform is moved away from the sform; the sform is the truth.

The build is deterministic (seeded noise, gzip mtime 0), so two builds are
byte-identical. ``--dest`` is replaced only when it holds a previous build
(it has ``smoke_truth.json``); any other non-empty directory is refused.

Usage::

    python scripts/smoke/build_devtest.py --source <dataset_devtest_bak> --dest <dataset_devtest>
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml
from scipy import ndimage

HERE = Path(__file__).resolve().parent
SPEC = HERE / "devtest_spec.yaml"
TRUTH_NAME = "smoke_truth.json"


# ---------------------------------------------------------------------------
# geometry helpers


def rotation_matrix(rot_deg) -> np.ndarray:
    """4x4 rotation about x, then y, then z (degrees)."""
    rx, ry, rz = np.deg2rad(np.asarray(rot_deg, dtype=float))
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    M = np.eye(4)
    M[:3, :3] = Rz @ Ry @ Rx
    return M


def world_rigid(rot_deg, shift_mm, center_world) -> np.ndarray:
    """World-space rigid transform: rotate about ``center_world``, then shift."""
    T_c = np.eye(4)
    T_c[:3, 3] = center_world
    T_shift = np.eye(4)
    T_shift[:3, 3] = shift_mm
    return T_shift @ T_c @ rotation_matrix(rot_deg) @ np.linalg.inv(T_c)


def image_center_world(img: nib.Nifti1Image) -> np.ndarray:
    center_vox = (np.asarray(img.shape[:3], dtype=float) - 1) / 2.0
    return (img.affine @ np.append(center_vox, 1.0))[:3]


def resample_same_grid(data: np.ndarray, affine: np.ndarray, M_world: np.ndarray, order: int = 3) -> np.ndarray:
    """Content moved by ``M_world``, sampled on the same grid.

    Output voxel v sees source world point M^-1 (A v), so the voxel map is
    A^-1 M^-1 A.
    """
    vox_map = np.linalg.inv(affine) @ np.linalg.inv(M_world) @ affine
    return ndimage.affine_transform(
        data, vox_map[:3, :3], offset=vox_map[:3, 3], order=order, mode="constant", cval=0.0
    )


def foreground(data: np.ndarray) -> np.ndarray:
    """Voxels above 10% of the 99th percentile: the head, not the background."""
    return data > 0.1 * np.percentile(data, 99)


def fg_corr(a: np.ndarray, b: np.ndarray, ref: np.ndarray) -> float:
    m = foreground(ref)
    return float(np.corrcoef(a[m].ravel(), b[m].ravel())[0, 1])


# ---------------------------------------------------------------------------
# deterministic writing


def save_nifti(img: nib.Nifti1Image, path: Path) -> None:
    """Write a NIfTI; gzip with mtime 0 so rebuilds are byte-identical."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.name.endswith(".gz"):
        raw = img.to_bytes()
        buf = io.BytesIO()
        with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=6) as gz:
            gz.write(raw)
        path.write_bytes(buf.getvalue())
    else:
        nib.save(img, str(path))


def cast_like(data: np.ndarray, dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(data), info.min, info.max).astype(dtype)
    return data.astype(dtype)


def as_affine_image(img: nib.Nifti1Image) -> nib.Nifti1Image:
    """Copy with an explicit sform/qform (code 1) taken from ``img.affine``."""
    out = nib.Nifti1Image(np.asanyarray(img.dataobj), img.affine, img.header.copy())
    out.set_sform(img.affine, code=1)
    out.set_qform(img.affine, code=1)
    return out


# ---------------------------------------------------------------------------
# changes


def apply_rigid(src_path: Path, dst_path: Path, p: dict) -> dict:
    src = nib.load(str(src_path))
    data = np.asanyarray(src.dataobj).astype(np.float64)
    M = world_rigid(p["rot_deg"], p["shift_mm"], image_center_world(src))
    moved = resample_same_grid(data, src.affine, M, order=3)
    rng = np.random.default_rng(int(p.get("seed", 0)))
    sigma = float(p.get("noise_frac", 0.0)) * float(np.percentile(data, 99))
    moved = np.clip(moved + rng.normal(0.0, sigma, moved.shape), 0, None)
    moved = cast_like(moved, src.get_data_dtype())

    hdr = src.header.copy()
    out = nib.Nifti1Image(moved, src.affine, hdr)
    # Keep the source's (possibly absent) qform/sform codes: same header, new content.
    out.header["qform_code"] = src.header["qform_code"]
    out.header["sform_code"] = src.header["sform_code"]
    save_nifti(out, dst_path)

    # Reference values for the checker: the synthesized image is the average of
    # run-1 and run-2 moved back. If run-2 is not registered at all, the average
    # is run-1 and an offset copy; if registration is perfect, it is run-1 and a
    # noisy copy of itself.
    moved_f = moved.astype(np.float64)
    unregistered = (data + moved_f) / 2.0
    back = resample_same_grid(moved_f, src.affine, np.linalg.inv(M), order=3)
    ideal = (data + back) / 2.0
    return {
        "world_transform_run2_from_run1": np.round(M, 6).tolist(),
        "corr_unregistered": round(fg_corr(data, unregistered, data), 4),
        "corr_ideal": round(fg_corr(data, ideal, data), 4),
    }


def apply_reorient_oblique(path: Path, p: dict) -> dict:
    src = nib.load(str(path))
    if src.header["qform_code"] == 0 and src.header["sform_code"] == 0:
        src = as_affine_image(src)  # make the implicit LAS base affine explicit first
    target = tuple(p["axcodes"])
    ornt = nib.orientations.ornt_transform(
        nib.orientations.io_orientation(src.affine), nib.orientations.axcodes2ornt(target)
    )
    reo = src.as_reoriented(ornt)
    R = world_rigid(p["rot_deg"], [0.0, 0.0, 0.0], image_center_world(reo))
    new_aff = R @ reo.affine
    out = nib.Nifti1Image(np.asanyarray(reo.dataobj), new_aff, reo.header.copy())
    out.set_sform(new_aff, code=1)
    out.set_qform(new_aff, code=1)
    path.unlink()
    save_nifti(out, path)
    return {
        "axcodes": "".join(nib.aff2axcodes(new_aff)),
        "world_rotation_deg": list(p["rot_deg"]),
    }


def apply_qform_shift(path: Path, p: dict) -> dict:
    src = nib.load(str(path))
    sform = src.get_sform()
    shifted = sform.copy()
    shifted[:3, 3] += np.asarray(p["shift_mm"], dtype=float)
    out = nib.Nifti1Image(np.asanyarray(src.dataobj), sform, src.header.copy())
    out.set_sform(sform, code=int(src.header["sform_code"]) or 1)
    out.set_qform(shifted, code=int(src.header["qform_code"]) or 1)
    path.unlink()
    save_nifti(out, path)
    return {"sform": np.round(sform, 6).tolist(), "qform_shift_mm": list(p["shift_mm"])}


# ---------------------------------------------------------------------------
# build


def relabel(text: str, was: str, new: str) -> str:
    """Replace the subject label ``sub-<was>`` only where it is the whole label."""
    return re.sub(rf"sub-{re.escape(was)}(?=[_/.]|$)", f"sub-{new}", text)


def copy_subject(src_dir: Path, dst_dir: Path, was: str, new: str) -> list[str]:
    copied = []
    for f in sorted(p for p in src_dir.rglob("*") if p.is_file()):
        rel = relabel(str(f.relative_to(src_dir)), was, new)
        out = dst_dir / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, out)
        copied.append(rel)
    return copied


def build(source: Path, dest: Path, spec: dict) -> dict:
    truth: dict = {
        "version": spec["version"],
        "built_from": str(source),
        "tiers": {},
        "subjects": {},
        "cases": [],
    }
    for name, s in spec["subjects"].items():
        was = str(s["was"])
        src_dir = source / f"sub-{was}"
        if not src_dir.is_dir():
            raise SystemExit(f"source subject missing: {src_dir}")
        dst_dir = dest / f"sub-{name}"
        copy_subject(src_dir, dst_dir, was, name)
        truth["subjects"][name] = {"was": f"sub-{was}", "covers": s.get("covers", [])}
        for tier in s.get("tiers", []):
            truth["tiers"].setdefault(tier, []).append(name)

        for rel, change in (s.get("changes") or {}).items():
            path = dst_dir / rel
            ses = re.search(r"_ses-([^_]+)_", path.name)
            run = re.search(r"_run-([^_]+)_", path.name)
            modality = re.search(r"_(T1w|T2w|bold)\.nii", path.name).group(1)
            case = {"subject": name, "session": ses.group(1) if ses else None, "modality": modality, "file": f"sub-{name}/{rel}"}
            if "rigid" in change:
                ref = dst_dir / change["from"]
                case.update(kind="synthesis", reference=f"sub-{name}/{change['from']}", moved_run=run.group(1) if run else None)
                case.update(apply_rigid(ref, path, change["rigid"]))
            elif "reorient_oblique" in change:
                case.update(kind="oblique")
                case.update(apply_reorient_oblique(path, change["reorient_oblique"]))
            elif "qform_shift" in change:
                case.update(kind="qform_sform")
                case.update(apply_qform_shift(path, change["qform_shift"]))
            else:
                raise SystemExit(f"unknown change for {rel}: {change}")
            truth["cases"].append(case)

        for key, value in (s.get("expect") or {}).items():
            if key == "3d_bold":
                for f in sorted(dst_dir.rglob("*_bold.nii*")):
                    if nib.load(str(f)).ndim == 3:
                        truth["cases"].append({
                            "kind": "3d_bold", "subject": name, "file": str(f.relative_to(dest)), "expect": value,
                        })
            else:
                raise SystemExit(f"unknown expectation {key} for {name}")

    # Synthesis cases that already exist in the data (several runs of one contrast
    # in one session, no known transform): only the absolute floor applies.
    known = {(c["subject"], c["session"], c["modality"]) for c in truth["cases"] if c["kind"] == "synthesis"}
    for name in spec["subjects"]:
        groups: dict = {}
        for f in sorted((dest / f"sub-{name}").rglob("*_T[12]w.nii*")):
            ses = re.search(r"_ses-([^_]+)_", f.name)
            mod = re.search(r"_(T1w|T2w)\.nii", f.name).group(1)
            groups.setdefault((ses.group(1) if ses else None, mod), []).append(f)
        for (ses, mod), files in groups.items():
            if len(files) > 1 and (name, ses, mod) not in known:
                truth["cases"].append({
                    "kind": "synthesis", "subject": name, "session": ses, "modality": mod,
                    "reference": str(files[0].relative_to(dest)),
                })

    for d in spec.get("derivatives", []):
        was, name = str(d["was"]), d["subject"]
        src_dir = source / "derivatives" / f"sub-{was}"
        copy_subject(src_dir, dest / "derivatives" / f"sub-{name}", was, name)
        truth["cases"].append({"kind": "ignored_derivatives", "subject": name, "path_fragment": "/derivatives/"})

    return truth


def write_readme(dest: Path, spec: dict, truth: dict) -> None:
    lines = [
        "# dataset_devtest: brainana smoke-test dataset",
        "",
        "Built by `scripts/smoke/build_devtest.py` from `scripts/smoke/devtest_spec.yaml`.",
        "Do not edit by hand: change the spec and rebuild.",
        f"Source: `{truth['built_from']}`",
        "",
        "| subject | was | tiers | covers |",
        "|---|---|---|---|",
    ]
    for name, s in spec["subjects"].items():
        covers = "<br>".join(s.get("covers", []))
        lines.append(f"| sub-{name} | sub-{s['was']} | {', '.join(s.get('tiers', []))} | {covers} |")
    lines += [
        "",
        f"Ground truth and declared outcomes for the checker are in `{TRUTH_NAME}`.",
        "",
    ]
    (dest / "README.md").write_text("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, required=True, help="the original devtest data (dataset_devtest_bak)")
    ap.add_argument("--dest", type=Path, required=True, help="where to build the smoke dataset (dataset_devtest)")
    ap.add_argument("--spec", type=Path, default=SPEC)
    args = ap.parse_args()

    spec = yaml.safe_load(args.spec.read_text())
    source, dest = args.source.resolve(), args.dest.resolve()
    if not source.is_dir():
        ap.error(f"source not found: {source}")
    if dest == source or source in dest.parents:
        ap.error("--dest must be outside --source")
    if dest.exists() and any(dest.iterdir()):
        if not (dest / TRUTH_NAME).is_file():
            ap.error(f"{dest} is not empty and is not a previous build (no {TRUTH_NAME}); refusing to replace it")
        shutil.rmtree(dest)

    tmp = dest.with_name(dest.name + ".building")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    truth = build(source, tmp, spec)
    write_readme(tmp, spec, truth)
    (tmp / TRUTH_NAME).write_text(json.dumps(truth, indent=2) + "\n")
    tmp.rename(dest)

    print(f"Built {dest}")
    for tier, subs in truth["tiers"].items():
        print(f"  {tier}: {', '.join(subs)}")
    for c in truth["cases"]:
        extra = {k: c[k] for k in ("corr_unregistered", "corr_ideal", "axcodes") if k in c}
        print(f"  case {c['kind']:<20} sub-{c['subject']} {extra or ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
