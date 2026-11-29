"""Run brainana's anatomical segmentation step on conformed T1w images, as ANAT_SKULLSTRIPPING
(modules/anatomical.nf) does: anat_skullstripping(StepInput(...)) with the pipeline config, then
the same output names and sidecars. Meant to run inside the brainana Docker image, so the image's
code and its pretrained_model/ files (or files bind-mounted over them) are what is tested.

One subject failing is written to <out>/failures.tsv and the loop goes on. Done subjects are
skipped (resumable). Each subject's step work dir is kept only when it fails.

    python run_seg_step.py --conform /conform --config /config.yaml --out /out
"""

import argparse
import json
import shutil
import time
import traceback
from pathlib import Path

from nhp_mri_prep.operations.preprocessing import EmptyBrainMaskError
from nhp_mri_prep.steps.anatomical import anat_skullstripping
from nhp_mri_prep.steps.types import StepInput
from nhp_mri_prep.utils.nextflow import load_config
from nhp_mri_prep.utils.sidecar import write_derivative_sidecar

ap = argparse.ArgumentParser()
ap.add_argument("--conform", type=Path, required=True)
ap.add_argument("--config", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--subjects", nargs="*")
a = ap.parse_args()

config = load_config(str(a.config))
fail_f = a.out / "failures.tsv"
if not fail_f.exists():
    fail_f.write_text("subject\terror\n")

for img in sorted(a.conform.glob("sub-*_desc-conform_T1w.nii.gz")):
    prefix = img.name[: -len("_desc-conform_T1w.nii.gz")]  # sub-X[_ses-Y]
    sub = prefix.split("_")[0]
    ses = next((p[4:] for p in prefix.split("_") if p.startswith("ses-")), None)
    if a.subjects and sub not in a.subjects:
        continue
    anat = a.out / sub / (f"ses-{ses}" if ses else "") / "anat"
    seg_f = anat / f"{prefix}_space-T1w_desc-brain_atlasARM2.nii.gz"
    if seg_f.exists():
        print(f"{prefix}: done already", flush=True)
        continue
    work = a.out / "_work" / prefix
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    t = time.time()
    try:
        result = anat_skullstripping(StepInput(
            input_file=img, working_dir=work, config=config, output_name="anat_brain.nii.gz",
            metadata={"subject_id": sub[4:], "session_id": ses or "null"}))
        anat.mkdir(parents=True, exist_ok=True)
        qc = result.metadata.get("segmentation_qc") or {}
        atlas = result.metadata.get("atlas_name") or "ARM2"
        src = [img.name]
        files = result.additional_files

        def put(key, name, **kw):
            if key in files:
                dst = anat / name
                shutil.copyfile(Path(files[key]).resolve(), dst)
                if name.endswith(".nii.gz"):
                    write_derivative_sidecar(dst, sources=src, **kw)

        put("brain_mask", f"{prefix}_space-T1w_desc-brain_mask.nii.gz", roi_type="Brain", extra=qc or None)
        put("hemimask", f"{prefix}_space-T1w_desc-brain_hemimask.nii.gz", roi_type="ROI")
        put("atlas_lut", f"{prefix}_space-T1w_desc-brain_atlas{atlas}.tsv")
        put("segmentation", f"{prefix}_space-T1w_desc-brain_atlas{atlas}.nii.gz", extra={**qc, "Atlas": atlas})
        shutil.copyfile(img, anat / img.name)  # background for figures
        # With two passes, keep the other pass's segmentation too, so a trigger threshold can be
        # simulated offline: pass1/ when pass 2 was kept, pass2_rejected/ when it was not.
        for sub_dir, desc in (("pass1", "pass1"), ("pass2_rejected", "pass2rejected")):
            hits = sorted(work.glob(f"**/{sub_dir}/segmentation.nii.gz"))
            if hits:
                shutil.copyfile(hits[0], anat / f"{prefix}_space-T1w_desc-{desc}_atlas{atlas}.nii.gz")
            mhits = sorted(work.glob(f"**/{sub_dir}/mask.nii.gz"))
            if mhits:
                shutil.copyfile(mhits[0], anat / f"{prefix}_space-T1w_desc-{desc}_mask.nii.gz")
        dev = (result.metadata.get("device") or {}).get("device") if isinstance(result.metadata.get("device"), dict) else None
        (anat / f"{prefix}_timing.json").write_text(json.dumps({"seconds": round(time.time() - t, 1), "device": dev}))
        (anat / f"{prefix}_step_metadata.json").write_text(json.dumps(result.metadata, indent=1, default=str))
        shutil.rmtree(work, ignore_errors=True)
        print(f"{prefix}: ok ({time.time() - t:.0f}s) passes={qc.get('SegmentationPasses')} "
              f"tplDice={(qc.get('TemplatePrior') or {}).get('TemplateDice')}", flush=True)
    except Exception as e:  # noqa: BLE001  one subject must not stop the others
        kind = "empty brain mask" if isinstance(e, EmptyBrainMaskError) else type(e).__name__
        msg = str(e).strip().splitlines()[-1][:300] if str(e).strip() else ""
        with open(fail_f, "a") as fh:
            fh.write(f"{prefix}\t{kind}: {msg}\n")
        (work / "traceback.txt").write_text(traceback.format_exc())
        print(f"{prefix}: FAILED {kind}: {msg} ({time.time() - t:.0f}s)", flush=True)
print("SEG STEP DONE", flush=True)
