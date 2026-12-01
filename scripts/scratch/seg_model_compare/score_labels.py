"""Score each arm's conformed-space segmentation against labels on the subject's scanner grid.

Per subject (rows of --labels-map: subject, label): the arm's space-T1w_desc-brain_atlas<A> is
taken to scanner space with the run's from-T1w_to-scanner .mat (FLIRT, nearest neighbour, ref =
space-scanner_T1w), the label is resampled in world coordinates onto the same grid (it may be
stored in another orientation), and Dice is computed: mean over the label's structures, and the
brain mask (nonzero). A subject is skipped unless --label-image (the image the label was drawn
on, column 'image') lands on space-scanner_T1w with correlation >= --min-corr (0.95).

    python score_labels.py --labels-map map.tsv --ref-run .../pipeline_shipped/preprocessed \
        --arm shipped=.../shipped --arm v4=.../v4 --out labels_score.tsv
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--labels-map", type=Path, required=True)
ap.add_argument("--ref-run", type=Path, required=True, help="run with space-scanner_T1w + from-T1w_to-scanner .mat")
ap.add_argument("--arm", action="append", required=True, help="name=folder")
ap.add_argument("--atlas", default="ARM2")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--min-corr", type=float, default=0.95,
                help="label image vs space-scanner_T1w correlation needed (pipeline preprocessing changes intensities a little)")
a = ap.parse_args()


def one(anat, pat):
    h = sorted(anat.glob(pat))
    return h[0] if h else None


def dice(gt, pr):
    labels = [v for v in np.unique(gt) if v != 0]
    per = [2 * ((gt == v) & (pr == v)).sum() / ((gt == v).sum() + (pr == v).sum()) for v in labels]
    m = 2 * ((gt > 0) & (pr > 0)).sum() / max((gt > 0).sum() + (pr > 0).sum(), 1)
    return float(np.mean(per)), float(m)


rows = []
mp = pd.read_csv(a.labels_map, sep="\t")
for _, r in mp.iterrows():
    sub = r["subject"]
    anat = next(iter(sorted((a.ref_run / sub).glob("**/anat"))), None)
    sc = one(anat, "*space-scanner_T1w.nii.gz") if anat else None
    mat = one(anat, "*from-T1w_to-scanner_mode-image_xfm.mat") if anat else None
    if sc is None or mat is None:
        print(f"{sub}: no scanner T1w / .mat in the reference run, skipped", flush=True)
        continue
    sc_img = nib.load(sc)
    if isinstance(r.get("image"), str) and Path(r["image"]).exists():
        raw = resample_from_to(nib.load(r["image"]), sc_img, order=1)
        c = np.corrcoef(np.asarray(raw.dataobj).ravel(), np.asarray(sc_img.dataobj).ravel())[0, 1]
        if c < a.min_corr:
            print(f"{sub}: label image does not land on scanner T1w (r={c:.3f}), skipped", flush=True)
            continue
    gt = np.asarray(resample_from_to(nib.load(r["label"]), sc_img, order=0).dataobj).astype(np.int64)
    for spec in a.arm:
        name, folder = spec.split("=", 1)
        aanat = next(iter(sorted((Path(folder) / sub).glob("**/anat"))), None)
        seg = one(aanat, f"*space-T1w_desc-brain_atlas{a.atlas}.nii.gz") if aanat else None
        if seg is None:
            continue
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "seg_scanner.nii.gz"
            subprocess.run(["flirt", "-in", str(seg), "-ref", str(sc), "-applyxfm", "-init", str(mat),
                            "-interp", "nearestneighbour", "-out", str(out)], check=True)
            pr = np.asarray(nib.load(out).dataobj).astype(np.int64)
        ld, md = dice(gt, pr)
        rows.append(dict(subject=sub, arm=name, gt_label_dice=ld, gt_mask_dice=md, image_corr=c if "c" in dir() else None))
        print(f"{sub} {name}: labels {ld:.4f} mask {md:.4f}", flush=True)
pd.DataFrame(rows).to_csv(a.out, sep="\t", index=False)
print(f"wrote {a.out}")
