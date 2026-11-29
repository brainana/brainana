"""Per-label volume ratio vs the template atlas, to calibrate a "label volume" trigger for the
second segmentation pass.

ratio(label) = (label voxels / all labelled voxels in the subject)
             / (label voxels / all labelled voxels in the template atlas)

Only cortical labels (atlas LUT region == "cortex") are used: small subcortical labels swing
widely between subjects. For each session the minimum cortical ratio and its label are written,
for the segmentation and, where given, for the reference label (to tell a real anatomy/age
effect from a segmentation miss).

    python label_ratio_calibration.py --out calib.tsv \
        --set test:<seg_dir>:<label_dir> --set val:<seg_dir>:<label_dir> \
        --arm-set dataset_T1w:<arm_dir>
"""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

BRAINANA = Path("/home/star/github/brainana")
ATLAS = BRAINANA / "template_zoo/atlas/ARM/atlas-ARM2_space-NMT2Sym_res-05.nii.gz"

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--set", action="append", default=[], help="name:seg_dir:label_dir (evaluate_checkpoint *_pred.nii.gz)")
ap.add_argument("--arm-set", action="append", default=[], help="name:arm_dir (run_seg_step output)")
ap.add_argument("--lut", type=Path, required=True,
                help="atlas roiinfo (key, region, hemi, name), e.g. fastsurfer_nn/atlas/atlas-ARM2/atlas-ARM2_roiinfo.txt")
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()

lut = pd.read_csv(a.lut, sep=None, engine="python")
cortex = set(lut.loc[lut["region"].astype(str) == "cortex", "key"].astype(int))
names = dict(zip(lut["key"].astype(int), lut["hemi"].astype(str) + "-" + lut["name"].astype(str)))
A = np.asarray(nib.load(ATLAS).dataobj).astype(np.int64)
ids, cnt = np.unique(A[A > 0], return_counts=True)
tshare = dict(zip(ids.tolist(), (cnt / cnt.sum()).tolist()))


def ratios(f: Path) -> dict[int, float]:
    S = np.asarray(nib.load(f).dataobj).astype(np.int64)
    i, c = np.unique(S[S > 0], return_counts=True)
    share = dict(zip(i.tolist(), (c / c.sum()).tolist()))
    return {k: share.get(k, 0.0) / tshare[k] for k in tshare if k in cortex}


def low(r: dict[int, float]) -> tuple[float, str]:
    k = min(r, key=r.get)
    return r[k], names.get(k, str(k))


rows, per_label = [], []
for spec in a.set:
    name, seg_dir, lab_dir = spec.split(":")
    for f in sorted(Path(seg_dir).glob("*_pred.nii.gz")):
        stem = f.name[: -len("_pred.nii.gz")]
        r = ratios(f)
        m, lab = low(r)
        row = dict(set=name, session=stem, min_ratio=m, label=lab)
        lf = sorted(Path(lab_dir).glob(f"{stem}_*.nii.gz"))
        if lf:
            rl = ratios(lf[0])
            row["label_min_ratio"], row["label_label"] = low(rl)
            k = min(r, key=r.get)
            row["label_ratio_same_label"] = rl.get(k)
        rows.append(row)
        per_label.append(dict(set=name, session=stem, **{names.get(k, str(k)): v for k, v in r.items()}))
for spec in a.arm_set:
    name, arm_dir = spec.split(":")
    for f in sorted(Path(arm_dir).glob("sub-*/anat/*_desc-brain_atlasARM2.nii.gz")):
        r = ratios(f)
        m, lab = low(r)
        rows.append(dict(set=name, session=f.parts[-3], min_ratio=m, label=lab))
        per_label.append(dict(set=name, session=f.parts[-3], **{names.get(k, str(k)): v for k, v in r.items()}))
df = pd.DataFrame(rows).sort_values("min_ratio")
df.to_csv(a.out, sep="\t", index=False)
pd.DataFrame(per_label).to_csv(a.out.with_name(a.out.stem + "_per_label.tsv"), sep="\t", index=False)
for s, g in df.groupby("set"):
    q = g["min_ratio"].quantile([0, 0.05, 0.5]).round(3).tolist()
    print(f"{s:12s} n={len(g):3d} min cortical ratio: min {q[0]} p5 {q[1]} median {q[2]}")
print(df.head(15).to_string(index=False))
