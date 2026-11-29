"""Compare two segmentation arms that differ only in the models (run_seg_arm.sh, or two
full pipeline runs with --subdir preprocessed).

Per subject: Dice between the arms' space-T1w_desc-brain_atlas<A> (parcellation, mean per label)
and desc-brain_mask (mask), each arm's mask QC from the mask sidecar (volume, mask/template
ratio, template-prior Dice and missed brain, CNN passes), and, with --gt, each arm's Dice
against manual/template labels (score_labels.py). --noise gives the Dice between two runs of the
same models (the noise floor) for the summary. Writes <root>/<name>.tsv, <root>/<name>.md and,
unless --no-figures, side-by-side figures <root>/QC/<sub>.png (QC/index.md, lowest agreement first).

    python compare_arms.py --root .../seg_model_compare --a shipped --b v4 --subdir "" \
        --participants .../dataset_T1w/participants.tsv --gt .../labels_score.tsv --noise .../sanity.tsv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


def agreement(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    ma, mb = a != 0, b != 0
    brain = 2 * (ma & mb).sum() / max(int(ma.sum() + mb.sum()), 1)
    u = np.union1d(np.unique(a), np.unique(b))
    ia, ib = np.searchsorted(u, a), np.searchsorted(u, b)
    inter = np.bincount(ia[a == b], minlength=len(u))
    size = np.bincount(ia.ravel(), minlength=len(u)) + np.bincount(ib.ravel(), minlength=len(u))
    keep = (u != 0) & (size > 0)
    return float(brain), float((2 * inter[keep] / size[keep]).mean())


def md_table(df: pd.DataFrame) -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.3f}"
        return "" if v is None else str(v)
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    return head + "\n" + "\n".join("| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False))


def find(anat: Path, pattern: str) -> Path | None:
    hits = sorted(anat.glob(pattern))
    return hits[0] if hits else None


def mask_qc(js: Path | None) -> dict:
    if js is None or not js.exists():
        return {}
    d = json.loads(js.read_text())
    tp = d.get("TemplatePrior") or {}
    return dict(mask_cm3=d.get("MaskVolumeCm3"), mask_ratio=d.get("MaskToTemplateBrainRatio"),
                undersized=d.get("MaskUndersized"), passes=d.get("SegmentationPasses"),
                tpl_dice=tp.get("TemplateDice"), missed_cm3=tp.get("MissedCm3"))


def colors(n: int = 4096) -> np.ndarray:
    rng = np.random.default_rng(7)
    c = rng.uniform(0.15, 1.0, (n, 4))
    c[:, 3] = 1
    c[0] = 0
    return c


def figure(img: Path, segs: dict[str, Path], out: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    im = np.asarray(nib.load(img).dataobj, dtype=np.float32)
    lab = {k: np.asarray(nib.load(v).dataobj).astype(np.int64) for k, v in segs.items()}
    ref = next(iter(lab.values()))
    nz = np.argwhere(ref > 0) if (ref > 0).any() else np.argwhere(np.ones_like(ref))
    lo, hi = nz.min(0), nz.max(0)
    vmax = np.percentile(im[ref > 0], 99) if (ref > 0).any() else np.percentile(im, 99)
    lut = colors(int(max(v.max() for v in lab.values())) + 1)
    arms = list(lab)
    fig, axes = plt.subplots(3 * len(arms), 3, figsize=(9, 3 * 3 * len(arms) * 0.95))
    for ax_i in range(3):
        for j, f in enumerate((0.35, 0.5, 0.65)):
            idx = int(lo[ax_i] + f * (hi[ax_i] - lo[ax_i]))
            for k, arm in enumerate(arms):
                sl = [slice(None)] * 3
                sl[ax_i] = idx
                bg = np.rot90(im[tuple(sl)])
                lb = np.rot90(lab[arm][tuple(sl)])
                a = axes[ax_i * len(arms) + k, j]
                a.imshow(bg, cmap="gray", vmin=0, vmax=vmax)
                rgba = lut[lb]
                rgba[..., 3] = np.where(lb > 0, 0.45, 0)
                a.imshow(rgba)
                a.set_xticks([]), a.set_yticks([])
                if j == 0:
                    a.set_ylabel(f"{arm}\n{'xyz'[ax_i]}={idx}", fontsize=8)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--a", default="shipped")
    ap.add_argument("--b", default="v4")
    ap.add_argument("--root-a", type=Path, help="arm a folder if not <root>/<a>")
    ap.add_argument("--subdir", default="", help="'preprocessed' for full pipeline output folders")
    ap.add_argument("--name", default="summary", help="output base name (<name>.tsv / <name>.md)")
    ap.add_argument("--participants", type=Path)
    ap.add_argument("--gt", type=Path, help="score_labels.py table (Dice vs labels per arm)")
    ap.add_argument("--noise", type=Path, help="a <name>.tsv from two runs of the same models")
    ap.add_argument("--atlas", default="ARM2")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()

    meta = pd.read_csv(a.participants, sep="\t").set_index("participant_id") if a.participants else None
    pa = (a.root_a or a.root / a.a) / a.subdir
    pb = a.root / a.b / a.subdir
    subs = sorted({p.name for p in pa.glob("sub-*") if p.is_dir()} | {p.name for p in pb.glob("sub-*") if p.is_dir()})
    if meta is not None:
        subs = sorted(meta.index)
    rows = []
    for sub in subs:
        r = dict(subject=sub)
        if meta is not None and sub in meta.index:
            r.update(dataset=meta.loc[sub, "dataset"], v4_status=meta.loc[sub, "v4_status"])
        seg, mask, img = {}, {}, None
        for arm, root in ((a.a, pa), (a.b, pb)):
            anat_dirs = sorted((root / sub).glob("**/anat"))
            anat = anat_dirs[0] if anat_dirs else root / sub / "anat"
            s = find(anat, f"*space-T1w_desc-brain_atlas{a.atlas}.nii.gz")
            m = find(anat, "*space-T1w_desc-brain_mask.nii.gz")
            q = mask_qc(find(anat, "*space-T1w_desc-brain_mask.json"))
            r.update({f"{k}_{arm}": v for k, v in q.items()})
            r[f"ok_{arm}"] = s is not None
            if s is not None:
                seg[arm] = s
            if m is not None:
                mask[arm] = m
            img = img or find(anat, "*desc-conform_T1w.nii.gz") or find(anat, "*space-T1w_desc-preproc_T1w.nii.gz")
        if len(seg) == 2:
            x, y = nib.load(seg[a.a]), nib.load(seg[a.b])
            if x.shape == y.shape and np.allclose(x.affine, y.affine, atol=1e-3):
                _, r["label_dice"] = agreement(np.asarray(x.dataobj).astype(np.int64),
                                               np.asarray(y.dataobj).astype(np.int64))
                if len(mask) == 2:
                    r["mask_dice"], _ = agreement(np.asarray(nib.load(mask[a.a]).dataobj) > 0,
                                                  np.asarray(nib.load(mask[a.b]).dataobj) > 0)
            else:
                r["note"] = "grids differ"
            if not a.no_figures and img is not None:
                figure(img, seg, a.root / "QC" / f"{sub}.png",
                       f"{sub}  {r.get('dataset', '')} ({r.get('v4_status', '')})  "
                       f"parcellation {r.get('label_dice', float('nan')):.3f}  mask {r.get('mask_dice', float('nan')):.3f}")
        rows.append(r)
        print(sub, {k: r.get(k) for k in ("label_dice", "mask_dice", f"tpl_dice_{a.a}", f"tpl_dice_{a.b}")}, flush=True)

    df = pd.DataFrame(rows)
    for k in ("mask_cm3", "tpl_dice", "missed_cm3"):
        if f"{k}_{a.a}" in df and f"{k}_{a.b}" in df:
            df[f"{k}_diff"] = pd.to_numeric(df[f"{k}_{a.b}"]) - pd.to_numeric(df[f"{k}_{a.a}"])
    if "mask_cm3_diff" in df:
        df["mask_change_pct"] = 100 * df["mask_cm3_diff"] / pd.to_numeric(df[f"mask_cm3_{a.a}"])
    if f"passes_{a.a}" in df:
        df["passes_differ"] = df[f"passes_{a.a}"] != df[f"passes_{a.b}"]
    if a.gt and a.gt.exists():
        gt = pd.read_csv(a.gt, sep="\t")
        gt = gt.pivot_table(index="subject", columns="arm", values=["gt_label_dice", "gt_mask_dice"])
        gt.columns = [f"{v}_{arm}" for v, arm in gt.columns]
        df = df.merge(gt, left_on="subject", right_index=True, how="left")
    df = df.sort_values("label_dice", na_position="first") if "label_dice" in df else df
    df.to_csv(a.root / f"{a.name}.tsv", sep="\t", index=False)

    n_both = int((df[f"ok_{a.a}"] & df[f"ok_{a.b}"]).sum())
    lines = [f"# Segmentation models: {a.a} vs {a.b}", "", f"{len(df)} subjects; segmented by both: {n_both}", ""]
    for arm, root in ((a.a, pa), (a.b, pb)):
        miss = df.loc[~df[f"ok_{arm}"], "subject"].tolist()
        lines.append(f"- **{arm}** failed/missing: {', '.join(miss) or 'none'}")
        ff = root / "failures.tsv"
        if ff.exists():
            for line in ff.read_text().splitlines()[1:]:
                lines.append(f"  - {line}")
    if a.noise and a.noise.exists():
        nz = pd.read_csv(a.noise, sep="\t")
        lines += ["", f"Noise floor (same models, two runs; n={nz['label_dice'].notna().sum()}): parcellation Dice "
                  f"median {nz['label_dice'].median():.4f} (min {nz['label_dice'].min():.4f}), mask Dice median "
                  f"{nz['mask_dice'].median():.4f} (min {nz['mask_dice'].min():.4f}). Differences between the arms "
                  "below this level are run-to-run noise, not the models."]
    lines += ["", f"{a.b} vs {a.a}: parcellation Dice median {df['label_dice'].median():.3f}, "
              f"mask Dice median {df['mask_dice'].median():.3f}" if "mask_dice" in df else ""]
    if f"gt_label_dice_{a.a}" in df and f"gt_label_dice_{a.b}" in df:
        g = df.dropna(subset=[f"gt_label_dice_{a.a}", f"gt_label_dice_{a.b}"])
        d = g[f"gt_label_dice_{a.b}"] - g[f"gt_label_dice_{a.a}"]
        dm = g[f"gt_mask_dice_{a.b}"] - g[f"gt_mask_dice_{a.a}"]
        lines += ["", f"## Against labels (n={len(g)}; QC'd template-atlas labels, scanner space)", "",
                  f"- parcellation Dice: {a.a} {g[f'gt_label_dice_{a.a}'].mean():.4f}, {a.b} "
                  f"{g[f'gt_label_dice_{a.b}'].mean():.4f}; {a.b} better on {(d > 0).sum()}/{len(g)} "
                  f"(mean {d.mean():+.4f}, min {d.min():+.4f})",
                  f"- brain mask Dice: {a.a} {g[f'gt_mask_dice_{a.a}'].mean():.4f}, {a.b} "
                  f"{g[f'gt_mask_dice_{a.b}'].mean():.4f}; {a.b} better on {(dm > 0).sum()}/{len(g)}",
                  "- by v4 split status: " + "; ".join(
                      f"{k} n={len(v)} {d[v.index].mean():+.4f}" for k, v in g.groupby("v4_status"))]
    lines += ["", "## Label-free mask checks (all subjects)", "",
              "Template-prior Dice = mask vs the registered template brain (higher is better); missed = brain "
              "the template finds outside the mask (cm3, lower is better); passes = 2 when the first CNN pass "
              "missed brain and the N4 second pass ran.", ""]
    if f"tpl_dice_{a.a}" in df:
        t = df[[f"tpl_dice_{a.a}", f"tpl_dice_{a.b}", "tpl_dice_diff"]].apply(pd.to_numeric)
        lines.append(f"- mean template-prior Dice: {a.a} {t.iloc[:, 0].mean():.4f}, {a.b} {t.iloc[:, 1].mean():.4f}; "
                     f"{a.b} higher on {(t['tpl_dice_diff'] > 0).sum()}, lower on {(t['tpl_dice_diff'] < 0).sum()}")
        flag = df[(pd.to_numeric(df["tpl_dice_diff"]) < -0.01) | (pd.to_numeric(df.get("mask_change_pct", 0)).abs() > 5)
                  | df.get("passes_differ", False)]
        lines.append(f"- look at these first (template Dice down > 0.01, mask volume change > 5%, or passes differ): "
                     f"{', '.join(flag['subject']) or 'none'}")
    cols = ["subject", "dataset", "v4_status", "label_dice", "mask_dice",
            f"gt_label_dice_{a.a}", f"gt_label_dice_{a.b}", f"gt_mask_dice_{a.a}", f"gt_mask_dice_{a.b}",
            f"tpl_dice_{a.a}", f"tpl_dice_{a.b}", f"missed_cm3_{a.a}", f"missed_cm3_{a.b}",
            f"mask_cm3_{a.a}", f"mask_cm3_{a.b}", "mask_change_pct", f"passes_{a.a}", f"passes_{a.b}"]
    cols = [c for c in cols if c in df]
    lines += ["", "## Per subject (lowest parcellation agreement first)", "", md_table(df[cols])]
    (a.root / f"{a.name}.md").write_text("\n".join(lines) + "\n")
    if not a.no_figures:
        idx = ["# QC figures: top = " + a.a + ", bottom = " + a.b + " (lowest agreement first)", ""] + [
            f"- [{s}]({s}.png) parcellation {d:.3f}" for s, d in zip(df["subject"], df.get("label_dice", [np.nan] * len(df)))
            if (a.root / "QC" / f"{s}.png").exists()]
        (a.root / "QC" / "index.md").write_text("\n".join(idx) + "\n")
    print(f"wrote {a.root / (a.name + '.md')}")


if __name__ == "__main__":
    main()
