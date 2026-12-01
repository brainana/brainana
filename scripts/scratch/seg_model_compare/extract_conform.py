"""Copy each subject's ANAT_CONFORM output (desc-conform_T1w) out of a brainana run's work dir.

The trace (nextflow_reports/nextflow_trace.txt) maps 'ANAT_WF:ANAT_CONFORM (<sub>_<ses>)' to a
work-dir hash; the conformed image is the task's *_desc-conform_T1w.nii.gz. These are the exact
inputs ANAT_SKULLSTRIPPING received, so every model arm segments the same images.

    python extract_conform.py --run .../pipeline_shipped --out .../conform [--subjects sub-a sub-b]
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--run", type=Path, required=True, help="output root with preprocessed/ and preprocessed_wd/")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--subjects", nargs="*", help="participant ids to keep (default: all)")
a = ap.parse_args()

trace = pd.read_csv(a.run / "preprocessed/nextflow_reports/nextflow_trace.txt", sep="\t")
conf = trace[trace["name"].str.match(r"ANAT_WF:ANAT_CONFORM \(") & trace["status"].isin(["COMPLETED", "CACHED"])]
a.out.mkdir(parents=True, exist_ok=True)
done = set()
for _, r in conf.iterrows():
    tag = r["name"].split("(", 1)[1].rstrip(")")
    sub, ses = tag.rsplit("_", 1)
    pid = f"sub-{sub}"
    if a.subjects and pid not in a.subjects:
        continue
    pre, rest = r["hash"].split("/")
    hits = list((a.run / "preprocessed_wd/work" / pre).glob(f"{rest}*/*_desc-conform_T1w.nii.gz"))
    if len(hits) != 1:
        print(f"{pid}: {len(hits)} conform files in {r['hash']}, skipped")
        continue
    name = f"{pid}{'' if ses == 'null' else f'_ses-{ses}'}_desc-conform_T1w.nii.gz"
    shutil.copyfile(hits[0].resolve(), a.out / name)
    done.add(pid)
want = set(a.subjects or [])
print(f"{len(done)} conformed images -> {a.out}" + (f"; missing: {sorted(want - done)}" if want - done else ""))
