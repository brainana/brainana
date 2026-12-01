"""Subject-name helpers shared by data prep, training and evaluation.

Training subjects are image stems such as ``site-ohsu_sub-032217_ses-002_run-1_T1w``.
"""

from __future__ import annotations

from pathlib import Path


def site_of(subject: str) -> str:
    """'site-ohsu_sub-032217_ses-002_T1w' -> 'site-ohsu'; names without a site prefix -> 'unknown'."""
    return subject.split("_", 1)[0] if subject.startswith("site-") else "unknown"


def animal_key(stem: str) -> str:
    """'site-ohsu_sub-032217_ses-002_run-1_T1w' -> 'site-ohsu_sub-032217'."""
    parts = stem.split("_")
    sub = next((p for p in parts if p.startswith("sub-")), parts[0])
    site = parts[0] if parts[0].startswith("site-") else ""
    return f"{site}_{sub}" if site else sub


def read_age_bins(path: str | Path | None) -> dict[str, str]:
    """``age_bins.tsv`` (written by the data prep: subject, age, age_bin) -> {subject: age_bin}.

    Missing file -> {}; rows with age_bin "n/a" are left out.
    """
    if not path:
        return {}
    path = Path(path)
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) >= 3 and parts[2] != "n/a":
            out[parts[0]] = parts[2]
    return out
