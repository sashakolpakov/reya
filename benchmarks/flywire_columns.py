"""Evaluation-only protocerebral bridge glomeruli in two right-side cohorts.

Use the FlyWire v783 community labels by Dustin Garner (Sung Soo Kim Lab)
and the hemibrain v1.2.1 instance names. A unique cell type and glomerulus
combination is an anatomical proxy. It cannot establish individual homology.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
from pathlib import Path
import re

import numpy as np

from benchmarks import benchmark_hemibrain as hb
from benchmarks.benchmark_faust_registrations import _sha256

URL = (
    "https://storage.googleapis.com/flywire-data/codex/data/fafb/783/"
    "labels.csv.gz?generation=1750685673369295"
)
SHA256 = "bdd4eafab2bfe30540256c84ea1513e4b1877c0c4cf03f919204b4eafae5868e"

# Canonical names are the hemibrain types used in both Somata tables.
_FLY_TYPES = {"EPG": "EPG", "PEG": "PEG", "PEN1": "PEN_a(PEN1)", "PEN2": "PEN_b(PEN2)"}
_HB_TYPES = {
    "EPG(PB08)": "EPG", "PEG(PB07)": "PEG",
    "PEN_a(PB06a)": "PEN_a(PEN1)", "PEN_b(PB06b)": "PEN_b(PEN2)",
}


def _unique(cells, records, names):
    if cells.ids is None:
        raise ValueError("column scoring requires neuron IDs")
    index = {str(key): i for i, key in enumerate(cells.ids)}
    if "" in index or len(index) != len(cells.ids) or len(index) != len(cells.cell_type):
        raise ValueError("expected one unique ID per cell")
    frequency = Counter(cells.cell_type)
    by_cell, by_site = defaultdict(set), defaultdict(set)
    for identifier, annotation in records:
        i = index.get(identifier)
        if i is None:
            continue
        name, _, site = annotation.rpartition("_")
        if name not in names or not re.fullmatch(r"[LR][1-9]", site):
            continue
        key = names[name], site
        by_cell[i].add(key)
        by_site[key].add(i)

    result = {}
    for key, rows in by_site.items():
        kind, site = key
        if len(rows) == 1 and site.startswith("R") and frequency[kind] > 1:
            (i,) = rows
            if len(by_cell[i]) == 1 and cells.cell_type[i] == kind:
                result[key] = i
    return result


def column_pairs(labels_path: Path, hemibrain_path: Path, src, dst) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned query and answer indices without restricting the candidate pool."""
    for path, digest in ((labels_path, SHA256), (hemibrain_path, hb.SHA256)):
        if _sha256(path) != digest:
            raise ValueError(f"SHA-256 mismatch for {path}")
    with gzip.open(labels_path, "rt", encoding="utf-8", newline="") as stream:
        # The older semicolon-delimited labels use opposite side letters.
        records = (
            (r["root_id"], r["label"]) for r in csv.DictReader(stream)
            if r["date_created"].startswith("2023-10-12 ")
        )
        left = _unique(src, records, _FLY_TYPES)
    with hemibrain_path.open(encoding="utf-8", newline="") as stream:
        records = ((r["bodyId"], r["instance"]) for r in csv.DictReader(stream))
        right = _unique(dst, records, _HB_TYPES)
    keys = sorted(left.keys() & right.keys())
    if not keys:
        raise ValueError("no shared unique glomeruli in repeated cell types")
    return np.array([left[key] for key in keys]), np.array([right[key] for key in keys])
