"""Evaluation-only type and hemilineage proxies for FlyWire and hemibrain.

A unique combination within a repeated type can distinguish members of
that type. The annotations cannot establish individual identity across flies.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from benchmarks import benchmark_flywire as fw
from benchmarks import benchmark_hemibrain as hb
from benchmarks.benchmark_faust_registrations import _sha256


def _unique(path, cells, id_column, delimiter):
    if cells.ids is None:
        raise ValueError("lineage scoring requires neuron IDs")
    index = {str(key): i for i, key in enumerate(cells.ids)}
    if "" in index or len(index) != len(cells.ids) or len(index) != len(cells.cell_type):
        raise ValueError("expected one unique ID per cell")
    frequency = Counter(cells.cell_type)
    groups = defaultdict(list)
    seen = set()
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter=delimiter):
            i = index.get(row[id_column])
            if i is None:
                continue
            if i in seen:
                raise ValueError(f"duplicate cohort ID in {path}")
            seen.add(i)
            kind = cells.cell_type[i]
            lineage = row["ito_lee_hemilineage"].strip()
            if kind and frequency[kind] > 1 and lineage not in ("", "putative_primary"):
                groups[kind, lineage].append(i)
    if len(seen) != len(index):
        raise ValueError(f"missing cohort ID in {path}")
    return {key: rows[0] for key, rows in groups.items() if len(rows) == 1}


def lineage_pairs(fly: Path, hemi: Path, src, dst) -> tuple[np.ndarray, np.ndarray]:
    """Return pairs with a unique shared type and Ito-Lee hemilineage.

    Count each type in the full cohort, including cells with no known
    hemilineage. Require at least two cells of that type on each side.
    """
    for path, digest in ((fly, fw.SHA256), (hemi, hb.SHA256)):
        if _sha256(path) != digest:
            raise ValueError(f"SHA-256 mismatch for {path}")
    left = _unique(fly, src, "root_id", "\t")
    right = _unique(hemi, dst, "bodyId", ",")
    keys = sorted(left.keys() & right.keys())
    if not keys:
        raise ValueError("no shared unique hemilineages in repeated cell types")
    return np.array([left[key] for key in keys]), np.array([right[key] for key in keys])
