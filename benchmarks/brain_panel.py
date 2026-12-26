"""Shared inputs, feature matches and reference metrics for the central-brain studies."""

import csv
from hashlib import sha256

import numpy as np

from benchmarks import benchmark_cross_precision as cross
from benchmarks import benchmark_flywire as fw
from benchmarks import benchmark_hemibrain as hb
from benchmarks import benchmark_precision_recall as pr
from benchmarks import benchmark_synapse_features as panel
from benchmarks import flywire_columns as columns
from benchmarks import flywire_lineage, morphology_proxies as morphology
from benchmarks import synapse_features as syn
from reya import pointcloud as pc

BACKGROUND = 0.05
NEIGHBORS = 128
FLOORS = (0.80, 0.85, 0.90, 0.91, 0.95)
SPLIT_PREFIX = "reya-cross-v1/"


def split(cell_type):
    """Assign every member of a type to development when its digest is even."""
    return sha256((SPLIT_PREFIX + cell_type).encode()).digest()[-1] % 2 == 0


def references(data, fly, hemi, src, dst):
    i, j = morphology.morphology_pairs(data / cross.NBLAST, src, dst)
    dev = np.array([split(name) for name in src.cell_type[i]], dtype=bool)
    return {
        "morphology_development": (i[dev], j[dev]),
        "morphology_reserved": (i[~dev], j[~dev]),
        "morphology_all": (i, j),
        "singleton": fw.singleton_pairs(src, dst),
        "lineage": flywire_lineage.lineage_pairs(fly, hemi, src, dst),
        "columns": columns.column_pairs(data / cross.LABELS, hemi, src, dst),
    }


def graph_maps(x, y, f, g, left, right):
    """Match measurements in both directions without an initial pose."""
    p = pc.match_point_features(x, y, f, g, source_graph=left, target_graph=right,
                                spatial_weight=0, k=fw.K)
    q = pc.match_point_features(y, x, g, f, source_graph=right, target_graph=left,
                                spatial_weight=0, k=fw.K)
    return p, q


def curve(scores, hits, total, path=None):
    """Add precision floors and a complete threshold table for these proxies."""
    summary = pr.curve(scores, hits, total)
    # Count all candidates tied at a score before computing either metric.
    levels, groups, counts = np.unique(-scores, return_inverse=True, return_counts=True)
    correct = np.bincount(groups[hits], minlength=len(levels)).cumsum()
    rows = [
        {"score": float(-level), "accepted": int(n), "correct": int(c),
         "precision": float(c / n), "recall": float(c / total)}
        for level, n, c in zip(levels, counts.cumsum(), correct)
    ]
    summary["at_precision"] = {
        str(p): next((row for row in reversed(rows) if row["precision"] >= p), None)
        for p in FLOORS
    }
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, ("score", "accepted", "correct", "precision", "recall"))
            writer.writeheader()
            writer.writerows(rows)
    return summary
