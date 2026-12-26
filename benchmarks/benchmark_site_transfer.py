#!/usr/bin/env python3
"""Compare reciprocal graph and synapse location rankings across specimens.

Inputs are local copies of the pinned releases. See docs/point-clouds.rst
for credits and the limitations of the anatomical and morphology proxies.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_cross_precision as cross
from benchmarks import benchmark_flywire as fw
from benchmarks import benchmark_hemibrain as hb
from benchmarks import benchmark_precision_recall as pr
from benchmarks import benchmark_synapse_features as panel
from benchmarks import flywire_columns as columns
from benchmarks import flywire_sites, hemibrain_sites
from benchmarks import morphology_proxies as morphology
from benchmarks import synapse_features as syn
from benchmarks.benchmark_faust_registrations import _sha256, _write_json
from reya import pointcloud

SOURCE_SITES = "transfer/synapse_coordinates.csv.gz"
TARGET_SITES = "transfer/hemibrain-sites.feather"
FILES = {
    **cross.FILES,
    SOURCE_SITES: (flywire_sites.URL, flywire_sites.SHA256),
    TARGET_SITES: (hemibrain_sites.URL, hemibrain_sites.SHA256),
}
SPACING = 10.0
CUTOFF = 0.85
FLOORS = (0.80, 0.85, 0.90, 0.91, 0.95)
SPLIT_PREFIX = "reya-cross-v1/"


def split(cell_type):
    """Assign every member of a type to development when its digest is even."""
    return sha256((SPLIT_PREFIX + cell_type).encode()).digest()[-1] % 2 == 0


def references(data, hemi, src, dst):
    i, j = morphology.morphology_pairs(data / cross.NBLAST, src, dst)
    dev = np.array([split(name) for name in src.cell_type[i]], dtype=bool)
    return {
        "morphology_development": (i[dev], j[dev]),
        "morphology_reserved": (i[~dev], j[~dev]),
        "morphology_all": (i, j),
        "singleton": fw.singleton_pairs(src, dst),
        "columns": columns.column_pairs(data / cross.LABELS, hemi, src, dst),
    }


def coverage(sites, count):
    result = {}
    present = []
    for name, (owners, _) in zip(("outgoing", "incoming"), sites, strict=True):
        mask = np.bincount(owners, minlength=count) > 0
        present.append(mask)
        result[name] = {"sites": len(owners), "cells": int(mask.sum())}
    result["both"] = int((present[0] & present[1]).sum())
    result["either"] = int((present[0] | present[1]).sum())
    return result


def predict(x, y, f, g, left, right, source_sites, target_sites):
    """Use the same two population-wide weighted maps for both rankings."""
    fit = pointcloud.register_point_clouds(x, y, orientation="either", k=fw.K).refine()
    p = pointcloud.match_point_features(
        fit.aligned_source, y, f, g, source_graph=left, target_graph=right, k=fw.K,
    )
    q = pointcloud.match_point_features(
        fit.aligned_target, x, g, f, source_graph=right, target_graph=left, k=fw.K,
    )
    def sites(channels):
        return pointcloud.rank_point_sites(
            p, q, source_sites[channels], target_sites[channels], spacing=SPACING,
            aligned_source=fit.aligned_source, target=y,
        )

    return {
        "previous": pointcloud.rank_point_pairs(p, q, left, right),
        "sites": sites(slice(1, 2)),
        "outgoing": sites(slice(0, 1)),
        "both": sites(slice(None)),
    }, (p, q)


def candidate_coverage(reference, forward, backward):
    """Count proxy pairs available before ranking or one-to-one selection."""
    i, j = reference
    a = np.asarray(forward[i, j]).ravel() > 0
    b = np.asarray(backward[j, i]).ravel() > 0
    return {
        "forward": int(a.sum()), "backward": int(b.sum()),
        "either": int((a | b).sum()), "reciprocal": int((a & b).sum()),
    }


def _curve(scores, hits, total, previous, path):
    """Add precision floors and a complete threshold table for these proxies."""
    summary = pr.curve(scores, hits, total, reference=previous)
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


def evaluate(reference, rankings, group, directory=None):
    """Restrict scored sources only after both full rankings have been made."""
    i, j = reference
    truth = dict(zip(i, j, strict=True))
    if not len(i) or len(truth) != len(i):
        raise ValueError("expected a nonempty proxy set with unique source indices")
    report = {"eligible": len(i), "curves": {}}
    previous = None
    for method in ("previous", "sites", "outgoing", "both"):
        if method not in rankings:
            continue
        cutoff = pr.CUTOFF if method == "previous" else CUTOFF
        pairs, scores = rankings[method]
        mask = np.isin(pairs[:, 0], i)
        values = scores[mask]
        hits = np.array([truth[s] == t for s, t in pairs[mask]], dtype=bool)
        keep = values >= cutoff
        accepted, correct = int(keep.sum()), int(hits[keep].sum())
        report[method] = {
            "accepted": accepted, "correct": correct,
            "precision": correct / accepted if accepted else None, "recall": correct / len(i),
        }
        if method == "previous" and accepted:
            previous = report[method]
        path = None if directory is None else directory / f"{group}-{method}.csv"
        report["curves"][method] = _curve(values, hits, len(i), previous, path)
    return report


def benchmark(data, directory=None):
    fly, hemi, table, edges, traced = panel.inputs(data, download=False)
    src = hb.unambiguous_types(fw.load(fly, type_column="hemibrain_type", super_class="central")[1])
    dst = hb.load(hemi)
    a, b, left, right, _ = syn.load_features(table, edges, traced, src.ids, dst.ids, cross=True)
    f, g = panel.descriptors(a, left)[1], panel.descriptors(b, right)[1]
    del a, b
    source = flywire_sites.load(data / SOURCE_SITES, src.ids)
    target = hemibrain_sites.load(data / TARGET_SITES, dst.ids)
    sites = {"source": coverage(source, len(src.xyz)), "target": coverage(target, len(dst.xyz))}
    ranked, maps = predict(src.xyz, dst.xyz, f, g, left, right, source, target)
    del f, g, left, right, source, target
    groups = {}
    for name, ref in references(data, hemi, src, dst).items():
        result = evaluate(ref, ranked, name, directory)
        result["candidate_coverage"] = candidate_coverage(ref, *maps)
        if name.startswith("morphology_"):
            result["type_count"] = len(set(src.cell_type[ref[0]]))
        groups[name] = result
    return {
        "purpose": "Cross-specimen ranking against separate proxy sets on the same two graphs.",
        "files": {name: {"url": url, "sha256": sha} for name, (url, sha) in FILES.items()},
        "source_count": len(src.xyz), "target_count": len(dst.xyz), "site_coverage": sites,
        "k": fw.K, "graph_mode": "weighted", "spacing_um": SPACING,
        "cutoffs": {"previous": pr.CUTOFF, "sites": CUTOFF},
        "site_channels": {"sites": ["incoming"], "outgoing": ["outgoing"],
                          "both": ["outgoing", "incoming"]},
        "development_split": f"SHA-256 of UTF-8 {SPLIT_PREFIX}<cell_type> is even",
        "groups": groups,
        "environment": {**fw.environment(Path(__file__)), "pyarrow": version("pyarrow")},
        "helpers_sha256": {
            Path(mod.__file__).name: _sha256(Path(mod.__file__))
            for mod in (fw, hb, syn, panel, columns, morphology, cross, pr, flywire_sites, hemibrain_sites)
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--curves", type=Path, help="Write one threshold CSV per method and proxy set.")
    args = parser.parse_args(argv)
    if args.output and args.output.resolve() in {(args.data / key).resolve() for key in FILES}:
        parser.error("--output cannot overwrite inputs")
    print(_write_json(args.output, benchmark(args.data, args.curves)), end="")


if __name__ == "__main__":
    main()
