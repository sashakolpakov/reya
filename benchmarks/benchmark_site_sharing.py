#!/usr/bin/env python3
"""Share endpoint evidence across two fixed site searches before assignment.

Uses the same nine local tables and adaptive positions as benchmark_site_density.
All methods see the same candidate union. Read evaluation pairs only after ranking.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_site_density as study
from benchmarks.benchmark_faust_registrations import _sha256, _write_json
from reya import _point_sites, pointcloud as pc

panel, sites = study.panel, study.sites
CUTOFF = panel.expansion.CUTOFF
CONTRASTS = [
    ("sharing", "adaptive"),
    ("peak_support", "adaptive_support"),
    ("scores_support", "adaptive_support"),
    ("sharing_support", "adaptive_support"),
    ("sharing_support", "scores_support"),
]


def rank(short, wide, current, left, right):
    """Separate the change in confidence from the change in assignment."""
    a, b = short.weights, wide.weights
    mean = (a + b) * .5
    baseline = pc.rank_site_weights(mean, mode="occupancy")
    arms = {
        "adaptive": baseline,
        "peak": panel.peak_scores(baseline[0], a, b, mean),
        "scores": _point_sites._shared_scores(
            baseline[0], short, wide, _point_sites._shared_weights(short, wide),
        ),
        "sharing": pc.rank_site_consensus(short, wide),
    }
    rankings = {key: arms[key] for key in ("adaptive", "sharing")}
    for key, ranking in arms.items():
        rankings[key + "_support"] = study.supported(ranking, current, left, right)
    return rankings, {"short": a.nnz, "wide": b.nnz, "consensus": mean.nnz}


def _present(matrix, i, j):
    if not len(i):
        return np.empty(0, dtype=bool)
    return np.asarray(matrix[i, j]).ravel() > 0


def exclusive_edges(wide, current, i, j):
    """Reciprocal in the wide search and missing at least one short direction."""
    p, q = current
    return _present(wide, i, j) & ~(_present(p, i, j) & _present(q, j, i))


def _write_exclusive(path, scores, hits, subset):
    """Include all labeled exclusive decisions, grouping equal thresholds."""
    levels, sizes = np.unique(-scores, return_counts=True)
    ends = sizes.cumsum() - 1
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("score", "accepted", "correct", "wide_only"))
        writer.writerows(zip(-levels, ends + 1, hits.cumsum()[ends], (hits & subset).cumsum()[ends]))


def evaluate(ref, labels, original, current, wide, rankings, group, directory=None):
    """Distinguish a fixed reference subset from all predictions absent in the short search."""
    result = panel.evaluate(ref, labels, original, current, rankings, group, directory,
                            contrasts=CONTRASTS)
    i, j = ref
    only = ~panel.expansion._support(ref, original) & exclusive_edges(wide, current, i, j)
    result["wide_only"] = int(only.sum())
    truth = np.full(wide.shape[0], -1, dtype=np.intp)
    truth[i] = j
    subset = np.zeros(len(truth), dtype=bool)
    subset[i] = only
    for name, (pairs, values) in rankings.items():
        r, c = pairs.T
        hit = truth[r] == c
        chosen = values >= CUTOFF
        # Count every accepted wide-only prediction on a labeled source,
        # including errors where the true target was in the short search.
        exclusive = exclusive_edges(wide, current, r, c)
        labeled = exclusive & (truth[r] >= 0)
        accepted = labeled & chosen
        if directory is not None:
            _write_exclusive(directory / f"{group}-{name}-exclusive.csv",
                             values[labeled], hit[labeled], subset[r[labeled]])
        result[name].update(
            assigned_wide_only=int((hit & subset[r]).sum()),
            accepted_wide_only=int((hit & subset[r] & chosen).sum()),
            exclusive_correct=int((hit & accepted).sum()),
            exclusive_accepted=int(accepted.sum()),
        )
    return result


def benchmark(data, directory=None):
    fly, hemi, src, dst, f, g, left, right = panel.inputs(data)
    original, current, short, wide, spatial, _ = study.prepare(
        src.xyz, dst.xyz, f, g, left, right,
        sites.flywire_sites.load(data / sites.SOURCE_SITES, src.ids),
        sites.hemibrain_sites.load(data / sites.TARGET_SITES, dst.ids),
    )
    print("Balancing and sharing evidence", file=sys.stderr, flush=True)
    shape = current[0].shape
    coords = _point_sites._positions(shape, *spatial["adaptive"])
    a, b = (_point_sites._spatial_balance(edges, shape, sites.SPACING, coords, return_slack=True)
            for edges in (short, wide))
    rankings, edges = rank(a, b, current, left, right)
    groups = {
        key: evaluate(ref, src.cell_type, original, current, b.weights, rankings, key, directory)
        for key, ref in panel.references(data, fly, hemi, src, dst).items()
    }
    report = study.report(src, dst, groups, edges, Path(__file__),
                          "Share endpoint slack across independently balanced site searches.")
    report["helpers_sha256"][Path(study.__file__).name] = _sha256(Path(study.__file__))
    report["population_exclusive_accepted"] = {
        key: int((exclusive_edges(b.weights, current, *pairs.T) & (scores >= CUTOFF)).sum())
        for key, (pairs, scores) in rankings.items()
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--curves", type=Path, help="Write one CSV per ranking and proxy set.")
    args = parser.parse_args(argv)
    if args.output and args.output.resolve() in {(args.data / name).resolve() for name in sites.FILES}:
        parser.error("--output cannot overwrite inputs")
    print(_write_json(args.output, benchmark(args.data, args.curves)), end="")


if __name__ == "__main__":
    main()
