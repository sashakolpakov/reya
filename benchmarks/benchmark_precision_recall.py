#!/usr/bin/env python3
"""Compare one-way and reciprocal cell matching on partial observations.

Replay the independent-count trials and repeat with new random seeds on the
same reconstruction. Each proposed match to an absent partner is an error.
See docs/point-clouds.rst for attribution and interpretation.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_flywire as fw
from benchmarks import benchmark_flywire_identity as original
from benchmarks import benchmark_partial_identity as partial
from benchmarks import benchmark_synapse_features as panel
from benchmarks import synapse_features as syn
from benchmarks.benchmark_faust_registrations import _sha256, _write_json
from reya._point_features import _supported_scores
from reya.pointcloud import (
    match_point_features, rank_point_pairs, register_point_clouds, supported_point_pairs,
)

TRIALS = {"replay": partial.TRIALS["independent"], "fresh": (21, 22, 23)}
CUTOFF = 18.0
STRICT_CUTOFF = 20.0


def curve(scores, correct, positives, *, reference=None, missing=None, output=None):
    """Compute non-interpolated average precision against all true pairs."""
    # Include whole score ties. Their internal order must not affect precision.
    order = np.argsort(-scores, kind="stable")
    ends = np.flatnonzero(np.diff(scores[order]) != 0)
    if len(order):
        ends = np.append(ends, len(order) - 1)
    thresholds = scores[order[ends]]
    accepted = ends + 1
    hits = np.cumsum(correct[order])[ends]
    precision = hits / accepted
    recall = hits / positives
    if output is not None:
        absent = np.cumsum(missing[order])[ends]
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("score", "accepted", "correct", "precision", "recall", "accepted_missing"))
            writer.writerows(zip(thresholds, accepted, hits, precision, recall, absent))

    def point(k):
        return {"score": float(thresholds[k]), "accepted": int(accepted[k]),
                "correct": int(hits[k]), "precision": float(precision[k]), "recall": float(recall[k])}

    def at_precision(floor):
        valid = np.flatnonzero(precision >= floor)
        return point(valid[-1]) if len(valid) else None

    result = {
        "average_precision": float(np.dot(np.diff(hits, prepend=0), precision) / positives),
        "all": point(-1) if len(hits) else None,
        "at_precision": {str(p): at_precision(p) for p in (0.95, 0.98, 0.99, 0.995)},
    }
    if reference is not None:
        result["at_previous_precision"] = at_precision(reference["correct"] / reference["accepted"])
        valid = np.flatnonzero(hits >= reference["correct"])
        result["at_previous_recall"] = (
            point(valid[precision[valid].argmax()]) if len(valid) else None
        )
    return result


def trial(cells, contacts, seed):
    rng = np.random.default_rng(seed)
    left, right = partial.samples(contacts, "independent", rng)
    x, cx, a, src = original.observation(cells.xyz, contacts, left, rng)
    y, cy, b, dst = original.observation(cells.xyz, contacts, right, rng)
    f, a = original.measurements(cx, a, 1)
    g, b = original.measurements(cy, b, 1)
    fit = register_point_clouds(x, y, seed=seed, k=fw.K).refine()
    forward = match_point_features(
        fit.aligned_source, y, f, g, source_graph=a, target_graph=b, k=fw.K, **partial.OPTIONS,
    )
    backward = match_point_features(
        fit.aligned_target, x, g, f, source_graph=b, target_graph=a, k=fw.K, **partial.OPTIONS,
    )
    previous = supported_point_pairs(forward, a, b, **partial.FILTER)
    # The old filter has two gates. Rank its unrestricted winners by the
    # same product it uses to resolve collisions, and report both gates separately.
    one_way, quality = _supported_scores(forward, a, b, 0, 0)
    pairs, scores = rank_point_pairs(forward, backward, a, b)

    absent = ~np.isin(src, dst)

    def grade(proposed, weights):
        i, j = proposed.T
        return weights, src[i] == dst[j], absent[i]

    record = {
        "seed": seed, "previous": partial.retention(previous, src, dst),
        "reciprocal": partial.retention(pairs[scores >= CUTOFF], src, dst),
        "strict": partial.retention(pairs[scores >= STRICT_CUTOFF], src, dst),
    }
    return record, {"one_way": grade(one_way, quality), "reciprocal": grade(pairs, scores)}


def pool(trials, group, directory):
    def total(method):
        return {key: sum(row[method][key] for row, _ in trials) for key in trials[0][0][method]}

    previous = total("previous")
    curves = {}
    for name in ("one_way", "reciprocal"):
        scores, correct, missing = map(np.concatenate, zip(*(v[name] for _, v in trials)))
        path = None if directory is None else directory / f"{group}-{name}.csv"
        curves[name] = curve(scores, correct, previous["present"], reference=previous,
                             missing=missing, output=path)
    return {"records": [row for row, _ in trials], "previous": previous,
            "reciprocal": total("reciprocal"), "strict": total("strict"), "curves": curves}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--curves", type=Path, help="Write complete pooled threshold tables here.")
    args = parser.parse_args(argv)
    fly = args.data / "flywire/annotations.tsv"
    graph = args.data / "connectivity/connections.csv.gz"
    if args.output and args.output.resolve() in {fly.resolve(), graph.resolve()}:
        parser.error("--output cannot overwrite inputs")
    cells = fw.load(fly, super_class="central")[1]
    contacts = original.edges(graph, cells.ids)
    groups = {}
    for group, seeds in TRIALS.items():
        trials = []
        for seed in seeds:
            trials.append(trial(cells, contacts, seed))
            print(group, trials[-1][0], file=sys.stderr, flush=True)
        groups[group] = pool(trials, group, args.curves)
    report = {
        "purpose": "Exact identities under independent perturbations of one reconstruction.",
        "flywire": {"url": fw.SOURCE, "sha256": fw.SHA256},
        "connections": {"url": syn.FLY_EDGES_URL, "sha256": syn.FLY_EDGES_SHA256},
        "population": len(cells.xyz), "noise_sd_um": original.NOISE_UM,
        "retained_fraction": original.KEEP, "independent_edge_dropout": partial.DROP,
        "k": fw.K, "partner_options": partial.OPTIONS, "previous_filter": partial.FILTER,
        "reciprocal_cutoff": CUTOFF, "strict_cutoff": STRICT_CUTOFF, "groups": groups,
        "environment": fw.environment(Path(__file__)),
        "helpers_sha256": {
            Path(mod.__file__).name: _sha256(Path(mod.__file__))
            for mod in (fw, syn, panel, original, partial)
        },
    }
    print(_write_json(args.output, report), end="")


if __name__ == "__main__":
    main()
