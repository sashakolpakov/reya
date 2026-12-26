#!/usr/bin/env python3
"""Evaluate fixed pair selectors on the full FlyWire to hemibrain match.

The three reference sets measure agreement with annotations or morphology.
They cannot establish individual homology. See docs/point-clouds.rst for
release terms and the origins of the evaluation data.
"""
from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_flywire as fw
from benchmarks import benchmark_hemibrain as hb
from benchmarks import benchmark_partial_identity as partial
from benchmarks import benchmark_precision_recall as pr
from benchmarks import benchmark_synapse_features as panel
from benchmarks import flywire_columns as columns
from benchmarks import morphology_proxies as morphology
from benchmarks import synapse_features as syn
from benchmarks.benchmark_faust_registrations import _sha256, _write_json
from reya.pointcloud import (
    match_point_features, rank_point_pairs, register_point_clouds, supported_point_pairs,
)

LABELS = "cross_anatomy/labels.csv.gz"
NBLAST = "cross/mirrored.feather"
FILES = {
    **panel.FILES,
    LABELS: (columns.URL, columns.SHA256),
    NBLAST: (morphology.URL, morphology.SHA256),
}


def predict(x, y, f, g, left, right):
    """Run both directions with the default weighted graph settings."""
    fit = register_point_clouds(x, y, orientation="either", k=fw.K).refine()
    forward = match_point_features(
        fit.aligned_source, y, f, g, source_graph=left, target_graph=right, k=fw.K,
    )
    reverse = match_point_features(
        fit.aligned_target, x, g, f, source_graph=right, target_graph=left, k=fw.K,
    )
    supported = supported_point_pairs(forward, left, right, **partial.FILTER)
    pairs, scores = rank_point_pairs(forward, reverse, left, right)
    return supported, pairs, scores


def evaluate(reference, supported, pairs, scores):
    """Score proxy sources after competition across the complete populations."""
    i, j = reference
    truth = dict(zip(i, j, strict=True))
    if not len(i) or len(truth) != len(i):
        raise ValueError("expected a nonempty reference with unique source indices")

    def correct(rows):
        return np.array([truth[s] == t for s, t in rows], dtype=bool)

    def counts(hits):
        return {"hits": int(hits.sum()), "proposed": len(hits), "eligible": len(i)}

    selected = supported[np.isin(supported[:, 0], i)]
    mask = np.isin(pairs[:, 0], i)
    hits = correct(pairs[mask])
    values = scores[mask]
    ap = pr.curve(values, hits, len(i))["average_precision"]
    return {
        "supported": counts(correct(selected)),
        "cutoff": counts(hits[values >= pr.CUTOFF]),
        "ranked": {**counts(hits), "average_precision": ap},
    }


def benchmark(data):
    fly, hemi, table, edges, traced = panel.inputs(data, download=False)
    src = hb.unambiguous_types(fw.load(fly, type_column="hemibrain_type", super_class="central")[1])
    dst = hb.load(hemi)
    a, b, left, right, _ = syn.load_features(table, edges, traced, src.ids, dst.ids, cross=True)
    f, g = panel.descriptors(a, left)[1], panel.descriptors(b, right)[1]
    supported, pairs, scores = predict(src.xyz, dst.xyz, f, g, left, right)

    # The additional files are pinned and read by their evaluation helpers.
    references = {
        "singleton": fw.singleton_pairs(src, dst),
        "columns": columns.column_pairs(data / LABELS, hemi, src, dst),
        "morphology": morphology.morphology_pairs(data / NBLAST, src, dst),
    }
    return {
        "purpose": "Cross-specimen precision and recall against three separate proxy sets.",
        "files": {name: {"url": url, "sha256": sha} for name, (url, sha) in FILES.items()},
        "source_count": len(src.xyz), "target_count": len(dst.xyz), "k": fw.K,
        "graph_mode": "weighted", "filter": partial.FILTER, "cutoff": pr.CUTOFF,
        "population_proposals": {
            "supported": len(supported), "cutoff": int((scores >= pr.CUTOFF).sum()), "ranked": len(pairs),
        },
        "scores": {
            key: evaluate(reference, supported, pairs, scores) for key, reference in references.items()
        },
        "environment": {**fw.environment(Path(__file__)), "pyarrow": version("pyarrow")},
        "helpers_sha256": {
            Path(mod.__file__).name: _sha256(Path(mod.__file__))
            for mod in (fw, hb, syn, panel, columns, morphology, partial, pr)
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output and args.output.resolve() in {(args.data / key).resolve() for key in FILES}:
        parser.error("--output cannot overwrite inputs")
    print(_write_json(args.output, benchmark(args.data)), end="")


if __name__ == "__main__":
    main()
