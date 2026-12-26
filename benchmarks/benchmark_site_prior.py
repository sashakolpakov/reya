#!/usr/bin/env python3
"""Compare assignments on the same reciprocal site-coordinate candidates.

Requires the nine local tables described in docs/point-clouds.rst.
The morphology and annotation proxies enter only when scoring the results.
"""
from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_site_coordinates as coordinates
from benchmarks import benchmark_site_transfer as sites
from benchmarks import flywire_lineage
from benchmarks.benchmark_faust_registrations import _sha256, _write_json
from reya import pointcloud
from reya._point_features import _pair_scores

POWER = 0.5
CUTOFFS = {"graph": sites.pr.CUTOFF, "occupancy": 0.775, "softened": 0.775}


def predict(x, y, f, g, left, right, source_sites, target_sites):
    """Fix the two searches, the site alignment anchors and the candidate support."""
    fit = pointcloud.register_point_clouds(x, y, k=sites.fw.K, orientation="either").refine()

    def maps(u, v):
        return (
            pointcloud.match_point_features(
                fit.aligned_source, y, u, v, source_graph=left, target_graph=right, k=sites.fw.K,
            ),
            pointcloud.match_point_features(
                fit.aligned_target, x, v, u, source_graph=right, target_graph=left, k=sites.fw.K,
            ),
        )

    original = maps(f, g)
    options = dict(spacing=sites.SPACING, aligned_source=fit.aligned_source, target=y)
    a, b = pointcloud.point_site_features(*original, source_sites, target_sites, **options)
    p, q = maps(np.column_stack((f, coordinates.WEIGHT * a)),
                np.column_stack((g, coordinates.WEIGHT * b)))
    rankings = {"graph": pointcloud.rank_point_pairs(p, q, left, right)}
    for label, power in (("occupancy", 1.0), ("softened", POWER)):
        rankings[label] = pointcloud.rank_point_sites(
            p, q, source_sites[1:], target_sites[1:], mode="occupancy", prior_power=power, **options,
        )
    # Include losing scores for the audit. A candidate can have score zero.
    i, j, scores = _pair_scores(p, q, left, right)
    return original, (p, q), rankings, csr_matrix((scores, (i, j)), shape=p.shape)


def conflicts(i, j, scores, graph):
    """Which stronger graph choices occupied each newly available endpoint?"""
    pairs, values = graph
    by_source = np.full(scores.shape[0], -np.inf)
    by_target = np.full(scores.shape[1], -np.inf)
    by_source[pairs[:, 0]] = by_target[pairs[:, 1]] = values
    before = np.asarray(scores[i, j]).ravel() if len(i) else np.empty(0)
    left, right = by_source[i] > before, by_target[j] > before
    return {
        "above_cutoff_before_assignment": int((before >= CUTOFFS["graph"]).sum()),
        "blocked_source_only": int((left & ~right).sum()),
        "blocked_target_only": int((right & ~left).sum()),
        "blocked_both": int((left & right).sum()),
    }


def evaluate(reference, original, current, rankings, scores, group, directory=None):
    i, j = reference
    truth = dict(zip(i, j, strict=True))
    if not len(i) or len(truth) != len(i):
        raise ValueError("expected a nonempty reference with unique sources")

    def supported(p, q):
        return (np.asarray(p[i, j]).ravel() > 0) & (np.asarray(q[j, i]).ravel() > 0)

    old, now = supported(*original), supported(*current)
    added = ~old & now
    report = {
        "eligible": len(i), "reciprocal": int(now.sum()), "recovered": int(added.sum()),
        "graph_conflicts": conflicts(i[added], j[added], scores, rankings["graph"]),
    }
    for name, (pairs, values) in rankings.items():
        rows = np.isin(pairs[:, 0], i)
        chosen, v = pairs[rows], values[rows]
        hits = np.array([truth[s] == t for s, t in chosen], dtype=bool)
        new_hits = hits & np.isin(chosen[:, 0], i[added])
        keep = v >= CUTOFFS[name]
        path = None if directory is None else directory / f"{group}-{name}.csv"
        curve = sites._curve(v, hits, len(i), None, path)
        report[name] = {
            "assigned": int(hits.sum()), "proposed": len(hits),
            "assigned_recovered": int(new_hits.sum()),
            "accepted": int(keep.sum()), "correct": int(hits[keep].sum()),
            "accepted_recovered": int(new_hits[keep].sum()),
            "average_precision": curve["average_precision"], "at_precision": curve["at_precision"],
        }
    return report


def benchmark(data, directory=None):
    fly, hemi, table, edges, traced = sites.panel.inputs(data, download=False)
    src = sites.hb.unambiguous_types(
        sites.fw.load(fly, type_column="hemibrain_type", super_class="central")[1]
    )
    dst = sites.hb.load(hemi)
    a, b, left, right, _ = sites.syn.load_features(table, edges, traced, src.ids, dst.ids, cross=True)
    f, g = sites.panel.descriptors(a, left)[1], sites.panel.descriptors(b, right)[1]
    del a, b
    outputs = predict(
        src.xyz, dst.xyz, f, g, left, right,
        sites.flywire_sites.load(data / sites.SOURCE_SITES, src.ids),
        sites.hemibrain_sites.load(data / sites.TARGET_SITES, dst.ids),
    )
    refs = sites.references(data, hemi, src, dst)
    lineage = flywire_lineage.lineage_pairs(fly, hemi, src, dst)
    refs["lineage"] = lineage
    other = ~np.isin(lineage[0], refs["morphology_all"][0])
    if other.any():
        refs["lineage_other_sources"] = tuple(ids[other] for ids in lineage)
    return {
        "purpose": "Assignment on fixed reciprocal candidates after adding 234 site coordinates.",
        "files": {name: {"url": url, "sha256": sha} for name, (url, sha) in sites.FILES.items()},
        "source_count": len(src.xyz), "target_count": len(dst.xyz),
        "k": sites.fw.K, "spacing_um": sites.SPACING, "feature_multiplier": coordinates.WEIGHT,
        "population_edges": outputs[3].nnz, "site_ranking": ["incoming"],
        "prior_power": {"occupancy": 1.0, "softened": POWER}, "cutoffs": CUTOFFS,
        "groups": {key: evaluate(ref, *outputs, key, directory) for key, ref in refs.items()},
        "environment": {**sites.fw.environment(Path(__file__)), "pyarrow": version("pyarrow")},
        "helpers_sha256": {
            Path(mod.__file__).name: _sha256(Path(mod.__file__))
            for mod in (coordinates, sites, sites.fw, sites.hb, sites.syn, sites.panel, sites.columns,
                        sites.morphology, sites.cross, sites.pr, sites.flywire_sites,
                        sites.hemibrain_sites, flywire_lineage)
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--curves", type=Path, help="Write one CSV per ranking and proxy set.")
    args = parser.parse_args(argv)
    if args.output and args.output.resolve() in {(args.data / key).resolve() for key in sites.FILES}:
        parser.error("--output cannot overwrite inputs")
    print(_write_json(args.output, benchmark(args.data, args.curves)), end="")


if __name__ == "__main__":
    main()
