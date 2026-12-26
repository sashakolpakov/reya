#!/usr/bin/env python3
"""Combine short and wide site searches after balancing and before assignment.

Requires the nine local tables described in docs/point-clouds.rst.
The morphology and annotation proxies enter only when scoring the results.
"""
from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_candidate_expansion as expansion
from benchmarks import benchmark_site_coordinates as coordinates
from benchmarks import benchmark_site_prior as prior
from benchmarks import benchmark_site_transfer as sites
from benchmarks import flywire_lineage, site_bootstrap
from benchmarks.benchmark_faust_registrations import _sha256, _write_json
from reya import pointcloud


def peak_scores(pairs, short, wide, consensus):
    """Exploratory control with the stronger weight for a selected pair.

    Keep the consensus assignment and the mean weights of all rivals.
    This allows a pair seen in just one search to receive a high score.
    """
    if not len(pairs):
        return pairs, np.empty(0)
    i, j = pairs.T
    strength = np.maximum(np.asarray(short[i, j]).ravel(), np.asarray(wide[i, j]).ravel())
    rivals = consensus.copy()
    rivals[i, j] = 0
    rows = rivals.max(axis=1).toarray().ravel()
    cols = rivals.max(axis=0).toarray().ravel()
    scores = 2 * strength / (1 + strength + np.sqrt(rows[i] * cols[j]))
    order = np.argsort(-scores, kind="stable")
    return pairs[order], scores[order]


def rank_searches(short, wide):
    """Keep the weights of all competitors until the final one-to-one selection."""
    if short.shape != wide.shape:
        raise ValueError("searches must cover the same populations")
    consensus = (short + wide) * 0.5
    weights = {"short": short, "wide": wide, "consensus": consensus}
    rankings = {
        name: pointcloud.rank_site_weights(matrix, mode="occupancy")
        for name, matrix in weights.items()
    }
    rankings["peak"] = peak_scores(rankings["consensus"][0], short, wide, consensus)
    return rankings, {name: matrix.nnz for name, matrix in weights.items()}


def searches(x, y, f, g, left, right, source_sites, target_sites):
    """Run both searches over all observations before loading the proxy pairs."""
    fit = pointcloud.register_point_clouds(x, y, k=sites.fw.K, orientation="either").refine()

    def maps(u, v, k):
        return (
            pointcloud.match_point_features(
                fit.aligned_source, y, u, v, source_graph=left, target_graph=right, k=k,
            ),
            pointcloud.match_point_features(
                fit.aligned_target, x, v, u, source_graph=right, target_graph=left, k=k,
            ),
        )

    original = maps(f, g, sites.fw.K)
    options = dict(spacing=sites.SPACING, aligned_source=fit.aligned_source, target=y)
    a, b = pointcloud.point_site_features(*original, source_sites, target_sites, **options)
    current = maps(np.column_stack((f, coordinates.WEIGHT * a)),
                   np.column_stack((g, coordinates.WEIGHT * b)), sites.fw.K)
    expanded = pointcloud.expand_point_candidates(
        *original, source_sites, target_sites, k=expansion.K, **options,
    )
    combined = pointcloud.supplement_point_candidates(*expanded, *maps(f, g, expansion.K))
    return original, current, combined, fit


def predict(x, y, f, g, left, right, source_sites, target_sites):
    """Balance the original site evidence with a forward spatial penalty."""
    original, current, combined, fit = searches(x, y, f, g, left, right, source_sites, target_sites)
    options = dict(spacing=sites.SPACING, aligned_source=fit.aligned_source, target=y)
    incoming = source_sites[1:], target_sites[1:]
    short = pointcloud.point_site_weights(
        *current, *incoming, mode="occupancy", prior_power=prior.POWER, **options,
    )
    wide = pointcloud.point_site_weights(*combined, *incoming, mode="occupancy", **options)
    rankings, edges = rank_searches(short, wide)
    return original, current, rankings, edges


def evaluate(reference, labels, original, current, rankings, group, directory=None, *,
             contrasts=None):
    """Use the same recovered subset for all rankings, including the wider search."""
    i, j = reference
    if not len(i) or len(np.unique(i)) != len(i):
        raise ValueError("expected a nonempty reference with unique sources")
    missing = ~expansion._support(reference, original)
    recovered = missing & expansion._support(reference, current)
    result = {
        "eligible": len(i), "missing": int(missing.sum()), "recovered": int(recovered.sum()),
    }
    positions = np.full(original[0].shape[0], -1, dtype=np.intp)
    positions[i] = np.arange(len(i))
    arms = {}
    for name, (pairs, scores) in rankings.items():
        index = positions[pairs[:, 0]]
        mask = index >= 0
        index, values = index[mask], scores[mask]
        hits = j[index] == pairs[mask, 1]
        arms[name] = values, hits, index
        added = hits & recovered[index]
        previously_missing = hits & missing[index]
        keep = values >= expansion.CUTOFF
        path = None if directory is None else directory / f"{group}-{name}.csv"
        curve = sites._curve(values, hits, len(i), None, path)
        for row in curve["at_precision"].values():
            if row:
                row["recovered"] = int(added[values >= row["score"]].sum())
        result[name] = {
            **expansion._point(hits, keep, len(i)),
            "proposed": len(hits), "assigned": int(hits.sum()),
            "assigned_missing": int(previously_missing.sum()),
            "accepted_missing": int(previously_missing[keep].sum()),
            "assigned_recovered": int(added.sum()), "accepted_recovered": int(added[keep].sum()),
            "average_precision": curve["average_precision"], "at_precision": curve["at_precision"],
        }
    if group.startswith("morphology_"):
        result["paired_bootstrap"] = site_bootstrap.compare(labels[i], arms, contrasts=contrasts)
    return result


def inputs(data):
    fly, hemi, table, edges, traced = sites.panel.inputs(data, download=False)
    src = sites.hb.unambiguous_types(
        sites.fw.load(fly, type_column="hemibrain_type", super_class="central")[1]
    )
    dst = sites.hb.load(hemi)
    a, b, left, right, _ = sites.syn.load_features(table, edges, traced, src.ids, dst.ids, cross=True)
    f, g = sites.panel.descriptors(a, left)[1], sites.panel.descriptors(b, right)[1]
    del a, b
    return fly, hemi, src, dst, f, g, left, right


def references(data, fly, hemi, src, dst):
    refs = sites.references(data, hemi, src, dst)
    lineage = flywire_lineage.lineage_pairs(fly, hemi, src, dst)
    refs["lineage"] = lineage
    other = ~np.isin(lineage[0], refs["morphology_all"][0])
    if other.any():
        refs["lineage_other_sources"] = tuple(ids[other] for ids in lineage)
    return refs


def benchmark(data, directory=None):
    fly, hemi, src, dst, f, g, left, right = inputs(data)
    original, current, rankings, edges_per_search = predict(
        src.xyz, dst.xyz, f, g, left, right,
        sites.flywire_sites.load(data / sites.SOURCE_SITES, src.ids),
        sites.hemibrain_sites.load(data / sites.TARGET_SITES, dst.ids),
    )
    refs = references(data, fly, hemi, src, dst)
    return {
        "purpose": "Average independently balanced site weights before one-to-one assignment.",
        "files": {name: {"url": url, "sha256": sha} for name, (url, sha) in sites.FILES.items()},
        "source_count": len(src.xyz), "target_count": len(dst.xyz),
        "k": sites.fw.K, "spacing_um": sites.SPACING, "feature_multiplier": coordinates.WEIGHT,
        "wide_k": expansion.K, "population_edges": edges_per_search, "site_ranking": ["incoming"],
        "prior_power": {"short": prior.POWER, "wide": 1.0}, "cutoff": expansion.CUTOFF,
        "development_split": f"SHA-256 of UTF-8 {sites.SPLIT_PREFIX}<cell_type> is even",
        "peak": "Rescore consensus winners by their stronger weight with unchanged mean rivals.",
        "groups": {
            key: evaluate(ref, src.cell_type, original, current, rankings, key, directory)
            for key, ref in refs.items()
        },
        "environment": {**sites.fw.environment(Path(__file__)), "pyarrow": version("pyarrow")},
        "helpers_sha256": {
            Path(mod.__file__).name: _sha256(Path(mod.__file__))
            for mod in (coordinates, prior, expansion, site_bootstrap, sites, sites.fw, sites.hb,
                        sites.syn, sites.panel, sites.columns,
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
