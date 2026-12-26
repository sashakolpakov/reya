#!/usr/bin/env python3
"""Compare cross-specimen assignments on identical expanded candidate maps.

Use the nine local inputs documented in docs/point-clouds.rst. The paired
comparisons measure agreement with anatomical and morphology proxies.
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
from benchmarks import benchmark_site_transfer as sites
from benchmarks import flywire_lineage
from benchmarks.benchmark_faust_registrations import _sha256, _write_json
from reya import pointcloud

CUTOFF = expansion.CUTOFF
PROTECT = 0.5


def protect_prior(previous, revised):
    """Restore conflicting strong pairs from the pre-expansion ranking.

    Both inputs are one-to-one. Keep the revised score if they agree.
    A restored pair blocks any new pair incident on either endpoint.
    """
    old, before = previous
    pairs, scores = revised
    matches = set(map(tuple, pairs))
    restore = np.array([tuple(pair) not in matches for pair in old], dtype=bool)
    restore &= before >= PROTECT
    fixed = old[restore]
    free = ~(np.isin(pairs[:, 0], fixed[:, 0]) | np.isin(pairs[:, 1], fixed[:, 1]))
    combined = np.vstack((fixed, pairs[free]))
    values = np.concatenate((before[restore], scores[free]))
    order = np.argsort(-values, kind="stable")
    return combined[order], values[order]


def predict(x, y, f, g, left, right, source_sites, target_sites):
    """Keep retrieval and incoming channels fixed before loading any references."""
    prior, original, expanded, wide = expansion.predict(
        x, y, f, g, left, right, source_sites, target_sites, supplement=True,
    )
    fit = pointcloud.register_point_clouds(x, y, orientation="either", k=sites.fw.K).refine()
    revised = pointcloud.rank_point_sites(
        *expanded, source_sites[1:], target_sites[1:], spacing=sites.SPACING,
        aligned_source=fit.aligned_source, target=y, mode="occupancy",
    )
    rankings = {
        "sites": prior["sites"], "assignment": revised,
        "protected": protect_prior(prior["previous"], revised),
    }
    return rankings, original, expanded, wide


def evaluate(reference, rankings, original, expanded, wide, group, directory=None):
    """Track which newly reachable proxies win assignments and pass the cutoff."""
    i, j = reference
    truth = dict(zip(i, j, strict=True))
    if not len(i) or len(truth) != len(i):
        raise ValueError("expected a nonempty proxy set with unique source indices")
    old, new = expansion._support(reference, original), expansion._support(reference, expanded)
    added = i[new & ~old]
    result = {
        "eligible": len(i), "added": len(added), "lost": int((old & ~new).sum()),
        "original": sites.candidate_coverage(reference, *original),
        "wide_graph": sites.candidate_coverage(reference, *wide),
        "expanded": sites.candidate_coverage(reference, *expanded),
        "curves": {},
    }
    for name in ("sites", "assignment", "protected"):
        pairs, scores = rankings[name]
        mask = np.isin(pairs[:, 0], i)
        chosen, values = pairs[mask], scores[mask]
        hits = np.array([truth[s] == t for s, t in chosen], dtype=bool)
        recovered = hits & np.isin(chosen[:, 0], added)
        keep = values >= CUTOFF
        result[name] = {
            **expansion._point(hits, keep, len(i)),
            "ranked": int(hits.sum()), "proposed": len(chosen),
            "added_ranked": int(recovered.sum()), "added_accepted": int(recovered[keep].sum()),
        }
        baseline = result["sites"]
        path = None if directory is None else directory / f"{group}-{name}.csv"
        result["curves"][name] = sites._curve(
            values, hits, len(i), baseline if baseline["accepted"] else None, path,
        )
    return result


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
    return report(data, directory, fly, hemi, src, dst, outputs)


def report(data, directory, fly, hemi, src, dst, outputs):
    """Score cached population rankings without rerunning retrieval."""
    rankings, original, expanded, wide = outputs
    references = sites.references(data, hemi, src, dst)
    lineage = flywire_lineage.lineage_pairs(fly, hemi, src, dst)
    references["lineage"] = lineage
    unseen = ~np.isin(lineage[0], references["morphology_all"][0])
    if unseen.any():
        references["lineage_other_sources"] = tuple(ids[unseen] for ids in lineage)
    groups = {}
    for name, ref in references.items():
        group = evaluate(ref, rankings, original, expanded, wide, name, directory)
        group["type_count"] = len(set(src.cell_type[ref[0]]))
        groups[name] = group
    return {
        "purpose": "Compare assignment on identical combined cross-specimen candidates.",
        "files": {name: {"url": url, "sha256": sha} for name, (url, sha) in sites.FILES.items()},
        "source_count": len(src.xyz), "target_count": len(dst.xyz),
        "graph_k": sites.fw.K, "expansion_k": expansion.K, "wide_graph_k": expansion.K,
        "spacing_um": sites.SPACING, "retrieval": ["outgoing", "incoming"], "ranking": ["incoming"],
        "cutoffs": {key: CUTOFF for key in rankings},
        "protected_minimum": PROTECT,
        "modes": {"sites": "mass", "assignment": "occupancy",
                  "protected": "occupancy with strong original matches restored"},
        "development_split": f"SHA-256 of UTF-8 {sites.SPLIT_PREFIX}<cell_type> is even",
        "population_edges": {
            "original": int(original[0].multiply(original[1].T).nnz),
            "wide_graph": int(wide[0].multiply(wide[1].T).nnz),
            "expanded": int(expanded[0].nnz),
        },
        "groups": groups,
        "environment": {**sites.fw.environment(Path(__file__)), "pyarrow": version("pyarrow")},
        "helpers_sha256": {
            Path(mod.__file__).name: _sha256(Path(mod.__file__))
            for mod in (expansion, sites, sites.fw, sites.hb, sites.syn, sites.panel, sites.columns,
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
