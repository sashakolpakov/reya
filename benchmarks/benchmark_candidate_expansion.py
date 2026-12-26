#!/usr/bin/env python3
"""Trace cross-specimen proxy pairs from candidate generation to selection.

Use the same nine local inputs as benchmark_site_transfer.py. See
docs/point-clouds.rst for sources, release terms and evaluation limits.
"""
from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_site_transfer as sites
from benchmarks import flywire_lineage
from benchmarks.benchmark_faust_registrations import _sha256, _write_json
from reya import pointcloud

K = 256
CUTOFF = 0.775


def predict(x, y, f, g, left, right, source_sites, target_sites, *, supplement=False):
    """Rank the complete populations before reading any reference pairs."""
    fit = pointcloud.register_point_clouds(x, y, orientation="either", k=sites.fw.K).refine()

    def maps(k):
        p = pointcloud.match_point_features(
            fit.aligned_source, y, f, g, source_graph=left, target_graph=right, k=k,
        )
        q = pointcloud.match_point_features(
            fit.aligned_target, x, g, f, source_graph=right, target_graph=left, k=k,
        )
        return p, q

    original = maps(sites.fw.K)
    options = dict(spacing=sites.SPACING, aligned_source=fit.aligned_source, target=y)
    incoming = source_sites[1:], target_sites[1:]
    previous = pointcloud.rank_point_sites(*original, *incoming, **options)
    expanded = pointcloud.expand_point_candidates(
        *original, source_sites, target_sites, k=K, **options,
    )
    # The wider graph is a coverage control in the main comparison.
    # The exploratory comparison also uses its reciprocal edges.
    wide = maps(K)
    if supplement:
        expanded = pointcloud.supplement_point_candidates(*expanded, *wide)
    ranking = pointcloud.rank_point_sites(*expanded, *incoming, **options)
    return {"previous": previous, "sites": ranking}, original, expanded, wide


def _support(reference, maps):
    i, j = reference
    p, q = maps
    return (np.asarray(p[i, j]).ravel() > 0) & (np.asarray(q[j, i]).ravel() > 0)


def _point(hits, keep, total):
    correct, accepted = int(hits[keep].sum()), int(keep.sum())
    return {
        "correct": correct, "accepted": accepted,
        "precision": correct / accepted if accepted else None, "recall": correct / total,
    }


def evaluate(reference, rankings, original, expanded, wide, group, directory=None):
    """Separate retrieval from assignment and thresholding, including lost pairs."""
    i, j = reference
    truth = dict(zip(i, j, strict=True))
    if not len(i) or len(truth) != len(i):
        raise ValueError("expected a nonempty proxy set with unique source indices")
    old, new = _support(reference, original), _support(reference, expanded)
    missing = i[~old]
    report = {
        "eligible": len(i),
        "original": sites.candidate_coverage(reference, *original),
        "wide_graph": sites.candidate_coverage(reference, *wide),
        "expanded": sites.candidate_coverage(reference, *expanded),
        "added": int((new & ~old).sum()), "lost": int((old & ~new).sum()),
        "curves": {},
    }
    for name, cutoff in (("previous", sites.CUTOFF), ("sites", CUTOFF)):
        pairs, scores = rankings[name]
        mask = np.isin(pairs[:, 0], i)
        values = scores[mask]
        selected = pairs[mask]
        hits = np.array([truth[s] == t for s, t in selected], dtype=bool)
        path = None if directory is None else directory / f"{group}-{name}.csv"
        report[name] = _point(hits, values >= cutoff, len(i))
        baseline = report["previous"]
        report["curves"][name] = sites._curve(
            values, hits, len(i), baseline if baseline["accepted"] else None, path,
        )
        if name == "previous":
            report["previous_at_new_cutoff"] = _point(hits, values >= CUTOFF, len(i))
        else:
            added_hits = hits & np.isin(selected[:, 0], missing)
            report["added_ranked"] = int(added_hits.sum())
            report["added_accepted"] = int(added_hits[values >= cutoff].sum())
            report["same_cutoff"] = _point(hits, values >= sites.CUTOFF, len(i))
    return report


def benchmark(data, directory=None, *, supplement=False):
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
        supplement=supplement,
    )
    return report(data, directory, fly, hemi, src, dst, outputs, supplement=supplement)


def report(data, directory, fly, hemi, src, dst, outputs, *, supplement):
    """Score previously computed population maps and rankings against the pinned references."""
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

    purpose = "Candidate coverage and agreement with cross-specimen proxies."
    if supplement:
        purpose = "Exploratory union with reciprocal edges from the wider graph search."
    return {
        "purpose": purpose,
        "files": {name: {"url": url, "sha256": sha} for name, (url, sha) in sites.FILES.items()},
        "source_count": len(src.xyz), "target_count": len(dst.xyz),
        "graph_k": sites.fw.K, "expansion_k": K, "wide_graph_k": K,
        "spacing_um": sites.SPACING, "retrieval": ["outgoing", "incoming"], "ranking": ["incoming"],
        "cutoffs": {"previous": sites.CUTOFF, "sites": CUTOFF},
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
            for mod in (sites, sites.fw, sites.hb, sites.syn, sites.panel, sites.columns,
                        sites.morphology, sites.cross, sites.pr, sites.flywire_sites,
                        sites.hemibrain_sites, flywire_lineage)
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--curves", type=Path, help="Write one CSV per ranking and proxy set.")
    parser.add_argument("--supplement", action="store_true",
                        help="Include reciprocal candidates from the wider graph search.")
    args = parser.parse_args(argv)
    if args.output and args.output.resolve() in {(args.data / key).resolve() for key in sites.FILES}:
        parser.error("--output cannot overwrite inputs")
    result = benchmark(args.data, args.curves, supplement=args.supplement)
    print(_write_json(args.output, result), end="")


if __name__ == "__main__":
    main()
