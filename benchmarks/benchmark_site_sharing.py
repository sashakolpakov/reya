#!/usr/bin/env python3
"""Share endpoint evidence across two fixed site searches before assignment.

Uses the nine local tables listed in docs/point-clouds.rst.
All methods see the same candidate union. Read evaluation pairs only after ranking.
"""
from __future__ import annotations

import argparse
import csv
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_synapse_features as features
from benchmarks import brain_panel as panel, flywire_sites, hemibrain_sites, site_bootstrap
from benchmarks.benchmark_faust_registrations import _sha256, _write_json
from reya import _point_sites, pointcloud as pc

SOURCE_SITES = "transfer/synapse_coordinates.csv.gz"
TARGET_SITES = "transfer/hemibrain-sites.feather"
FILES = {
    **panel.cross.FILES,
    SOURCE_SITES: (flywire_sites.URL, flywire_sites.SHA256),
    TARGET_SITES: (hemibrain_sites.URL, hemibrain_sites.SHA256),
}
SPACING = 10.0
WEIGHT = 2.0
WIDE_K = 256
CUTOFF = 0.775
CONTRASTS = [
    ("sharing", "adaptive"),
    ("scores_support", "adaptive_support"),
    ("sharing_support", "adaptive_support"),
    ("sharing_support", "scores_support"),
]


def inputs(data):
    fly, hemi, table, edges, traced = features.inputs(data, download=False)
    src = panel.hb.unambiguous_types(
        panel.fw.load(fly, type_column="hemibrain_type", super_class="central")[1]
    )
    dst = panel.hb.load(hemi)
    a, b, left, right, _ = panel.syn.load_features(table, edges, traced, src.ids, dst.ids, cross=True)
    f, g = features.descriptors(a, left)[1], features.descriptors(b, right)[1]
    del a, b
    return fly, hemi, src, dst, f, g, left, right


def searches(x, y, f, g, left, right, source_sites, target_sites):
    """Run both searches over all observations before loading the proxy pairs."""
    fit = pc.register_point_clouds(x, y, k=panel.fw.K, orientation="either").refine()

    def maps(u, v, k):
        return (
            pc.match_point_features(
                fit.aligned_source, y, u, v, source_graph=left, target_graph=right, k=k,
            ),
            pc.match_point_features(
                fit.aligned_target, x, v, u, source_graph=right, target_graph=left, k=k,
            ),
        )

    original = maps(f, g, panel.fw.K)
    options = dict(spacing=SPACING, aligned_source=fit.aligned_source, target=y)
    a, b = pc.point_site_features(*original, source_sites, target_sites, **options)
    current = maps(np.column_stack((f, WEIGHT * a)),
                   np.column_stack((g, WEIGHT * b)), panel.fw.K)
    wide = pc.expand_point_candidates(
        *original, source_sites, target_sites, k=WIDE_K, supplement=maps(f, g, WIDE_K), **options,
    )
    return original, current, wide


def predict(x, y, f, g, left, right, source_sites, target_sites):
    print("Building both searches", file=sys.stderr, flush=True)
    original, current, wide = searches(x, y, f, g, left, right, source_sites, target_sites)
    print("Fitting positions from graph evidence", file=sys.stderr, flush=True)
    fit = pc.register_point_coupling(
        x, y, *panel.graph_maps(x, y, f, g, left, right),
        orientation="either", k=panel.fw.K, background=panel.BACKGROUND,
    )
    # Regional columns precede four log totals and the matching neighbor columns.
    width = (f.shape[1] - 4) // 2
    local = fit.refine_density(f[:, :width], g[:, :width], neighbors=panel.NEIGHBORS)
    scales = fit.residual_scales(local, scale=2 * SPACING, neighbors=panel.NEIGHBORS)
    print("Ranking incoming sites", file=sys.stderr, flush=True)
    # Reuse the public ranker's two balances for the benchmark controls.
    a, b = _point_sites._evidence(
        *current, source_sites[1:], target_sites[1:], spacing=SPACING, wide=wide,
        aligned_source=local.aligned_source, target=y, source=x,
        aligned_target=local.aligned_target, position_scales=scales,
    )
    rankings, sizes = rank(a, b, current, left, right)
    return original, current, b.weights, rankings, sizes


def supported(ranking, current, left, right):
    """Rescore fixed winners by overlap of their mapped outgoing partners."""
    pairs, scores = ranking
    i, j = pairs.T
    p, q = current
    w = p.sqrt().multiply(q.T.sqrt()).tocsr()

    def outgoing(graph):
        a = graph.astype(float).tocsr(copy=True)
        a.setdiag(0)
        a.eliminate_zeros()
        a.data = np.sqrt(a.data) * (1 + a.getnnz(axis=0)[a.indices])**(-0.15)
        return a

    a, b = outgoing(left), outgoing(right)
    common = (a @ w)[i].multiply(b[j]).sum(axis=1).A1
    source = (a.power(2) @ w.sum(axis=1).A1)[i]
    target = (b.power(2) @ w.sum(axis=0).A1)[j]
    overlap = 2 * common / (10 + source + target)
    # Multiply the odds directly so scores zero and one stay fixed.
    numerator = scores * np.exp(overlap - 0.5)
    adjusted = numerator / (numerator + (1 - scores))
    order = np.argsort(-adjusted, kind="stable")
    return pairs[order], adjusted[order]


def rank(short, wide, current, left, right):
    """Compare the site ranker against the previous mean on identical candidates."""
    a, b = short.weights, wide.weights
    mean = (a + b) * .5
    pairs = _point_sites._select(mean)
    baseline = _point_sites._ordered(pairs, _point_sites._confidence(mean, *pairs.T))
    rescored = _point_sites._shared_scores(
        baseline[0], short, wide, _point_sites._shared_weights(short, wide),
    )
    sharing = _point_sites._rank(short, wide)
    rankings = {
        "adaptive": baseline,
        "sharing": sharing,
        "adaptive_support": supported(baseline, current, left, right),
        "scores_support": supported(rescored, current, left, right),
        "sharing_support": supported(sharing, current, left, right),
    }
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
    i, j = ref
    if not len(i) or len(np.unique(i)) != len(i):
        raise ValueError("expected a nonempty reference with unique sources")
    missing = ~(_present(original[0], i, j) & _present(original[1], j, i))
    recovered = missing & _present(current[0], i, j) & _present(current[1], j, i)
    only = missing & ~recovered & _present(wide, i, j)
    result = {
        "eligible": len(i), "missing": int(missing.sum()), "recovered": int(recovered.sum()),
        "wide_only": int(only.sum()),
    }
    index = np.full(wide.shape[0], -1, dtype=np.intp)
    index[i] = np.arange(len(i))
    arms = {}
    for name, (pairs, scores) in rankings.items():
        mask = index[pairs[:, 0]] >= 0
        r, c = pairs[mask].T
        positions = index[r]
        values, hits = scores[mask], j[positions] == c
        arms[name] = values, hits, positions
        path = None if directory is None else directory / f"{group}-{name}.csv"
        curve = panel.curve(values, hits, len(i), path)
        keep = values >= CUTOFF
        accepted, correct = int(keep.sum()), int(hits[keep].sum())
        # Count every exclusive prediction on labeled sources, including
        # errors where the true target was in the short search.
        exclusive = exclusive_edges(wide, current, r, c)
        if path is not None:
            _write_exclusive(directory / f"{group}-{name}-exclusive.csv",
                             values[exclusive], hits[exclusive], only[positions[exclusive]])
        row = {
            "proposed": len(hits), "assigned": int(hits.sum()),
            "accepted": accepted, "correct": correct,
            "precision": correct / accepted if accepted else None, "recall": correct / len(i),
            "exclusive_correct": int((hits & exclusive & keep).sum()),
            "exclusive_accepted": int((exclusive & keep).sum()),
            "average_precision": curve["average_precision"], "at_precision": curve["at_precision"],
        }
        for category, subset in (("missing", missing), ("recovered", recovered), ("wide_only", only)):
            found = hits & subset[positions]
            row[f"assigned_{category}"] = int(found.sum())
            row[f"accepted_{category}"] = int(found[keep].sum())
        for point in row["at_precision"].values():
            if point:
                point["recovered"] = int((hits & recovered[positions] & (values >= point["score"])).sum())
        result[name] = row
    if group.startswith("morphology_"):
        result["paired_bootstrap"] = site_bootstrap.compare(labels[i], arms, contrasts=CONTRASTS)
    return result


def benchmark(data, directory=None):
    fly, hemi, src, dst, f, g, left, right = inputs(data)
    original, current, wide, rankings, edges = predict(
        src.xyz, dst.xyz, f, g, left, right,
        flywire_sites.load(data / SOURCE_SITES, src.ids),
        hemibrain_sites.load(data / TARGET_SITES, dst.ids),
    )
    refs = panel.references(data, fly, hemi, src, dst)
    lineage = refs["lineage"]
    other = ~np.isin(lineage[0], refs["morphology_all"][0])
    if other.any():
        refs["lineage_other_sources"] = tuple(ids[other] for ids in lineage)
    groups = {
        key: evaluate(ref, src.cell_type, original, current, wide, rankings, key, directory)
        for key, ref in refs.items()
    }
    return {
        "purpose": "Share endpoint slack across independently balanced site searches.",
        "files": {k: {"url": url, "sha256": sha} for k, (url, sha) in FILES.items()},
        "source_count": len(src.xyz), "target_count": len(dst.xyz), "population_edges": edges,
        "background": panel.BACKGROUND, "neighbors": panel.NEIGHBORS,
        "k": panel.fw.K, "wide_k": WIDE_K, "spacing_um": SPACING,
        "prior_power": {"short": .5, "wide": 1.0}, "site_ranking": ["incoming"],
        "feature_multiplier": WEIGHT, "cutoff": CUTOFF,
        "development_split": f"SHA-256 of UTF-8 {panel.SPLIT_PREFIX}<cell_type> is even",
        "groups": groups,
        "population_exclusive_accepted": {
            key: int((exclusive_edges(wide, current, *pairs.T) & (scores >= CUTOFF)).sum())
            for key, (pairs, scores) in rankings.items()
        },
        "environment": {**panel.fw.environment(Path(__file__)), "pyarrow": version("pyarrow")},
        "helpers_sha256": {
            Path(mod.__file__).name: _sha256(Path(mod.__file__))
            for mod in (site_bootstrap, panel, panel.fw, panel.hb, panel.syn, features,
                        panel.columns, panel.morphology, panel.cross, panel.pr, flywire_sites,
                        hemibrain_sites, panel.flywire_lineage)
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--curves", type=Path, help="Write one CSV per ranking and proxy set.")
    args = parser.parse_args(argv)
    if args.output and args.output.resolve() in {(args.data / name).resolve() for name in FILES}:
        parser.error("--output cannot overwrite inputs")
    print(_write_json(args.output, benchmark(args.data, args.curves)), end="")


if __name__ == "__main__":
    main()
