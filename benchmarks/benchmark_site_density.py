#!/usr/bin/env python3
"""Measure two-way position penalties on fixed synapse-site candidates.

Uses the nine local tables of benchmark_site_consensus.py. Fit positions
and rank all cells before reading any of the proxy correspondences.
"""
from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_point_density as density
from benchmarks import benchmark_site_consensus as panel
from benchmarks import benchmark_site_transfer as sites
from benchmarks.benchmark_faust_registrations import _sha256, _write_json
from reya import _point_sites, pointcloud as pc

CONTRASTS = [
    ("density", "consensus"), ("adaptive", "density"), ("adaptive", "consensus"),
    ("consensus_support", "consensus"), ("adaptive_support", "adaptive"),
    ("adaptive_support", "consensus"), ("adaptive_support", "consensus_support"),
]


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


def evidence(maps, incoming, power):
    """Reuse the exact site histograms across all the spatial controls."""
    p, q, a, b, _, _ = _point_sites._inputs(*maps, *incoming, sites.SPACING, None, None, True)
    return _point_sites._site_affinity(p, q, a, b, sites.SPACING, True, "occupancy", power)


def rank(short, wide, current, left, right, positions):
    """Rebalance each search after applying each position penalty."""
    shape = current[0].shape
    rankings = {}
    for name, args in positions.items():
        coords = _point_sites._positions(shape, *args)
        a, b = (_point_sites._spatial_balance(edges, shape, sites.SPACING, coords)
                for edges in (short, wide))
        mean = (a + b) * 0.5
        rankings[name] = pc.rank_site_weights(mean, mode="occupancy")
        if name in ("consensus", "adaptive"):
            rankings[name + "_support"] = supported(rankings[name], current, left, right)
    return rankings, {"short": len(short[0]), "wide": len(wide[0]), "consensus": mean.nnz}


def prepare(x, y, f, g, left, right, source_sites, target_sites):
    """Build identical search, site and position evidence for ranking experiments."""
    print("Building the short and wide searches", file=sys.stderr, flush=True)
    original, current, combined, geometry = panel.searches(
        x, y, f, g, left, right, source_sites, target_sites,
    )
    print("Fitting positions from graph evidence", file=sys.stderr, flush=True)
    p = pc.match_point_features(x, y, f, g, source_graph=left, target_graph=right,
                                spatial_weight=0, k=sites.fw.K)
    q = pc.match_point_features(y, x, g, f, source_graph=right, target_graph=left,
                                spatial_weight=0, k=sites.fw.K)
    # Each regional histogram column has a corresponding neighbor column.
    # The four centered log totals appear only in the first block.
    width = (f.shape[1] - 4) // 2

    def refine(maps):
        fit = pc.register_point_coupling(x, y, *maps, orientation="either", k=sites.fw.K,
                                         background=density.BACKGROUND)
        local = fit.refine_density(f[:, :width], g[:, :width], neighbors=density.NEIGHBORS)
        return fit, local

    fit, local = refine((p, q))
    scales = fit.residual_scales(local, scale=2 * sites.SPACING, neighbors=density.NEIGHBORS)
    spatial = {
        "consensus": (geometry.aligned_source, y, None, None, None),
        "density": (local.aligned_source, y, x, local.aligned_target, None),
        "adaptive": (local.aligned_source, y, x, local.aligned_target, scales),
    }
    positions = {
        "geometry": geometry.aligned_source,
        "density": local.aligned_source,
        "short_coupling": refine(current)[1].aligned_source,
    }
    incoming = source_sites[1:], target_sites[1:]
    print("Measuring incoming sites on short candidates", file=sys.stderr, flush=True)
    short = evidence(current, incoming, panel.prior.POWER)
    print("Measuring incoming sites on wide candidates", file=sys.stderr, flush=True)
    wide = evidence(combined, incoming, 1.0)
    return original, current, short, wide, spatial, positions


def predict(x, y, f, g, left, right, source_sites, target_sites):
    original, current, short, wide, spatial, positions = prepare(
        x, y, f, g, left, right, source_sites, target_sites,
    )
    print("Balancing and assigning", file=sys.stderr, flush=True)
    rankings, edges = rank(short, wide, current, left, right, spatial)
    return original, current, rankings, edges, positions


def benchmark(data, directory=None):
    fly, hemi, src, dst, f, g, left, right = panel.inputs(data)
    original, current, rankings, edges, positions = predict(
        src.xyz, dst.xyz, f, g, left, right,
        sites.flywire_sites.load(data / sites.SOURCE_SITES, src.ids),
        sites.hemibrain_sites.load(data / sites.TARGET_SITES, dst.ids),
    )
    groups = {}
    for key, ref in panel.references(data, fly, hemi, src, dst).items():
        groups[key] = panel.evaluate(
            ref, src.cell_type, original, current, rankings, key, directory, contrasts=CONTRASTS,
        )
        groups[key]["positions"] = density.evaluate(ref, dst.xyz, positions, {})["positions"]
    return report(src, dst, groups, edges, Path(__file__),
                  "Test reciprocal positions and local scales before site assignment.")


def report(src, dst, groups, edges, runner, purpose):
    return {
        "purpose": purpose,
        "files": {k: {"url": url, "sha256": sha} for k, (url, sha) in sites.FILES.items()},
        "source_count": len(src.xyz), "target_count": len(dst.xyz), "population_edges": edges,
        "background": density.BACKGROUND, "neighbors": density.NEIGHBORS,
        "k": sites.fw.K, "wide_k": panel.expansion.K, "spacing_um": sites.SPACING,
        "prior_power": {"short": panel.prior.POWER, "wide": 1.0}, "site_ranking": ["incoming"],
        "feature_multiplier": panel.coordinates.WEIGHT, "cutoff": panel.expansion.CUTOFF,
        "development_split": f"SHA-256 of UTF-8 {sites.SPLIT_PREFIX}<cell_type> is even",
        "groups": groups,
        "environment": {**sites.fw.environment(runner), "pyarrow": version("pyarrow")},
        "helpers_sha256": {
            Path(mod.__file__).name: _sha256(Path(mod.__file__))
            for mod in (panel, density, panel.coordinates, panel.prior, panel.expansion,
                        panel.site_bootstrap, sites, sites.fw, sites.hb, sites.syn, sites.panel,
                        sites.columns, sites.morphology, sites.cross, sites.pr, sites.flywire_sites,
                        sites.hemibrain_sites, panel.flywire_lineage)
        },
    }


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
