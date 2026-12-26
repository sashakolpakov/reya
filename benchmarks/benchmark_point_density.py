#!/usr/bin/env python3
"""Compare uniform and reciprocal mass for central-brain point registration.

Use the seven pinned inputs from benchmark_cross_precision.py. No cell
types, morphology scores or lineage annotations are supplied to the fit.
"""
from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_site_transfer as sites
from benchmarks import flywire_lineage
from benchmarks.benchmark_faust_registrations import _sha256, _write_json
from reya import pointcloud as pc

BACKGROUND = 0.05
NEIGHBORS = 128
QUERY_FRACTION = 0.5
FOLDS = 5
SCALE = 20.0
BANDWIDTHS = (0.05, 0.1, 0.2)


def paired_positions(x, y, local):
    """Encode forward and reverse errors together in units of SCALE micrometers."""
    scale = SCALE * np.sqrt(2)
    return {
        "source_features": np.column_stack((local.aligned_source, x)) / scale,
        "target_features": np.column_stack((y, local.aligned_target)) / scale,
    }


def log_density(fit, points, side):
    """Three dimensionless shape coordinates, including each point's own mass."""
    values = np.column_stack([
        fit.density(points, bandwidth=h, side=side, spherical=True) for h in BANDWIDTHS
    ])
    return np.log(values) / np.sqrt(len(BANDWIDTHS))


def query_diagnostics(before, after):
    """Check movement against the nearest other prediction in the same frame."""
    spacing = cKDTree(before).query(before, k=2)[0][:, 1]
    distance = np.linalg.norm(after - before, axis=1)
    return {
        "median_shift_um": float(np.median(distance)),
        "p90_shift_um": float(np.percentile(distance, 90)),
        "over_limit": int((distance > QUERY_FRACTION * spacing + 1e-10).sum()),
    }


def excluded_positions(x, y, joint, features, orientation):
    """Remove a fifth of the source rows from both marginals and all local votes.

    The full graphs, measurements and coordinates are still visible.
    Only the reciprocal pair evidence from the query rows is excluded.
    """
    moved = np.empty_like(x, dtype=float)
    for fold in range(FOLDS):
        omit = np.arange(len(x)) % FOLDS == fold
        w = joint.multiply((~omit)[:, None]).tocsr()
        w.eliminate_zeros()
        fit = pc._fit_coupling(x, y, w, sites.fw.K, orientation, BACKGROUND, 0)
        aligned = pc._density_shift(x, fit.transform(x), y, w, features, NEIGHBORS)
        moved[omit] = aligned[omit]
    return moved


def predict(x, y, counts, other_counts, left, right, *, cross):
    orientation = "either" if cross else "reflected"
    setup = dict(k=sites.fw.K, orientation=orientation)
    initial = pc.register_point_clouds(x, y, **setup)
    geometry = initial.refine()
    regional, f = sites.panel.descriptors(counts, left)
    other_regional, g = sites.panel.descriptors(other_counts, right)
    # Exclude the four centered log totals from the nonnegative marks.
    a, b = regional[:, :-4], other_regional[:, :-4]
    p = pc.match_point_features(x, y, f, g, source_graph=left, target_graph=right,
                                spatial_weight=0, k=sites.fw.K)
    q = pc.match_point_features(y, x, g, f, source_graph=right, target_graph=left,
                                spatial_weight=0, k=sites.fw.K)
    uniform = pc.register_point_coupling(x, y, p, q, background=1, **setup)
    fit = pc.register_point_coupling(x, y, p, q, background=BACKGROUND, **setup)
    density = fit.refine_density(a, b, neighbors=NEIGHBORS)
    query = fit.refine_density(a, b, neighbors=NEIGHBORS, query_fraction=QUERY_FRACTION)
    positions = {
        "global_geometry": initial.transform(x),
        "global_uniform_coupling": uniform.transform(x),
        "global_coupling": fit.transform(x),
        "refined_geometry": geometry.aligned_source,
        "refined_unmarked": fit.refine_density(neighbors=NEIGHBORS).aligned_source,
        "refined_marked": density.aligned_source,
        "query_conditioned": query.aligned_source,
        "excluded_marked": excluded_positions(x, y, fit._coupling, a, orientation),
    }
    coords = paired_positions(x, y, density)
    rankings = {
        "graph": pc.rank_point_pairs(p, q, left, right),
        "geometry": pc.rank_point_pairs(p, q, left, right, **paired_positions(x, y, geometry)),
        "density": pc.rank_point_pairs(p, q, left, right, **coords),
        "query_conditioned": pc.rank_point_pairs(p, q, left, right, **paired_positions(x, y, query)),
        "with_log_density": pc.rank_point_pairs(
            p, q, left, right,
            source_features=np.column_stack((coords["source_features"], log_density(fit, x, "source"))),
            target_features=np.column_stack((coords["target_features"], log_density(fit, y, "target"))),
        ),
    }
    diagnostics = {
        "orientation": orientation, "geometry_refinement": geometry.method,
        "mark_columns": a.shape[1], "graph_columns": f.shape[1],
        "reciprocal_pairs": fit._coupling.nnz,
        "query_movement": {
            "forward": query_diagnostics(density.aligned_source, query.aligned_source),
            "reverse": query_diagnostics(density.aligned_target, query.aligned_target),
        },
        "effective_source_count": float(1 / np.sum(fit._mass[0] ** 2)),
        "effective_target_count": float(1 / np.sum(fit._mass[1] ** 2)),
        "parity": {name: int(np.sign(np.linalg.det(obj.rotation))) for name, obj in (
            ("geometry", initial), ("uniform_coupling", uniform), ("coupling", fit),
        )},
    }
    return positions, rankings, diagnostics


def evaluate(reference, y, positions, rankings):
    i, j = reference
    if not len(i) or len(np.unique(i)) != len(i):
        raise ValueError("expected a nonempty proxy set with unique sources")
    result = {"eligible": len(i), "positions": {}, "rankings": {}}
    tree = cKDTree(y)
    for name, points in positions.items():
        distances = np.linalg.norm(points[i] - y[j], axis=1)
        neighbors = tree.query(points[i], k=sites.fw.K)[1]
        result["positions"][name] = {
            "median_um": float(np.median(distances)), "mean_um": float(distances.mean()),
            "p90_um": float(np.percentile(distances, 90)),
            "within_10um": int((distances <= 10).sum()),
            "first": int((neighbors[:, 0] == j).sum()),
            "in_eight": int((neighbors == j[:, None]).any(axis=1).sum()),
        }
    truth = dict(zip(i, j, strict=True))
    for name, (pairs, scores) in rankings.items():
        mask = np.isin(pairs[:, 0], i)
        hits = np.array([truth[s] == t for s, t in pairs[mask]], dtype=bool)
        values = scores[mask]
        keep = values >= sites.pr.CUTOFF
        curve = sites._curve(values, hits, len(i), None, None)
        result["rankings"][name] = {
            "assigned": int(hits.sum()), "proposed": len(hits), "accepted": int(keep.sum()),
            "correct": int(hits[keep].sum()), "average_precision": curve["average_precision"],
            "at_precision": curve["at_precision"],
        }
    return result


def benchmark(data):
    fly, hemi, table, edges, traced = sites.panel.inputs(data, download=False)
    left, right = sites.fw.load(fly, super_class="central")
    src = sites.hb.unambiguous_types(
        sites.fw.load(fly, type_column="hemibrain_type", super_class="central")[1]
    )
    dst = sites.hb.load(hemi)
    comparisons = {}
    for name, source, target in [("across", src, dst), ("within", left, right)]:
        cross = name == "across"
        print(f"Fitting {name} populations", file=sys.stderr, flush=True)
        a, b, u, v, _ = sites.syn.load_features(
            table, edges, traced, source.ids, target.ids, cross=cross,
        )
        positions, rankings, diagnostics = predict(source.xyz, target.xyz, a, b, u, v, cross=cross)
        del a, b, u, v
        if cross:
            refs = sites.references(data, hemi, src, dst)
            refs["lineage"] = flywire_lineage.lineage_pairs(fly, hemi, src, dst)
        else:
            refs = {"singleton": sites.fw.singleton_pairs(left, right)}
        comparisons[name] = {
            "source_count": len(source.xyz), "target_count": len(target.xyz), **diagnostics,
            "groups": {
                key: evaluate(ref, target.xyz, positions, rankings) for key, ref in refs.items()
            },
        }
    return {
        "purpose": "Exploratory spatial registration and graph ranking on central somata.",
        "files": {k: {"url": url, "sha256": sha} for k, (url, sha) in sites.cross.FILES.items()},
        "background": BACKGROUND, "neighbors": NEIGHBORS, "k": sites.fw.K,
        "query_fraction": QUERY_FRACTION,
        "spatial_weight": 0, "pair_scale_um": SCALE, "cutoff": sites.pr.CUTOFF,
        "bandwidths": BANDWIDTHS, "excluded_folds": FOLDS, "comparisons": comparisons,
        "environment": {**sites.fw.environment(Path(__file__)), "pyarrow": version("pyarrow")},
        "helpers_sha256": {
            Path(mod.__file__).name: _sha256(Path(mod.__file__))
            for mod in (sites, sites.fw, sites.hb, sites.syn, sites.panel, sites.columns,
                        sites.morphology, sites.cross, sites.pr, flywire_lineage)
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output and args.output.resolve() in {(args.data / key).resolve() for key in sites.cross.FILES}:
        parser.error("--output cannot overwrite inputs")
    print(_write_json(args.output, benchmark(args.data)), end="")


if __name__ == "__main__":
    main()
