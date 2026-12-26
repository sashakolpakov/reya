#!/usr/bin/env python3
"""Test directed partner matching on incomplete observations of one brain.

Replay the split-synapse trials and compare with independently drawn counts
and missing connections. Neither simulation provides biological validation
across specimens. See docs/point-clouds.rst for credits and release terms.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_flywire as fw
from benchmarks import benchmark_flywire_identity as original
from benchmarks import benchmark_synapse_features as panel
from benchmarks import synapse_features as syn
from benchmarks.benchmark_faust_registrations import _sha256, _write_json
from reya._point_features import _partners, _stochastic
from reya.pointcloud import match_point_features, register_point_clouds

DROP = 0.2
OPTIONS = {"graph_mode": "partners", "spatial_weight": 4.0, "graph_weight": 32.0}
FILTER = {"min_weight": 0.9, "min_overlap": 0.5}
TRIALS = {"split": (0, 1, 2), "independent": (11, 12, 13)}


def _one_way(forward, source_graph, target_graph, *, min_weight, min_overlap):
    """Reproduce the historical one-way filter and its collision scores.

    All unique first choices vote, even those below the two thresholds.
    Apply both thresholds before resolving competing claims to a target.
    """
    matrix = _stochastic(forward, "forward")
    n, m = matrix.shape
    left, right = _partners(source_graph, n), _partners(target_graph, m)

    best = np.asarray(matrix.argmax(axis=1)).ravel()
    weight = np.asarray(matrix[np.arange(n), best]).ravel()
    maxima = matrix.data == np.repeat(weight, np.diff(matrix.indptr))
    unique = np.add.reduceat(maxima, matrix.indptr[:-1]) == 1
    sources = np.flatnonzero(unique)
    votes = csr_matrix((np.ones(len(sources)), (sources, best[sources])), shape=(n, m))

    def shared(a, b):
        # Several source neighbors may make the same choice. Count it once.
        matched = (a @ votes).sign()
        return matched.multiply(b[best]).sum(axis=1).A1

    def degree(graph):
        return graph.getnnz(axis=0) + graph.getnnz(axis=1)

    common = shared(left, right) + shared(left.T, right.T)
    overlap = 2 * common / (degree(left) + degree(right)[best] + 2)
    eligible = unique & (weight >= min_weight) & (common > 0) & (overlap >= min_overlap)
    candidates = np.flatnonzero(eligible)
    quality = weight * overlap
    strongest = np.zeros(m)
    np.maximum.at(strongest, best[candidates], quality[candidates])
    winners = candidates[quality[candidates] == strongest[best[candidates]]]
    ties = np.bincount(best[winners], minlength=m)
    keep = winners[ties[best[winners]] == 1]
    return np.column_stack((keep, best[keep])), quality[keep]


def samples(contacts, profile, rng):
    """Draw counts before choosing the two clouds, keeping original row order."""
    pre, post, _, counts = contacts
    if profile == "split":
        left = rng.binomial(counts, 0.5)
        return left, counts - left
    if profile != "independent":
        raise ValueError("unknown observation profile")
    # Mask a whole directed connection, including all its regions. Different
    # views draw new counts, so they need not sum to the original count.
    _, groups = np.unique(np.column_stack([pre, post]), axis=0, return_inverse=True)
    groups = groups.ravel()

    def draw():
        keep = rng.random(int(groups.max()) + 1) >= DROP
        return rng.poisson(0.5 * counts) * keep[groups]

    return draw(), draw()


def retention(pairs, src, dst):
    """Score returned pairs against every source, including absent partners."""
    i, j = pairs.T
    present = np.isin(src, dst)
    return {
        "present": int(present.sum()), "missing": int((~present).sum()),
        "accepted": len(i), "correct": int((src[i] == dst[j]).sum()),
        "accepted_missing": int((~present[i]).sum()),
    }


def trial(cells, contacts, profile, seed):
    rng = np.random.default_rng(seed)
    left, right = samples(contacts, profile, rng)
    x, cx, a, src = original.observation(cells.xyz, contacts, left, rng)
    y, cy, b, dst = original.observation(cells.xyz, contacts, right, rng)
    aligned = register_point_clouds(x, y, seed=seed, k=fw.K).refine().aligned_source
    scores = {}
    for name, cutoff, options in (
        ("five_contacts", 5, {}), ("all_contacts", 1, {}), ("partners", 1, OPTIONS),
    ):
        f, u = original.measurements(cx, a, cutoff)
        g, v = original.measurements(cy, b, cutoff)
        mapping = match_point_features(
            aligned, y, f, g, source_graph=u, target_graph=v, k=fw.K, **options,
        )
        scores[name] = original.evaluate(mapping, src, dst, cells.cell_type)
        if name == "partners":
            pairs, _ = _one_way(mapping, u, v, **FILTER)
    # This diagnostic uses the true identities only after prediction.
    _, i, j = np.intersect1d(src, dst, return_indices=True)
    common = a[i][:, i].sign()
    other = b[j][:, j].sign()
    return {
        "profile": profile, "seed": seed, "source_count": len(src), "target_count": len(dst),
        "source_edges_between_shared_cells": int(common.nnz),
        "also_present_in_target": int(common.multiply(other).nnz),
        "scores": scores, "supported_pairs": retention(pairs, src, dst),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    fly = args.data / "flywire/annotations.tsv"
    graph = args.data / "connectivity/connections.csv.gz"
    if args.output and args.output.resolve() in {fly.resolve(), graph.resolve()}:
        parser.error("--output cannot overwrite inputs")
    cells = fw.load(fly, super_class="central")[1]
    contacts = original.edges(graph, cells.ids)
    records = []
    for profile, seeds in TRIALS.items():
        for seed in seeds:
            record = trial(cells, contacts, profile, seed)
            records.append(record)
            print(profile, seed, record["scores"]["partners"], file=sys.stderr, flush=True)
    report = {
        "purpose": "Simulated observation of a single reconstruction, with known cell indices.",
        "flywire": {"url": fw.SOURCE, "sha256": fw.SHA256},
        "connections": {"url": syn.FLY_EDGES_URL, "sha256": syn.FLY_EDGES_SHA256},
        "population": len(cells.xyz), "noise_sd_um": original.NOISE_UM,
        "retained_fraction": original.KEEP, "independent_edge_dropout": DROP,
        "k": fw.K, "partner_options": OPTIONS, "filter": FILTER, "records": records,
        "environment": fw.environment(Path(__file__)),
        "helpers_sha256": {
            Path(mod.__file__).name: _sha256(Path(mod.__file__)) for mod in (fw, syn, panel, original)
        },
    }
    print(_write_json(args.output, report), end="")


if __name__ == "__main__":
    main()
