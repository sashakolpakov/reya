#!/usr/bin/env python3
"""Recover exact indices in two simulated observations of one FlyWire sample.

We split integer synapse counts, thin the cells independently and add noise
to both sets of positions. The target may contain several cells of one type.
Only the same original cell counts as correct. This is a simulation using a
single reconstruction. See docs/point-clouds.rst for attribution and limits.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_flywire as fw
from benchmarks import benchmark_synapse_features as panel
from benchmarks import synapse_features as syn
from benchmarks.benchmark_faust_registrations import _sha256, _write_json
from reya.pointcloud import match_point_features, register_point_clouds

KEEP = 0.8
NOISE_UM = 10.0


def edges(path, ids):
    """Index region-tagged counts internal to the original population."""
    if _sha256(path) != syn.FLY_EDGES_SHA256:
        raise ValueError(f"SHA-256 mismatch for {path}")
    index = {key: i for i, key in enumerate(ids)}
    regions = {"UNASGD": 0}
    rows = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        next(reader)
        for pre, post, region, count, _ in reader:
            if pre in index and post in index:
                r = regions.setdefault(region, len(regions))
                rows.append((index[pre], index[post], r, int(count)))
    return np.array(rows, dtype=np.int64).T


def observation(xyz, contacts, weights, rng):
    """Rebuild all measurements from only the cells and contacts in this view."""
    pre, post, region, _ = contacts
    order = rng.permutation(len(xyz))[:int(KEEP * len(xyz))]
    n = len(order)
    lookup = np.full(len(xyz), -1)
    lookup[order] = np.arange(n)
    a, b = lookup[pre], lookup[post]
    keep = (a >= 0) & (b >= 0) & (weights > 0)
    i, j, r, w = (v[keep] for v in (a, b, region, weights))
    counts = np.zeros((n, 4, int(region.max()) + 1), np.float32)
    for offset, cells in ((0, j), (2, i)):
        np.add.at(counts[:, offset], (cells, r), w)
        np.add.at(counts[:, offset + 1], (cells, r), 1)
    graph = csr_matrix((w.astype(np.float32), (i, j)), shape=(n, n))
    noisy = xyz[order] + rng.normal(scale=NOISE_UM, size=(n, 3))
    return noisy, counts[:, :, 1:], graph, order


def measurements(counts, graph, min_contacts):
    """Threshold the observed graph before deriving the neighbor coordinates."""
    graph = graph.copy()
    graph.data[graph.data < min_contacts] = 0
    graph.eliminate_zeros()
    _, features = panel.descriptors(counts, graph)
    return features, graph


def view(xyz, contacts, weights, rng):
    """Use the original five-contact threshold for the first identity report."""
    noisy, counts, graph, order = observation(xyz, contacts, weights, rng)
    features, graph = measurements(counts, graph, 5)
    return noisy, features, graph, order


def evaluate(mapping, src, dst, labels):
    """Use original indices only for scoring, with no exclusion of distractors."""
    common, i, j = np.intersect1d(src, dst, return_indices=True)
    first = np.asarray(mapping.argmax(axis=1)).ravel()[i] == j
    supported = np.asarray(mapping[i, j]).ravel() > 0
    frequencies = Counter(labels[dst])
    repeated = np.array([bool(t) and frequencies[t] >= 2 for t in labels[common]])

    def counts(mask):
        return {"queries": int(mask.sum()), "first": int(first[mask].sum()),
                "in_eight": int(supported[mask].sum())}

    return {"shared": counts(np.ones(len(i), bool)), "repeated_target_type": counts(repeated)}


def trial(cells, contacts, seed):
    rng = np.random.default_rng(seed)
    split = rng.binomial(contacts[3], 0.5)
    x, f, left, src = view(cells.xyz, contacts, split, rng)
    y, g, right, dst = view(cells.xyz, contacts, contacts[3] - split, rng)
    local = register_point_clouds(x, y, seed=seed, k=fw.K).refine()
    maps = {
        "geometry": local.correspondence.forward,
        "regions_and_neighbors": match_point_features(local.aligned_source, y, f, g, k=fw.K),
        "combined": match_point_features(
            local.aligned_source, y, f, g, source_graph=left, target_graph=right, k=fw.K,
        ),
    }
    return {
        "seed": seed, "source_count": len(x), "target_count": len(y),
        "method": local.method,
        "scores": {name: evaluate(mapping, src, dst, cells.cell_type) for name, mapping in maps.items()},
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
    contacts = edges(graph, cells.ids)
    records = []
    for seed in (0, 1, 2):
        records.append(trial(cells, contacts, seed))
        print(records[-1], file=sys.stderr, flush=True)
    report = {
        "purpose": "Exact cell identity under simulated perturbations of one reconstruction.",
        "flywire": {"url": fw.SOURCE, "sha256": fw.SHA256},
        "connections": {"url": syn.FLY_EDGES_URL, "sha256": syn.FLY_EDGES_SHA256},
        "population": len(cells.xyz), "noise_sd_um": NOISE_UM, "retained_fraction": KEEP,
        "split_probability": 0.5, "k": fw.K, "records": records,
        "environment": fw.environment(Path(__file__)),
        "helpers_sha256": {Path(mod.__file__).name: _sha256(Path(mod.__file__)) for mod in (fw, syn, panel)},
    }
    print(_write_json(args.output, report), end="")


if __name__ == "__main__":
    main()
