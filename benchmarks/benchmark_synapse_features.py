#!/usr/bin/env python3
"""Rank singleton type proxies with spatial and connectivity measurements.

See docs/point-clouds.rst for data licenses, credits and limitations. The
optional download reads public FlyWire v783 and hemibrain data. Cell types
are used only for evaluation. Connectivity helped define those same types.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.request import urlretrieve

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_flywire as fw
from benchmarks import benchmark_hemibrain as hb
from benchmarks import synapse_features as syn
from benchmarks.benchmark_faust_registrations import _process_peak_rss_bytes, _sha256, _write_json
from reya.pointcloud import match_point_features, register_point_clouds

FILES = {
    "flywire/annotations.tsv": (fw.SOURCE, fw.SHA256),
    "secondbrain/hemibrain.csv": (hb.SOURCE, hb.SHA256),
    "connectivity/neuropil_synapse_table.csv.gz": (syn.FLY_TABLE_URL, syn.FLY_TABLE_SHA256),
    "connectivity/connections.csv.gz": (syn.FLY_EDGES_URL, syn.FLY_EDGES_SHA256),
    "connectivity/hemibrain-v1.2-all-traced-adjacencies.tar.gz": (syn.HB_EDGES_URL, syn.HB_EDGES_SHA256),
}
SPLIT_SEED = 2026


def inputs(data, download):
    for name, (url, digest) in FILES.items():
        path = data / name
        if download and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as folder:
                temp = Path(folder) / "download"
                urlretrieve(url, temp)
                if _sha256(temp) != digest:
                    raise ValueError(f"SHA-256 mismatch for {url}")
                temp.replace(path)
        if _sha256(path) != digest:
            raise ValueError(f"SHA-256 mismatch for {path}, expected {digest} from {url}")
        yield path


def descriptors(counts, graph):
    """Return regional measurements and the same vectors with neighbor summaries."""
    hist = np.sqrt(counts)
    hist /= np.maximum(1, np.linalg.norm(hist, axis=2, keepdims=True))
    totals = np.log1p(counts.sum(axis=2))
    regional = np.column_stack([
        hist.reshape(len(hist), -1), 0.15 * (totals - np.median(totals, axis=0)),
    ])
    contacts = np.column_stack([hist[:, 0], hist[:, 2]])

    def neighbors(edges):
        profile = edges @ contacts
        return profile / np.maximum(np.linalg.norm(profile, axis=1, keepdims=True), 1e-6)

    return regional, np.column_stack([regional, 1.5 * neighbors(graph), 1.5 * neighbors(graph.T)])


def score(mapping, src, dst, i, j, *, queries_only=False):
    """Use the same sorted proxy pairs and all target candidates in each comparison."""
    if mapping.shape != (len(i) if queries_only else len(src.xyz), len(dst.xyz)):
        raise ValueError("unexpected correspondence shape")
    best = np.asarray(mapping.argmax(axis=1)).ravel()
    rows = np.arange(len(i)) if queries_only else i
    first = best[rows] == j
    in_eight = np.asarray(mapping[rows, j]).ravel() > 0
    order = np.random.default_rng(SPLIT_SEED).permutation(len(i))
    mid = len(i) // 2

    def summarize(idx):
        return {"pairs": len(idx), "first": int(first[idx].sum()), "in_eight": int(in_eight[idx].sum())}

    report = {"all": summarize(order), "development": summarize(order[:mid]),
              "remainder": summarize(order[mid:])}
    if not queries_only:
        report["same_type"] = fw._agreement(src.cell_type, dst.cell_type, best)
        other = src.cell_type.copy()
        other[i] = ""
        report["same_type_outside_proxies"] = fw._agreement(other, dst.cell_type, best)
    return report


def benchmark(paths, *, cross):
    fly, hemibrain, table, edges, traced = paths
    if cross:
        src = fw.load(fly, type_column="hemibrain_type", super_class="central")[1]
        src, dst = hb.unambiguous_types(src), hb.load(hemibrain)
    else:
        src, dst = fw.load(fly)
    name = "across" if cross else "within"
    start = perf_counter()
    orientation = "either" if cross else "reflected"
    local = register_point_clouds(src.xyz, dst.xyz, orientation=orientation, k=fw.K).refine()
    x, y = local.aligned_source, dst.xyz
    a, b, left, right, regions = syn.load_features(
        table, edges, traced, src.ids, dst.ids, cross=cross,
    )
    f0, f = descriptors(a, left)
    g0, g = descriptors(b, right)
    i, j = fw.singleton_pairs(src, dst)
    results = {"geometry": score(local.correspondence.forward, src, dst, i, j)}
    # The independent rows can be queried in isolation. Graph transport always
    # uses every source and target cell, including cells without an annotation.
    for key, u, v in (("regions", f0, g0), ("regions_and_neighbors", f, g)):
        mapping = match_point_features(x[i], y, u[i], v, k=fw.K)
        results[key] = score(mapping, src, dst, i, j, queries_only=True)
    for key, weight in (("combined", 1.0), ("connectivity_only", 0.0)):
        print(f"{name} {key} at {perf_counter() - start:.1f}s", file=sys.stderr, flush=True)
        mapping = match_point_features(x, y, f, g, source_graph=left, target_graph=right,
                                       spatial_weight=weight, k=fw.K)
        results[key] = score(mapping, src, dst, i, j)
        print(results[key]["all"], file=sys.stderr, flush=True)
    return {
        "source_count": len(x), "target_count": len(y),
        "orientation": orientation, "refinement": local.method,
        "regions": regions, "feature_columns": f.shape[1],
        "empty_regional_profiles": [int((c.sum(axis=(1, 2)) == 0).sum()) for c in (a, b)],
        "directed_edges": [int(left.nnz), int(right.nnz)],
        "scores": results, "seconds": perf_counter() - start,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--download", action="store_true", help="fetch missing pinned files")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output and args.output.resolve() in {(args.data / key).resolve() for key in FILES}:
        parser.error("--output cannot overwrite inputs")
    paths = list(inputs(args.data, args.download))
    report = {
        "purpose": "Development experiment on singleton type proxies, with connectivity-informed labels.",
        "files": {name: {"url": url, "sha256": digest} for name, (url, digest) in FILES.items()},
        "shuffle_seed": fw.SEED, "split_seed": SPLIT_SEED, "k": fw.K,
        "environment": fw.environment(Path(__file__)),
        "helpers_sha256": {Path(mod.__file__).name: _sha256(Path(mod.__file__)) for mod in (fw, hb, syn)},
        "across": benchmark(paths, cross=True), "within": benchmark(paths, cross=False),
        "peak_rss_bytes": _process_peak_rss_bytes(),
    }
    print(_write_json(args.output, report), end="")


if __name__ == "__main__":
    main()
