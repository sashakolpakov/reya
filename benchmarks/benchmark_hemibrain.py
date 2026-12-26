#!/usr/bin/env python3
"""Match right central FlyWire v783 somata to Janelia hemibrain v1.2.1.

Use local copies of the two pinned tables. See benchmark_flywire.py for
FlyWire credits and Scheffer et al. (2020), doi:10.7554/eLife.57443, for
the hemibrain. Schlegel describes cross-dataset label matching at
https://gist.github.com/schlegelp/b52b3af9645fcaa49cbf21d379c1d064.

Both inputs are right-sided in anatomical labels. Acquisition handedness
and coverage differ. Cell type names are used only for evaluation, and
shared singleton names are a proxy for anatomical correspondence.
"""
from __future__ import annotations

import argparse
import csv
from itertools import permutations, product
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_flywire as fw
from benchmarks.benchmark_faust_registrations import _process_peak_rss_bytes, _sha256, _write_json
from reya.pointcloud import register_point_clouds

SOURCE = (
    "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/"
    "a83b2776d60d5764cef36b927f5f9679c16c47a2/"
    "supplemental_files/Supplemental_file5_hemibrain_meta.csv"
)
SHA256 = "c9ca8421a5b6a5382348e06a7f62ef452bc78562983deff9ff479e30be2bd2a2"
VOXEL_UM = 0.008


def load(path: Path) -> fw.Somata:
    if _sha256(path) != SHA256:
        raise ValueError(f"Hemibrain SHA-256 mismatch. Expected {SHA256} from {SOURCE}")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [
            (*row["somaLocation"].split(","), row["type"], row.get("bodyId", ""))
            for row in csv.DictReader(stream)
            if row["side"] == "right" and row["somaLocation"]
        ]
    order = np.random.default_rng(fw.SEED + 1).permutation(len(rows))
    values = np.asarray(rows, dtype=object)[order]
    return fw.Somata(
        values[:, :3].astype(float) * VOXEL_UM, values[:, 3], np.full(len(rows), ""), values[:, 4],
    )


def align_axes(x, y):
    """Choose a signed axis permutation using symmetric nearest distances."""
    a, b = x - x.mean(axis=0), y - y.mean(axis=0)
    left, right = cKDTree(a), cKDTree(b)

    def cost(matrix):
        return left.query(b @ matrix.T)[0].mean() + right.query(a @ matrix)[0].mean()

    matrices = (np.eye(3)[:, p] * signs
                for p in permutations(range(3)) for signs in product((-1, 1), repeat=3))
    best = min(matrices, key=cost)
    return a @ best + y.mean(axis=0), best


def unambiguous_types(src):
    """Keep every point in the cloud and score only unambiguous type names."""
    labels = ["" if "," in t or t.isdigit() else t for t in src.cell_type]
    return fw.Somata(src.xyz, np.asarray(labels, dtype=object), src.cell_class, src.ids)


def benchmark(flywire: Path, hemibrain: Path, *, check_stability=False) -> dict:
    src = fw.load(flywire, type_column="hemibrain_type", super_class="central")[1]
    dst = load(hemibrain)
    x, y = src.xyz, dst.xyz
    start = perf_counter()
    result = register_point_clouds(x, y, orientation="either", k=fw.K)
    seconds = perf_counter() - start
    start = perf_counter()
    local = result.refine()
    local_seconds = perf_counter() - start
    matches = result.correspondence
    refined = local.correspondence
    if np.any(np.diff(matches.forward.indptr) > fw.K):
        raise ValueError("forward map exceeds the declared support size")
    aligned, axes = align_axes(x, y)
    neighbors = cKDTree(y).query(aligned, k=fw.K)[1]

    src = unambiguous_types(src)
    i, j = fw.singleton_pairs(src, dst)

    def evaluate(transformed, best, support):
        metrics = fw.score(src, dst, i, j, transformed, best, support)
        metrics.pop("same_cell_class")  # Class definitions differ between atlases.
        return metrics

    records = fw.stability(x, y, i, j, "either") if check_stability else []
    return {
        "flywire": {"source": fw.SOURCE, "sha256": fw.SHA256, "voxel_um": fw.VOXEL_UM,
                    "right_central": len(x), "shuffle_seed": fw.SEED},
        "hemibrain": {"source": SOURCE, "sha256": SHA256, "voxel_um": VOXEL_UM,
                      "right": len(y), "shuffle_seed": fw.SEED + 1},
        "orientation": "either", "k": fw.K, "singleton_proxy_pairs": len(i),
        "selected_orientation": "reflected" if np.linalg.det(result.rotation) < 0 else "proper",
        "axis_matrix": axes.tolist(),
        "axes_centroid": evaluate(aligned, neighbors[:, 0], (neighbors[i] == j[:, None]).any(axis=1)),
        "reya": evaluate(result.transform(x), matches.src_to_dst, matches.forward[i, j] > 0),
        "refined": evaluate(
            local.aligned_source, refined.src_to_dst, refined.forward[i, j] > 0
        ),
        "refinement_method": local.method,
        "records": records,
        "registration_seconds": seconds,
        "refinement_seconds": local_seconds,
        "peak_rss_bytes": _process_peak_rss_bytes(),
        "environment": {**fw.environment(Path(__file__)), "flywire_runner_sha256": _sha256(Path(fw.__file__))},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flywire", type=Path, default=ROOT / "data/flywire/annotations.tsv")
    parser.add_argument("--hemibrain", type=Path, default=ROOT / "data/secondbrain/hemibrain.csv")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stability", action="store_true", help="also reshuffle and subsample")
    args = parser.parse_args(argv)
    if args.output and args.output.resolve() in (args.flywire.resolve(), args.hemibrain.resolve()):
        parser.error("--output cannot overwrite either input")
    report = benchmark(args.flywire, args.hemibrain, check_stability=args.stability)
    print(_write_json(args.output, report), end="")


if __name__ == "__main__":
    main()
