#!/usr/bin/env python3
"""Compare left and right FlyWire v783 somata using coordinates alone.

Use Supplemental_file1_neuron_annotations.tsv from SOURCE below. Voxel sizes
and annotation meanings are documented in the upstream supplemental_files README.
Credit Schlegel, Dorkenwald and Matsliah et al. (2024), Berg and Tastekin et al.
(2026). See https://github.com/flyconnectome/flywire_annotations#how-to-cite
and https://home.flywire.ai/guidelines for the public release terms.

A type occurring once per side in this sample gives a proxy partner. These
labels cannot establish individual neural homology. All right somata remain
candidates, including untyped cells and repeated types.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_faust_registrations import _process_peak_rss_bytes, _sha256, _write_json
from reya.pointcloud import register_point_clouds

SOURCE = (
    "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/"
    "a83b2776d60d5764cef36b927f5f9679c16c47a2/"
    "supplemental_files/Supplemental_file1_neuron_annotations.tsv"
)
SHA256 = "b214970b55d2fbe0853bba536fdcb9e28730f4eb7ab06f600491df795da683cd"
SEED = 783
K = 8
VOXEL_UM = (0.004, 0.004, 0.040)


@dataclass(frozen=True)
class Somata:
    xyz: np.ndarray
    cell_type: np.ndarray
    cell_class: np.ndarray
    ids: np.ndarray | None = None


def load(path: Path, *, type_column="cell_type", super_class=None) -> tuple[Somata, Somata]:
    """Return left and right intrinsic somata in micrometers, independently shuffled."""
    if _sha256(path) != SHA256:
        raise ValueError(f"FlyWire annotation SHA-256 mismatch. Expected {SHA256} from {SOURCE}")
    sides = {"left": [], "right": []}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            side = row["side"]
            if side not in sides or row["flow"] != "intrinsic":
                continue
            if super_class is not None and row["super_class"] != super_class:
                continue
            xyz = row["soma_x"], row["soma_y"], row["soma_z"]
            if all(xyz):
                sides[side].append((*xyz, row[type_column], row["cell_class"], row.get("root_id", "")))

    rng = np.random.default_rng(SEED)

    def shuffled(rows):
        values = np.asarray(rows, dtype=object)[rng.permutation(len(rows))]
        return Somata(values[:, :3].astype(float) * VOXEL_UM, values[:, 3], values[:, 4], values[:, 5])

    return shuffled(sides["left"]), shuffled(sides["right"])


def _singletons(labels):
    counts = Counter(labels)
    return {name: i for i, name in enumerate(labels) if name and counts[name] == 1}


def singleton_pairs(left, right):
    """Pair only nonempty type labels unique in each evaluation population."""
    a, b = _singletons(left.cell_type), _singletons(right.cell_type)
    shared = sorted(a.keys() & b.keys())
    if not shared:
        raise ValueError("no shared singleton types")
    return np.array([a[t] for t in shared]), np.array([b[t] for t in shared])


def _agreement(left, right, best):
    # Micro-average over all labeled sources. Unknown predictions count as misses.
    labeled = left != ""
    return {
        "labeled_source": int(labeled.sum()),
        "fraction": float(np.mean(left[labeled] == right[best[labeled]])) if labeled.any() else None,
    }


def score(left, right, i, j, transformed, best, in_support):
    """Report proxy partner recovery and per-cell agreement on labeled sources."""
    distance = np.linalg.norm(transformed[i] - right.xyz[j], axis=1)
    return {
        "singleton_median_distance_um": float(np.median(distance)),
        "singleton_top1_fraction": float(np.mean(best[i] == j)),
        "singleton_top8_fraction": float(np.mean(in_support)),
        "same_cell_type": _agreement(left.cell_type, right.cell_type, best),
        "same_cell_class": _agreement(left.cell_class, right.cell_class, best),
    }


def environment(runner: Path) -> dict:
    return {
        "platform": platform.platform(), "architecture": platform.machine(),
        "python": platform.python_version(), "compiler": platform.python_compiler(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "executable_sha256": _sha256(Path(sys.executable)),
        "runner_sha256": _sha256(runner),
        "library_sha256": {p.name: _sha256(p) for p in sorted((ROOT / "reya").glob("*.py"))},
    }


def stability(x, y, i, j, orientation):
    """Compare both fits on a reshuffle and three independently thinned pairs.

    Fix the proxy list before sampling. Removing a cell must never turn a
    repeated type into a new proxy.
    """
    records = []
    for seed, fraction in ((1, 1.0), (2, 0.8), (3, 0.8), (4, 0.8)):
        rng = np.random.default_rng(seed)

        def sample(points, ids):
            keep = rng.permutation(len(points))[:int(fraction * len(points))]
            inverse = np.full(len(points), -1, dtype=np.intp)
            inverse[keep] = np.arange(len(keep))
            return points[keep], inverse[ids]

        u, left = sample(x, i)
        v, right = sample(y, j)
        both = (left >= 0) & (right >= 0)
        src, dst = left[both], right[both]
        if not len(src):
            raise ValueError("no proxy pairs retained in the subsample")
        fit = register_point_clouds(u, v, orientation=orientation, k=K, seed=seed)

        def evaluate(local):
            matches = local.correspondence
            distances = np.linalg.norm(local.aligned_source[src] - v[dst], axis=1)
            return {
                "method": local.method,
                "median_um": float(np.median(distances)),
                "first": int(np.sum(matches.src_to_dst[src] == dst)),
                "in_eight": int(np.sum(matches.forward[src, dst] > 0)),
            }

        records.append({
            "seed": seed, "fraction": fraction, "source_count": len(u), "target_count": len(v),
            "proxy_pairs": len(src), "previous": evaluate(fit.refine(method="local")),
            "auto": evaluate(fit.refine()),
        })
    return records


def benchmark(path: Path, *, check_stability=False) -> dict:
    left, right = load(path)
    x, y = left.xyz, right.xyz
    start = perf_counter()
    result = register_point_clouds(x, y, orientation="reflected", k=K)
    seconds = perf_counter() - start
    start = perf_counter()
    local = result.refine()
    local_seconds = perf_counter() - start
    matches = result.correspondence
    refined = local.correspondence
    if np.any(np.diff(matches.forward.indptr) > K):
        raise ValueError("forward map exceeds the declared support size")

    mirrored = (x - x.mean(axis=0)) * [-1, 1, 1] + y.mean(axis=0)
    neighbors = cKDTree(y).query(mirrored, k=K)[1]
    i, j = singleton_pairs(left, right)

    records = stability(x, y, i, j, "reflected") if check_stability else []
    return {
        "source": SOURCE, "sha256": SHA256, "voxel_um": VOXEL_UM,
        "shuffle_seed": SEED, "orientation": "reflected", "k": K,
        "left": len(x), "right": len(y), "singleton_proxy_pairs": len(i),
        "mirror_x_centroid": score(
            left, right, i, j, mirrored, neighbors[:, 0], (neighbors[i] == j[:, None]).any(axis=1)
        ),
        "reya": score(
            left, right, i, j, result.transform(x), matches.src_to_dst, matches.forward[i, j] > 0
        ),
        "refined": score(
            left, right, i, j, local.aligned_source, refined.src_to_dst, refined.forward[i, j] > 0
        ),
        "refinement_method": local.method,
        "records": records,
        "registration_seconds": seconds,
        "refinement_seconds": local_seconds,
        "peak_rss_bytes": _process_peak_rss_bytes(),
        "environment": environment(Path(__file__)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, epilog=f"Download the TSV from {SOURCE}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "annotations", nargs="?", type=Path, default=ROOT / "data/flywire/annotations.tsv",
        help="local TSV file (default data/flywire/annotations.tsv)",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stability", action="store_true", help="also reshuffle and subsample")
    args = parser.parse_args(argv)
    if args.output and args.output.resolve() == args.annotations.resolve():
        parser.error("--output cannot overwrite the annotations")
    report = benchmark(args.annotations, check_stability=args.stability)
    print(_write_json(args.output, report), end="")


if __name__ == "__main__":
    main()
