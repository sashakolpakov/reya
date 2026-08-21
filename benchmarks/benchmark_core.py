#!/usr/bin/env python3
"""Reproducible timing of REYA's centering, alignment, and lookup stages."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np
import scipy
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reya import mobius_center, mobius_transform, register_weighted_sphere


@dataclass(frozen=True)
class Timing:
    atoms: int
    center_seconds: float
    align_seconds: float
    lookup_seconds: float
    total_seconds: float
    paired_mean_angular_error: float
    source_center_residual: float
    target_center_residual: float
    eigengap: float
    candidate_margin: float


def fibonacci_measure(count: int) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(count, dtype=float) + 0.5
    z = 1.0 - 2.0 * indices / count
    theta = np.pi * (1.0 + np.sqrt(5.0)) * indices
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    points = np.column_stack((radius * np.cos(theta), radius * np.sin(theta), z))
    # A smooth, positive, deliberately asymmetric surface-area density.
    log_density = (
        0.85 * points[:, 0]
        - 0.45 * points[:, 1]
        + 0.35 * points[:, 1] * points[:, 2]
        + 0.25 * points[:, 0] ** 2 * points[:, 2]
    )
    weights = np.exp(log_density - log_density.max())
    return points, weights


def rotation() -> np.ndarray:
    axis = np.array([0.2, -0.5, 0.7])
    axis /= np.linalg.norm(axis)
    angle = 0.81
    cross = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
    )
    return np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * cross @ cross


def _once(count: int, seed: int) -> Timing:
    source, source_weights = fibonacci_measure(count)
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(count)
    inverse = np.argsort(permutation)
    transformed = mobius_transform(source @ rotation().T, np.array([0.27, -0.18, 0.13]))
    target = transformed[permutation]
    target_weights = source_weights[permutation]

    start = time.perf_counter()
    source_center = mobius_center(source, source_weights)
    target_center = mobius_center(target, target_weights)
    centered = time.perf_counter()
    alignment = register_weighted_sphere(
        source_center.points,
        target_center.points,
        source_weights,
        target_weights,
    )
    aligned = time.perf_counter()
    aligned_source = source_center.points @ alignment.rotation.T
    cKDTree(target_center.points).query(aligned_source)
    looked_up = time.perf_counter()

    paired_target = target_center.points[inverse]
    chord = np.linalg.norm(aligned_source - paired_target, axis=1)
    paired_error = float(np.mean(2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))))
    return Timing(
        atoms=count,
        center_seconds=centered - start,
        align_seconds=aligned - centered,
        lookup_seconds=looked_up - aligned,
        total_seconds=looked_up - start,
        paired_mean_angular_error=paired_error,
        source_center_residual=source_center.residual,
        target_center_residual=target_center.residual,
        eigengap=min(alignment.source_eigengap, alignment.target_eigengap),
        candidate_margin=alignment.candidate_margin,
    )


def _median(records: list[Timing]) -> Timing:
    values = {key: np.median([getattr(record, key) for record in records]) for key in asdict(records[0])}
    values["atoms"] = records[0].atoms
    return Timing(**values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[1_000, 10_000, 100_000])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or any(size < 32 for size in args.sizes):
        parser.error("repeats must be positive and every size must be at least 32")

    records = []
    for size in args.sizes:
        # One unreported warm-up avoids charging imports and allocator startup.
        _once(size, args.seed)
        samples = [_once(size, args.seed + repeat) for repeat in range(args.repeats)]
        records.append(asdict(_median(samples)))
    result = {
        "system": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "method": "REYA weighted moments (orders 3,4), one CPU process",
        "aggregation": f"median of {args.repeats} timed runs after one warm-up",
        "records": records,
    }
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
