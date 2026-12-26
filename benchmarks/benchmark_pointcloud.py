#!/usr/bin/env python3
"""Compare global and locally refined cloud registration on synthetic volumes.

Both profiles draw from an asymmetric Gaussian mixture. The permutation
profile has exact matches after a conformal map. The independent profile
has known deformed coordinates for each query, even though those positions
are absent from the target sample. All distances use the target root mean
square radius about its centroid as the unit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reya.pointcloud import register_point_clouds


def _pair(profile, seed):
    rng = np.random.default_rng(seed)
    centers = np.array([
        [-1.25, -0.35, 0.15], [0.1, 0.7, -0.5],
        [1.25, 0.2, 0.35], [0.1, -0.65, -0.65],
    ])
    pose = Rotation.random(random_state=rng)

    def sample(count):
        ids = rng.choice(len(centers), count, p=[0.36, 0.31, 0.21, 0.12])
        return centers[ids] + rng.normal(size=(count, 3)) * [0.35, 0.23, 0.18]

    def warp(points):
        if profile == "permuted":
            # A sphere inversion followed by a reflection preserves orientation.
            q = points - [2.5, -1.5, 1.2]
            mapped = q * [-1, 1, 1] / np.sum(q**2, axis=1, keepdims=True)
        elif profile == "independent":
            x, y, z = points.T
            mapped = np.column_stack((x, y + 0.18 * x**2, z + 0.07 * x * y))
        else:
            raise ValueError("unknown point cloud profile")
        return 1.7 * pose.apply(mapped) + [0.3, -1.5, 2.1]

    source = sample(512)
    truth = warp(source)
    if profile == "permuted":
        order = rng.permutation(len(source))
        return source, truth[order], truth, np.argsort(order)
    return source, warp(sample(704)), truth, None


def _evaluate(profile, seed):
    x, y, truth, ids = _pair(profile, seed)
    radius = float(np.sqrt(np.mean(np.sum((y - y.mean(axis=0))**2, axis=1))))
    fit = register_point_clouds(x, y, seed=seed)
    local = fit.refine()

    def median(prediction):
        return float(np.median(np.linalg.norm(prediction - truth, axis=1)) / radius)

    def metrics(aligned, correspondence):
        scores = {
            "transformed_median": median(aligned),
            "interpolated_median": median(correspondence.forward @ y),
        }
        if ids is not None:
            scores["exact_fraction"] = float(np.mean(correspondence.src_to_dst == ids))
        return scores

    return {
        "profile": profile, "seed": seed,
        "source_count": len(x), "target_count": len(y), "target_rms_radius": radius,
        "methods": {
            "global": metrics(fit.transform(x), fit.correspondence),
            "refined": metrics(local.aligned_source, local.correspondence),
        },
    }


def run(full: bool) -> dict:
    """Run both profiles on the first seed or all eight seeds."""
    return {"records": [
        _evaluate(profile, seed)
        for profile in ("permuted", "independent")
        for seed in range(8 if full else 1)
    ]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="run eight seeds per profile")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    text = json.dumps(run(args.full), allow_nan=False, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
