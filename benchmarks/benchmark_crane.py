#!/usr/bin/env python3
"""Same-machine residual-rotation timing against Möbius Registration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import re
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reya import register_weighted_sphere


def spherical_grid(resolution: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    i, j = np.meshgrid(np.arange(resolution), np.arange(resolution), indexing="ij")
    theta = 2.0 * np.pi * i / resolution
    phi = np.pi * (2.0 * j + 1.0) / (2.0 * resolution)
    points = np.column_stack(
        (
            (np.sin(phi) * np.cos(theta)).ravel(),
            np.cos(phi).ravel(),
            (np.sin(phi) * np.sin(theta)).ravel(),
        )
    )
    x, y, z = points.T
    signal = (
        0.9 * x
        - 0.55 * y
        + 0.38 * y * z
        + 0.27 * x * x * z
        - 0.19 * x * y * y
    )
    quadrature = np.sin(phi).ravel()
    weights = quadrature * np.exp(signal - signal.max())
    return points, signal.astype(np.float32), weights


def write_sgrid(path: Path, resolution: int, signal: np.ndarray) -> None:
    with path.open("wb") as stream:
        stream.write(struct.pack("=i", resolution))
        stream.write(np.asarray(signal, dtype=np.float32).tobytes(order="C"))


def median_runtime(function, repeats: int) -> tuple[float, object]:
    times = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - start)
    return float(np.median(times)), result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--crane-register", type=Path, required=True)
    parser.add_argument("--resolutions", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    executable = args.crane_register.resolve()
    if not executable.is_file():
        parser.error(f"Crane Register executable not found: {executable}")

    records = []
    with tempfile.TemporaryDirectory(prefix="reya-crane-") as directory:
        temp = Path(directory)
        for resolution in args.resolutions:
            points, signal, weights = spherical_grid(resolution)
            grid = temp / f"identity-{resolution}.sgrid"
            write_sgrid(grid, resolution, signal)

            def run_reya():
                return register_weighted_sphere(points, points, weights, weights)

            reya_seconds, reya_result = median_runtime(run_reya, args.repeats)

            def run_crane():
                completed = subprocess.run(
                    [str(executable), "--in", str(grid), str(grid)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                return completed.stdout

            crane_seconds, crane_stdout = median_runtime(run_crane, args.repeats)
            match = re.search(r"Error:\s*([-+0-9.eE]+)", str(crane_stdout))
            records.append(
                {
                    "resolution": resolution,
                    "spherical_samples": resolution * resolution,
                    "reya_alignment_seconds": reya_seconds,
                    "crane_correlation_seconds": crane_seconds,
                    "speedup": crane_seconds / reya_seconds,
                    "reya_rotation_frobenius_error": float(
                        np.linalg.norm(reya_result.rotation - np.eye(3), ord="fro")
                    ),
                    "reya_candidate_margin": reya_result.candidate_margin,
                    "crane_reported_signal_error": float(match.group(1)) if match else None,
                }
            )
    payload = {
        "system": {
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "comparison": (
            "Residual SO(3) alignment only: REYA weighted moments versus the authors' "
            "unmodified Register correlation executable, identity ground truth"
        ),
        "aggregation": f"median of {args.repeats} runs",
        "records": records,
    }
    output = json.dumps(payload, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
