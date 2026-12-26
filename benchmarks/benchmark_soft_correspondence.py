#!/usr/bin/env python3
"""Diagnostic on prepared registered FAUST and cow meshes.

Compare hard vertex predictions and soft XYZ interpolation separately. A soft
prediction can lie off the target surface. Only evaluation uses the registered
vertex identities. This small local panel is for development.
"""

from __future__ import annotations

import argparse
from functools import cache
import platform
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_faust_registrations import (
    _process_peak_rss_bytes,
    _sha256,
    _write_json,
)
from benchmarks.benchmark_tosca_wolf import _off, summary
import reya
from reya._validation import triangle_areas
from reya.registration import _same_sampling_connectivity


NEIGHBORS = 8
DEFAULT_PAIRS = (
    ("faust000", "faust001"),
    ("faust000", "faust009"),
    ("faust000", "faust010"),
    ("faust000", "faust055"),
    ("cow0", "cow1"),
    ("cow0", "cow2"),
    ("faust003", "faust008"),
    ("faust021", "faust076"),
    ("cow3", "cow7"),
)


def parse_pair(value: str) -> tuple[str, str]:
    if not re.fullmatch(r"faust0[0-9]{2}:faust0[0-9]{2}|cow[0-7]:cow[0-7]", value):
        raise argparse.ArgumentTypeError("expected faust000:faust001 or cow0:cow1")
    source, target = value.split(":")
    if source == target:
        raise argparse.ArgumentTypeError("choose distinct meshes")
    return source, target


def _metrics(vertices, area_scale, indices, weights):
    if (
        indices.shape != (len(vertices),)
        or np.any(indices < 0)
        or np.any(indices >= len(vertices))
    ):
        raise ValueError("invalid target indices")
    soft_xyz = weights @ vertices
    if soft_xyz.shape != vertices.shape or not np.isfinite(soft_xyz).all():
        raise ValueError("invalid soft XYZ prediction")
    hard = summary(np.linalg.norm(vertices[indices] - vertices, axis=1) / area_scale)
    hard["exact_vertex_fraction"] = float(np.mean(indices == np.arange(len(vertices))))
    soft = summary(np.linalg.norm(soft_xyz - vertices, axis=1) / area_scale)
    return hard, soft


def benchmark(data: Path, pairs=DEFAULT_PAIRS) -> dict:
    started = perf_counter()
    assets = {}
    library_hashes = {
        path.name: _sha256(path) for path in sorted((ROOT / "reya").glob("*.py"))
    }
    script_hash = _sha256(Path(__file__))

    @cache
    def load(name):
        directory = "cows_off" if name.startswith("cow") else "faust_registered_off"
        path = data / directory / f"{name}.off"
        assets[name] = {"sha256": _sha256(path)}
        vertices, faces = _off(path)
        clock = perf_counter()
        parameterization = reya.spherical_parameterize(vertices, faces)
        assets[name]["parameterization_seconds"] = perf_counter() - clock
        return vertices, faces, parameterization

    records = []
    for source, target in pairs:
        timing = {}
        row = {"pair_id": f"{source}-to-{target}", "timing": timing, "methods": {}}
        records.append(row)
        stage = "input"
        try:
            sv, sf, sp = load(source)
            tv, tf, tp = load(target)
            if not _same_sampling_connectivity(sf, tf, len(sv), len(tv)):
                raise ValueError("registered meshes must share indexed topology")
            area_scale = float(np.sqrt(triangle_areas(tv, tf).sum()))
            row.update(query_count=len(sv), area_scale=area_scale)
            stage = "registration"
            clock = perf_counter()
            result = reya.register_parameterizations(
                sp, tp, tv, src_vertices=sv, compute_surface_transfer=False
            )
            timing["registration_seconds"] = perf_counter() - clock
            stage = "original"
            clock = perf_counter()
            weights = result.soft_correspondence(k=NEIGHBORS)
            timing["original_soft_seconds"] = perf_counter() - clock
            methods = row["methods"]
            methods["original_hard"], methods["original_soft_xyz"] = _metrics(
                tv, area_scale, result.src_to_dst, weights
            )
            stage = "refinement"
            clock = perf_counter()
            refined = reya.refine_soft_correspondence(result, sv, tv, k=NEIGHBORS)
            timing["refinement_seconds"] = perf_counter() - clock
            methods["refined_hard"], methods["refined_soft_xyz"] = _metrics(
                tv, area_scale, refined.src_to_dst, refined.forward
            )
            row.update(
                status="completed",
                selected_candidate=refined.selected_candidate,
                candidate_scores=refined.candidate_scores,
                geometric_scores=refined.geometric_scores,
                symmetry_penalties=refined.symmetry_penalties,
            )
        except Exception as error:
            row.update(
                status="rejected",
                failure_stage=stage,
                failure=f"{type(error).__name__}: {error}",
            )
        row["process_peak_rss_bytes"] = _process_peak_rss_bytes()

    completed = sum(row["status"] == "completed" for row in records)
    return {
        "schema_version": 1,
        "options": {
            "registration": "register_parameterizations defaults, no surface transfer",
            "neighbors": NEIGHBORS,
            "orientation": "area-integrated per-axis cubic moments",
            "landmarks": None,
        },
        "scope": "registered FAUST and cow development diagnostic",
        "ground_truth": "template vertex i maps to i, evaluation only",
        "metric": "Euclidean distance / sqrt(target area), soft XYZ may be off-surface",
        "environment": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "compiler": platform.python_compiler(),
            "python": platform.python_version(),
            "executable_sha256": _sha256(Path(sys.executable)),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "script_sha256": script_hash,
        "helper_sha256": {
            name: _sha256(ROOT / "benchmarks" / name)
            for name in ("benchmark_tosca_wolf.py", "benchmark_faust_registrations.py")
        },
        "library_sha256": library_hashes,
        "assets": assets,
        "records": records,
        "completed": completed,
        "rejected": len(records) - completed,
        "elapsed_seconds": perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/benchmarks/prepared")
    parser.add_argument(
        "--pair", action="append", type=parse_pair, metavar="SOURCE:TARGET",
        help="repeat to override the default nine pairs, e.g. faust000:faust001",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = benchmark(args.data, args.pair or DEFAULT_PAIRS)
    print(_write_json(args.output, report), end="")
    if report["rejected"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
