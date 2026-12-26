#!/usr/bin/env python3
"""Frozen soft orientation comparison on new analytic shapes and remeshings.

Only the analytic families are new geometry. The registered data have already
appeared in other REYA studies. No template IDs, barycentric maps, landmarks or
truth coordinates are passed to either registration method.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_faust_registrations import (
    _process_peak_rss_bytes,
    _sha256,
    _write_json,
)
from benchmarks.benchmark_tosca_wolf import _off
from reya import refine_soft_correspondence, register_nonrigid
from reya._validation import triangle_areas
from reya.registration import _same_sampling_connectivity

PROTOCOL = ROOT / "benchmarks/manifests/soft_holdout_v1.json"


def _directions(n, rng):
    # Independently rotated, jittered equal-area samples, triangulated
    # before embedding to retain concave parts of the deformed surface.
    i = np.arange(n)
    z = 1 - (2 * i + 1) / n
    t = np.pi * (3 - np.sqrt(5)) * i
    r = np.sqrt(1 - z * z)
    p = np.column_stack((r * np.cos(t), r * np.sin(t), z))
    p += rng.normal(size=p.shape) * (0.25 / np.sqrt(n))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    p = Rotation.random(random_state=rng).apply(p[rng.permutation(n)])
    return p, ConvexHull(p).simplices


def analytic(kind, seed, counts):
    rng = np.random.default_rng(seed)
    axes = rng.uniform([1.25, 0.72, 0.95], [1.55, 0.9, 1.10])
    centers = Rotation.random(random_state=rng).as_matrix()
    amplitudes = rng.uniform([0.05, -0.12, 0.02], [0.14, -0.04, 0.07])
    exponent = 2 if kind == "twist" else 3.5
    amount = rng.choice([-1, 1]) * rng.uniform(0.04, 0.14)
    pose = Rotation.random(random_state=rng)

    def sample(n):
        d, faces = _directions(n, rng)
        bumps = np.exp(8 * (d @ centers.T - 1)) @ amplitudes
        radius = (1 + bumps) / np.linalg.norm(d, ord=exponent, axis=1)
        return d * radius[:, None] * axes, faces

    def warp(p):
        x, y, z = p.T
        if kind == "twist":
            c, s = np.cos(amount * x), np.sin(amount * x)
            q = np.column_stack((x, c * y - s * z, s * y + c * z))
        elif kind == "bend":
            q = np.column_stack((x, y + amount * x**2, z))
        else:
            raise ValueError("unknown analytic family")
        return 1.7 * pose.apply(q) + [0.4, -1.2, 2.1]

    x, f = sample(counts[0])
    raw_target, g = sample(counts[1])
    y = warp(raw_target)
    return x, f, y, g, warp(x), np.sqrt(triangle_areas(y, g).sum())


def registered(data, pair, seed, counts, hashes):
    from benchmarks.soft_resampling import resample

    def load(name):
        folder = "cows_off" if name.startswith("cow") else "faust_registered_off"
        path = data / folder / (name + ".off")
        if _sha256(path) != hashes[name]:
            raise ValueError(f"unexpected input hash for {name}")
        return _off(path)

    src, sf = load(pair[0])
    dst, df = load(pair[1])
    if not _same_sampling_connectivity(sf, df, len(src), len(dst)):
        raise ValueError("raw template connectivity mismatch")
    x, f, bary = resample(src, sf, counts[0], 2 * seed)
    y, g, _ = resample(dst, df, counts[1], 2 * seed + 1)
    # The same barycentric point on the raw target is available even when
    # the target decimator removed all three of its supporting vertices.
    scale = np.sqrt(triangle_areas(dst, df).sum())
    pose = Rotation.random(random_state=np.random.default_rng(seed))
    return x, f, pose.apply(y), g, pose.apply(bary @ dst), scale


def _metrics(prediction, truth, scale):
    if prediction.shape != truth.shape or not np.isfinite(prediction).all():
        raise ValueError("invalid prediction")
    errors = np.linalg.norm(prediction - truth, axis=1) / scale
    return {
        "mean": float(errors.mean()),
        "median": float(np.median(errors)),
        "pck10": float(np.mean(errors <= 0.1)),
    }


def evaluate(x, f, y, g, truth, scale):
    result = register_nonrigid(x, f, y, g, compute_surface_transfer=False)
    automatic = refine_soft_correspondence(result, x, y)
    winner = min(automatic.geometric_scores, key=automatic.geometric_scores.get)
    # After coarse selection the algorithm is independent of the penalty.
    # Repeat the solve only when the ablation selects another candidate.
    geometric = automatic
    if winner != automatic.selected_candidate:
        geometric = refine_soft_correspondence(result, x, y, use_symmetry=False)
        if geometric.selected_candidate != winner:
            raise RuntimeError("geometry-only sign selection is not reproducible")

    floor = cKDTree(y).query(truth)[0]
    return {
        "query_count": len(x),
        "nearest_vertex_floor": float(floor.mean() / scale),
        "geometry_choice": winner,
        "automatic_choice": automatic.selected_candidate,
        "methods": {
            "registration": _metrics(y[result.src_to_dst], truth, scale),
            "geometry": _metrics(y[geometric.src_to_dst], truth, scale),
            "automatic": _metrics(y[automatic.src_to_dst], truth, scale),
            "soft_position": _metrics(automatic.forward @ y, truth, scale),
        },
    }


def cases(protocol):
    for family in protocol["families"]:
        for i in range(protocol["trials"]):
            yield family, protocol["families"][family] + i, protocol["sizes"][i % 2], None
    for i, pair in enumerate(protocol["pairs"]):
        yield "registered", protocol["registration_seed"] + i, protocol["registered_sizes"], pair


def aggregate(records):
    rows = [row for row in records if row["status"] == "completed"]
    out = {"planned": len(records), "completed": len(rows)}
    if rows:
        out["changed"] = sum(r["geometry_choice"] != r["automatic_choice"] for r in rows)
        out["methods"] = {
            key: {
                "mean": float(np.mean([r["methods"][key]["mean"] for r in rows])),
                "pck10": float(np.mean([r["methods"][key]["pck10"] for r in rows])),
                "median_ge_0.20": sum(r["methods"][key]["median"] >= 0.20 for r in rows),
            }
            for key in rows[0]["methods"]
        }
    return out


def run(data, protocol):
    records = []
    for family, seed, counts, pair in cases(protocol):
        row = dict(family=family, seed=seed, counts=counts, pair=pair)
        start = perf_counter()
        stage = "input"
        try:
            if pair is None:
                inputs = analytic(family, seed, counts)
            else:
                inputs = registered(data, pair, seed, counts, protocol["assets"])
            digest = hashlib.sha256()
            for array in inputs[:5]:
                digest.update(np.ascontiguousarray(array).tobytes())
            row["mesh_and_truth_sha256"] = digest.hexdigest()
            stage = "registration_and_refinement"
            row.update(evaluate(*inputs), status="completed")
        except Exception as error:
            row.update(
                status="rejected",
                failure_stage=stage,
                failure=f"{type(error).__name__}: {error}",
            )
        row["seconds"] = perf_counter() - start
        records.append(row)
        print(family, seed, pair, row["status"], row.get("failure", ""), file=sys.stderr)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/benchmarks/prepared")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text())
    for path, expected in protocol["code"].items():
        if _sha256(ROOT / path) != expected:
            parser.error(f"frozen code differs at {path}")
    records = run(args.data, protocol)
    groups = [*protocol["families"], "registered"]
    report = {
        "schema_version": 1,
        "protocol_sha256": _sha256(PROTOCOL),
        "environment": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "python": platform.python_version(),
            "executable_sha256": _sha256(Path(sys.executable)),
            "compiler": platform.python_compiler(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "peak_rss_bytes": _process_peak_rss_bytes(),
        },
        "summary": {g: aggregate([r for r in records if r["family"] == g]) for g in groups},
        "records": records,
    }
    print(_write_json(args.output, report), end="")
    if any(r["status"] != "completed" for r in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
