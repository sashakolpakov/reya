#!/usr/bin/env python3
"""Compare geodesic and subsampling choices on identical unlabeled meshes."""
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_soft_intrinsic as v2
from benchmarks.benchmark_faust_registrations import _process_peak_rss_bytes, _sha256, _write_json
from reya.robust import register_soft_nonrigid
from reya.subsampling import refine_with_subsampling

PROTOCOL = ROOT / "benchmarks/manifests/soft_subsampling_v3.json"
HISTORY = ROOT / "docs/_data/soft_intrinsic_v2.json"


def replay_cases():
    history = json.loads(HISTORY.read_text())
    protocol = json.loads(v2.INTRINSIC.read_text())
    for group, cases in (("replay", v2.replay_cases()), ("fresh_resampling", v2.fresh_cases(protocol))):
        for case, old in zip(cases, history[group]["records"], strict=True):
            pair, seed, counts, assets, _ = case
            if (old["pair"], old["seed"], old["counts"], old["status"]) != (
                pair, seed, counts, "completed"
            ):
                raise ValueError("v2 record does not match the registered case")
            yield pair, seed, counts, assets, old


def _verify(row, old):
    if row["method"] != old["method"]:
        raise ValueError("registration route differs from v2")
    for mode in ("vertex", "position"):
        for key, value in row["geodesic"][mode].items():
            if not np.isclose(value, old["geodesic"][mode][key], rtol=1e-8, atol=1e-10):
                raise ValueError(f"geodesic {mode} {key} differs from v2")


def aggregate(rows):
    completed = [r for r in rows if r["status"] == "completed"]
    out = {
        "planned": len(rows),
        "completed": len(completed),
        "changed": sum(r["changed"] for r in completed),
        "intrinsic": sum(r["method"] == "intrinsic" for r in completed),
    }
    for key in ("geodesic", "subsampling"):
        summary = v2.summarize([{**r, **r[key]} for r in completed])
        out[key] = {mode: summary[mode] for mode in ("vertex", "position") if mode in summary}
    return out


def run(data, inputs):
    rows = []
    for pair, seed, counts, assets, old in inputs:
        row = dict(pair=pair, seed=seed, counts=counts)
        start = perf_counter()
        stage = "resampling"
        try:
            x, f, y, g, truth, scale = v2.registered(data, pair, seed, counts, assets)
            digest = hashlib.sha256()
            for array in (x, f, y, g, truth):
                digest.update(np.ascontiguousarray(array).tobytes())
            row["mesh_and_truth_sha256"] = digest.hexdigest()
            if old is not None and old["mesh_and_truth_sha256"] != digest.hexdigest():
                raise ValueError("resampling differs from v2")

            stage = "registration"
            initial = register_soft_nonrigid(x, f, y, g)
            row["method"] = initial.method
            stage = "refinement"
            result = refine_with_subsampling(initial.correspondence, x, f, y, g)
            row["geodesic"] = v2._score(result.geodesic.correspondence, y, truth, scale)
            if old is not None:
                stage = "verify_v2"
                _verify(row, old)
                row["v2_verified"] = True

            stage = "evaluation"
            row.update(
                subsampling=v2._score(result.correspondence, y, truth, scale),
                changed=bool(result.changed),
                votes={k: int(v) for k, v in result.votes.items()},
                scores={k: float(v) for k, v in result.scores.items()},
                status="completed",
            )
        except Exception as exc:
            row.update(status="rejected", stage=stage, error=f"{type(exc).__name__}: {exc}")
        row["seconds"] = perf_counter() - start
        rows.append(row)
        print(pair, row["status"], row.get("error", ""), file=sys.stderr)
    return {"summary": aggregate(rows), "records": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/benchmarks/prepared")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text())
    for path, expected in protocol["code"].items():
        if _sha256(ROOT / path) != expected:
            parser.error(f"frozen input changed at {path}")
    result = {
        "schema_version": 3,
        "protocol_sha256": _sha256(PROTOCOL),
        "replay": run(args.data, replay_cases()),
        "fresh_resampling": run(args.data, v2.fresh_cases(protocol)),
        "environment": {
            "platform": platform.platform(), "architecture": platform.machine(),
            "python": platform.python_version(), "compiler": platform.python_compiler(),
            "executable_sha256": _sha256(Path(sys.executable)),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "peak_rss_bytes": _process_peak_rss_bytes(),
        },
    }
    print(_write_json(args.output, result), end="")
    for group in ("replay", "fresh_resampling"):
        summary = result[group]["summary"]
        if summary["planned"] != summary["completed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
