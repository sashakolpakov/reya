#!/usr/bin/env python3
"""Replay the remeshing panel with chart-failure recovery, plus fresh pairs."""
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

from benchmarks.benchmark_faust_registrations import _process_peak_rss_bytes, _sha256, _write_json
from benchmarks.benchmark_soft_holdout import PROTOCOL, _metrics, cases, registered
from reya.robust import register_soft_nonrigid

RECOVERY = ROOT / "benchmarks/manifests/soft_recovery_v1.json"
BASELINE = ROOT / "docs/_data/soft_holdout_v1.json"


def summarize(rows):
    completed = [r for r in rows if r["status"] == "completed"]
    result = {
        "planned": len(rows), "completed": len(completed),
        "intrinsic": sum(r["method"] == "intrinsic" for r in completed),
    }
    if completed:
        for mode in ("vertex", "position"):
            result[mode] = {
                "mean": float(np.mean([r[mode]["mean"] for r in completed])),
                "pck10": float(np.mean([r[mode]["pck10"] for r in completed])),
                "median_ge_0.20": sum(r[mode]["median"] >= 0.20 for r in completed),
            }
    return result


def run(data, protocol, previous=None):
    rows = []
    for family, seed, counts, pair in cases(protocol):
        if family != "registered":
            continue
        row = dict(pair=pair, seed=seed)
        start = perf_counter()
        stage = "resampling"
        try:
            x, f, y, g, truth, scale = registered(data, pair, seed, counts, protocol["assets"])
            digest = hashlib.sha256()
            for array in (x, f, y, g, truth):
                digest.update(np.ascontiguousarray(array).tobytes())
            row["mesh_and_truth_sha256"] = digest.hexdigest()
            if previous is not None:
                old = previous[seed]
                if old["mesh_and_truth_sha256"] != digest.hexdigest():
                    raise ValueError("resampling differs from the frozen input")
                row["previous_status"] = old["status"]
            stage = "registration"
            result = register_soft_nonrigid(x, f, y, g)
            matches = result.correspondence
            row.update(
                method=result.method, flash_failure=result.flash_failure,
                selected_candidate=matches.selected_candidate,
                vertex=_metrics(y[matches.src_to_dst], truth, scale),
                position=_metrics(matches.forward @ y, truth, scale),
                status="completed",
            )
        except Exception as exc:
            row.update(status="rejected", stage=stage, error=f"{type(exc).__name__}: {exc}")
        row["seconds"] = perf_counter() - start
        rows.append(row)
        print(pair, row["status"], row.get("method", ""), file=sys.stderr)
    return {"summary": summarize(rows), "records": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/benchmarks/prepared")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    original = json.loads(PROTOCOL.read_text())
    extra = json.loads(RECOVERY.read_text())
    for path, expected in {**original["code"], **extra["code"]}.items():
        if _sha256(ROOT / path) != expected:
            parser.error(f"frozen input changed at {path}")
    previous = {r["seed"]: r for r in json.loads(BASELINE.read_text())["records"]}
    result = {
        "schema_version": 1,
        "protocol_sha256": _sha256(RECOVERY),
        "replay": run(args.data, original, previous),
        "fresh_resampling": run(args.data, extra),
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
