#!/usr/bin/env python3
"""Paired test of geodesic refinement on replayed and new remeshings.

Both methods use the same initial solve. Only the evaluator receives the
template truth. The raw FAUST collection has prior exposure in REYA.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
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
from benchmarks.benchmark_soft_recovery import RECOVERY, summarize
from reya.geodesic import refine_with_geodesics
from reya.robust import register_soft_nonrigid

INTRINSIC = ROOT / "benchmarks/manifests/soft_intrinsic_v2.json"
HISTORY = ROOT / "docs/_data/soft_recovery_v1.json"


def replay_cases():
    history = json.loads(HISTORY.read_text())
    for path, group in ((PROTOCOL, "replay"), (RECOVERY, "fresh_resampling")):
        protocol = json.loads(path.read_text())
        inputs = (case for case in cases(protocol) if case[0] == "registered")
        for (_, seed, counts, pair), old in zip(inputs, history[group]["records"], strict=True):
            if (old["pair"], old["seed"], old["status"]) != (pair, seed, "completed"):
                raise ValueError("historical record does not match the registered case")
            yield pair, seed, counts, protocol["assets"], old


def fresh_cases(protocol):
    sizes = protocol["sizes"]
    for i, pair in enumerate(protocol["pairs"]):
        yield pair, protocol["registration_seed"] + i, sizes[i % len(sizes)], protocol["assets"], None


def _score(matches, y, truth, scale):
    return {
        "selected_candidate": matches.selected_candidate,
        "vertex": _metrics(y[matches.src_to_dst], truth, scale),
        "position": _metrics(matches.forward @ y, truth, scale),
    }


def _verify_baseline(row, old):
    # Equivalent eigenvector sign conventions can change the candidate label.
    # Check the measured predictions rather than requiring the same label.
    if row["method"] != old["method"]:
        raise ValueError("baseline method differs from v1")
    for mode in ("vertex", "position"):
        for key, expected in old[mode].items():
            if not np.isclose(row["baseline"][mode][key], expected, rtol=1e-8, atol=1e-10):
                raise ValueError(f"baseline {mode} {key} differs from v1")


def aggregate(rows):
    # Compare like with like even when one refinement rejects. Keep every
    # planned pair in the denominator and retain any successful first solve.
    paired = [r for r in rows if r["status"] == "completed"]
    result = {
        "planned": len(rows),
        "baseline_completed": sum("baseline" in r for r in rows),
        "completed": len(paired),
        "changed": sum(r["changed"] for r in paired),
        "intrinsic": sum(r["method"] == "intrinsic" for r in paired),
    }
    for key in ("baseline", "geodesic"):
        scores = summarize([{**r, **r[key]} for r in paired])
        result[key] = {mode: scores[mode] for mode in ("vertex", "position") if mode in scores}
    return result


def run(data, inputs):
    rows = []
    for pair, seed, counts, assets, old in inputs:
        row = dict(pair=pair, seed=seed, counts=counts)
        start = perf_counter()
        stage = "resampling"
        try:
            x, f, y, g, truth, scale = registered(data, pair, seed, counts, assets)
            digest = hashlib.sha256()
            for array in (x, f, y, g, truth):
                digest.update(np.ascontiguousarray(array).tobytes())
            row["mesh_and_truth_sha256"] = digest.hexdigest()
            if old is not None and old["mesh_and_truth_sha256"] != digest.hexdigest():
                raise ValueError("resampling differs from v1")

            stage = "baseline"
            initial = register_soft_nonrigid(x, f, y, g)
            row["method"] = initial.method
            row["baseline"] = _score(initial.correspondence, y, truth, scale)
            if old is not None:
                stage = "verify_baseline"
                _verify_baseline(row, old)
                row["v1_verified"] = True

            stage = "geodesic"
            clock = perf_counter()
            result = refine_with_geodesics(initial.correspondence, x, f, y, g)
            row.update(
                refinement_seconds=perf_counter() - clock,
                initial_quality=asdict(result.initial_quality),
                quality=asdict(result.quality),
                alternative_scores={name: q.score for name, q in result.alternatives.items()},
                changed=bool(result.changed),
                geodesic=_score(result.correspondence, y, truth, scale),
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
    protocol = json.loads(INTRINSIC.read_text())
    for path, expected in protocol["code"].items():
        if _sha256(ROOT / path) != expected:
            parser.error(f"frozen input changed at {path}")
    result = {
        "schema_version": 2,
        "protocol_sha256": _sha256(INTRINSIC),
        "replay": run(args.data, replay_cases()),
        "fresh_resampling": run(args.data, fresh_cases(protocol)),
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
