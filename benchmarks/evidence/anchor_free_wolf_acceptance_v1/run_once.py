#!/usr/bin/env python3
"""One-shot registered wolf acceptance run for the anchor-free branch."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time


if len(sys.argv) != 3:
    raise SystemExit("usage: reya-anchorfree-wolves-once.py DATASET_ROOT OUTPUT_JSON")

repo = Path.cwd().resolve()
sys.path.insert(0, str(repo))

from benchmarks.benchmark_continuous_bulk import (  # noqa: E402
    BENCHMARK_ID,
    _canonical_digest,
    _run_contract,
    _summary,
    run_pair,
)
from benchmarks.benchmark_full_reya import _write_json  # noqa: E402
from benchmarks.benchmark_protocol import MANIFEST_PATH, load_manifest, verify_dataset  # noqa: E402


dataset_root = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2]).resolve()
sidecar_root = output.parent / f"{output.stem}.continuous-bulk-sidecars"
started = time.perf_counter()
manifest = load_manifest(MANIFEST_PATH)
expected = ["tosca-wolf0-to-wolf1", "tosca-wolf0-to-wolf2"]
pairs = manifest["pairs"][:2]
if [pair["id"] for pair in pairs] != expected:
    raise RuntimeError("registered wolf acceptance rows changed")
contract = _run_contract(manifest)
run_key = _canonical_digest(contract)
verification_started = time.perf_counter()
verification = verify_dataset(dataset_root, manifest)
verification_seconds = time.perf_counter() - verification_started
records = [
    run_pair(dataset_root, manifest, pair, sidecar_root, run_key)
    for pair in pairs
]
summary = _summary(records)
summary["acceptance_rows_declared"] = len(records)
summary["passed"] = (
    len(records) == 2
    and summary["pairs_completed"] == 2
    and summary["pairs_rejected"] == 0
    and summary["quality_gate_failures"] == 0
)
wrapper_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
payload = {
    "schema_version": 1,
    "benchmark": f"{BENCHMARK_ID}-anchor-free-wolf-acceptance",
    "experimental": True,
    "production_evidence": False,
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "status": "passed" if summary["passed"] else "failed",
    "run_key": run_key,
    "run_contract": contract,
    "selection_contract": {
        "pair_ids": expected,
        "purpose": "iteration-3 anchor-free clean-control acceptance",
        "wrapper_sha256": wrapper_sha256,
        "retry_policy": "none",
    },
    "dataset_verification": verification,
    "sidecar_root": str(sidecar_root),
    "summary": summary,
    "records": records,
    "timing": {
        "dataset_verification_seconds": verification_seconds,
        "total_elapsed_seconds": time.perf_counter() - started,
    },
}
print(_write_json(output, payload), end="")
raise SystemExit(0 if summary["passed"] else 1)
