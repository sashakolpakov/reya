#!/usr/bin/env python3
"""Create or verify the manifest for checked benchmark results."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "_data"
MANIFEST = DATA / "manifest.json"

COMMANDS = {
    "core_scaling.json": "python benchmarks/benchmark_core.py",
    "crane_same_machine.json": "python benchmarks/benchmark_crane.py --crane-bin <path>",
    "failure_surface.json": "python benchmarks/benchmark_failure_surface.py",
    "native_rivin_cows.json": (
        "python benchmarks/benchmark_native_rivin_registration.py "
        "<numbered cow OFF directory> <native executable> "
        "--reference-all --family cow"
    ),
    "robustness.json": "python benchmarks/benchmark_robustness.py",
    "tosca_scope_audit.json": "python benchmarks/audit_tosca_off.py <data directory>",
    "tosca_wolf.json": "python benchmarks/benchmark_tosca_wolf.py <data directory>",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_manifest() -> dict:
    records = []
    for name, command in sorted(COMMANDS.items()):
        path = DATA / name
        payload = json.loads(path.read_text())
        records.append(
            {
                "path": f"docs/_data/{name}",
                "bytes": path.stat().st_size,
                "sha256": digest(path),
                "record_count": len(payload.get("records", [])),
                "generating_command": command,
            }
        )
    return {
        "purpose": "Integrity and command manifest for checked benchmark results",
        "schema_version": 1,
        "results": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if the checked manifest differs from current result files",
    )
    arguments = parser.parse_args()
    expected = build_manifest()
    if arguments.check:
        observed = json.loads(MANIFEST.read_text())
        if observed != expected:
            raise SystemExit("result manifest is stale; run benchmarks/make_manifest.py")
        print("result manifest matches all checked benchmark files")
        return
    MANIFEST.write_text(json.dumps(expected, indent=2) + "\n")
    print(f"wrote {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
