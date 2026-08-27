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
    "becos_available_f2f_reference.json": (
        "python benchmarks/aggregate_becos_results.py "
        "docs/_data/becos_nine_f2f_reference.json "
        "docs/_data/becos_cow_f2f_reference.json "
        "--output docs/_data/becos_available_f2f_reference.json"
    ),
    "becos_cow_extraction_receipt.json": (
        "python benchmarks/prepare_becos_smal_cows.py <cows_results.tgz> "
        "<source data> --receipt docs/_data/becos_cow_extraction_receipt.json"
    ),
    "becos_cow_f2f_preparation_receipt.json": (
        "<BeCoS Python> benchmarks/prepare_becos_f2f.py <official code> "
        "<source data> <generated cow root> --fast-simplification-source "
        "<patched v0.1.7 source> --pair 18 --receipt "
        "docs/_data/becos_cow_f2f_preparation_receipt.json"
    ),
    "becos_cow_f2f_reference.json": (
        "python benchmarks/benchmark_becos.py <generated cow root> --split test "
        "--pair 18 --geodesic-mode reference-matrix --output "
        "docs/_data/becos_cow_f2f_reference.json"
    ),
    "becos_cow_reference_geodesic_receipt.json": (
        "python benchmarks/prepare_becos_reference_geodesics.py "
        "<generated cow root> <pinned chirality checkout> --dependency-root "
        "<pinned dependency directory> --split test --pair 18 --receipt "
        "docs/_data/becos_cow_reference_geodesic_receipt.json"
    ),
    "becos_f2f_preparation_receipt.json": (
        "<BeCoS Python> benchmarks/prepare_becos_f2f.py <official code> "
        "<source data> <generated BeCoS root> --fast-simplification-source "
        "<patched v0.1.7 source> --skip-missing; copy the generated preparation "
        "receipt to docs/_data/becos_f2f_preparation_receipt.json"
    ),
    "becos_faust_branch_recovery_ablation.json": (
        "python benchmarks/benchmark_becos.py <generated BeCoS root> --split test "
        "--pair 27 --pair 73 --geodesic-mode reference-matrix "
        "--rotation-candidate-recovery-margin 0 "
        "--output docs/_data/becos_faust_branch_recovery_ablation.json"
    ),
    "becos_nine_f2f_reference.json": (
        "python benchmarks/benchmark_becos.py <generated BeCoS root> --split test "
        "--pair 27 --pair 46 --pair 54 --pair 67 --pair 73 --pair 83 "
        "--pair 114 --pair 120 --pair 135 --geodesic-mode reference-matrix "
        "--output docs/_data/becos_nine_f2f_reference.json"
    ),
    "becos_reference_geodesic_receipt.json": (
        "python benchmarks/prepare_becos_reference_geodesics.py "
        "<generated BeCoS root> <pinned chirality checkout> --dependency-root "
        "<pinned dependency directory> --split test --pair 27 --pair 46 "
        "--pair 54 --pair 67 --pair 73 --pair 83 --pair 135; copy the generated "
        "receipt to docs/_data/becos_reference_geodesic_receipt.json"
    ),
    "becos_tosca_f2f_no_refinement.json": (
        "python benchmarks/benchmark_becos.py <generated BeCoS root> --split test "
        "--geodesic-mode reference-matrix --rotation-refinement-fraction 0 "
        "--output docs/_data/becos_tosca_f2f_no_refinement.json"
    ),
    "becos_tosca_f2f_reference.json": (
        "python benchmarks/benchmark_becos.py <generated BeCoS root> --split test "
        "--geodesic-mode reference-matrix "
        "--output docs/_data/becos_tosca_f2f_reference.json"
    ),
    "core_scaling.json": "python benchmarks/benchmark_core.py",
    "crane_same_machine.json": "python benchmarks/benchmark_crane.py --crane-bin <path>",
    "failure_surface.json": "python benchmarks/benchmark_failure_surface.py",
    "full_reya_smoke_v1.json": (
        "python benchmarks/benchmark_full_reya.py <CorrsBenchmark> "
        "--checkpoint <checkpoint.jsonl> --output docs/_data/full_reya_smoke_v1.json "
        "--query-details-directory docs/_data/query_details"
    ),
    "full_reya_smoke_v2.json": (
        "python benchmarks/benchmark_full_reya.py <CorrsBenchmark> "
        "--manifest benchmarks/manifests/full_reya_smoke_v2.json "
        "--checkpoint <checkpoint.jsonl> --output docs/_data/full_reya_smoke_v2.json "
        "--query-details-directory docs/_data/query_details"
    ),
    "full_reya_smoke_v3.json": (
        "python benchmarks/benchmark_full_reya.py <CorrsBenchmark> "
        "--manifest benchmarks/manifests/full_reya_smoke_v2.json "
        "--output docs/_data/full_reya_smoke_v3.json"
    ),
    "robustness.json": "python benchmarks/benchmark_robustness.py",
    "tosca_scope_audit.json": "python benchmarks/audit_tosca_off.py <data directory>",
    "tosca_wolf.json": "python benchmarks/benchmark_tosca_wolf.py <data directory>",
}

SMOKE_RECEIPTS = ("full_reya_smoke_v1.json", "full_reya_smoke_v2.json")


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
    query_details = []
    for receipt_name in SMOKE_RECEIPTS:
        smoke = json.loads((DATA / receipt_name).read_text())
        for record in smoke["records"]:
            metadata = record.get("query_details")
            if metadata is None:
                continue
            path = DATA / "query_details" / metadata["relative_path"]
            if (
                path.stat().st_size != metadata["bytes"]
                or digest(path) != metadata["sha256"]
            ):
                raise ValueError(
                    f"query-detail integrity failed for {receipt_name}:{record['pair_id']}"
                )
            query_details.append(
                {
                    "receipt": f"docs/_data/{receipt_name}",
                    "run_key": smoke["run_key"],
                    "pair_id": record["pair_id"],
                    "path": path.relative_to(ROOT).as_posix(),
                    "bytes": metadata["bytes"],
                    "sha256": metadata["sha256"],
                    "semantic_sha256": metadata["semantic_sha256"],
                    "schema_version": metadata["schema_version"],
                }
            )
    return {
        "purpose": "Integrity and command manifest for checked benchmark results",
        "schema_version": 3,
        "results": records,
        "query_details": query_details,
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
