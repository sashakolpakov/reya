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
    "site_sharing.json": (
        "python benchmarks/benchmark_site_sharing.py --curves data/sharing/tables "
        "--output data/sharing/site_sharing.json"
    ),
    "site_density.json": (
        "python benchmarks/benchmark_site_density.py --curves data/propagate/tables "
        "--output data/propagate/site_density.json"
    ),
    "point_density.json": (
        "python benchmarks/benchmark_point_density.py --output data/density/point_density.json"
    ),
    "site_consensus.json": (
        "python benchmarks/benchmark_site_consensus.py --curves data/consensus/tables "
        "--output data/consensus/site_consensus.json"
    ),
    "site_prior.json": (
        "python benchmarks/benchmark_site_prior.py --curves data/prior/tables "
        "--output data/prior/site_prior.json"
    ),
    "site_coordinates.json": (
        "python benchmarks/benchmark_site_coordinates.py --output data/coords/site_coordinates.json"
    ),
    "assignment.json": (
        "python benchmarks/benchmark_assignment.py --curves data/assign/tables "
        "--output data/assign/assignment.json"
    ),
    "expansion.json": (
        "python benchmarks/benchmark_candidate_expansion.py --curves data/expand/tables "
        "--output data/expand/expansion.json"
    ),
    "expansion_supplement.json": (
        "python benchmarks/benchmark_candidate_expansion.py --supplement "
        "--curves data/expand/combined/tables --output data/expand/combined/expansion.json"
    ),
    "site_transfer.json": (
        "python benchmarks/benchmark_site_transfer.py --curves data/transfer/tables "
        "--output data/transfer/site_transfer.json"
    ),
    "precision_recall.json": (
        "python benchmarks/benchmark_precision_recall.py --curves data/pr/tables "
        "--output data/pr/precision_recall.json"
    ),
    "cross_precision.json": (
        "python benchmarks/benchmark_cross_precision.py --output data/pr/cross.json"
    ),
    "pointcloud.json": (
        "python benchmarks/benchmark_pointcloud.py --full --output data/pointcloud.json"
    ),
    "synapse_features.json": (
        "python benchmarks/benchmark_synapse_features.py --output data/connectivity/report.json"
    ),
    "partner_transfer.json": (
        "python benchmarks/benchmark_partner_transfer.py --output data/repeat/transfer.json"
    ),
    "partial_identity.json": (
        "python benchmarks/benchmark_partial_identity.py --output data/repeat/result.json"
    ),
    "flywire_identity.json": (
        "python benchmarks/benchmark_flywire_identity.py --output data/connectivity/identity.json"
    ),
    "flywire_v2.json": (
        "python benchmarks/benchmark_flywire.py --stability --output data/flywire/result-v2.json"
    ),
    "hemibrain_v2.json": (
        "python benchmarks/benchmark_hemibrain.py --stability --output data/secondbrain/result-v2.json"
    ),
    "flywire.json": (
        "python benchmarks/benchmark_flywire.py --output data/flywire/result.json"
    ),
    "hemibrain.json": (
        "python benchmarks/benchmark_hemibrain.py --output data/secondbrain/result.json"
    ),
    "soft_subsampling_v3.json": (
        "python3 benchmarks/benchmark_soft_subsampling.py --output data/soft-subsampling-v3-rerun.json"
    ),
    "soft_intrinsic_v2.json": (
        "python3 benchmarks/benchmark_soft_intrinsic.py --output data/soft-intrinsic-v2-rerun.json"
    ),
    "soft_holdout_v1.json": (
        "python3 benchmarks/benchmark_soft_holdout.py --output data/soft-holdout-v1-rerun.json"
    ),
    "soft_recovery_v1.json": (
        "python3 benchmarks/benchmark_soft_recovery.py --output data/soft-recovery-v1-rerun.json"
    ),
    "soft_correspondence_symmetry.json": (
        "python3 benchmarks/benchmark_soft_correspondence.py "
        "--output docs/_data/soft_correspondence_symmetry.json"
    ),
    "soft_correspondence.json": (
        "python3 benchmarks/benchmark_soft_correspondence.py "
        "--output docs/_data/soft_correspondence.json"
    ),
    "becos_available_f2f_reference.json": (
        "python benchmarks/benchmark_becos.py <generated BeCoS root> --split test "
        "--geodesic-mode reference-matrix --output <available-10.json>; "
        "python benchmarks/aggregate_becos_results.py <available-10.json> "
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
        "python benchmarks/aggregate_becos_results.py <official pair-18 JSON> "
        "--output "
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
        "<patched v0.1.7 source> --skip-missing --receipt "
        "docs/_data/becos_f2f_preparation_receipt.json"
    ),
    "becos_faust_branch_recovery_ablation.json": (
        "python benchmarks/benchmark_becos.py <generated BeCoS root> --split test "
        "--pair 27 --pair 73 --geodesic-mode reference-matrix "
        "--rotation-candidate-recovery-margin 0 "
        "--output docs/_data/becos_faust_branch_recovery_ablation.json"
    ),
    "becos_nine_f2f_reference.json": (
        "python benchmarks/aggregate_becos_results.py "
        "<nine independent official-pair result JSONs> "
        "--output docs/_data/becos_nine_f2f_reference.json"
    ),
    "becos_reference_geodesic_receipt.json": (
        "python benchmarks/prepare_becos_reference_geodesics.py "
        "<generated BeCoS root> <pinned chirality checkout> --dependency-root "
        "<pinned dependency directory> --split test --receipt "
        "docs/_data/becos_reference_geodesic_receipt.json"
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
    "faust_cycle005_fallback32_failure_modes.json": (
        "python benchmarks/analyze_faust_failures.py "
        "<faust-cycle005-fallback32-complete-9900.json> --output "
        "docs/_data/faust_cycle005_fallback32_failure_modes.json"
    ),
    "faust_cycle005_fallback32_summary.json": (
        "python benchmarks/summarize_faust_results.py "
        "<faust-cycle005-fallback32-complete-9900.json> --output "
        "docs/_data/faust_cycle005_fallback32_summary.json"
    ),
    "faust_cycle005_post_failure_modes.json": (
        "python benchmarks/analyze_faust_failures.py "
        "<faust-cycle005-complete-9900.json> --output "
        "docs/_data/faust_cycle005_post_failure_modes.json"
    ),
    "faust_cycle005_summary.json": (
        "python benchmarks/summarize_faust_results.py "
        "<faust-cycle005-complete-9900.json> --output "
        "docs/_data/faust_cycle005_summary.json"
    ),
    "faust_cycle_selector_holdout_v1.json": (
        "python benchmarks/compare_faust_selector_results.py "
        "<faust-mixed-complete-9900.json> <faust-cycle005-complete-9900.json> "
        "--output docs/_data/faust_cycle_selector_holdout_v1.json"
    ),
    "faust_density_coverage_branch_audit.json": (
        "python benchmarks/summarize_faust_branch_audit.py "
        "<faust-residual-branch-audit.json> <faust-collision-branch-audit.json> "
        "--output docs/_data/faust_density_coverage_branch_audit.json"
    ),
    "faust_failure_modes.json": (
        "python benchmarks/analyze_faust_failures.py "
        "<faust-mixed-complete-9900.json> --output "
        "docs/_data/faust_failure_modes.json"
    ),
    "faust_fallback32_external_gates.json": (
        "python benchmarks/compare_faust_selector_external_gates.py "
        "--smoke-baseline <smoke-charge.json> --smoke-candidate "
        "<smoke-fallback32.json> --becos-baseline <becos-charge.json> "
        "--becos-candidate <becos-fallback32.json> --output "
        "docs/_data/faust_fallback32_external_gates.json"
    ),
    "faust_mixed_baseline_summary.json": (
        "python benchmarks/summarize_faust_results.py "
        "<faust-mixed-complete-9900.json> --output "
        "docs/_data/faust_mixed_baseline_summary.json"
    ),
    "faust_selector_external_gates.json": (
        "python benchmarks/compare_faust_selector_external_gates.py "
        "--smoke-baseline <smoke-charge.json> --smoke-candidate "
        "<smoke-cycle005.json> --becos-baseline <becos-charge.json> "
        "--becos-candidate <becos-cycle005.json> --output "
        "docs/_data/faust_selector_external_gates.json"
    ),
    "faust_symmetric_cycle_guarded_external_gates.json": (
        "python benchmarks/compare_faust_selector_external_gates.py "
        "--smoke-baseline <smoke-charge.json> --smoke-candidate "
        "<smoke-guarded-cycle.json> --becos-baseline <becos-charge.json> "
        "--becos-candidate <becos-guarded-cycle.json> --candidate-description "
        "<shared-connectivity one-third symmetric retry> "
        "--require-inactive-exact --output "
        "docs/_data/faust_symmetric_cycle_guarded_external_gates.json"
    ),
    "faust_symmetric_cycle_guarded_summary.json": (
        "python benchmarks/materialize_faust_symmetric_cycle_retry.py "
        "<faust-cycle005-fallback32-complete-9900.json> "
        "<faust-one-third-426-branch-audit.json> --output "
        "<faust-symmetric-cycle-complete-9900.json>; python "
        "benchmarks/summarize_faust_results.py "
        "<faust-symmetric-cycle-complete-9900.json> --output "
        "docs/_data/faust_symmetric_cycle_guarded_summary.json"
    ),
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
    "native_rivin_cows.json": (
        "python benchmarks/benchmark_native_rivin_registration.py "
        "<numbered cow OFF directory> <native executable> "
        "--reference-all --family cow"
    ),
    "robustness.json": "python benchmarks/benchmark_robustness.py",
    "registered_smal_full_v7.json": (
        "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "
        "VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=. python "
        "benchmarks/benchmark_registered_smal.py <registered-cow-directory> "
        "--cache-directory <cache-directory> --checkpoint <checkpoint.json> "
        "--output <full-result.json>; compact and hash-pin the full result to "
        "docs/_data/registered_smal_full_v7.json"
    ),
    "surface_collection_scape_repaired_flash_71.json": (
        "python benchmarks/audit_surface_collection.py <CorrsBenchmark/Data> "
        "--collection SCAPE --repair-topology --workers 2 --checkpoint "
        "<checkpoint.jsonl> --output "
        "docs/_data/surface_collection_scape_repaired_flash_71.json"
    ),
    "surface_collection_shrec_cmcf_failures_40.json": (
        "python benchmarks/audit_surface_collection.py <CorrsBenchmark/Data> "
        "--collection SHREC07 <40 FLASH-rejected clean --shape IDs> "
        "--parameterization-method cmcf --workers 2 --checkpoint "
        "<checkpoint.jsonl> --output "
        "docs/_data/surface_collection_shrec_cmcf_failures_40.json"
    ),
    "surface_collection_shrec_flash_400.json": (
        "python benchmarks/audit_surface_collection.py <CorrsBenchmark/Data> "
        "--collection SHREC07 --workers 2 --checkpoint <checkpoint.jsonl> "
        "--output docs/_data/surface_collection_shrec_flash_400.json"
    ),
    "surface_collection_shrec351_degenerate_repair.json": (
        "python benchmarks/audit_surface_collection.py <CorrsBenchmark/Data> "
        "--collection SHREC07 --shape 351 --repair-topology --workers 1 "
        "--output <full-shrec351-repair.json>; compact the checked repair "
        "receipt to docs/_data/surface_collection_shrec351_degenerate_repair.json"
    ),
    "surface_collection_shrec_genus1_cycle256_46.json": (
        "python benchmarks/audit_surface_collection.py <CorrsBenchmark/Data> "
        "--collection SHREC07 <46 genus-one --shape IDs> --repair-topology "
        "--max-generator-cycle-edges 256 --workers 2 --checkpoint "
        "<checkpoint.jsonl> --output "
        "docs/_data/surface_collection_shrec_genus1_cycle256_46.json"
    ),
    "surface_collection_shrec_genus1_repair_46.json": (
        "python benchmarks/audit_surface_collection.py <CorrsBenchmark/Data> "
        "--collection SHREC07 <46 genus-one --shape IDs> --repair-topology "
        "--workers 2 --checkpoint <checkpoint.jsonl> --output "
        "docs/_data/surface_collection_shrec_genus1_repair_46.json"
    ),
    "surface_collection_topology_551.json": (
        "python benchmarks/audit_surface_collection.py <CorrsBenchmark/Data> "
        "--topology-only --workers 1 --output "
        "docs/_data/surface_collection_topology_551.json"
    ),
    "surface_collection_tosca_cmcf_failures_27.json": (
        "python benchmarks/audit_surface_collection.py <CorrsBenchmark/Data> "
        "--collection TOSCA <27 FLASH-rejected --shape IDs> "
        "--parameterization-method cmcf --workers 2 --checkpoint "
        "<checkpoint.jsonl> --output "
        "docs/_data/surface_collection_tosca_cmcf_failures_27.json"
    ),
    "surface_collection_tosca_flash_80.json": (
        "python benchmarks/audit_surface_collection.py <CorrsBenchmark/Data> "
        "--collection TOSCA --workers 2 --checkpoint <checkpoint.jsonl> "
        "--output docs/_data/surface_collection_tosca_flash_80.json"
    ),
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
        record_count = len(payload.get("records", []))
        if name == "synapse_features.json":
            record_count = sum(key in payload for key in ("within", "across"))
        if name == "precision_recall.json":
            record_count = sum(len(group["records"]) for group in payload["groups"].values())
        if name == "cross_precision.json":
            record_count = len(payload["scores"])
        if name in {"site_coordinates.json", "point_density.json"}:
            record_count = sum(len(c["groups"]) for c in payload["comparisons"].values())
        if name in {"site_transfer.json", "expansion.json", "expansion_supplement.json",
                    "assignment.json", "site_prior.json", "site_consensus.json",
                    "site_density.json", "site_sharing.json"}:
            record_count = len(payload["groups"])
        if name in {"soft_recovery_v1.json", "soft_intrinsic_v2.json", "soft_subsampling_v3.json"}:
            record_count = sum(
                len(payload[group]["records"]) for group in ("replay", "fresh_resampling")
            )
        records.append(
            {
                "path": f"docs/_data/{name}",
                "bytes": path.stat().st_size,
                "sha256": digest(path),
                "record_count": record_count,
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
