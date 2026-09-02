#!/usr/bin/env python3
"""Materialize the accepted v2 FAUST sign rule over all 9,900 pairs."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from benchmarks.benchmark_faust_registrations import _canonical_digest, summarize
from benchmarks.evaluate_faust_surface_conflict_rule import (
    _manifest_decision,
    _resolved_manifest,
)
from benchmarks.materialize_faust_surface_conflict_rescue import (
    METHOD,
    SPHERE_ABLATION,
    _comparison,
    _expected_conflict_pair_ids,
    _validate_baseline,
    _validate_branch_audit,
)


ABSOLUTE_TOLERANCE = 1e-12


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _validated_inputs(
    baseline: dict[str, Any],
    branch_audit: dict[str, Any],
    candidate_audit: dict[str, Any],
    decision_receipt: dict[str, Any],
    sphere_receipt: dict[str, Any],
    *,
    baseline_path: Path,
    candidate_audit_path: Path,
    decision_receipt_path: Path,
    manifest_path: Path,
) -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, Any],
]:
    baseline_records = _validate_baseline(baseline)
    branch_by_id = _validate_branch_audit(branch_audit)
    definition = candidate_audit.get("definition", {})
    minimum = float(definition.get("minimum_unique_fraction_exclusive", -1.0))
    maximum = float(definition.get("maximum_unique_fraction_inclusive", -1.0))
    candidate_rows = candidate_audit.get("rows")
    expected_ids = _expected_conflict_pair_ids(
        baseline_records, minimum, maximum
    )
    if (
        not isinstance(candidate_rows, list)
        or [row.get("pair_id") for row in candidate_rows] != expected_ids
        or candidate_audit.get("integrity", {}).get("baseline_sha256")
        != _sha256(baseline_path)
    ):
        raise ValueError("candidate audit does not match the complete baseline")

    decisions = decision_receipt.get("decisions")
    manifest = _resolved_manifest(manifest_path)
    if (
        not isinstance(decisions, list)
        or decision_receipt.get("stage") != "final"
        or decision_receipt.get("final_test_acceptance", {}).get("passed")
        is not True
        or decision_receipt.get("deployment_acceptance", {}).get("passed")
        is not True
        or decision_receipt.get("integrity", {}).get("audit_sha256")
        != _sha256(candidate_audit_path)
        or decision_receipt.get("integrity", {}).get("manifest_sha256")
        != _sha256(manifest_path)
        or [decision.get("pair_id") for decision in decisions] != expected_ids
    ):
        raise ValueError("final decision receipt violates its frozen contract")
    for row, recorded in zip(candidate_rows, decisions, strict=True):
        reproduced = _manifest_decision(row, manifest)
        for key in (
            "pair_id",
            "incumbent_candidate_index",
            "proposed_candidate_index",
            "selected_candidate_index",
            "switched",
            "assigned_path",
            "raw_paths",
            "ratios",
            "current_metrics",
            "selected_metrics",
        ):
            if reproduced[key] != recorded.get(key):
                raise ValueError(
                    f"{row['pair_id']} does not reproduce final decision {key}"
                )

    switched = [decision for decision in decisions if decision["switched"]]
    sphere_rows = sphere_receipt.get("rows")
    if (
        sphere_receipt.get("contract_hashes", {}).get("baseline_sha256")
        != _sha256(baseline_path)
        or sphere_receipt.get("contract_hashes", {}).get(
            "candidate_audit_sha256"
        )
        != _sha256(candidate_audit_path)
        or sphere_receipt.get("contract_hashes", {}).get(
            "decision_receipt_sha256"
        )
        != _sha256(decision_receipt_path)
        or not isinstance(sphere_rows, list)
        or [row.get("pair_id") for row in sphere_rows]
        != [decision["pair_id"] for decision in switched]
    ):
        raise ValueError("sphere metrics do not match the final switches")
    sphere_by_id = {row["pair_id"]: row for row in sphere_rows}
    if any(
        sphere_by_id[decision["pair_id"]]["selected_candidate_index"]
        != decision["selected_candidate_index"]
        for decision in switched
    ):
        raise ValueError("sphere metrics select a different sign branch")
    return (
        baseline_records,
        branch_by_id,
        candidate_rows,
        decisions,
        sphere_by_id,
        manifest,
    )


def materialize(
    baseline: dict[str, Any],
    branch_audit: dict[str, Any],
    candidate_audit: dict[str, Any],
    decision_receipt: dict[str, Any],
    sphere_receipt: dict[str, Any],
    *,
    baseline_path: Path,
    branch_audit_path: Path,
    candidate_audit_path: Path,
    decision_receipt_path: Path,
    sphere_receipt_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    (
        baseline_records,
        branch_by_id,
        candidate_rows,
        decisions,
        sphere_by_id,
        manifest,
    ) = _validated_inputs(
        baseline,
        branch_audit,
        candidate_audit,
        decision_receipt,
        sphere_receipt,
        baseline_path=baseline_path,
        candidate_audit_path=candidate_audit_path,
        decision_receipt_path=decision_receipt_path,
        manifest_path=manifest_path,
    )
    records = deepcopy(baseline_records)
    records_by_id = {record["pair_id"]: record for record in records}

    # Preserve the earlier exact 426-row correction of a diagnostic mean that
    # had accidentally been materialized from the angular median.
    for pair_id, branch in branch_by_id.items():
        record = records_by_id[pair_id]
        selected = int(
            record["diagnostics"]["rotation_refinement"][
                "selected_candidate_index"
            ]
        )
        candidate = branch["symmetric_bidirectional"]["candidates"][selected]
        if record["methods"][METHOD] != candidate[METHOD]:
            raise ValueError(f"{pair_id} does not reproduce its branch audit")
        record["diagnostics"]["mean_angular_error"] = float(
            candidate["mean_angular_error"]
        )

    revision = manifest["selector_revision"]
    for audit, decision in zip(candidate_rows, decisions, strict=True):
        pair_id = audit["pair_id"]
        record = records_by_id[pair_id]
        refinement = record["diagnostics"]["rotation_refinement"]
        current = int(decision["incumbent_candidate_index"])
        proposal = int(decision["proposed_candidate_index"])
        selected = int(decision["selected_candidate_index"])
        if (
            int(refinement["selected_candidate_index"]) != current
            or record["methods"][METHOD] != decision["current_metrics"]
            or not math.isclose(
                float(refinement["candidate_angular_medians"][current]),
                float(audit["candidate_angular_medians"][current]),
                rel_tol=0.0,
                abs_tol=ABSOLUTE_TOLERANCE,
            )
        ):
            raise ValueError(f"{pair_id} does not reproduce its incumbent")

        refinement.update(
            {
                "surface_conflict_selector_version": "v2",
                "surface_conflict_rescue_minimum_unique_fraction_threshold": (
                    candidate_audit["definition"][
                        "minimum_unique_fraction_exclusive"
                    ]
                ),
                "surface_conflict_rescue_unique_fraction_threshold": (
                    candidate_audit["definition"][
                        "maximum_unique_fraction_inclusive"
                    ]
                ),
                "surface_conflict_rescue_shared_sampling_eligible": True,
                "surface_conflict_rescue_observed_unique_target_fraction": (
                    audit["observed_unique_target_fraction"]
                ),
                "candidate_surface_intrinsic_edge_scores": deepcopy(
                    audit["candidate_surface_intrinsic_edge_scores"]
                ),
                "candidate_surface_one_ring_metric_scores": deepcopy(
                    audit["candidate_surface_one_ring_metric_scores"]
                ),
                "candidate_symmetric_descriptor_residual_scores": deepcopy(
                    audit["candidate_symmetric_descriptor_residual_scores"]
                ),
                "candidate_conflict_surface_edge_scores": deepcopy(
                    audit["candidate_conflict_surface_edge_scores"]
                ),
                "candidate_conflict_surface_procrustes_scores": deepcopy(
                    audit["candidate_surface_procrustes_scores"]
                ),
                "candidate_conflict_surface_sparse_procrustes_scores": deepcopy(
                    audit["candidate_surface_sparse_procrustes_scores"]
                ),
                "surface_conflict_v1_path": decision.get("v1_assigned_path"),
                "surface_conflict_balanced_thresholds": deepcopy(
                    revision["balanced_surface_evidence"]["thresholds"]
                ),
                "surface_conflict_strong_dense_thresholds": deepcopy(
                    revision["strong_dense_conflict"]["thresholds"]
                ),
                "pre_surface_conflict_rescue_selected_candidate_index": current,
                "surface_conflict_rescue_proposed_candidate_index": proposal,
                "surface_conflict_rescue_path": decision["assigned_path"],
                "surface_conflict_rescue_evaluated": True,
                "surface_conflict_rescue_switched": bool(decision["switched"]),
            }
        )
        if selected == current:
            continue

        record["methods"][METHOD] = deepcopy(decision["selected_metrics"])
        record["methods"][SPHERE_ABLATION] = deepcopy(
            sphere_by_id[pair_id]["sphere_metrics"]
        )
        record["diagnostics"]["mean_angular_error"] = float(
            audit["candidate_angular_means"][selected]
        )
        refinement.update(deepcopy(audit["candidate_refinements"][selected]))
        refinement["selected_candidate_index"] = selected
        refinement["selection_policy"] = (
            f"{refinement['selection_policy']}, overridden by frozen v2 "
            f"surface-conflict path {decision['assigned_path']}"
        )
        refinement["score_measure"] = (
            f"{refinement['score_measure']} with symmetric local metric and "
            "sparse/dense original-surface Procrustes evidence"
        )
        refinement["materialized_surface_conflict_diagnostic_limit"] = (
            "candidate metrics and selected branch are exact; baseline timing "
            "is retained"
        )

    registration = deepcopy(baseline["run_contract"]["registration_options"])
    registration["rotation_surface_conflict_rescue_unique_fraction"] = (
        candidate_audit["definition"]["maximum_unique_fraction_inclusive"]
    )
    registration["surface_conflict_rescue"] = {
        "protocol": manifest["protocol"],
        "minimum_unique_fraction_exclusive": candidate_audit["definition"][
            "minimum_unique_fraction_exclusive"
        ],
        "maximum_unique_fraction_inclusive": candidate_audit["definition"][
            "maximum_unique_fraction_inclusive"
        ],
        "v1_selector": deepcopy(manifest["selector"]),
        "v2_revision": deepcopy(revision),
    }
    contract = {
        "method": "checked exact-metric FAUST frozen-v2 materialization",
        "materializer_code_sha256": _sha256(Path(__file__).resolve()),
        "baseline_file": baseline_path.name,
        "baseline_sha256": _sha256(baseline_path),
        "baseline_run_key": baseline["run_key"],
        "symmetric_branch_audit_file": branch_audit_path.name,
        "symmetric_branch_audit_sha256": _sha256(branch_audit_path),
        "candidate_audit_file": candidate_audit_path.name,
        "candidate_audit_sha256": _sha256(candidate_audit_path),
        "decision_receipt_file": decision_receipt_path.name,
        "decision_receipt_sha256": _sha256(decision_receipt_path),
        "sphere_receipt_file": sphere_receipt_path.name,
        "sphere_receipt_sha256": _sha256(sphere_receipt_path),
        "selector_manifest_file": manifest_path.name,
        "selector_manifest_sha256": _sha256(manifest_path),
        "selection": {
            "shared_sampling_required": True,
            "selector": "frozen v2 balanced surface-conflict sign rule",
            "ground_truth_used_for_runtime_selection": False,
            "ground_truth_used_for_threshold_development": True,
        },
        "parameterization_options": deepcopy(
            baseline["run_contract"]["parameterization_options"]
        ),
        "registration_options": registration,
    }
    switch_count = sum(bool(decision["switched"]) for decision in decisions)
    pair_space = deepcopy(baseline["pair_space"])
    pair_space.update(
        {
            "surface_conflict_candidate_pairs": len(candidate_rows),
            "surface_conflict_switched_pairs": switch_count,
            "surface_conflict_exact_reused_pairs": len(records) - switch_count,
            "surface_conflict_exact_substituted_pairs": switch_count,
        }
    )
    result = {
        **{
            key: deepcopy(value)
            for key, value in baseline.items()
            if key != "records"
        },
        "benchmark": "REYA frozen-v2 sign selection on complete MPI-FAUST",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "exact metric substitution over all 9,900 directed registered-"
            "FAUST pairs; baseline timings are retained"
        ),
        "run_contract": contract,
        "run_key": _canonical_digest(contract),
        "records": records,
        "pair_space": pair_space,
        "surface_conflict_aggregation": {
            "mode": "checked baseline plus frozen exact branch substitution",
            "audited_pair_count": len(candidate_rows),
            "switch_count": switch_count,
            "invariant_pair_count": len(records) - switch_count,
            "sphere_metric_materialization": deepcopy(
                sphere_receipt["summary"]
            ),
            "decision_summary": deepcopy(decision_receipt["summary"]),
            "final_test_acceptance": deepcopy(
                decision_receipt["final_test_acceptance"]
            ),
            "deployment_acceptance": deepcopy(
                decision_receipt["deployment_acceptance"]
            ),
        },
        "timing": {
            "scope": "materialization only; no full candidate wall time claimed"
        },
        "peak_memory": None,
    }
    result["summary"] = summarize(records)
    result["comparison_to_surface_sampling_baseline"] = _comparison(
        baseline_records, records
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("branch_audit", type=Path)
    parser.add_argument("candidate_audit", type=Path)
    parser.add_argument("decision_receipt", type=Path)
    parser.add_argument("sphere_receipt", type=Path)
    parser.add_argument("selector_manifest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    paths = [
        arguments.baseline.resolve(),
        arguments.branch_audit.resolve(),
        arguments.candidate_audit.resolve(),
        arguments.decision_receipt.resolve(),
        arguments.sphere_receipt.resolve(),
        arguments.selector_manifest.resolve(),
    ]
    output_path = arguments.output.resolve()
    if output_path in paths:
        parser.error("--output must not overwrite an input")
    try:
        documents = [json.loads(path.read_text()) for path in paths[:5]]
        result = materialize(
            *documents,
            baseline_path=paths[0],
            branch_audit_path=paths[1],
            candidate_audit_path=paths[2],
            decision_receipt_path=paths[3],
            sphere_receipt_path=paths[4],
            manifest_path=paths[5],
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["summary"], indent=2, allow_nan=False))
    print(
        json.dumps(
            result["comparison_to_surface_sampling_baseline"],
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
