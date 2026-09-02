#!/usr/bin/env python3
"""Verify production v3 parity and report its explicitly post-hoc FAUST result."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from benchmarks.analyze_faust_failures import REYA, _validate_complete
from reya.registration import (
    _SURFACE_CONFLICT_MINIMUM_UNIQUE_TARGET_RATIO,
    _surface_conflict_rule_v3_decision,
)


THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.50)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _write(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    old = np.asarray([row["current_metrics"]["median"] for row in rows])
    new = np.asarray([row["selected_metrics"]["median"] for row in rows])
    old_pck = np.asarray([row["current_metrics"]["pck_0.10"] for row in rows])
    new_pck = np.asarray([row["selected_metrics"]["pck_0.10"] for row in rows])
    switched = np.asarray([row["switched"] for row in rows], dtype=bool)
    lower = new < old - 1e-15
    higher = new > old + 1e-15
    result = {
        "pair_count": len(rows),
        "switch_count": int(np.count_nonzero(switched)),
        "switches_with_lower_pair_median": int(np.count_nonzero(switched & lower)),
        "switches_with_equal_pair_median": int(
            np.count_nonzero(switched & ~(lower | higher))
        ),
        "switches_with_higher_pair_median": int(np.count_nonzero(switched & higher)),
        "current_mean_pair_median": float(np.mean(old)),
        "selected_mean_pair_median": float(np.mean(new)),
        "current_median_pair_median": float(np.median(old)),
        "selected_median_pair_median": float(np.median(new)),
        "current_worst_pair_median": float(np.max(old)),
        "selected_worst_pair_median": float(np.max(new)),
        "current_macro_pair_pck_0.10": float(np.mean(old_pck)),
        "selected_macro_pair_pck_0.10": float(np.mean(new_pck)),
        "switched_pair_ids_with_higher_median": [
            row["pair_id"]
            for row, keep in zip(rows, switched & higher, strict=True)
            if keep
        ],
        "threshold_counts": {},
    }
    for threshold in THRESHOLDS:
        old_bad = old >= threshold
        new_bad = new >= threshold
        result["threshold_counts"][f"median_at_least_{threshold:.2f}"] = {
            "current": int(np.count_nonzero(old_bad)),
            "selected": int(np.count_nonzero(new_bad)),
            "resolved": int(np.count_nonzero(old_bad & ~new_bad)),
            "created": int(np.count_nonzero(~old_bad & new_bad)),
        }
    return result


def verify(
    baseline: dict[str, Any],
    audit: dict[str, Any],
    v2_receipt: dict[str, Any],
    v2_manifest: dict[str, Any],
    v3_manifest: dict[str, Any],
    *,
    baseline_path: Path,
    audit_baseline: dict[str, Any] | None = None,
    audit_baseline_path: Path | None = None,
    audit_path: Path,
    v2_receipt_path: Path,
    v2_manifest_path: Path,
    v3_manifest_path: Path,
) -> dict[str, Any]:
    records = _validate_complete(baseline, "baseline")
    baseline_by_id = {record["pair_id"]: record for record in records}
    if (audit_baseline is None) != (audit_baseline_path is None):
        raise ValueError("audit baseline document and path must be provided together")
    frozen_baseline = baseline if audit_baseline is None else audit_baseline
    frozen_baseline_path = (
        baseline_path if audit_baseline_path is None else audit_baseline_path
    )
    frozen_records = _validate_complete(frozen_baseline, "audit baseline")
    frozen_by_id = {record["pair_id"]: record for record in frozen_records}
    if list(frozen_by_id) != list(baseline_by_id):
        raise ValueError("derived and audit baselines have different pair spaces")
    candidate_rows = audit.get("rows")
    decisions = v2_receipt.get("decisions")
    extension = v3_manifest.get("extends", {})
    posthoc = v3_manifest.get("faust_posthoc_development", {})
    revision = v3_manifest.get("selector_revision", {})
    if (
        not isinstance(candidate_rows, list)
        or not isinstance(decisions, list)
        or [row.get("pair_id") for row in candidate_rows]
        != [row.get("pair_id") for row in decisions]
        or audit.get("integrity", {}).get("baseline_sha256")
        != _sha256(frozen_baseline_path)
        or v2_receipt.get("stage") != "final"
        or v2_receipt.get("final_test_acceptance", {}).get("passed") is not False
        or v2_receipt.get("deployment_acceptance", {}).get("passed") is not False
        or v2_receipt.get("integrity", {}).get("audit_sha256") != _sha256(audit_path)
        or v2_receipt.get("integrity", {}).get("manifest_sha256")
        != _sha256(v2_manifest_path)
        or extension.get("filename") != v2_manifest_path.name
        or extension.get("sha256") != _sha256(v2_manifest_path)
        or posthoc.get("v2_final_receipt_sha256") != _sha256(v2_receipt_path)
        or revision.get(
            "minimum_proposal_to_incumbent_unique_target_fraction_ratio"
        )
        != _SURFACE_CONFLICT_MINIMUM_UNIQUE_TARGET_RATIO
        or revision.get("ground_truth_used_for_runtime_decision") is not False
    ):
        raise ValueError("v3 inputs do not reproduce the failed frozen-v2 contract")

    selected_by_id: dict[str, dict[str, Any]] = {}
    candidate_results = []
    for row, v2 in zip(candidate_rows, decisions, strict=True):
        current = int(v2["incumbent_candidate_index"])
        metrics = row["candidate_metrics_by_index"]
        unique = np.asarray(
            [metric["unique_target_fraction"] for metric in metrics], dtype=float
        )
        production = _surface_conflict_rule_v3_decision(
            current,
            np.asarray(row["candidate_surface_intrinsic_edge_scores"]),
            np.asarray(row["candidate_surface_one_ring_metric_scores"]),
            np.asarray(row["candidate_symmetric_descriptor_residual_scores"]),
            np.asarray(row["candidate_angular_medians"]),
            np.asarray(row["candidate_conflict_surface_edge_scores"]),
            np.asarray(row["candidate_surface_sparse_procrustes_scores"]),
            np.asarray(row["candidate_surface_procrustes_scores"]),
            unique,
        )
        if (
            production.proposal != v2["proposed_candidate_index"]
            or production.v1_path != v2.get("v1_assigned_path")
            or list(production.v1_raw_paths) != v2.get("v1_raw_paths")
            or production.v2_path != v2.get("assigned_path")
            or list(production.v2_raw_paths) != v2.get("raw_paths")
        ):
            raise ValueError(f"{row['pair_id']} production helper diverges from v2")
        selected = production.proposal if production.selected_path else current
        switched = selected != current
        result = {
            "pair_id": row["pair_id"],
            "source": row["source"],
            "target": row["target"],
            "incumbent_candidate_index": current,
            "proposed_candidate_index": production.proposal,
            "selected_candidate_index": selected,
            "switched": switched,
            "v1_path": production.v1_path,
            "v2_path": production.v2_path,
            "selected_path": production.selected_path,
            "proposal_to_incumbent_unique_target_ratio": (
                production.unique_target_ratio
            ),
            "current_metrics": row["current_metrics"],
            "selected_metrics": metrics[selected],
        }
        for label, records_by_id in (
            ("audit", frozen_by_id),
            ("derived", baseline_by_id),
        ):
            if records_by_id[row["pair_id"]]["methods"][REYA] != result[
                "current_metrics"
            ]:
                raise ValueError(
                    f"{row['pair_id']} does not reproduce the {label} baseline"
                )
        candidate_results.append(result)
        if switched:
            selected_by_id[row["pair_id"]] = result

    complete_results = []
    for record in records:
        selected = selected_by_id.get(record["pair_id"])
        current_metrics = record["methods"][REYA]
        complete_results.append(
            {
                "pair_id": record["pair_id"],
                "source": record["source"],
                "target": record["target"],
                "switched": selected is not None,
                "current_metrics": current_metrics,
                "selected_metrics": (
                    current_metrics if selected is None else selected["selected_metrics"]
                ),
            }
        )

    summaries = {
        "all_9900_posthoc": _summary(complete_results),
        "candidate_rows_posthoc": _summary(candidate_results),
        "development_sources_000_049_posthoc": _summary(
            [row for row in candidate_results if int(row["source"]) < 50]
        ),
        "validation_sources_050_069_posthoc": _summary(
            [row for row in candidate_results if 50 <= int(row["source"]) < 70]
        ),
        "former_final_sources_070_099_posthoc": _summary(
            [row for row in candidate_results if int(row["source"]) >= 70]
        ),
    }
    complete = summaries["all_9900_posthoc"]
    declared = v3_manifest["posthoc_faust_result"]
    comparisons = {
        "switches": complete["switch_count"],
        "switches_with_lower_pair_median": complete[
            "switches_with_lower_pair_median"
        ],
        "switches_with_higher_pair_median": complete[
            "switches_with_higher_pair_median"
        ],
        "mean_pair_median": complete["selected_mean_pair_median"],
        "median_pair_median": complete["selected_median_pair_median"],
        "macro_pair_pck_0.10": complete["selected_macro_pair_pck_0.10"],
        "pair_median_at_least_0.20": complete["threshold_counts"][
            "median_at_least_0.20"
        ]["selected"],
        "pair_median_at_least_0.30": complete["threshold_counts"][
            "median_at_least_0.30"
        ]["selected"],
        "pair_median_at_least_0.50": complete["threshold_counts"][
            "median_at_least_0.50"
        ]["selected"],
        "worst_pair_median": complete["selected_worst_pair_median"],
    }
    mismatches = {
        key: {"computed": value, "declared": declared[key]}
        for key, value in comparisons.items()
        if not math.isclose(
            float(value), float(declared[key]), rel_tol=0.0, abs_tol=1e-14
        )
    }
    if mismatches and audit_baseline is None:
        raise ValueError(
            "production v3 does not reproduce its frozen post-hoc receipt: "
            + json.dumps(mismatches, sort_keys=True)
        )

    return {
        "benchmark": "production-v3 parity and post-hoc complete FAUST audit",
        "scientific_status": (
            "post-hoc development only; registered SCAPE is the sealed v3 holdout"
            if audit_baseline is None
            else (
                "post-hoc current-selector materialization; the severe-stage "
                "area rule was developed after registered-SCAPE exposure"
            )
        ),
        "integrity": {
            "baseline_file": baseline_path.name,
            "baseline_sha256": _sha256(baseline_path),
            "audit_baseline_file": frozen_baseline_path.name,
            "audit_baseline_sha256": _sha256(frozen_baseline_path),
            "candidate_audit_file": audit_path.name,
            "candidate_audit_sha256": _sha256(audit_path),
            "failed_v2_receipt_file": v2_receipt_path.name,
            "failed_v2_receipt_sha256": _sha256(v2_receipt_path),
            "v2_manifest_sha256": _sha256(v2_manifest_path),
            "v3_manifest_sha256": _sha256(v3_manifest_path),
            "production_registration_sha256": _sha256(
                REPOSITORY_ROOT / "reya" / "registration.py"
            ),
            "verifier_code_sha256": _sha256(Path(__file__).resolve()),
        },
        "runtime_selection_uses_ground_truth": False,
        "threshold_development_used_all_faust_ground_truth": True,
        "frozen_v3_receipt_comparison": {
            "matches": not bool(mismatches),
            "expected_to_match": audit_baseline is None,
            "mismatches": mismatches,
        },
        "summaries": summaries,
        "vetoed_v2_regressions": [
            decision["pair_id"]
            for decision in decisions
            if decision["switched"]
            and decision["selected_metrics"]["median"]
            > decision["current_metrics"]["median"] + 1e-15
            and decision["pair_id"] not in selected_by_id
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate_audit", type=Path)
    parser.add_argument("failed_v2_receipt", type=Path)
    parser.add_argument("v2_manifest", type=Path)
    parser.add_argument("v3_manifest", type=Path)
    parser.add_argument(
        "--audit-baseline",
        type=Path,
        help=(
            "original baseline named by the frozen candidate audit when the "
            "positional baseline is a later disjoint-stage materialization"
        ),
    )
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    paths = [
        arguments.baseline.resolve(),
        arguments.candidate_audit.resolve(),
        arguments.failed_v2_receipt.resolve(),
        arguments.v2_manifest.resolve(),
        arguments.v3_manifest.resolve(),
    ]
    audit_baseline_path = (
        arguments.audit_baseline.resolve()
        if arguments.audit_baseline is not None
        else None
    )
    output = arguments.output.resolve()
    if output in paths or output == audit_baseline_path:
        parser.error("--output must not overwrite an input")
    try:
        documents = [json.loads(path.read_text()) for path in paths]
        audit_baseline = (
            json.loads(audit_baseline_path.read_text())
            if audit_baseline_path is not None
            else None
        )
        payload = verify(
            *documents,
            baseline_path=paths[0],
            audit_baseline=audit_baseline,
            audit_baseline_path=audit_baseline_path,
            audit_path=paths[1],
            v2_receipt_path=paths[2],
            v2_manifest_path=paths[3],
            v3_manifest_path=paths[4],
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    _write(output, payload)
    print(json.dumps(payload["summaries"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
