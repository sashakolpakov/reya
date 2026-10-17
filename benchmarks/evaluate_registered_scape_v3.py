#!/usr/bin/env python3
"""Evaluate the sealed registered-SCAPE v3 output under its frozen gate."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from benchmarks.benchmark_faust_registrations import _canonical_digest, _write_json
from benchmarks.benchmark_registered_scape import (
    EXPECTED_MESH_COUNT,
    EXPECTED_PAIR_COUNT,
    KNOWN_ENDPOINTS,
    _candidate_pair_ids,
    _novel_pair,
    _sha256,
    _shard_pair_ids,
)


THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.50)
BASELINE = "production_without_surface_conflict_v3"
CANDIDATE = "production_surface_conflict_v3"
FROZEN_SELECTOR_VERSION = "v3-scape-holdout"


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("registered-SCAPE evaluation population is empty")
    baseline_metrics = [row["methods"][BASELINE] for row in rows]
    candidate_metrics = [row["methods"][CANDIDATE] for row in rows]
    old = np.asarray([metric["median"] for metric in baseline_metrics], dtype=float)
    new = np.asarray([metric["median"] for metric in candidate_metrics], dtype=float)
    old_pck = np.asarray(
        [metric["pck_0.10"] for metric in baseline_metrics], dtype=float
    )
    new_pck = np.asarray(
        [metric["pck_0.10"] for metric in candidate_metrics], dtype=float
    )
    switched = np.asarray(
        [
            bool(
                row["diagnostics"]["rotation_refinement"][
                    "surface_conflict_rescue_switched"
                ]
            )
            for row in rows
        ],
        dtype=bool,
    )
    lower = new < old - 1e-15
    higher = new > old + 1e-15
    result = {
        "pair_count": len(rows),
        "switch_count": int(np.count_nonzero(switched)),
        "switches_with_lower_pair_median": int(np.count_nonzero(switched & lower)),
        "switches_with_equal_pair_median": int(
            np.count_nonzero(switched & ~(lower | higher))
        ),
        "switches_with_higher_pair_median": int(
            np.count_nonzero(switched & higher)
        ),
        "baseline_mean_pair_median": float(np.mean(old)),
        "candidate_mean_pair_median": float(np.mean(new)),
        "baseline_median_pair_median": float(np.median(old)),
        "candidate_median_pair_median": float(np.median(new)),
        "baseline_worst_pair_median": float(np.max(old)),
        "candidate_worst_pair_median": float(np.max(new)),
        "baseline_macro_pair_pck_0.10": float(np.mean(old_pck)),
        "candidate_macro_pair_pck_0.10": float(np.mean(new_pck)),
        "switched_pair_ids_with_higher_median": [
            row["pair_id"]
            for row, selected in zip(rows, switched & higher, strict=True)
            if selected
        ],
        "threshold_counts": {},
    }
    for threshold in THRESHOLDS:
        old_bad = old >= threshold
        new_bad = new >= threshold
        result["threshold_counts"][f"median_at_least_{threshold:.2f}"] = {
            "baseline": int(np.count_nonzero(old_bad)),
            "candidate": int(np.count_nonzero(new_bad)),
            "resolved": int(np.count_nonzero(old_bad & ~new_bad)),
            "created": int(np.count_nonzero(~old_bad & new_bad)),
        }
    return result


def _acceptance(summary: dict[str, Any]) -> dict[str, Any]:
    threshold = summary["threshold_counts"]["median_at_least_0.20"]
    checks = {
        "zero_switched_pair_median_increases": (
            summary["switches_with_higher_pair_median"] == 0
        ),
        "zero_created_pair_median_at_least_0.20": threshold["created"] == 0,
        "pair_median_at_least_0.20_did_not_increase": (
            threshold["candidate"] <= threshold["baseline"]
        ),
        "macro_pair_pck_0.10_did_not_decrease": (
            summary["candidate_macro_pair_pck_0.10"]
            >= summary["baseline_macro_pair_pck_0.10"] - 1e-15
        ),
    }
    return {"passed": all(checks.values()), "checks": checks}


def _row_selector_contract(row: dict[str, Any]) -> bool:
    diagnostics = row.get("diagnostics", {})
    refinement = diagnostics.get("rotation_refinement", {})
    evaluated = refinement.get("surface_conflict_rescue_evaluated")
    switched = refinement.get("surface_conflict_rescue_switched")
    retry = refinement.get("symmetric_cycle_retry_activated")
    reconstruction = diagnostics.get("baseline_reconstruction")
    if not isinstance(evaluated, bool) or not isinstance(switched, bool):
        return False
    if switched and not evaluated:
        return False
    if evaluated and (
        retry is not False
        or refinement.get("surface_conflict_selector_version")
        != FROZEN_SELECTOR_VERSION
        or refinement.get("surface_conflict_rescue_shared_sampling_eligible")
        is not True
    ):
        return False
    if switched:
        return bool(
            reconstruction == "recomputed_pre_v3_incumbent_branch"
            and refinement.get("surface_conflict_rescue_path") is not None
            and refinement.get(
                "pre_surface_conflict_rescue_selected_candidate_index"
            )
            != refinement.get("selected_candidate_index")
        )
    return bool(
        reconstruction == "identical_unswitched_map"
        and row.get("methods", {}).get(BASELINE)
        == row.get("methods", {}).get(CANDIDATE)
    )


def evaluate(
    results: list[dict[str, Any]],
    manifest: dict[str, Any],
    *,
    result_paths: list[Path],
    manifest_path: Path,
) -> dict[str, Any]:
    runner_path = REPOSITORY_ROOT / "benchmarks" / "benchmark_registered_scape.py"
    evaluator_path = Path(__file__).resolve()
    registration_path = REPOSITORY_ROOT / "reya" / "registration.py"
    inventory_path = (
        REPOSITORY_ROOT
        / "docs"
        / "_data"
        / manifest["sealed_scape_holdout"]["inventory_receipt_file"]
    )
    execution = manifest.get("scape_execution", {})
    preprocessing = manifest.get("scape_preprocessing", {})
    implementation = manifest.get("implementation_freeze", {})
    if (
        manifest.get("protocol")
        != "surface-conflict-rule-v3-scape-holdout"
        or execution.get("runner_sha256") != _sha256(runner_path)
        or execution.get("evaluator_sha256") != _sha256(evaluator_path)
        or implementation.get("registration_sha256") != _sha256(registration_path)
        or manifest["sealed_scape_holdout"]["inventory_receipt_sha256"]
        != _sha256(inventory_path)
        or execution.get("worker_count_per_shard") != 1
        or execution.get("shard_count") != 8
        or execution.get("maximum_concurrent_shards") != 8
        or len(results) != execution.get("shard_count")
        or len(result_paths) != len(results)
    ):
        raise ValueError("registered-SCAPE shard set violates frozen provenance")

    mesh_ids = results[0].get("run_contract", {}).get("mesh_ids")
    if not isinstance(mesh_ids, list) or len(mesh_ids) != EXPECTED_MESH_COUNT:
        raise ValueError("registered-SCAPE shard omitted its mesh inventory")
    pair_ids = _candidate_pair_ids(mesh_ids)
    if len(pair_ids) != EXPECTED_PAIR_COUNT:
        raise ValueError("registered-SCAPE global pair population changed")
    rows_by_pair: dict[str, dict[str, Any]] = {}
    shard_integrity = []
    observed_indices = set()
    for result, result_path in zip(results, result_paths, strict=True):
        contract = result.get("run_contract", {})
        rows = result.get("records")
        digests = result.get("record_sha256")
        shard_count = contract.get("shard_count")
        shard_index = contract.get("shard_index")
        selected = (
            _shard_pair_ids(pair_ids, shard_count, shard_index)
            if isinstance(shard_count, int) and isinstance(shard_index, int)
            else []
        )
        if (
            not result_path.is_file()
            or contract.get("manifest_sha256") != _sha256(manifest_path)
            or contract.get("runner_sha256") != _sha256(runner_path)
            or contract.get("evaluator_sha256") != _sha256(evaluator_path)
            or contract.get("registration_sha256") != _sha256(registration_path)
            or contract.get("inventory_receipt_sha256") != _sha256(inventory_path)
            or contract.get("worker_count_this_shard") != 1
            or contract.get("asset_lru_capacity") != 2
            or shard_count != execution.get("shard_count")
            or not isinstance(shard_index, int)
            or not 0 <= shard_index < shard_count
            or shard_index in observed_indices
            or contract.get("mesh_ids") != mesh_ids
            or contract.get("global_pair_ids_sha256") != _canonical_digest(pair_ids)
            or contract.get("global_directed_pair_count") != EXPECTED_PAIR_COUNT
            or contract.get("selected_pair_ids_sha256")
            != _canonical_digest(selected)
            or contract.get("selected_directed_pair_count") != len(selected)
            or contract.get("canonical_repaired_connectivity_sha256")
            != preprocessing.get("common_repaired_connectivity_sha256")
            or contract.get("parameterization_dependency_sha256")
            != preprocessing.get("parameterization_dependency_sha256")
            or contract.get("common_template_connectivity", {}).get("mesh_id")
            != preprocessing.get("template_mesh_id")
            or contract.get("common_template_connectivity", {}).get("raw_sha256")
            != preprocessing.get("template_raw_sha256")
            or not isinstance(
                contract.get("native_connectivity_sha256_by_mesh"), dict
            )
            or len(set(contract["native_connectivity_sha256_by_mesh"].values()))
            != preprocessing.get("distinct_native_connectivities")
            or not isinstance(rows, list)
            or len(rows) != len(selected)
            or not isinstance(digests, list)
            or digests != [_canonical_digest(row) for row in rows]
            or [row.get("pair_id") for row in rows] != selected
            or any(
                row.get("status") != "completed"
                or row.get("source") != row["pair_id"].split("-to-", 1)[0]
                or row.get("target") != row["pair_id"].split("-to-", 1)[1]
                or row.get("novel_endpoint_disjoint")
                is not _novel_pair(row["pair_id"])
                or set(row.get("methods", {})) != {BASELINE, CANDIDATE}
                or not _row_selector_contract(row)
                for row in rows
            )
        ):
            raise ValueError(
                f"registered-SCAPE shard violates its contract: {result_path.name}"
            )
        observed_indices.add(shard_index)
        for row in rows:
            if row["pair_id"] in rows_by_pair:
                raise ValueError("registered-SCAPE shards overlap")
            rows_by_pair[row["pair_id"]] = row
        shard_integrity.append(
            {
                "shard_index": shard_index,
                "result_file": result_path.name,
                "result_sha256": _sha256(result_path),
                "pair_count": len(rows),
            }
        )
    if observed_indices != set(range(execution["shard_count"])) or set(
        rows_by_pair
    ) != set(pair_ids):
        raise ValueError("registered-SCAPE shards do not cover the global pair space")
    rows = [rows_by_pair[pair_id] for pair_id in pair_ids]
    novel_rows = [row for row in rows if row["novel_endpoint_disjoint"]]
    excluded_rows = [row for row in rows if not row["novel_endpoint_disjoint"]]
    if (
        len(novel_rows) != 4692
        or len(excluded_rows) != 278
        or any(
            not ({row["source"], row["target"]} & KNOWN_ENDPOINTS)
            for row in excluded_rows
        )
    ):
        raise ValueError("registered-SCAPE endpoint exclusions changed")
    summaries = {
        "novel_endpoint_disjoint_4692": _summary(novel_rows),
        "all_directed_pairs_4970": _summary(rows),
        "previously_touched_endpoints_278": _summary(excluded_rows),
    }
    acceptance = _acceptance(summaries["novel_endpoint_disjoint_4692"])
    return {
        "evaluation": "frozen v3 registered-SCAPE holdout gate",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_status": (
            "first correspondence-error evaluation of the geometry-endpoint-"
            "disjoint, mesh000-template-normalized registered-SCAPE index "
            "population under the frozen v3 rule; not native-triangulation SCAPE"
        ),
        "integrity": {
            "shards": sorted(shard_integrity, key=lambda item: item["shard_index"]),
            "manifest_file": manifest_path.name,
            "manifest_sha256": _sha256(manifest_path),
            "runner_sha256": _sha256(runner_path),
            "evaluator_sha256": _sha256(evaluator_path),
            "registration_sha256": _sha256(registration_path),
            "inventory_receipt_sha256": _sha256(inventory_path),
        },
        "registered_index_compatibility_used_for_common_template_preprocessing": (
            True
        ),
        "correspondence_identity_or_error_used_by_runtime_sign_selection": False,
        "correspondence_errors_used_for_evaluation_and_acceptance": True,
        "anti_tuning_rule": manifest["anti_tuning_rule"],
        "summaries": summaries,
        "holdout_acceptance": acceptance,
        "deployment_candidate": acceptance["passed"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    result_paths = [path.resolve() for path in arguments.results]
    manifest_path = arguments.manifest.resolve()
    output_path = arguments.output.resolve()
    if (
        not all(path.is_file() for path in result_paths)
        or not manifest_path.is_file()
        or output_path == manifest_path
        or output_path in result_paths
        or len(set(result_paths)) != len(result_paths)
    ):
        parser.error("result, manifest, and evaluation output must be distinct files")
    try:
        receipt = evaluate(
            [json.loads(path.read_text()) for path in result_paths],
            json.loads(manifest_path.read_text()),
            result_paths=result_paths,
            manifest_path=manifest_path,
        )
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    _write_json(output_path, receipt)
    print(json.dumps(receipt["summaries"], indent=2, allow_nan=False))
    print(json.dumps(receipt["holdout_acceptance"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
