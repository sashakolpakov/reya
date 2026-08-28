#!/usr/bin/env python3
"""Compare the frozen FAUST baseline with its predeclared cycle-selector run."""

from __future__ import annotations

import argparse
from collections import Counter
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

from benchmarks.benchmark_faust_registrations import (
    _canonical_digest,
    _runner_code_sha256,
    select_pairs,
    summarize,
)
from benchmarks.summarize_faust_results import _distribution


METHODS = ("reya_density_vertex", "sphere_nearest_vertex_ablation")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _expected_pair_ids() -> list[str]:
    return [
        f"{source}-to-{target}"
        for source, target in select_pairs(None, all_pairs=True)
    ]


def _validate_complete(
    document: dict[str, Any], label: str, expected: list[str]
) -> list[dict[str, Any]]:
    records = document.get("records")
    pair_space = document.get("pair_space")
    if (
        not isinstance(records, list)
        or not isinstance(pair_space, dict)
        or pair_space.get("complete") is not True
        or pair_space.get("aggregated_pairs") != len(expected)
        or [record.get("pair_id") for record in records] != expected
    ):
        raise ValueError(f"{label} is not a complete ordered FAUST aggregate")
    if document.get("run_key") != _canonical_digest(document.get("run_contract")):
        raise ValueError(f"{label} aggregate run-key checksum changed")
    if document.get("summary") != summarize(records):
        raise ValueError(f"{label} aggregate summary does not match its records")
    rejected = [record["pair_id"] for record in records if record.get("status") != "completed"]
    if rejected:
        raise ValueError(f"{label} contains {len(rejected)} rejected pairs")
    return records


def _without_path(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _without_path(item)
            for key, item in value.items()
            if key not in {"path", "created_utc"}
        }
    if isinstance(value, list):
        return [_without_path(item) for item in value]
    return value


def _contract_without_declared_differences(
    contract: dict[str, Any], *, ignore_runner_hash: bool = False
) -> dict[str, Any]:
    result = dict(contract)
    result.pop("git_sha", None)
    result.pop("shard_count", None)
    result.pop("aggregated_shard_count", None)
    if ignore_runner_hash:
        result.pop("runner_code_sha256", None)
    parameterization = dict(result["parameterization_options"])
    parameterization.setdefault("flash_fallback_anchor_trials", 8)
    result["parameterization_options"] = parameterization
    registration = dict(result["registration_options"])
    registration.pop("rotation_candidate_rescore_margin", None)
    registration.setdefault(
        "rotation_candidate_rescore_policy", "shared-sampling-cycle"
    )
    result["registration_options"] = registration
    return result


def _validated_incremental_source_update(
    baseline_document: dict[str, Any],
    candidate_document: dict[str, Any],
    *,
    baseline_path: Path,
) -> bool:
    baseline_contract = baseline_document["run_contract"]
    candidate_contract = candidate_document["run_contract"]
    if (
        baseline_contract.get("runner_code_sha256")
        == candidate_contract.get("runner_code_sha256")
    ):
        return False
    receipt = candidate_document.get("candidate_incremental_evaluation")
    if not isinstance(receipt, dict):
        raise ValueError(
            "selector source hash changed without an incremental evaluation receipt"
        )
    baseline_receipt = receipt.get("baseline_aggregate")
    materializer = REPOSITORY_ROOT / "benchmarks" / "materialize_faust_selector_candidate.py"
    if (
        not isinstance(baseline_receipt, dict)
        or baseline_receipt.get("sha256") != _sha256(baseline_path)
        or baseline_receipt.get("run_key") != baseline_document.get("run_key")
        or receipt.get("materializer_code_sha256") != _sha256(materializer)
        or candidate_contract.get("runner_code_sha256") != _runner_code_sha256()
        or int(receipt.get("recomputed_changed_branch_rows", -1))
        + int(receipt.get("exact_reused_rows", -1))
        != len(candidate_document.get("records", ()))
    ):
        raise ValueError("selector incremental source-update receipt is invalid")
    return True


def _metric(record: dict[str, Any], method: str, name: str) -> float:
    value = float(record["methods"][method][name])
    if not math.isfinite(value):
        raise ValueError(f"nonfinite {method}:{name} in {record['pair_id']}")
    return value


def _group_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {"pair_count": len(records)}
    for method in METHODS:
        medians = np.asarray([_metric(record, method, "median") for record in records])
        pck = np.asarray([_metric(record, method, "pck_0.10") for record in records])
        output[method] = {
            "mean_pair_median_normalized_euclidean": float(np.mean(medians)),
            "median_pair_median_normalized_euclidean": float(np.median(medians)),
            "macro_pair_pck_0.10": float(np.mean(pck)),
            "catastrophic_pair_median_at_least_0.50": int(
                np.count_nonzero(medians >= 0.50)
            ),
        }
    return output


def _paired_changes(
    baseline: list[dict[str, Any]], candidate: list[dict[str, Any]], method: str
) -> dict[str, Any]:
    baseline_median = np.asarray([_metric(record, method, "median") for record in baseline])
    candidate_median = np.asarray([_metric(record, method, "median") for record in candidate])
    baseline_pck = np.asarray([_metric(record, method, "pck_0.10") for record in baseline])
    candidate_pck = np.asarray([_metric(record, method, "pck_0.10") for record in candidate])
    median_change = candidate_median - baseline_median
    pck_change = candidate_pck - baseline_pck
    tolerance = 1e-15
    return {
        "pairs_lower_median": int(np.count_nonzero(median_change < -tolerance)),
        "pairs_higher_median": int(np.count_nonzero(median_change > tolerance)),
        "pairs_higher_pck_0.10": int(np.count_nonzero(pck_change > tolerance)),
        "pairs_lower_pck_0.10": int(np.count_nonzero(pck_change < -tolerance)),
        "candidate_minus_baseline_pair_median": _distribution(median_change),
        "candidate_minus_baseline_pair_pck_0.10": _distribution(pck_change),
        "catastrophic_pairs_recovered": int(
            np.count_nonzero((baseline_median >= 0.50) & (candidate_median < 0.50))
        ),
        "new_catastrophic_pairs": int(
            np.count_nonzero((baseline_median < 0.50) & (candidate_median >= 0.50))
        ),
    }


def _selector_changes(
    baseline: list[dict[str, Any]], candidate: list[dict[str, Any]]
) -> dict[str, Any]:
    rows = []
    for before, after in zip(baseline, candidate, strict=True):
        old = before["diagnostics"]["rotation_refinement"]
        new = after["diagnostics"]["rotation_refinement"]
        old_index = int(old["selected_candidate_index"])
        new_index = int(new["selected_candidate_index"])
        if old_index == new_index:
            continue
        rows.append(
            {
                "pair_id": before["pair_id"],
                "baseline_candidate": old_index,
                "candidate_candidate": new_index,
                "baseline_pair_median": _metric(before, METHODS[0], "median"),
                "candidate_pair_median": _metric(after, METHODS[0], "median"),
                "baseline_pck_0.10": _metric(before, METHODS[0], "pck_0.10"),
                "candidate_pck_0.10": _metric(after, METHODS[0], "pck_0.10"),
            }
        )
    delta = np.asarray(
        [row["candidate_pair_median"] - row["baseline_pair_median"] for row in rows]
    )
    return {
        "changed_pair_count": len(rows),
        "improved_median_count": int(np.count_nonzero(delta < -1e-15)),
        "degraded_median_count": int(np.count_nonzero(delta > 1e-15)),
        "worst_20_candidate_median": sorted(
            rows,
            key=lambda row: (-row["candidate_pair_median"], row["pair_id"]),
        )[:20],
        "largest_20_median_improvements": sorted(
            rows,
            key=lambda row: (
                row["candidate_pair_median"] - row["baseline_pair_median"],
                row["pair_id"],
            ),
        )[:20],
        "largest_20_median_regressions": sorted(
            rows,
            key=lambda row: (
                row["baseline_pair_median"] - row["candidate_pair_median"],
                row["pair_id"],
            ),
        )[:20],
    }


def compare(
    baseline_document: dict[str, Any],
    candidate_document: dict[str, Any],
    protocol: dict[str, Any],
    *,
    baseline_path: Path,
    candidate_path: Path,
    protocol_path: Path,
    expected_pair_ids: list[str] | None = None,
    holdout_source_start: int = 50,
    expected_holdout_pairs: int = 4950,
) -> dict[str, Any]:
    expected = _expected_pair_ids() if expected_pair_ids is None else expected_pair_ids
    baseline = _validate_complete(baseline_document, "baseline", expected)
    candidate = _validate_complete(candidate_document, "candidate", expected)
    baseline_contract = baseline_document["run_contract"]
    candidate_contract = candidate_document["run_contract"]
    incremental_source_update = _validated_incremental_source_update(
        baseline_document,
        candidate_document,
        baseline_path=baseline_path,
    )
    if (
        _contract_without_declared_differences(
            baseline_contract, ignore_runner_hash=incremental_source_update
        )
        != _contract_without_declared_differences(
            candidate_contract, ignore_runner_hash=incremental_source_update
        )
    ):
        raise ValueError("FAUST runs differ beyond Git/sharding and the declared selector option")
    option_keys = (
        "rotation_candidate_rescore_margin",
        "rotation_candidate_recovery_margin",
        "rotation_candidate_recovery_ratio",
    )
    if (
        baseline_contract["git_sha"] != protocol["baseline"]["git_sha"]
        or baseline_contract["runner_code_sha256"]
        != protocol["baseline"]["runner_code_sha256"]
        or baseline_contract["archive_sha256"] != protocol["baseline"]["archive_sha256"]
        or any(
            baseline_contract["registration_options"][key]
            != protocol["baseline"][key]
            for key in option_keys
        )
        or any(
            candidate_contract["registration_options"][key]
            != protocol["candidate"][key]
            for key in option_keys
        )
    ):
        raise ValueError("FAUST selector runs do not match the frozen protocol")
    for key in ("archive", "ground_truth", "topology", "parameterizations"):
        if _without_path(baseline_document[key]) != _without_path(candidate_document[key]):
            raise ValueError(f"FAUST selector runs disagree on {key}")

    split_records = {}
    for name, predicate in (
        ("full", lambda record: True),
        (
            "development_sources_000_049",
            lambda record: int(record["source"]) < holdout_source_start,
        ),
        (
            "holdout_sources_050_099",
            lambda record: int(record["source"]) >= holdout_source_start,
        ),
    ):
        before = [record for record in baseline if predicate(record)]
        after = [record for record in candidate if predicate(record)]
        split_records[name] = {
            "baseline": _group_summary(before),
            "candidate": _group_summary(after),
            "paired_changes": {
                method: _paired_changes(before, after, method) for method in METHODS
            },
        }

    holdout = split_records["holdout_sources_050_099"]
    old = holdout["baseline"][METHODS[0]]
    new = holdout["candidate"][METHODS[0]]
    checks = {
        "all_4950_holdout_pairs_completed": holdout["candidate"]["pair_count"]
        == expected_holdout_pairs,
        "macro_pck_0.10_improved": new["macro_pair_pck_0.10"]
        > old["macro_pair_pck_0.10"],
        "median_pair_median_not_increased": new[
            "median_pair_median_normalized_euclidean"
        ]
        <= old["median_pair_median_normalized_euclidean"],
        "catastrophic_pair_count_not_increased": new[
            "catastrophic_pair_median_at_least_0.50"
        ]
        <= old["catastrophic_pair_median_at_least_0.50"],
    }
    return {
        "schema_version": 1,
        "benchmark": "frozen FAUST cycle-selector holdout comparison",
        "protocol": protocol["protocol"],
        "integrity": {
            "baseline": {
                "file": baseline_path.name,
                "bytes": baseline_path.stat().st_size,
                "sha256": _sha256(baseline_path),
                "run_key": baseline_document["run_key"],
            },
            "candidate": {
                "file": candidate_path.name,
                "bytes": candidate_path.stat().st_size,
                "sha256": _sha256(candidate_path),
                "run_key": candidate_document["run_key"],
            },
            "protocol": {
                "file": protocol_path.name,
                "bytes": protocol_path.stat().st_size,
                "sha256": _sha256(protocol_path),
            },
            "comparator_code_sha256": _sha256(Path(__file__).resolve()),
        },
        "declared_option_change": {
            "baseline_rotation_candidate_rescore_margin": baseline_contract[
                "registration_options"
            ]["rotation_candidate_rescore_margin"],
            "candidate_rotation_candidate_rescore_margin": candidate_contract[
                "registration_options"
            ]["rotation_candidate_rescore_margin"],
            "runner_code_sha256_equal": baseline_contract["runner_code_sha256"]
            == candidate_contract["runner_code_sha256"],
            "incremental_source_update_validated": incremental_source_update,
            "archive_sha256_equal": baseline_contract["archive_sha256"]
            == candidate_contract["archive_sha256"],
        },
        "split_results": split_records,
        "selector_changes": _selector_changes(baseline, candidate),
        "holdout_acceptance_checks": checks,
        "holdout_accepted": all(checks.values()),
        "external_regression_gates": {
            "five_pair_smoke": "pending separate rerun",
            "available_ten_row_becos": "pending separate diagnostic rerun",
        },
        "status_counts": {
            "baseline": dict(sorted(Counter(record["status"] for record in baseline).items())),
            "candidate": dict(sorted(Counter(record["status"] for record in candidate).items())),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=(
            Path(__file__).resolve().parent
            / "manifests"
            / "faust_cycle_selector_holdout_v1.json"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    paths = [arguments.baseline.resolve(), arguments.candidate.resolve()]
    output = arguments.output.resolve()
    if output in paths:
        parser.error("--output must not overwrite an aggregate")
    try:
        protocol_path = arguments.protocol.resolve()
        payload = compare(
            json.loads(paths[0].read_text()),
            json.loads(paths[1].read_text()),
            json.loads(protocol_path.read_text()),
            baseline_path=paths[0],
            candidate_path=paths[1],
            protocol_path=protocol_path,
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(json.dumps(payload["holdout_acceptance_checks"], indent=2))


if __name__ == "__main__":
    main()
