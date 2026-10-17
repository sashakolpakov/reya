#!/usr/bin/env python3
"""Materialize the checked shared-sampling symmetric-cycle FAUST candidate.

The residual branch audit evaluates every legal sign branch without using the
registered-template labels for selection.  This consumer substitutes the
cycle-selected symmetric-refinement metrics only for pairs whose provisional
density map covers at most one third of target vertices.  Every other row is
copied from the complete fallback-32 shared-cycle aggregate.

The result is an exact metric materialization, not a claim that all 9,900
registrations were timed again.  Its receipts bind both source artifacts and
make that distinction explicit.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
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
    select_pairs,
    summarize,
)


THRESHOLD = 1.0 / 3.0
CATASTROPHIC_THRESHOLD = 0.5
METHOD = "reya_density_vertex"
SPHERE_ABLATION = "sphere_nearest_vertex_ablation"
SELECTION_POLICY = (
    "low-coverage symmetric forward/reverse refinement followed by maximum "
    "dense two-cycle coverage with robust angular tie-break"
)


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


def _validate_baseline(document: dict[str, Any]) -> list[dict[str, Any]]:
    records = document.get("records")
    contract = document.get("run_contract")
    expected = _expected_pair_ids()
    if (
        not isinstance(records, list)
        or not isinstance(contract, dict)
        or [record.get("pair_id") for record in records] != expected
        or document.get("summary") != summarize(records)
        or document.get("run_key") != _canonical_digest(contract)
        or document.get("pair_space", {}).get("complete") is not True
        or Counter(record.get("status") for record in records)
        != {"completed": len(expected)}
    ):
        raise ValueError("baseline is not a checked complete FAUST aggregate")
    parameterization = contract.get("parameterization_options", {})
    registration = contract.get("registration_options", {})
    if (
        parameterization.get("flash_fallback_anchor_trials") != 32
        or registration.get("rotation_candidate_rescore_margin") != 0.005
        or registration.get("rotation_candidate_rescore_policy")
        != "shared-sampling-cycle"
    ):
        raise ValueError("baseline is not the fallback-32 shared-cycle aggregate")
    return records


def _selected_candidate(strategy: dict[str, Any], pair_id: str) -> dict[str, Any]:
    candidates = strategy.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 4:
        raise ValueError(f"{pair_id} omitted four symmetric candidates")
    cycles = np.asarray([candidate["cycle_score"] for candidate in candidates])
    angular = np.asarray(
        [candidate["median_angular_error"] for candidate in candidates]
    )
    if not np.all(np.isfinite(cycles)) or not np.all(np.isfinite(angular)):
        raise ValueError(f"{pair_id} contains nonfinite selector diagnostics")
    selected = int(np.lexsort((angular, -cycles))[0])
    if selected != int(strategy.get("cycle_selected_index", -1)):
        raise ValueError(f"{pair_id} symmetric cycle selector is inconsistent")
    candidate = candidates[selected]
    if not math.isclose(
        float(candidate[METHOD]["median"]),
        float(strategy["cycle_selected_median"]),
        rel_tol=0.0,
        abs_tol=1e-15,
    ):
        raise ValueError(f"{pair_id} selected metric does not match its summary")
    return candidate


def _validate_audit(
    document: dict[str, Any],
    baseline: dict[str, Any],
    baseline_path: Path,
    baseline_records: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    integrity = document.get("integrity", {})
    definition = document.get("definition", {})
    rows = document.get("rows")
    expected = [
        record["pair_id"]
        for record in baseline_records
        if float(record["methods"][METHOD]["unique_target_fraction"])
        <= THRESHOLD
    ]
    if (
        integrity.get("aggregate_sha256") != _sha256(baseline_path)
        or integrity.get("aggregate_run_key") != baseline.get("run_key")
        or definition.get("input_maximum_unique_target_fraction") != THRESHOLD
        or not isinstance(rows, list)
        or [row.get("pair_id") for row in rows] != expected
    ):
        raise ValueError("branch audit does not match the one-third baseline cohort")
    baseline_by_id = {record["pair_id"]: record for record in baseline_records}
    replacements: dict[str, dict[str, Any]] = {}
    for row in rows:
        pair_id = row["pair_id"]
        before = baseline_by_id[pair_id]
        if not math.isclose(
            float(row["aggregate_median"]),
            float(before["methods"][METHOD]["median"]),
            rel_tol=0.0,
            abs_tol=1e-15,
        ):
            raise ValueError(f"{pair_id} audit does not reproduce the baseline")
        replacements[pair_id] = _selected_candidate(
            row["symmetric_bidirectional"], pair_id
        )
    return replacements


def _comparison(
    before: list[dict[str, Any]], after: list[dict[str, Any]]
) -> dict[str, Any]:
    old = np.asarray([record["methods"][METHOD]["median"] for record in before])
    new = np.asarray([record["methods"][METHOD]["median"] for record in after])
    old_bad = old >= CATASTROPHIC_THRESHOLD
    new_bad = new >= CATASTROPHIC_THRESHOLD
    pair_ids = [record["pair_id"] for record in before]
    return {
        "catastrophic_threshold": CATASTROPHIC_THRESHOLD,
        "baseline_catastrophic_pairs": int(np.count_nonzero(old_bad)),
        "candidate_catastrophic_pairs": int(np.count_nonzero(new_bad)),
        "resolved_catastrophic_pairs": int(np.count_nonzero(old_bad & ~new_bad)),
        "new_catastrophic_pairs": int(np.count_nonzero(~old_bad & new_bad)),
        "persistent_catastrophic_pairs": int(np.count_nonzero(old_bad & new_bad)),
        "resolved_pair_ids": [
            pair_id
            for pair_id, selected in zip(pair_ids, old_bad & ~new_bad, strict=True)
            if selected
        ],
        "new_pair_ids": [
            pair_id
            for pair_id, selected in zip(pair_ids, ~old_bad & new_bad, strict=True)
            if selected
        ],
        "persistent_pair_ids": [
            pair_id
            for pair_id, selected in zip(pair_ids, old_bad & new_bad, strict=True)
            if selected
        ],
        "pairs_with_lower_median": int(np.count_nonzero(new < old)),
        "pairs_with_higher_median": int(np.count_nonzero(new > old)),
        "pairs_with_equal_median": int(np.count_nonzero(new == old)),
    }


def materialize(
    baseline: dict[str, Any],
    audit: dict[str, Any],
    *,
    baseline_path: Path,
    audit_path: Path,
) -> dict[str, Any]:
    baseline_records = _validate_baseline(baseline)
    replacements = _validate_audit(
        audit, baseline, baseline_path, baseline_records
    )
    audit_by_id = {row["pair_id"]: row for row in audit["rows"]}
    baseline_by_id = {record["pair_id"]: record for record in baseline_records}
    records = deepcopy(baseline_records)
    for record in records:
        candidate = replacements.get(record["pair_id"])
        if candidate is None:
            continue
        previous = record["diagnostics"]["rotation_refinement"]
        candidates = audit_by_id[record["pair_id"]]["symmetric_bidirectional"][
            "candidates"
        ]
        cycles = np.asarray([item["cycle_score"] for item in candidates])
        selected = int(np.lexsort((
            np.asarray([item["median_angular_error"] for item in candidates]),
            -cycles,
        ))[0])
        record["methods"][METHOD] = deepcopy(candidate[METHOD])
        record["methods"][SPHERE_ABLATION] = deepcopy(candidate[SPHERE_ABLATION])
        record["diagnostics"]["rotation_refinement"] = {
            **previous,
            "correspondence_count": 2 * int(candidate[METHOD]["query_count"]),
            "retained_count": 2
            * int(math.ceil(0.7 * int(candidate[METHOD]["query_count"]))),
            "descriptor_residual_threshold": None,
            "angular_update": None,
            "selected_candidate_index": selected,
            "candidate_scores": None,
            "candidate_margin": None,
            "candidate_angular_updates": None,
            "candidate_angular_medians": [
                float(item["median_angular_error"]) for item in candidates
            ],
            "candidate_forward_unique_fractions": [
                float(item["forward_unique_fraction"]) for item in candidates
            ],
            "candidate_reverse_unique_fractions": [
                float(item["reverse_unique_fraction"]) for item in candidates
            ],
            "candidate_mutual_fractions": [
                float(item["mutual_fraction"]) for item in candidates
            ],
            "candidate_cycle_scores": cycles.tolist(),
            "candidate_cycle_margin": float(
                np.sort(cycles)[-1] - np.sort(cycles)[-2]
            ),
            "score_measure": "dense centered-vertex bidirectional cycle coverage",
            "selection_policy": SELECTION_POLICY,
            "candidate_recovery_ratio": None,
            "symmetric_cycle_retry_unique_fraction_threshold": THRESHOLD,
            "pre_retry_selected_candidate_index": previous[
                "selected_candidate_index"
            ],
            "observed_unique_target_fraction": float(
                baseline_by_id[record["pair_id"]]["methods"][METHOD][
                    "unique_target_fraction"
                ]
            ),
            "symmetric_cycle_retry_shared_sampling_eligible": True,
            "symmetric_cycle_retry_activated": True,
            "materialized_diagnostic_limit": (
                "candidate rotations and metrics are exact; per-candidate "
                "angular-update and descriptor-threshold scalars were not "
                "retained by the branch audit"
            ),
        }

    registration = dict(baseline["run_contract"]["registration_options"])
    registration["rotation_symmetric_cycle_retry_unique_fraction"] = THRESHOLD
    contract = {
        "method": "checked exact-metric FAUST symmetric-cycle materialization",
        "materializer_code_sha256": _sha256(Path(__file__).resolve()),
        "baseline_file": baseline_path.name,
        "baseline_sha256": _sha256(baseline_path),
        "baseline_run_key": baseline["run_key"],
        "branch_audit_file": audit_path.name,
        "branch_audit_sha256": _sha256(audit_path),
        "branch_audit_analyzer_sha256": audit["integrity"][
            "analyzer_code_sha256"
        ],
        "selection": {
            "shared_sampling_required": True,
            "maximum_provisional_unique_target_fraction": THRESHOLD,
            "strategy": "symmetric_bidirectional",
            "selector": "maximum dense two-cycle coverage",
            "ground_truth_used_for_selection": False,
        },
        "parameterization_options": baseline["run_contract"][
            "parameterization_options"
        ],
        "registration_options": registration,
    }
    result = {
        **{key: deepcopy(value) for key, value in baseline.items() if key != "records"},
        "benchmark": "REYA on MPI-FAUST with guarded symmetric-cycle retry",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "exact metric materialization over all 9,900 directed registered-"
            "FAUST pairs; baseline timings are not candidate timings"
        ),
        "run_contract": contract,
        "run_key": _canonical_digest(contract),
        "records": records,
        "aggregation": {
            "mode": "checked baseline plus exact all-branch metric substitution",
            "selected_pair_count": len(replacements),
            "invariant_pair_count": len(records) - len(replacements),
            "source_results": [
                {
                    "path": str(baseline_path),
                    "sha256": _sha256(baseline_path),
                    "role": "complete fallback-32 shared-cycle baseline",
                },
                {
                    "path": str(audit_path),
                    "sha256": _sha256(audit_path),
                    "role": "one-third low-coverage all-branch audit",
                },
            ],
        },
        "timing": {
            "scope": "materialization only; no full candidate wall time claimed"
        },
        "peak_memory": None,
    }
    result["summary"] = summarize(records)
    result["comparison_to_fallback32_baseline"] = _comparison(
        baseline_records, records
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    baseline_path = arguments.baseline.resolve()
    audit_path = arguments.audit.resolve()
    output_path = arguments.output.resolve()
    if output_path in {baseline_path, audit_path}:
        parser.error("--output must not overwrite an input")
    try:
        baseline = json.loads(baseline_path.read_text())
        audit = json.loads(audit_path.read_text())
        result = materialize(
            baseline,
            audit,
            baseline_path=baseline_path,
            audit_path=audit_path,
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
