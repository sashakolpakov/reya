#!/usr/bin/env python3
"""Materialize the frozen FAUST moderate-coverage surface-conflict rescue.

The input baseline already contains the guarded symmetric-cycle, original-
surface geometry, and sampling-area selectors.  This consumer substitutes only
the exact candidate metrics accepted by the independently frozen conflict rule.
It retains baseline timings and makes no claim that all 9,900 registrations
were timed again.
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

from benchmarks.analyze_faust_surface_conflict_rescue import _summary as audit_summary
from benchmarks.benchmark_faust_registrations import (
    _canonical_digest,
    select_pairs,
    summarize,
)
from reya.registration import (
    _SURFACE_CONFLICT_ANGULAR_RATIO,
    _SURFACE_CONFLICT_DESCRIPTOR_DISAGREEMENT_RATIO,
    _SURFACE_CONFLICT_INTRINSIC_EDGE_FRACTION,
    _SURFACE_CONFLICT_INTRINSIC_EDGE_RATIO,
    _SURFACE_CONFLICT_SURFACE_EDGE_RATIO,
    _SURFACE_CONSENSUS_ANGULAR_RATIO,
    _SURFACE_CONSENSUS_DENSE_PROCRUSTES_RATIO,
    _SURFACE_CONSENSUS_DESCRIPTOR_RATIO,
    _SURFACE_CONSENSUS_INTRINSIC_EDGE_RATIO,
    _SURFACE_CONSENSUS_SPARSE_PROCRUSTES_RATIO,
    _SURFACE_CONSENSUS_SURFACE_EDGE_RATIO,
)


METHOD = "reya_density_vertex"
SPHERE_ABLATION = "sphere_nearest_vertex_ablation"
ABSOLUTE_TOLERANCE = 1e-14
SELECTION_POLICY_SUFFIX = (
    "overridden by conservative shared-surface intrinsic conflict rescue"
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
    registration = contract.get("registration_options", {})
    if (
        contract.get("method")
        != "checked exact-metric FAUST surface-geometry materialization"
        or contract.get("selection", {}).get("ground_truth_used_for_selection")
        is not False
        or registration.get("rotation_candidate_rescore_policy")
        != "shared-sampling-cycle"
        or registration.get("rotation_symmetric_cycle_retry_unique_fraction")
        != 1.0 / 3.0
    ):
        raise ValueError("baseline is not the guarded surface-sampling aggregate")
    return records


def _validate_branch_audit(
    document: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    rows = document.get("rows")
    if not isinstance(rows, list) or len(rows) != 426:
        raise ValueError("symmetric branch audit must contain 426 rows")
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        pair_id = row.get("pair_id")
        candidates = row.get("symmetric_bidirectional", {}).get("candidates")
        if (
            not isinstance(pair_id, str)
            or pair_id in result
            or not isinstance(candidates, list)
            or len(candidates) != 4
        ):
            raise ValueError("symmetric branch audit has an invalid row")
        result[pair_id] = row
    return result


def _expected_conflict_pair_ids(
    records: list[dict[str, Any]], minimum: float, maximum: float
) -> list[str]:
    return [
        record["pair_id"]
        for record in records
        if minimum
        < float(record["methods"][METHOD]["unique_target_fraction"])
        <= maximum
        and record["diagnostics"]["rotation_refinement"].get(
            "candidate_scores"
        )
        is not None
    ]


def _validate_conflict_audit(
    document: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    baseline_path: Path,
) -> dict[str, dict[str, Any]]:
    definition = document.get("definition", {})
    consensus = definition.get("surface_consensus", {})
    minimum = float(definition.get("minimum_unique_fraction_exclusive", -1.0))
    maximum = float(definition.get("maximum_unique_fraction_inclusive", -1.0))
    rows = document.get("rows")
    if (
        definition.get("intrinsic_edge_ratio")
        != _SURFACE_CONFLICT_INTRINSIC_EDGE_RATIO
        or definition.get("descriptor_disagreement_ratio")
        != _SURFACE_CONFLICT_DESCRIPTOR_DISAGREEMENT_RATIO
        or definition.get("angular_ratio") != _SURFACE_CONFLICT_ANGULAR_RATIO
        or definition.get("surface_edge_ratio")
        != _SURFACE_CONFLICT_SURFACE_EDGE_RATIO
        or consensus.get("intrinsic_edge_ratio")
        != _SURFACE_CONSENSUS_INTRINSIC_EDGE_RATIO
        or consensus.get("descriptor_ratio")
        != _SURFACE_CONSENSUS_DESCRIPTOR_RATIO
        or consensus.get("angular_ratio") != _SURFACE_CONSENSUS_ANGULAR_RATIO
        or consensus.get("surface_edge_ratio")
        != _SURFACE_CONSENSUS_SURFACE_EDGE_RATIO
        or consensus.get("sparse_procrustes_ratio")
        != _SURFACE_CONSENSUS_SPARSE_PROCRUSTES_RATIO
        or consensus.get("dense_procrustes_ratio")
        != _SURFACE_CONSENSUS_DENSE_PROCRUSTES_RATIO
        or definition.get("ground_truth_used_for_selection") is not False
        or document.get("integrity", {}).get("baseline_sha256")
        != _sha256(baseline_path)
        or not isinstance(rows, list)
        or [row.get("pair_id") for row in rows]
        != _expected_conflict_pair_ids(records, minimum, maximum)
        or document.get("summary") != audit_summary(rows)
    ):
        raise ValueError("surface-conflict audit does not match the baseline")

    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        pair_id = row["pair_id"]
        intrinsic = np.asarray(row["candidate_surface_intrinsic_edge_scores"])
        descriptor = np.asarray(
            row["candidate_symmetric_descriptor_residual_scores"]
        )
        surface_edge = np.asarray(
            row["candidate_conflict_surface_edge_scores"]
        )
        angular = np.asarray(row["candidate_angular_medians"])
        angular_means = np.asarray(row["candidate_angular_means"])
        surface_procrustes = np.asarray(
            row["candidate_surface_procrustes_scores"]
        )
        sparse_surface_procrustes = np.asarray(
            row["candidate_surface_sparse_procrustes_scores"]
        )
        refinements = row.get("candidate_refinements")
        current = int(row["pre_surface_conflict_rescue_selected_candidate_index"])
        proposal = int(np.argmin(intrinsic))
        strict_descriptor_conflict = bool(
            proposal != current
            and intrinsic[proposal]
            <= intrinsic[current] * _SURFACE_CONFLICT_INTRINSIC_EDGE_RATIO
            and descriptor[proposal]
            >= descriptor[current]
            * _SURFACE_CONFLICT_DESCRIPTOR_DISAGREEMENT_RATIO
            and angular[proposal]
            >= angular[current] * _SURFACE_CONFLICT_ANGULAR_RATIO
            and surface_edge[proposal]
            <= surface_edge[current] * _SURFACE_CONFLICT_SURFACE_EDGE_RATIO
        )
        surface_consensus = bool(
            proposal != current
            and intrinsic[proposal]
            <= intrinsic[current] * _SURFACE_CONSENSUS_INTRINSIC_EDGE_RATIO
            and descriptor[proposal]
            >= descriptor[current] * _SURFACE_CONSENSUS_DESCRIPTOR_RATIO
            and angular[proposal]
            >= angular[current] * _SURFACE_CONSENSUS_ANGULAR_RATIO
            and surface_edge[proposal]
            <= surface_edge[current] * _SURFACE_CONSENSUS_SURFACE_EDGE_RATIO
            and sparse_surface_procrustes[proposal]
            <= sparse_surface_procrustes[current]
            * _SURFACE_CONSENSUS_SPARSE_PROCRUSTES_RATIO
            and surface_procrustes[proposal]
            <= surface_procrustes[current]
            * _SURFACE_CONSENSUS_DENSE_PROCRUSTES_RATIO
        )
        switched = strict_descriptor_conflict or surface_consensus
        expected_path = (
            "strict-descriptor-conflict"
            if strict_descriptor_conflict
            else ("surface-consensus" if surface_consensus else None)
        )
        if (
            intrinsic.shape != (4,)
            or descriptor.shape != (4,)
            or surface_edge.shape != (4,)
            or angular.shape != (4,)
            or angular_means.shape != (4,)
            or surface_procrustes.shape != (4,)
            or sparse_surface_procrustes.shape != (4,)
            or not all(
                np.all(np.isfinite(values))
                for values in (
                    intrinsic,
                    descriptor,
                    surface_edge,
                    angular,
                    angular_means,
                    surface_procrustes,
                    sparse_surface_procrustes,
                )
            )
            or not isinstance(refinements, list)
            or len(refinements) != 4
            or row.get("surface_conflict_rescue_proposed_candidate_index")
            != proposal
            or row.get("surface_conflict_rescue_switched") is not switched
            or row.get("surface_conflict_rescue_path") != expected_path
            or row.get("selected_candidate_index")
            != (proposal if switched else current)
            or row.get("surface_conflict_rescue_evaluated") is not True
            or (switched and row.get("candidate_sphere_metrics") is None)
        ):
            raise ValueError(f"{pair_id} does not reproduce the frozen rule")
        result[pair_id] = row
    return result


def _comparison(
    before: list[dict[str, Any]], after: list[dict[str, Any]]
) -> dict[str, Any]:
    old = np.asarray([record["methods"][METHOD]["median"] for record in before])
    new = np.asarray([record["methods"][METHOD]["median"] for record in after])
    pair_ids = [record["pair_id"] for record in before]
    result: dict[str, Any] = {
        "pairs_with_lower_median": int(np.count_nonzero(new < old)),
        "pairs_with_higher_median": int(np.count_nonzero(new > old)),
        "pairs_with_equal_median": int(np.count_nonzero(new == old)),
    }
    for threshold in (0.10, 0.15, 0.20, 0.25, 0.30, 0.50):
        old_bad = old >= threshold
        new_bad = new >= threshold
        key = f"median_at_least_{threshold:.2f}"
        result[key] = {
            "baseline": int(np.count_nonzero(old_bad)),
            "candidate": int(np.count_nonzero(new_bad)),
            "resolved": int(np.count_nonzero(old_bad & ~new_bad)),
            "created": int(np.count_nonzero(~old_bad & new_bad)),
            "persistent_pair_ids": [
                pair_id
                for pair_id, keep in zip(pair_ids, old_bad & new_bad, strict=True)
                if keep
            ],
        }
    return result


def materialize(
    baseline: dict[str, Any],
    branch_audit: dict[str, Any],
    conflict_audit: dict[str, Any],
    *,
    baseline_path: Path,
    branch_audit_path: Path,
    conflict_audit_path: Path,
) -> dict[str, Any]:
    baseline_records = _validate_baseline(baseline)
    branch_by_id = _validate_branch_audit(branch_audit)
    conflict_by_id = _validate_conflict_audit(
        conflict_audit,
        baseline_records,
        baseline_path=baseline_path,
    )
    records = deepcopy(baseline_records)

    # Correct the earlier materializer's median/mean diagnostic mix-up while
    # retaining its already-checked correspondence metrics.
    for record in records:
        branch = branch_by_id.get(record["pair_id"])
        if branch is None:
            continue
        selected = int(
            record["diagnostics"]["rotation_refinement"][
                "selected_candidate_index"
            ]
        )
        candidate = branch["symmetric_bidirectional"]["candidates"][selected]
        if record["methods"][METHOD] != candidate[METHOD]:
            raise ValueError(
                f"{record['pair_id']} does not reproduce its symmetric candidate"
            )
        record["diagnostics"]["mean_angular_error"] = float(
            candidate["mean_angular_error"]
        )

    switch_count = 0
    for record in records:
        audit = conflict_by_id.get(record["pair_id"])
        if audit is None:
            continue
        pair_id = record["pair_id"]
        refinement = record["diagnostics"]["rotation_refinement"]
        current = int(audit["pre_surface_conflict_rescue_selected_candidate_index"])
        proposal = int(audit["surface_conflict_rescue_proposed_candidate_index"])
        selected = int(audit["selected_candidate_index"])
        if (
            int(refinement["selected_candidate_index"]) != current
            or record["methods"][METHOD] != audit["current_metrics"]
            or not math.isclose(
                float(refinement["candidate_angular_medians"][current]),
                float(audit["candidate_angular_medians"][current]),
                rel_tol=0.0,
                abs_tol=ABSOLUTE_TOLERANCE,
            )
        ):
            raise ValueError(f"{pair_id} does not reproduce its incumbent branch")

        refinement.update(
            {
                "surface_conflict_rescue_minimum_unique_fraction_threshold": (
                    conflict_audit["definition"][
                        "minimum_unique_fraction_exclusive"
                    ]
                ),
                "surface_conflict_rescue_unique_fraction_threshold": (
                    conflict_audit["definition"][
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
                "surface_conflict_intrinsic_edge_ratio": (
                    _SURFACE_CONFLICT_INTRINSIC_EDGE_RATIO
                ),
                "surface_conflict_descriptor_disagreement_ratio": (
                    _SURFACE_CONFLICT_DESCRIPTOR_DISAGREEMENT_RATIO
                ),
                "surface_conflict_angular_ratio": _SURFACE_CONFLICT_ANGULAR_RATIO,
                "surface_conflict_surface_edge_ratio": (
                    _SURFACE_CONFLICT_SURFACE_EDGE_RATIO
                ),
                "surface_consensus_intrinsic_edge_ratio": (
                    _SURFACE_CONSENSUS_INTRINSIC_EDGE_RATIO
                ),
                "surface_consensus_descriptor_ratio": (
                    _SURFACE_CONSENSUS_DESCRIPTOR_RATIO
                ),
                "surface_consensus_angular_ratio": (
                    _SURFACE_CONSENSUS_ANGULAR_RATIO
                ),
                "surface_consensus_surface_edge_ratio": (
                    _SURFACE_CONSENSUS_SURFACE_EDGE_RATIO
                ),
                "surface_consensus_sparse_procrustes_ratio": (
                    _SURFACE_CONSENSUS_SPARSE_PROCRUSTES_RATIO
                ),
                "surface_consensus_dense_procrustes_ratio": (
                    _SURFACE_CONSENSUS_DENSE_PROCRUSTES_RATIO
                ),
                "pre_surface_conflict_rescue_selected_candidate_index": current,
                "surface_conflict_rescue_proposed_candidate_index": proposal,
                "surface_conflict_rescue_path": audit[
                    "surface_conflict_rescue_path"
                ],
                "surface_conflict_rescue_evaluated": True,
                "surface_conflict_rescue_switched": bool(
                    audit["surface_conflict_rescue_switched"]
                ),
            }
        )
        if selected == current:
            continue

        switch_count += 1
        candidate_refinement = audit["candidate_refinements"][selected]
        record["methods"][METHOD] = deepcopy(audit["candidate_metrics"])
        record["methods"][SPHERE_ABLATION] = deepcopy(
            audit["candidate_sphere_metrics"]
        )
        record["diagnostics"]["mean_angular_error"] = float(
            audit["candidate_angular_means"][selected]
        )
        refinement.update(deepcopy(candidate_refinement))
        refinement["selected_candidate_index"] = selected
        refinement["selection_policy"] = (
            f"{refinement['selection_policy']}, {SELECTION_POLICY_SUFFIX}"
        )
        refinement["score_measure"] = (
            f"{refinement['score_measure']} with bidirectional one-ring edge "
            "conflict audit"
        )
        refinement["materialized_surface_conflict_diagnostic_limit"] = (
            "candidate metrics and selected branch are exact; baseline timing "
            "is retained"
        )

    definition = conflict_audit["definition"]
    registration = deepcopy(baseline["run_contract"]["registration_options"])
    registration["rotation_surface_conflict_rescue_unique_fraction"] = definition[
        "maximum_unique_fraction_inclusive"
    ]
    registration["surface_conflict_rescue"] = {
        "minimum_unique_fraction_exclusive": definition[
            "minimum_unique_fraction_exclusive"
        ],
        "maximum_unique_fraction_inclusive": definition[
            "maximum_unique_fraction_inclusive"
        ],
        "trimmed_intrinsic_edge_fraction": (
            _SURFACE_CONFLICT_INTRINSIC_EDGE_FRACTION
        ),
        "maximum_intrinsic_edge_ratio": _SURFACE_CONFLICT_INTRINSIC_EDGE_RATIO,
        "minimum_descriptor_disagreement_ratio": (
            _SURFACE_CONFLICT_DESCRIPTOR_DISAGREEMENT_RATIO
        ),
        "minimum_angular_ratio": _SURFACE_CONFLICT_ANGULAR_RATIO,
        "maximum_surface_edge_ratio": _SURFACE_CONFLICT_SURFACE_EDGE_RATIO,
        "surface_consensus": {
            "maximum_intrinsic_edge_ratio": (
                _SURFACE_CONSENSUS_INTRINSIC_EDGE_RATIO
            ),
            "minimum_descriptor_ratio": _SURFACE_CONSENSUS_DESCRIPTOR_RATIO,
            "minimum_angular_ratio": _SURFACE_CONSENSUS_ANGULAR_RATIO,
            "maximum_surface_edge_ratio": (
                _SURFACE_CONSENSUS_SURFACE_EDGE_RATIO
            ),
            "maximum_sparse_procrustes_ratio": (
                _SURFACE_CONSENSUS_SPARSE_PROCRUSTES_RATIO
            ),
            "maximum_dense_procrustes_ratio": (
                _SURFACE_CONSENSUS_DENSE_PROCRUSTES_RATIO
            ),
        },
    }
    contract = {
        "method": "checked exact-metric FAUST surface-conflict materialization",
        "materializer_code_sha256": _sha256(Path(__file__).resolve()),
        "baseline_file": baseline_path.name,
        "baseline_sha256": _sha256(baseline_path),
        "baseline_run_key": baseline["run_key"],
        "symmetric_branch_audit_file": branch_audit_path.name,
        "symmetric_branch_audit_sha256": _sha256(branch_audit_path),
        "surface_conflict_audit_file": conflict_audit_path.name,
        "surface_conflict_audit_sha256": _sha256(conflict_audit_path),
        "selection": {
            "shared_sampling_required": True,
            "selector": (
                "existing guarded symmetric/surface selectors followed by the "
                "frozen moderate-coverage bidirectional one-ring conflict rule"
            ),
            "ground_truth_used_for_selection": False,
        },
        "parameterization_options": deepcopy(
            baseline["run_contract"]["parameterization_options"]
        ),
        "registration_options": registration,
    }
    result = {
        **{key: deepcopy(value) for key, value in baseline.items() if key != "records"},
        "benchmark": (
            "REYA on MPI-FAUST with guarded surface-geometry, sampling, and "
            "moderate-conflict sign selection"
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "exact metric materialization over all 9,900 directed registered-"
            "FAUST pairs; baseline timings are not candidate timings"
        ),
        "run_contract": contract,
        "run_key": _canonical_digest(contract),
        "records": records,
        "surface_conflict_aggregation": {
            "mode": "checked baseline plus exact audited branch substitution",
            "audited_pair_count": len(conflict_by_id),
            "switch_count": switch_count,
            "invariant_pair_count": len(records) - switch_count,
            "development_and_holdout_summary": deepcopy(
                conflict_audit["summary"]
            ),
            "source_results": [
                {
                    "path": str(baseline_path),
                    "sha256": _sha256(baseline_path),
                    "role": "complete guarded surface-sampling baseline",
                },
                {
                    "path": str(branch_audit_path),
                    "sha256": _sha256(branch_audit_path),
                    "role": "exact symmetric branch diagnostics",
                },
                {
                    "path": str(conflict_audit_path),
                    "sha256": _sha256(conflict_audit_path),
                    "role": "complete moderate-coverage conflict audit",
                },
            ],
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
    parser.add_argument("conflict_audit", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    paths = [
        arguments.baseline.resolve(),
        arguments.branch_audit.resolve(),
        arguments.conflict_audit.resolve(),
    ]
    output_path = arguments.output.resolve()
    if output_path in paths:
        parser.error("--output must not overwrite an input")
    try:
        documents = [json.loads(path.read_text()) for path in paths]
        result = materialize(
            *documents,
            baseline_path=paths[0],
            branch_audit_path=paths[1],
            conflict_audit_path=paths[2],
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
