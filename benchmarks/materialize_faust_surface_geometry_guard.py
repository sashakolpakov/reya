#!/usr/bin/env python3
"""Materialize the audited FAUST original-surface geometry guard.

The input baseline is the checked 9,900-pair symmetric-cycle aggregate.  The
geometry audit re-scores the same four label-free sign branches from the
original surfaces.  This consumer changes only rows for which the frozen guard
actually switches branches; candidate correspondence metrics come from the
all-branch audit and are therefore exact rather than estimated.

This is an exact metric materialization.  Baseline timings are retained and no
claim is made that all 9,900 registrations were timed again.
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
from reya.registration import (
    _SURFACE_GEOMETRY_CYCLE_RATIO,
    _SURFACE_GEOMETRY_AREA_RATIO,
    _SURFACE_GEOMETRY_EDGE_TOLERANCE,
    _SURFACE_GEOMETRY_PROCRUSTES_FRACTION,
    _SURFACE_GEOMETRY_PROCRUSTES_RATIO,
    _SURFACE_SAMPLING_AREA_FRACTION,
    _SURFACE_SAMPLING_AREA_RATIO,
    _SURFACE_SAMPLING_CYCLE_RATIO,
    _SURFACE_SAMPLING_DENSE_PROCRUSTES_RATIO,
    _SURFACE_SAMPLING_EDGE_RATIO,
    _SURFACE_SAMPLING_SPARSE_PROCRUSTES_FRACTION,
    _SURFACE_SAMPLING_SPARSE_PROCRUSTES_RATIO,
)


METHOD = "reya_density_vertex"
SPHERE_ABLATION = "sphere_nearest_vertex_ablation"
CATASTROPHIC_THRESHOLD = 0.5
ABSOLUTE_TOLERANCE = 1e-14
SELECTION_POLICY = (
    "maximum dense two-cycle coverage, overridden only by the shared-surface "
    "2%-edge/90%-cycle filter and at least 15% 70%-trimmed "
    "proper-Procrustes and 5% local-area improvement, then by a shared-sampling "
    "area proposal only with 5% area, 10% sparse Procrustes, non-worse dense Procrustes, "
    "2% edge, and 85% cycle guards"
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
    selection = contract.get("selection", {})
    registration = contract.get("registration_options", {})
    if (
        contract.get("method")
        != "checked exact-metric FAUST symmetric-cycle materialization"
        or selection.get("ground_truth_used_for_selection") is not False
        or registration.get("rotation_candidate_rescore_policy")
        != "shared-sampling-cycle"
        or registration.get("rotation_symmetric_cycle_retry_unique_fraction")
        != 1.0 / 3.0
    ):
        raise ValueError("baseline is not the guarded symmetric-cycle aggregate")
    return records


def _validate_audits(
    branch_audit: dict[str, Any],
    geometry_audit: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    branch_rows = branch_audit.get("rows")
    geometry_rows = geometry_audit.get("rows")
    definition = geometry_audit.get("definition", {})
    if (
        not isinstance(branch_rows, list)
        or not isinstance(geometry_rows, list)
        or [row.get("pair_id") for row in geometry_rows]
        != [row.get("pair_id") for row in branch_rows]
        or definition.get("edge_tolerance")
        != _SURFACE_GEOMETRY_EDGE_TOLERANCE
        or definition.get("cycle_ratio") != _SURFACE_GEOMETRY_CYCLE_RATIO
        or definition.get("procrustes_ratio")
        != _SURFACE_GEOMETRY_PROCRUSTES_RATIO
        or definition.get("procrustes_fraction")
        != _SURFACE_GEOMETRY_PROCRUSTES_FRACTION
    ):
        raise ValueError("geometry audit does not match the all-branch cohort")

    branch_by_id: dict[str, dict[str, Any]] = {}
    geometry_by_id: dict[str, dict[str, Any]] = {}
    for branch_row, geometry_row in zip(branch_rows, geometry_rows, strict=True):
        pair_id = branch_row["pair_id"]
        candidates = branch_row.get("symmetric_bidirectional", {}).get(
            "candidates"
        )
        if not isinstance(candidates, list) or len(candidates) != 4:
            raise ValueError(f"{pair_id} omitted four symmetric candidates")
        cycles = np.asarray([candidate["cycle_score"] for candidate in candidates])
        angular = np.asarray(
            [candidate["median_angular_error"] for candidate in candidates]
        )
        edge = np.asarray(geometry_row.get("candidate_surface_edge_scores"))
        procrustes = np.asarray(
            geometry_row.get("candidate_surface_procrustes_scores")
        )
        sparse_procrustes = np.asarray(
            geometry_row.get("candidate_surface_procrustes_30_scores")
        )
        area = np.asarray(
            geometry_row.get("candidate_surface_area_trimmed_scores")
        )
        audited_cycles = np.asarray(geometry_row.get("candidate_cycle_scores"))
        audited_angular = np.asarray(
            geometry_row.get("candidate_angular_medians")
        )
        if (
            edge.shape != (4,)
            or procrustes.shape != (4,)
            or sparse_procrustes.shape != (4,)
            or area.shape != (4,)
            or not np.all(np.isfinite(edge))
            or not np.all(np.isfinite(procrustes))
            or not np.all(np.isfinite(sparse_procrustes))
            or not np.all(np.isfinite(area))
            or not np.allclose(
                audited_cycles, cycles, rtol=0.0, atol=ABSOLUTE_TOLERANCE
            )
            or not np.allclose(
                audited_angular, angular, rtol=0.0, atol=ABSOLUTE_TOLERANCE
            )
        ):
            raise ValueError(f"{pair_id} has inconsistent candidate diagnostics")
        cycle_selected = int(np.lexsort((angular, -cycles))[0])
        eligible = np.flatnonzero(
            (edge <= edge.min() * _SURFACE_GEOMETRY_EDGE_TOLERANCE)
            & (cycles >= cycles.max() * _SURFACE_GEOMETRY_CYCLE_RATIO)
        )
        if not len(eligible):
            raise ValueError(f"{pair_id} geometry filter retained no branch")
        proposal = int(eligible[np.argmin(procrustes[eligible])])
        selected = cycle_selected
        if (
            proposal != cycle_selected
            and procrustes[proposal]
            <= procrustes[cycle_selected] * _SURFACE_GEOMETRY_PROCRUSTES_RATIO
        ):
            selected = proposal
        expected_values = {
            "pre_geometry_guard_selected_candidate_index": cycle_selected,
            "surface_geometry_guard_proposed_candidate_index": proposal,
            "selected_candidate_index": selected,
            "surface_geometry_guard_switched": selected != cycle_selected,
        }
        if any(geometry_row.get(key) != value for key, value in expected_values.items()):
            raise ValueError(f"{pair_id} does not reproduce the frozen guard")
        for metric_key, candidate_index in (
            ("current_metrics", cycle_selected),
            ("candidate_metrics", selected),
        ):
            if geometry_row.get(metric_key) != candidates[candidate_index][METHOD]:
                raise ValueError(f"{pair_id} {metric_key} is not exact")
        branch_by_id[pair_id] = branch_row
        geometry_by_id[pair_id] = geometry_row
    return branch_by_id, geometry_by_id


def _surface_sampling_selected(
    geometry: dict[str, Any], selected: int
) -> tuple[int, int, bool]:
    area = np.asarray(geometry["candidate_surface_area_trimmed_scores"])
    sparse_procrustes = np.asarray(
        geometry["candidate_surface_procrustes_30_scores"]
    )
    dense_procrustes = np.asarray(
        geometry["candidate_surface_procrustes_scores"]
    )
    edge = np.asarray(geometry["candidate_surface_edge_scores"])
    cycle = np.asarray(geometry["candidate_cycle_scores"])
    proposal = int(np.argmin(area))
    switched = bool(
        proposal != selected
        and area[proposal] <= area[selected] * _SURFACE_SAMPLING_AREA_RATIO
        and sparse_procrustes[proposal]
        <= sparse_procrustes[selected]
        * _SURFACE_SAMPLING_SPARSE_PROCRUSTES_RATIO
        and dense_procrustes[proposal]
        <= dense_procrustes[selected]
        * _SURFACE_SAMPLING_DENSE_PROCRUSTES_RATIO
        and edge[proposal] <= edge[selected] * _SURFACE_SAMPLING_EDGE_RATIO
        and cycle[proposal] >= cycle[selected] * _SURFACE_SAMPLING_CYCLE_RATIO
    )
    return (proposal if switched else selected), proposal, switched


def _surface_geometry_selected(
    geometry: dict[str, Any], cycle_selected: int
) -> tuple[int, int, bool]:
    """Replay the current geometry guard from frozen candidate diagnostics.

    The stored audit predates the local-area safety condition, so its recorded
    selected index remains useful for validating that historical artifact but
    must not be treated as the current production decision.
    """
    edge = np.asarray(geometry["candidate_surface_edge_scores"])
    procrustes = np.asarray(geometry["candidate_surface_procrustes_scores"])
    area = np.asarray(geometry["candidate_surface_area_trimmed_scores"])
    cycle = np.asarray(geometry["candidate_cycle_scores"])
    eligible = np.flatnonzero(
        (edge <= edge.min() * _SURFACE_GEOMETRY_EDGE_TOLERANCE)
        & (cycle >= cycle.max() * _SURFACE_GEOMETRY_CYCLE_RATIO)
    )
    if not len(eligible):
        raise ValueError("surface geometry filter retained no branch")
    proposal = int(eligible[np.argmin(procrustes[eligible])])
    switched = bool(
        proposal != cycle_selected
        and procrustes[proposal]
        <= procrustes[cycle_selected] * _SURFACE_GEOMETRY_PROCRUSTES_RATIO
        and area[proposal]
        <= area[cycle_selected] * _SURFACE_GEOMETRY_AREA_RATIO
    )
    return (proposal if switched else cycle_selected), proposal, switched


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
        "pairs_with_lower_median": int(np.count_nonzero(new < old)),
        "pairs_with_higher_median": int(np.count_nonzero(new > old)),
        "pairs_with_equal_median": int(np.count_nonzero(new == old)),
        "resolved_pair_ids": [
            pair_id
            for pair_id, changed in zip(pair_ids, old_bad & ~new_bad, strict=True)
            if changed
        ],
        "new_pair_ids": [
            pair_id
            for pair_id, changed in zip(pair_ids, ~old_bad & new_bad, strict=True)
            if changed
        ],
        "persistent_pair_ids": [
            pair_id
            for pair_id, changed in zip(pair_ids, old_bad & new_bad, strict=True)
            if changed
        ],
    }


def materialize(
    baseline: dict[str, Any],
    branch_audit: dict[str, Any],
    geometry_audit: dict[str, Any],
    *,
    baseline_path: Path,
    branch_audit_path: Path,
    geometry_audit_path: Path,
) -> dict[str, Any]:
    baseline_records = _validate_baseline(baseline)
    branch_by_id, geometry_by_id = _validate_audits(
        branch_audit, geometry_audit
    )
    records = deepcopy(baseline_records)
    geometry_switch_count = 0
    sampling_switch_count = 0
    final_switch_count = 0
    for record in records:
        geometry = geometry_by_id.get(record["pair_id"])
        if geometry is None:
            continue
        pair_id = record["pair_id"]
        branch = branch_by_id[pair_id]["symmetric_bidirectional"]
        cycle_selected = int(
            geometry["pre_geometry_guard_selected_candidate_index"]
        )
        geometry_selected, geometry_proposal, geometry_switched = (
            _surface_geometry_selected(geometry, cycle_selected)
        )
        selected, sampling_proposal, sampling_switched = (
            _surface_sampling_selected(geometry, geometry_selected)
        )
        geometry_switch_count += int(geometry_switched)
        sampling_switch_count += int(sampling_switched)
        if selected == cycle_selected:
            continue
        final_switch_count += 1
        candidate = branch["candidates"][selected]
        if record["methods"][METHOD] != geometry["current_metrics"]:
            raise ValueError(f"{pair_id} baseline does not reproduce cycle selection")
        record["methods"][METHOD] = deepcopy(candidate[METHOD])
        record["methods"][SPHERE_ABLATION] = deepcopy(candidate[SPHERE_ABLATION])
        refinement = record["diagnostics"]["rotation_refinement"]
        record["diagnostics"]["mean_angular_error"] = float(
            candidate["mean_angular_error"]
        )
        refinement.update(
            {
                "selected_candidate_index": selected,
                "candidate_surface_edge_scores": deepcopy(
                    geometry["candidate_surface_edge_scores"]
                ),
                "candidate_surface_procrustes_scores": deepcopy(
                    geometry["candidate_surface_procrustes_scores"]
                ),
                "candidate_surface_sparse_procrustes_scores": deepcopy(
                    geometry["candidate_surface_procrustes_30_scores"]
                ),
                "candidate_surface_area_scores": deepcopy(
                    geometry["candidate_surface_area_trimmed_scores"]
                ),
                "surface_geometry_guard_edge_tolerance": (
                    _SURFACE_GEOMETRY_EDGE_TOLERANCE
                ),
                "surface_geometry_guard_cycle_ratio": (
                    _SURFACE_GEOMETRY_CYCLE_RATIO
                ),
                "surface_geometry_guard_procrustes_ratio": (
                    _SURFACE_GEOMETRY_PROCRUSTES_RATIO
                ),
                "surface_geometry_guard_area_ratio": (
                    _SURFACE_GEOMETRY_AREA_RATIO
                ),
                "pre_geometry_guard_selected_candidate_index": int(
                    geometry["pre_geometry_guard_selected_candidate_index"]
                ),
                "surface_geometry_guard_proposed_candidate_index": int(
                    geometry_proposal
                ),
                "surface_geometry_guard_evaluated": True,
                "surface_geometry_guard_switched": geometry_switched,
                "surface_sampling_area_ratio": _SURFACE_SAMPLING_AREA_RATIO,
                "surface_sampling_sparse_procrustes_ratio": (
                    _SURFACE_SAMPLING_SPARSE_PROCRUSTES_RATIO
                ),
                "surface_sampling_dense_procrustes_ratio": (
                    _SURFACE_SAMPLING_DENSE_PROCRUSTES_RATIO
                ),
                "surface_sampling_edge_ratio": _SURFACE_SAMPLING_EDGE_RATIO,
                "surface_sampling_cycle_ratio": _SURFACE_SAMPLING_CYCLE_RATIO,
                "pre_surface_sampling_guard_selected_candidate_index": (
                    geometry_selected
                ),
                "surface_sampling_guard_proposed_candidate_index": (
                    sampling_proposal
                ),
                "surface_sampling_guard_evaluated": True,
                "surface_sampling_guard_switched": sampling_switched,
                "score_measure": (
                    "dense centered-vertex bidirectional cycle coverage with "
                    "label-free original-surface geometry guard"
                ),
                "selection_policy": SELECTION_POLICY,
                "materialized_surface_geometry_diagnostic_limit": (
                    "candidate metrics and selected branch are exact; baseline "
                    "timing is retained"
                ),
            }
        )

    registration = dict(baseline["run_contract"]["registration_options"])
    registration["surface_geometry_sign_guard"] = {
        "edge_tolerance": _SURFACE_GEOMETRY_EDGE_TOLERANCE,
        "minimum_cycle_ratio": _SURFACE_GEOMETRY_CYCLE_RATIO,
        "maximum_procrustes_ratio": _SURFACE_GEOMETRY_PROCRUSTES_RATIO,
        "trimmed_procrustes_fraction": _SURFACE_GEOMETRY_PROCRUSTES_FRACTION,
        "maximum_area_ratio": _SURFACE_GEOMETRY_AREA_RATIO,
        "trimmed_area_fraction": _SURFACE_SAMPLING_AREA_FRACTION,
    }
    registration["surface_sampling_area_guard"] = {
        "trimmed_area_fraction": _SURFACE_SAMPLING_AREA_FRACTION,
        "maximum_area_ratio": _SURFACE_SAMPLING_AREA_RATIO,
        "sparse_procrustes_fraction": (
            _SURFACE_SAMPLING_SPARSE_PROCRUSTES_FRACTION
        ),
        "maximum_sparse_procrustes_ratio": (
            _SURFACE_SAMPLING_SPARSE_PROCRUSTES_RATIO
        ),
        "maximum_dense_procrustes_ratio": (
            _SURFACE_SAMPLING_DENSE_PROCRUSTES_RATIO
        ),
        "maximum_edge_ratio": _SURFACE_SAMPLING_EDGE_RATIO,
        "minimum_cycle_ratio": _SURFACE_SAMPLING_CYCLE_RATIO,
    }
    contract = {
        "method": "checked exact-metric FAUST surface-geometry materialization",
        "materializer_code_sha256": _sha256(Path(__file__).resolve()),
        "baseline_file": baseline_path.name,
        "baseline_sha256": _sha256(baseline_path),
        "baseline_run_key": baseline["run_key"],
        "branch_audit_file": branch_audit_path.name,
        "branch_audit_sha256": _sha256(branch_audit_path),
        "surface_geometry_audit_file": geometry_audit_path.name,
        "surface_geometry_audit_sha256": _sha256(geometry_audit_path),
        "selection": {
            "shared_sampling_required": True,
            "selector": SELECTION_POLICY,
            "ground_truth_used_for_selection": False,
        },
        "parameterization_options": baseline["run_contract"][
            "parameterization_options"
        ],
        "registration_options": registration,
    }
    result = {
        **{key: deepcopy(value) for key, value in baseline.items() if key != "records"},
        "benchmark": (
            "REYA on MPI-FAUST with guarded surface-geometry and sampling "
            "sign selection"
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "exact metric materialization over all 9,900 directed registered-"
            "FAUST pairs; baseline timings are not candidate timings"
        ),
        "run_contract": contract,
        "run_key": _canonical_digest(contract),
        "records": records,
        "surface_geometry_aggregation": {
            "mode": "checked baseline plus exact audited branch substitution",
            "audited_pair_count": len(geometry_by_id),
            "surface_geometry_switch_count": geometry_switch_count,
            "surface_sampling_switch_count": sampling_switch_count,
            "final_switched_pair_count": final_switch_count,
            "invariant_pair_count": len(records) - final_switch_count,
            "development_and_holdout_summary": deepcopy(
                geometry_audit.get("summary")
            ),
            "source_results": [
                {
                    "path": str(baseline_path),
                    "sha256": _sha256(baseline_path),
                    "role": "complete guarded symmetric-cycle baseline",
                },
                {
                    "path": str(branch_audit_path),
                    "sha256": _sha256(branch_audit_path),
                    "role": "exact all-branch correspondence metrics",
                },
                {
                    "path": str(geometry_audit_path),
                    "sha256": _sha256(geometry_audit_path),
                    "role": "production surface-geometry sign audit",
                },
            ],
        },
        "timing": {
            "scope": "materialization only; no full candidate wall time claimed"
        },
        "peak_memory": None,
    }
    result["summary"] = summarize(records)
    result["comparison_to_symmetric_cycle_baseline"] = _comparison(
        baseline_records, records
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("branch_audit", type=Path)
    parser.add_argument("geometry_audit", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    paths = [
        arguments.baseline.resolve(),
        arguments.branch_audit.resolve(),
        arguments.geometry_audit.resolve(),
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
            geometry_audit_path=paths[2],
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["summary"], indent=2, allow_nan=False))
    print(
        json.dumps(
            result["comparison_to_symmetric_cycle_baseline"],
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
