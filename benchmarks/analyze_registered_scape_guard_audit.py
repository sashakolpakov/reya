#!/usr/bin/env python3
"""Analyze conservative vetoes for old registered-SCAPE surface guards.

The inputs contain exposed registered vertex identities and all four branch
metrics.  This program is therefore a post-exposure diagnostic, not an
inference-time selector and not an independent holdout evaluation.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


METHOD = "production_surface_conflict_v3"
THRESHOLDS = (0.90, 0.925, 0.95, 0.975, 0.99, 1.0, 1.05)
ERROR_THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.50)
PRODUCTION_AREA_RATIO = 0.95


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _unique_records(paths: list[Path], *, field: str) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for path in paths:
        payload = json.loads(path.resolve().read_text())
        values = payload.get(field)
        if not isinstance(values, list):
            raise ValueError(f"{path} has no list named {field}")
        for row in values:
            pair_id = row.get("pair_id") if isinstance(row, dict) else None
            if not isinstance(pair_id, str) or pair_id in records:
                raise ValueError(f"duplicate or invalid pair record in {path}: {pair_id}")
            records[pair_id] = row
    return records


def _branch_metric(audit: dict[str, Any], index: int) -> dict[str, Any]:
    branches = audit.get("candidate_branches")
    if not isinstance(branches, list) or len(branches) != 4:
        raise ValueError(f"{audit.get('pair_id')} has no four-branch audit")
    row = branches[index]
    if row.get("candidate_index") != index or not isinstance(row.get("metric"), dict):
        raise ValueError(f"{audit.get('pair_id')} branch ordering changed")
    return row["metric"]


def _aggregate(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    medians = np.asarray([row["median"] for row in metrics], dtype=float)
    pcks = np.asarray([row["pck_0.10"] for row in metrics], dtype=float)
    return {
        "pair_count": len(metrics),
        "mean_pair_median": float(np.mean(medians)),
        "median_pair_median": float(np.median(medians)),
        "worst_pair_median": float(np.max(medians)),
        "macro_pair_pck_0.10": float(np.mean(pcks)),
        "threshold_counts": {
            f"median_at_least_{threshold:.2f}": int(np.sum(medians >= threshold))
            for threshold in ERROR_THRESHOLDS
        },
    }


def _guard_row(
    production: dict[str, Any], audit: dict[str, Any]
) -> dict[str, Any]:
    diagnostic = production["diagnostics"]["rotation_refinement"]
    geometry = bool(diagnostic.get("surface_geometry_guard_switched"))
    sampling = bool(diagnostic.get("surface_sampling_guard_switched"))
    if geometry == sampling:
        raise ValueError(
            f"{production['pair_id']} must contain exactly one old-guard switch"
        )
    kind = "geometry" if geometry else "sampling"
    pre = diagnostic.get("pre_geometry_guard_selected_candidate_index")
    selected = diagnostic.get("selected_candidate_index")
    if not isinstance(pre, int) or not isinstance(selected, int) or pre == selected:
        raise ValueError(f"{production['pair_id']} has invalid guard branch indices")
    score_fields = {
        "cycle_scores": "candidate_cycle_scores",
        "edge_scores": "candidate_surface_edge_scores",
        "dense_procrustes_scores": "candidate_surface_procrustes_scores",
        "sparse_procrustes_scores": "candidate_surface_sparse_procrustes_scores",
        "area_scores": "candidate_surface_area_scores",
    }
    scores = {}
    for output_name, field_name in score_fields.items():
        values = diagnostic.get(field_name)
        if not isinstance(values, list) or len(values) != 4:
            raise ValueError(f"{production['pair_id']} omitted {field_name}")
        scores[output_name] = [float(value) for value in values]
    geometry_proposal = diagnostic.get(
        "surface_geometry_guard_proposed_candidate_index"
    )
    sampling_proposal = diagnostic.get(
        "surface_sampling_guard_proposed_candidate_index"
    )
    if not isinstance(geometry_proposal, int) or not isinstance(
        sampling_proposal, int
    ):
        raise ValueError(f"{production['pair_id']} omitted old-guard proposals")
    old_metric = _branch_metric(audit, pre)
    new_metric = _branch_metric(audit, selected)
    production_metric = production["methods"][METHOD]
    for key in ("mean", "median", "pck_0.10", "unique_target_fraction"):
        if abs(float(new_metric[key]) - float(production_metric[key])) > 1e-12:
            raise ValueError(
                f"{production['pair_id']} production metric does not match branch audit"
            )
    return {
        "pair_id": production["pair_id"],
        "kind": kind,
        "pre_guard_candidate_index": pre,
        "selected_candidate_index": selected,
        "oracle_candidate_index": audit["oracle_minimum_median_candidate_index"],
        "geometry_proposal_candidate_index": geometry_proposal,
        "sampling_proposal_candidate_index": sampling_proposal,
        **scores,
        "candidate_branch_metrics": [
            _branch_metric(audit, index) for index in range(4)
        ],
        "production_area_ratio": float(
            scores["area_scores"][selected] / scores["area_scores"][pre]
        ),
        "pre_guard_metric": old_metric,
        "production_metric": new_metric,
        "production_minus_pre_guard_median": float(
            new_metric["median"] - old_metric["median"]
        ),
    }


def _select(threshold: float, guard: dict[str, Any]) -> tuple[int, bool, bool]:
    selected = int(guard["pre_guard_candidate_index"])
    geometry_proposal = int(guard["geometry_proposal_candidate_index"])
    area = guard["area_scores"]
    dense = guard["dense_procrustes_scores"]
    if (
        geometry_proposal != selected
        and dense[geometry_proposal] <= dense[selected] * 0.85
        and area[geometry_proposal] <= area[selected] * threshold
    ):
        selected = geometry_proposal
    geometry_switched = selected != guard["pre_guard_candidate_index"]
    pre_sampling = selected
    sampling_proposal = int(guard["sampling_proposal_candidate_index"])
    sparse = guard["sparse_procrustes_scores"]
    edge = guard["edge_scores"]
    cycle = guard["cycle_scores"]
    if (
        sampling_proposal != selected
        and area[sampling_proposal] <= area[selected] * threshold
        and sparse[sampling_proposal] <= sparse[selected] * 0.90
        and dense[sampling_proposal] <= dense[selected]
        and edge[sampling_proposal] <= edge[selected] * 1.02
        and cycle[sampling_proposal] >= cycle[selected] * 0.85
    ):
        selected = sampling_proposal
    return selected, geometry_switched, selected != pre_sampling


def _simulate(
    threshold: float,
    production: dict[str, dict[str, Any]],
    guard_rows: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    metrics = []
    decisions = []
    for pair_id, row in production.items():
        guard = guard_rows.get(pair_id)
        if guard is None:
            metrics.append(row["methods"][METHOD])
        else:
            selected, geometry_switched, sampling_switched = _select(
                threshold, guard
            )
            chosen = guard["candidate_branch_metrics"][selected]
            metrics.append(chosen)
            decisions.append(
                {
                    **guard,
                    "new_selected_candidate_index": selected,
                    "new_geometry_switched": geometry_switched,
                    "new_sampling_switched": sampling_switched,
                    "new_metric": chosen,
                    "new_minus_cycle_median": float(
                        chosen["median"] - guard["pre_guard_metric"]["median"]
                    ),
                }
            )
    aggregate = _aggregate(metrics)
    accepted = [
        row
        for row in decisions
        if row["new_selected_candidate_index"]
        != row["pre_guard_candidate_index"]
    ]
    aggregate["maximum_accepted_area_ratio"] = threshold
    aggregate["accepted_old_guard_switches"] = len(accepted)
    aggregate["new_geometry_switches"] = sum(
        row["new_geometry_switched"] for row in decisions
    )
    aggregate["new_sampling_switches"] = sum(
        row["new_sampling_switched"] for row in decisions
    )
    aggregate["changed_from_production"] = sum(
        row["new_selected_candidate_index"]
        != row["selected_candidate_index"]
        for row in decisions
    )
    aggregate["accepted_improvements"] = sum(
        row["new_minus_cycle_median"] < 0.0 for row in accepted
    )
    aggregate["accepted_harms"] = sum(
        row["new_minus_cycle_median"] > 0.0 for row in accepted
    )
    aggregate["catastrophic_created_by_accepted_guards"] = sum(
        row["pre_guard_metric"]["median"] < 0.50
        and row["new_metric"]["median"] >= 0.50
        for row in accepted
    )
    aggregate["catastrophic_resolved_by_accepted_guards"] = sum(
        row["pre_guard_metric"]["median"] >= 0.50
        and row["new_metric"]["median"] < 0.50
        for row in accepted
    )
    return aggregate


def _current_failure_rows(
    production: dict[str, dict[str, Any]],
    guard_rows: dict[str, dict[str, Any]],
    *,
    threshold: float,
) -> list[dict[str, Any]]:
    rows = []
    for pair_id, production_row in production.items():
        guard = guard_rows.get(pair_id)
        if guard is None:
            metric = production_row["methods"][METHOD]
        else:
            selected, _, _ = _select(PRODUCTION_AREA_RATIO, guard)
            metric = guard["candidate_branch_metrics"][selected]
        if float(metric["median"]) >= threshold:
            rows.append(
                {
                    "pair_id": pair_id,
                    "median": float(metric["median"]),
                    "pck_0.10": float(metric["pck_0.10"]),
                }
            )
    return sorted(rows, key=lambda row: (-row["median"], row["pair_id"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scape-shard", action="append", required=True, type=Path)
    parser.add_argument("--branch-audit", action="append", required=True, type=Path)
    parser.add_argument("--production-replay-audit", action="append", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--failure-pair-output",
        type=Path,
        help="write the exact current median>=0.20 pair cohort for branch auditing",
    )
    arguments = parser.parse_args()
    production = _unique_records(arguments.scape_shard, field="records")
    audits = _unique_records(arguments.branch_audit, field="records")
    if len(production) != 4970:
        raise ValueError(f"expected 4970 production pairs, observed {len(production)}")
    affected = {
        pair_id
        for pair_id, row in production.items()
        if row["diagnostics"]["rotation_refinement"].get(
            "surface_geometry_guard_switched"
        )
        or row["diagnostics"]["rotation_refinement"].get(
            "surface_sampling_guard_switched"
        )
    }
    if affected != set(audits) or len(affected) != 66:
        raise ValueError("branch audit does not exactly cover all 66 old-guard switches")
    rows = {
        pair_id: _guard_row(production[pair_id], audits[pair_id])
        for pair_id in sorted(affected)
    }
    replay_verification = None
    if arguments.production_replay_audit:
        replay = _unique_records(
            arguments.production_replay_audit, field="records"
        )
        if set(replay) != set(rows):
            raise ValueError(
                "production replay must exactly cover all 66 old-guard switches"
            )
        selected_is_oracle = 0
        for pair_id, guard in rows.items():
            expected, _, _ = _select(PRODUCTION_AREA_RATIO, guard)
            actual = replay[pair_id]
            if actual.get("production_selected_candidate_index") != expected:
                raise ValueError(
                    f"{pair_id} production replay selected "
                    f"{actual.get('production_selected_candidate_index')}, expected {expected}"
                )
            expected_metric = guard["candidate_branch_metrics"][expected]
            if actual.get("production_selected_metric") != expected_metric:
                raise ValueError(f"{pair_id} production replay metric is not exact")
            selected_is_oracle += int(actual.get("production_selected_is_oracle") is True)
        replay_verification = {
            "area_ratio": PRODUCTION_AREA_RATIO,
            "pair_count": len(replay),
            "decision_and_metric_exact_matches": len(replay),
            "selected_is_label_oracle": selected_is_oracle,
            "selected_is_not_label_oracle": len(replay) - selected_is_oracle,
            "full_collection_expected_aggregate": _simulate(
                PRODUCTION_AREA_RATIO, production, rows
            ),
        }

    current_failures = _current_failure_rows(
        production, rows, threshold=0.20
    )
    payload = {
        "analysis": "registered-SCAPE old-guard local-area-consensus veto sweep",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_status": (
            "post-exposure diagnostic; thresholds evaluated with registered "
            "identity labels and requiring new independent validation"
        ),
        "definition": (
            "retain a geometry or sampling override only when its 70%-trimmed "
            "local vertex-area residual is at most the stated fraction of the "
            "pre-guard cycle winner's residual"
        ),
        "guard_switch_count": len(rows),
        "geometry_switch_count": sum(row["kind"] == "geometry" for row in rows.values()),
        "sampling_switch_count": sum(row["kind"] == "sampling" for row in rows.values()),
        "production_guard_outcomes": {
            "improved": sum(
                row["production_minus_pre_guard_median"] < 0.0 for row in rows.values()
            ),
            "harmed": sum(
                row["production_minus_pre_guard_median"] > 0.0 for row in rows.values()
            ),
        },
        "production": _aggregate(
            [row["methods"][METHOD] for row in production.values()]
        ),
        "production_replay_verification": replay_verification,
        "production_area95_median_at_least_0.20": current_failures,
        "sweep": [
            _simulate(threshold, production, rows) for threshold in THRESHOLDS
        ],
        "rows": list(rows.values()),
    }
    _write_json(arguments.output.resolve(), payload)
    if arguments.failure_pair_output is not None:
        failure_output = arguments.failure_pair_output.resolve()
        if failure_output == arguments.output.resolve():
            raise ValueError("failure pair output must differ from analysis output")
        _write_json(
            failure_output,
            {
                "analysis": "registered-SCAPE current median>=0.20 cohort",
                "source_analysis": arguments.output.resolve().name,
                "threshold": 0.20,
                "pair_count": len(current_failures),
                "geometry_pairs": [row["pair_id"] for row in current_failures],
                "sampling_pairs": [],
            },
        )
    print(json.dumps(payload["sweep"], indent=2))


if __name__ == "__main__":
    main()
