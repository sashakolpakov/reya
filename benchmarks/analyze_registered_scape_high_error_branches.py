#!/usr/bin/env python3
"""Analyze all four signs for the exposed registered-SCAPE high-error cohort.

Registered vertex identity is used by the input branch audit, so every result
from this program is post-exposure failure analysis rather than an independent
benchmark or an inference-time selection rule.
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
ERROR_THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.50)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _unique_records(paths: list[Path]) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for path in paths:
        payload = json.loads(path.resolve().read_text())
        rows = payload.get("records")
        if not isinstance(rows, list):
            raise ValueError(f"{path} omitted records")
        for row in rows:
            pair_id = row.get("pair_id") if isinstance(row, dict) else None
            if not isinstance(pair_id, str) or pair_id in records:
                raise ValueError(f"invalid or duplicate pair in {path}: {pair_id}")
            records[pair_id] = row
    return records


def _metric(audit: dict[str, Any], index: int) -> dict[str, Any]:
    branches = audit.get("candidate_branches")
    if not isinstance(branches, list) or len(branches) != 4:
        raise ValueError(f"{audit.get('pair_id')} omitted four branches")
    branch = branches[index]
    if branch.get("candidate_index") != index:
        raise ValueError(f"{audit.get('pair_id')} branch order changed")
    return branch["metric"]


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


def _ratio(values: Any, proposal: int, incumbent: int, pair_id: str) -> float:
    array = np.asarray(values, dtype=float)
    if array.shape != (4,) or not np.all(np.isfinite(array)) or np.any(array <= 0):
        raise ValueError(f"{pair_id} has invalid candidate scores")
    return float(array[proposal] / array[incumbent])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scape-shard", action="append", required=True, type=Path)
    parser.add_argument("--branch-audit", action="append", required=True, type=Path)
    parser.add_argument("--pair-file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--area-candidate-output",
        type=Path,
        help=(
            "optionally write the full-production label-free high-residual "
            "candidate cohort for a local-area audit"
        ),
    )
    parser.add_argument(
        "--overflow-candidate-output",
        type=Path,
        help="optionally write the label-free coverage-(.45,.48] cohort",
    )
    parser.add_argument(
        "--severe-candidate-output",
        type=Path,
        help="optionally write every label-free symmetric-cycle retry cohort pair",
    )
    arguments = parser.parse_args()

    production = _unique_records(arguments.scape_shard)
    audits = _unique_records(arguments.branch_audit)
    pair_payload = json.loads(arguments.pair_file.resolve().read_text())
    pair_ids = pair_payload.get("geometry_pairs")
    if (
        len(production) != 4970
        or not isinstance(pair_ids, list)
        or len(pair_ids) != 496
        or len(set(pair_ids)) != len(pair_ids)
        or set(pair_ids) != set(audits)
    ):
        raise ValueError("inputs do not exactly cover the 496-pair current cohort")

    rows = []
    for pair_id in pair_ids:
        production_row = production[pair_id]
        audit = audits[pair_id]
        diagnostic = production_row["diagnostics"]["rotation_refinement"]
        selected = audit.get("production_selected_candidate_index")
        oracle = audit.get("oracle_minimum_median_candidate_index")
        if not isinstance(selected, int) or not isinstance(oracle, int):
            raise ValueError(f"{pair_id} omitted selected or oracle sign")
        current_metric = _metric(audit, selected)
        if audit.get("production_selected_metric") != current_metric:
            raise ValueError(f"{pair_id} selected metric is not exact")
        paired = 3 - selected
        kind = (
            "moderate"
            if diagnostic.get("surface_conflict_rescue_evaluated") is True
            else (
                "severe"
                if diagnostic.get("symmetric_cycle_retry_activated") is True
                else "outside_dispatch"
            )
        )
        row: dict[str, Any] = {
            "pair_id": pair_id,
            "kind": kind,
            "selected_candidate_index": selected,
            "paired_candidate_index": paired,
            "oracle_candidate_index": oracle,
            "selected_is_oracle": selected == oracle,
            "paired_is_oracle": paired == oracle,
            "selected_metric": current_metric,
            "paired_metric": _metric(audit, paired),
            "oracle_metric": _metric(audit, oracle),
        }
        if kind == "moderate":
            ratios = {
                "intrinsic": _ratio(
                    diagnostic["candidate_surface_intrinsic_edge_scores"],
                    paired,
                    selected,
                    pair_id,
                ),
                "one_ring": _ratio(
                    diagnostic["candidate_surface_one_ring_metric_scores"],
                    paired,
                    selected,
                    pair_id,
                ),
                "descriptor": _ratio(
                    diagnostic["candidate_symmetric_descriptor_residual_scores"],
                    paired,
                    selected,
                    pair_id,
                ),
                "angular": _ratio(
                    diagnostic["candidate_angular_medians"],
                    paired,
                    selected,
                    pair_id,
                ),
                "edge": _ratio(
                    diagnostic["candidate_conflict_surface_edge_scores"],
                    paired,
                    selected,
                    pair_id,
                ),
                "sparse_procrustes": _ratio(
                    diagnostic[
                        "candidate_conflict_surface_sparse_procrustes_scores"
                    ],
                    paired,
                    selected,
                    pair_id,
                ),
                "dense_procrustes": _ratio(
                    diagnostic["candidate_conflict_surface_procrustes_scores"],
                    paired,
                    selected,
                    pair_id,
                ),
                "unique_target": _ratio(
                    diagnostic[
                        "candidate_surface_conflict_unique_target_fractions"
                    ],
                    paired,
                    selected,
                    pair_id,
                ),
            }
            one_ring = np.asarray(
                diagnostic["candidate_surface_one_ring_metric_scores"], dtype=float
            )
            high_residual_consensus = bool(
                ratios["intrinsic"] <= 0.98
                and ratios["one_ring"] <= 0.98
                and ratios["unique_target"] >= 0.95
                and one_ring[selected] >= 1.0
            )
            dense_consensus = bool(
                ratios["intrinsic"] <= 0.98
                and ratios["one_ring"] <= 0.98
                and ratios["edge"] <= 1.02
                and ratios["sparse_procrustes"] <= 0.90
                and ratios["dense_procrustes"] <= 0.90
                and ratios["unique_target"] >= 0.98
            )
            row.update(
                {
                    "paired_score_ratios": ratios,
                    "incumbent_one_ring_score": float(one_ring[selected]),
                    "high_residual_consensus": high_residual_consensus,
                    "dense_consensus": dense_consensus,
                }
            )
        rows.append(row)

    current = [row["selected_metric"] for row in rows]
    paired = [row["paired_metric"] for row in rows]
    oracle = [row["oracle_metric"] for row in rows]
    paired_deltas = np.asarray(
        [new["median"] - old["median"] for old, new in zip(current, paired, strict=True)]
    )
    moderate = [row for row in rows if row["kind"] == "moderate"]
    high_residual = [row for row in moderate if row["high_residual_consensus"]]
    dense_consensus = [row for row in moderate if row["dense_consensus"]]

    def rule_summary(values: list[dict[str, Any]]) -> dict[str, Any]:
        deltas = np.asarray(
            [
                row["paired_metric"]["median"]
                - row["selected_metric"]["median"]
                for row in values
            ]
        )
        return {
            "switch_count": len(values),
            "paired_is_oracle": sum(row["paired_is_oracle"] for row in values),
            "improved": int(np.sum(deltas < 0.0)),
            "harmed": int(np.sum(deltas > 0.0)),
        }

    payload = {
        "analysis": "registered-SCAPE current high-error four-sign audit",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_status": (
            "post-exposure diagnostic using registered identities only after all "
            "branch maps were completed; not an independent holdout"
        ),
        "pair_count": len(rows),
        "kind_counts": {
            kind: sum(row["kind"] == kind for row in rows)
            for kind in ("moderate", "severe", "outside_dispatch")
        },
        "selected_is_oracle": sum(row["selected_is_oracle"] for row in rows),
        "paired_is_oracle": sum(row["paired_is_oracle"] for row in rows),
        "paired_improves": int(np.sum(paired_deltas < 0.0)),
        "paired_harms": int(np.sum(paired_deltas > 0.0)),
        "aggregates": {
            "current": _aggregate(current),
            "paired": _aggregate(paired),
            "label_oracle": _aggregate(oracle),
        },
        "moderate_rule_diagnostics": {
            "high_residual_consensus": rule_summary(high_residual),
            "dense_consensus": rule_summary(dense_consensus),
        },
        "rows": rows,
    }
    _write_json(arguments.output.resolve(), payload)
    if arguments.area_candidate_output is not None:
        candidates = []
        for pair_id, production_row in production.items():
            diagnostic = production_row["diagnostics"]["rotation_refinement"]
            if diagnostic.get("surface_conflict_rescue_evaluated") is not True:
                continue
            incumbent = diagnostic["pre_surface_conflict_rescue_selected_candidate_index"]
            if not isinstance(incumbent, int):
                raise ValueError(f"{pair_id} omitted its moderate incumbent")
            paired_candidate = 3 - incumbent
            intrinsic_ratio = _ratio(
                diagnostic["candidate_surface_intrinsic_edge_scores"],
                paired_candidate,
                incumbent,
                pair_id,
            )
            one_ring_ratio = _ratio(
                diagnostic["candidate_surface_one_ring_metric_scores"],
                paired_candidate,
                incumbent,
                pair_id,
            )
            unique_ratio = _ratio(
                diagnostic["candidate_surface_conflict_unique_target_fractions"],
                paired_candidate,
                incumbent,
                pair_id,
            )
            incumbent_one_ring = float(
                diagnostic["candidate_surface_one_ring_metric_scores"][incumbent]
            )
            if (
                intrinsic_ratio <= 0.98
                and one_ring_ratio <= 0.98
                and unique_ratio >= 0.95
                and incumbent_one_ring >= 1.0
            ):
                candidates.append(pair_id)
        area_payload = {
            "analysis": (
                "registered-SCAPE label-free high-residual paired-area candidates"
            ),
            "scientific_status": (
                "selection uses only production label-free diagnostics; subsequent "
                "branch accuracy analysis is post-exposure"
            ),
            "selection_rule": {
                "paired_candidate": "3 - incumbent",
                "maximum_intrinsic_ratio": 0.98,
                "maximum_one_ring_ratio": 0.98,
                "minimum_unique_target_ratio": 0.95,
                "minimum_incumbent_one_ring_score": 1.0,
            },
            "geometry_pairs": candidates,
            "sampling_pairs": [],
        }
        _write_json(arguments.area_candidate_output.resolve(), area_payload)
        print(
            json.dumps(
                {
                    "area_candidate_output": str(
                        arguments.area_candidate_output.resolve()
                    ),
                    "area_candidate_count": len(candidates),
                },
                indent=2,
            )
        )
    if arguments.overflow_candidate_output is not None:
        overflow = []
        for pair_id, production_row in production.items():
            diagnostic = production_row["diagnostics"]["rotation_refinement"]
            observed = diagnostic.get(
                "surface_conflict_rescue_observed_unique_target_fraction"
            )
            if observed is not None and 0.45 < float(observed) <= 0.48:
                overflow.append(pair_id)
        overflow_payload = {
            "analysis": "registered-SCAPE label-free conflict overflow candidates",
            "scientific_status": (
                "coverage selection is label-free; subsequent branch accuracy "
                "analysis is post-exposure"
            ),
            "selection_rule": {
                "minimum_unique_target_fraction_exclusive": 0.45,
                "maximum_unique_target_fraction_inclusive": 0.48,
            },
            "geometry_pairs": overflow,
            "sampling_pairs": [],
        }
        _write_json(arguments.overflow_candidate_output.resolve(), overflow_payload)
        print(
            json.dumps(
                {
                    "overflow_candidate_output": str(
                        arguments.overflow_candidate_output.resolve()
                    ),
                    "overflow_candidate_count": len(overflow),
                },
                indent=2,
            )
        )
    if arguments.severe_candidate_output is not None:
        severe = [
            pair_id
            for pair_id, production_row in production.items()
            if production_row["diagnostics"]["rotation_refinement"].get(
                "symmetric_cycle_retry_activated"
            )
            is True
        ]
        severe_payload = {
            "analysis": "registered-SCAPE label-free severe-collapse candidates",
            "scientific_status": (
                "retry activation is label-free; subsequent branch accuracy "
                "analysis is post-exposure"
            ),
            "selection_rule": {
                "symmetric_cycle_retry_activated": True,
            },
            "geometry_pairs": severe,
            "sampling_pairs": [],
        }
        _write_json(arguments.severe_candidate_output.resolve(), severe_payload)
        print(
            json.dumps(
                {
                    "severe_candidate_output": str(
                        arguments.severe_candidate_output.resolve()
                    ),
                    "severe_candidate_count": len(severe),
                },
                indent=2,
            )
        )
    print(json.dumps({key: value for key, value in payload.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
