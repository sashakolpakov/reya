#!/usr/bin/env python3
"""Evaluate a label-free paired-sign local-area rule on registered SCAPE.

The candidate cohort and local-area scores are label-free. Registered vertex
identity is used only after all branch maps are complete, so threshold sweeps
and accuracy claims are post-exposure diagnostics rather than holdout results.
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
THRESHOLDS = (0.90, 0.95, 0.98, 1.00)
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


def _records(paths: list[Path]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in paths:
        payload = json.loads(path.resolve().read_text())
        rows = payload.get("records")
        if not isinstance(rows, list):
            raise ValueError(f"{path} omitted records")
        for row in rows:
            pair_id = row.get("pair_id") if isinstance(row, dict) else None
            if not isinstance(pair_id, str) or pair_id in result:
                raise ValueError(f"invalid or duplicate pair in {path}: {pair_id}")
            result[pair_id] = row
    return result


def _branch_metric(audit: dict[str, Any], index: int) -> dict[str, Any]:
    branches = audit.get("candidate_branches")
    if not isinstance(branches, list) or len(branches) != 4:
        raise ValueError(f"{audit.get('pair_id')} omitted four branches")
    row = branches[index]
    if row.get("candidate_index") != index:
        raise ValueError(f"{audit.get('pair_id')} branch order changed")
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scape-shard", action="append", required=True, type=Path)
    parser.add_argument("--area-audit", action="append", required=True, type=Path)
    parser.add_argument("--candidate-file", required=True, type=Path)
    parser.add_argument("--area95-guard-analysis", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()

    production = _records(arguments.scape_shard)
    audits = _records(arguments.area_audit)
    candidate_payload = json.loads(arguments.candidate_file.resolve().read_text())
    candidate_ids = candidate_payload.get("geometry_pairs")
    if (
        len(production) != 4970
        or not isinstance(candidate_ids, list)
        or len(candidate_ids) != len(set(candidate_ids))
        or set(candidate_ids) != set(audits)
    ):
        raise ValueError("inputs do not exactly cover production and area candidates")

    rows = []
    for pair_id in candidate_ids:
        audit = audits[pair_id]
        selected = int(audit["production_selected_candidate_index"])
        paired = 3 - selected
        oracle = int(audit["oracle_minimum_median_candidate_index"])
        scores = np.asarray(
            audit["label_free_score_variants"]["local_vertex_area"][
                "trimmed_fraction_0.70"
            ],
            dtype=float,
        )
        if scores.shape != (4,) or np.any(scores <= 0.0) or not np.all(
            np.isfinite(scores)
        ):
            raise ValueError(f"{pair_id} has invalid local-area scores")
        current = _branch_metric(audit, selected)
        paired_metric = _branch_metric(audit, paired)
        if audit.get("production_selected_metric") != current:
            raise ValueError(f"{pair_id} does not reproduce production exactly")
        rows.append(
            {
                "pair_id": pair_id,
                "selected_candidate_index": selected,
                "paired_candidate_index": paired,
                "oracle_candidate_index": oracle,
                "paired_is_oracle": paired == oracle,
                "cohort": "high_error" if current["median"] >= 0.20 else "control",
                "area_scores": scores.tolist(),
                "paired_area_ratio": float(scores[paired] / scores[selected]),
                "selected_metric": current,
                "paired_metric": paired_metric,
            }
        )

    production_metrics = {
        pair_id: row["methods"][METHOD] for pair_id, row in production.items()
    }
    guard_payload = json.loads(arguments.area95_guard_analysis.resolve().read_text())
    guard_rows = guard_payload.get("rows")
    if not isinstance(guard_rows, list) or len(guard_rows) != 66:
        raise ValueError("area95 guard analysis must contain its 66 affected rows")
    for row in guard_rows:
        pair_id = row.get("pair_id")
        if pair_id not in production_metrics:
            raise ValueError(f"area95 guard contains an unknown pair: {pair_id}")
        production_metrics[pair_id] = (
            row["production_metric"]
            if float(row["production_area_ratio"]) <= 0.95
            else row["pre_guard_metric"]
        )
    baseline = [production_metrics[pair_id] for pair_id in production]
    sweep = {}
    for threshold in THRESHOLDS:
        switched = [row for row in rows if row["paired_area_ratio"] <= threshold]
        switch_ids = {row["pair_id"] for row in switched}
        deltas = np.asarray(
            [
                row["paired_metric"]["median"] - row["selected_metric"]["median"]
                for row in switched
            ],
            dtype=float,
        )
        substituted = [
            (
                next(
                    row["paired_metric"]
                    for row in switched
                    if row["pair_id"] == pair_id
                )
                if pair_id in switch_ids
                else production_metrics[pair_id]
            )
            for pair_id in production
        ]
        sweep[f"maximum_area_ratio_{threshold:.2f}"] = {
            "switch_count": len(switched),
            "high_error_switch_count": sum(
                row["cohort"] == "high_error" for row in switched
            ),
            "control_switch_count": sum(
                row["cohort"] == "control" for row in switched
            ),
            "paired_is_oracle": sum(row["paired_is_oracle"] for row in switched),
            "improved": int(np.sum(deltas < 0.0)),
            "harmed": int(np.sum(deltas > 0.0)),
            "source_partition": {
                name: {
                    "switch_count": len(partition),
                    "high_error_switch_count": sum(
                        row["cohort"] == "high_error" for row in partition
                    ),
                    "control_switch_count": sum(
                        row["cohort"] == "control" for row in partition
                    ),
                    "improved": sum(
                        row["paired_metric"]["median"]
                        < row["selected_metric"]["median"]
                        for row in partition
                    ),
                    "harmed": sum(
                        row["paired_metric"]["median"]
                        > row["selected_metric"]["median"]
                        for row in partition
                    ),
                }
                for name, partition in (
                    (
                        "sources_mesh000_035",
                        [
                            row
                            for row in switched
                            if int(row["pair_id"][4:7]) <= 35
                        ],
                    ),
                    (
                        "sources_mesh036_071",
                        [
                            row
                            for row in switched
                            if int(row["pair_id"][4:7]) >= 36
                        ],
                    ),
                )
            },
            "full_production_aggregate": _aggregate(substituted),
        }

    payload = {
        "analysis": "registered-SCAPE paired-sign local-area rule",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_status": (
            "post-exposure diagnostic; candidates and scores are label-free, but "
            "registered identities evaluate branches and threshold sweeps"
        ),
        "candidate_count": len(rows),
        "candidate_cohorts": {
            cohort: sum(row["cohort"] == cohort for row in rows)
            for cohort in ("high_error", "control")
        },
        "production_baseline": _aggregate(baseline),
        "area_ratio_sweep": sweep,
        "rows": rows,
    }
    _write_json(arguments.output.resolve(), payload)
    print(json.dumps({key: value for key, value in payload.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
