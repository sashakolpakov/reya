#!/usr/bin/env python3
"""Summarize label-free score variants against a labeled SCAPE branch audit.

This is explicitly post-exposure failure analysis. Registered vertex identity
chooses each four-branch oracle only after every label-free score and branch
map has been computed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


FRACTIONS = ("trimmed_fraction_0.70", "trimmed_fraction_0.85", "trimmed_fraction_1.00")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _ratio(values: Any, paired: int, selected: int, pair_id: str) -> float:
    array = np.asarray(values, dtype=float)
    if array.shape != (4,) or np.any(array <= 0.0) or not np.all(np.isfinite(array)):
        raise ValueError(f"{pair_id} has invalid four-branch scores")
    return float(array[paired] / array[selected])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()

    records: dict[str, dict[str, Any]] = {}
    for path in arguments.audit:
        payload = json.loads(path.resolve().read_text())
        for row in payload.get("records", []):
            pair_id = row.get("pair_id") if isinstance(row, dict) else None
            if not isinstance(pair_id, str) or pair_id in records:
                raise ValueError(f"invalid or duplicate pair in {path}: {pair_id}")
            records[pair_id] = row
    if not records:
        raise ValueError("score-variant audit is empty")

    rows = []
    for pair_id, audit in records.items():
        selected = int(audit["production_selected_candidate_index"])
        paired = 3 - selected
        oracle = int(audit["oracle_minimum_median_candidate_index"])
        variants = audit.get("label_free_score_variants")
        alignment = audit.get("label_free_alignment_scores")
        if not isinstance(variants, dict) or not isinstance(alignment, dict):
            raise ValueError(f"{pair_id} omitted requested label-free variants")
        ratios: dict[str, dict[str, float]] = {}
        for name, score_sets in variants["symmetric_features"].items():
            ratios[name] = {
                fraction: _ratio(score_sets[fraction], paired, selected, pair_id)
                for fraction in FRACTIONS
            }
        for name in ("surface_procrustes", "local_vertex_area"):
            ratios[name] = {
                fraction: _ratio(
                    variants[name][fraction], paired, selected, pair_id
                )
                for fraction in FRACTIONS
            }
        moment = np.asarray(alignment["moments"], dtype=float)
        nearest = np.asarray(alignment["nearest"], dtype=float)
        if moment.shape != (4,) or nearest.shape != (4,):
            raise ValueError(f"{pair_id} omitted four alignment scores")
        selected_metric = audit["production_selected_metric"]
        paired_metric = audit["candidate_branches"][paired]["metric"]
        rows.append(
            {
                "pair_id": pair_id,
                "cohort": (
                    "high_error"
                    if selected_metric["median"] >= 0.20
                    else "control"
                ),
                "selected_candidate_index": selected,
                "paired_candidate_index": paired,
                "oracle_candidate_index": oracle,
                "paired_is_oracle": paired == oracle,
                "selected_median": selected_metric["median"],
                "paired_median": paired_metric["median"],
                "paired_delta_median": (
                    paired_metric["median"] - selected_metric["median"]
                ),
                "alignment_moment_argmin": int(np.argmin(moment)),
                "alignment_nearest_argmin": int(np.argmin(nearest)),
                "alignment_moment_paired_ratio": _ratio(
                    moment, paired, selected, pair_id
                ),
                "alignment_nearest_paired_ratio": _ratio(
                    nearest, paired, selected, pair_id
                ),
                "paired_score_ratios": ratios,
            }
        )

    def cohort_summary(cohort: str) -> dict[str, Any]:
        selected = [row for row in rows if row["cohort"] == cohort]
        deltas = np.asarray([row["paired_delta_median"] for row in selected])
        return {
            "pair_count": len(selected),
            "paired_is_oracle": sum(row["paired_is_oracle"] for row in selected),
            "paired_improves": int(np.sum(deltas < 0.0)),
            "paired_harms": int(np.sum(deltas > 0.0)),
            "moment_argmin_is_paired": sum(
                row["alignment_moment_argmin"] == row["paired_candidate_index"]
                for row in selected
            ),
            "nearest_argmin_is_paired": sum(
                row["alignment_nearest_argmin"] == row["paired_candidate_index"]
                for row in selected
            ),
        }

    threshold_sweep: dict[str, Any] = {}
    for name in (
        "mean_edge",
        "one_ring",
        "descriptor",
        "surface_procrustes",
        "local_vertex_area",
    ):
        threshold_sweep[name] = {}
        for fraction in FRACTIONS:
            threshold_sweep[name][fraction] = {}
            for threshold in (0.90, 0.95, 0.98, 1.00):
                picked = [
                    row
                    for row in rows
                    if row["paired_score_ratios"][name][fraction] <= threshold
                ]
                threshold_sweep[name][fraction][f"ratio_at_most_{threshold:.2f}"] = {
                    "count": len(picked),
                    "high_error": sum(row["cohort"] == "high_error" for row in picked),
                    "control": sum(row["cohort"] == "control" for row in picked),
                    "improved": sum(row["paired_delta_median"] < 0.0 for row in picked),
                    "harmed": sum(row["paired_delta_median"] > 0.0 for row in picked),
                }

    payload = {
        "analysis": "registered-SCAPE paired-sign score-variant audit",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_status": (
            "post-exposure diagnostic; registered identities score completed "
            "branch maps but never enter the label-free score variants"
        ),
        "pair_count": len(rows),
        "cohorts": {
            cohort: cohort_summary(cohort) for cohort in ("high_error", "control")
        },
        "threshold_sweep": threshold_sweep,
        "rows": rows,
    }
    _write_json(arguments.output.resolve(), payload)
    print(json.dumps({key: value for key, value in payload.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
