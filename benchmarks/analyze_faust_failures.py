#!/usr/bin/env python3
"""Build an auditable taxonomy of FAUST registration failure modes."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from benchmarks.benchmark_faust_registrations import select_pairs, summarize
from benchmarks.materialize_faust_selector_candidate import candidate_selected_index
from benchmarks.summarize_faust_results import _distribution


REYA = "reya_density_vertex"
SPHERE = "sphere_nearest_vertex_ablation"
CATASTROPHIC_THRESHOLD = 0.50


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _metric(record: dict[str, Any], method: str, name: str) -> float:
    value = float(record["methods"][method][name])
    if not math.isfinite(value):
        raise ValueError(f"nonfinite {method}:{name} in {record['pair_id']}")
    return value


def _expected_pair_ids() -> list[str]:
    return [
        f"{source}-to-{target}"
        for source, target in select_pairs(None, all_pairs=True)
    ]


def _validate_complete(document: dict[str, Any], label: str) -> list[dict[str, Any]]:
    records = document.get("records")
    pair_space = document.get("pair_space")
    expected = _expected_pair_ids()
    if (
        not isinstance(records, list)
        or not isinstance(pair_space, dict)
        or pair_space.get("complete") is not True
        or pair_space.get("aggregated_pairs") != len(expected)
        or [record.get("pair_id") for record in records] != expected
    ):
        raise ValueError(f"{label} is not a complete ordered FAUST aggregate")
    if document.get("summary") != summarize(records):
        raise ValueError(f"{label} summary does not match its records")
    if any(record.get("status") != "completed" for record in records):
        raise ValueError(f"{label} contains a rejected pair")
    return records


def _subset_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"pair_count": 0}
    medians = np.asarray([_metric(record, REYA, "median") for record in records])
    pck = np.asarray([_metric(record, REYA, "pck_0.10") for record in records])
    return {
        "pair_count": len(records),
        "mean_pair_median": float(np.mean(medians)),
        "median_pair_median": float(np.median(medians)),
        "macro_pair_pck_0.10": float(np.mean(pck)),
        "catastrophic_count": int(np.count_nonzero(medians >= CATASTROPHIC_THRESHOLD)),
        "catastrophic_rate": float(np.mean(medians >= CATASTROPHIC_THRESHOLD)),
    }


def _partition(
    records: list[dict[str, Any]],
    classifier: Callable[[dict[str, Any]], str],
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(classifier(record), []).append(record)
    return {key: _subset_summary(groups[key]) for key in sorted(groups)}


def _endpoint_ranking(
    records: list[dict[str, Any]], endpoint: str
) -> list[dict[str, Any]]:
    output = []
    for mesh_id in (f"{index:03d}" for index in range(100)):
        rows = [record for record in records if record[endpoint] == mesh_id]
        catastrophic = [
            record
            for record in rows
            if _metric(record, REYA, "median") >= CATASTROPHIC_THRESHOLD
        ]
        output.append(
            {
                "registration_id": mesh_id,
                "catastrophic_count": len(catastrophic),
                "catastrophic_rate": len(catastrophic) / len(rows),
                "median_pair_median": float(
                    np.median([_metric(record, REYA, "median") for record in rows])
                ),
                "macro_pair_pck_0.10": float(
                    np.mean([_metric(record, REYA, "pck_0.10") for record in rows])
                ),
            }
        )
    return sorted(
        output,
        key=lambda item: (
            -item["catastrophic_count"],
            item["median_pair_median"],
            item["registration_id"],
        ),
    )


def _block_matrix(
    records: list[dict[str, Any]], divisor: int, label: str
) -> dict[str, Any]:
    cells = []
    for source_group in range(divisor):
        for target_group in range(divisor):
            rows = [
                record
                for record in records
                if int(record["source"]) // (100 // divisor) == source_group
                and int(record["target"]) // (100 // divisor) == target_group
            ]
            catastrophic = sum(
                _metric(record, REYA, "median") >= CATASTROPHIC_THRESHOLD
                for record in rows
            )
            cells.append(
                {
                    "source_group": source_group,
                    "target_group": target_group,
                    "pair_count": len(rows),
                    "catastrophic_count": catastrophic,
                    "catastrophic_rate": catastrophic / len(rows),
                }
            )
    return {"definition": label, "cells": cells}


def _ones_digit_matrix(records: list[dict[str, Any]]) -> dict[str, Any]:
    cells = []
    for source_digit in range(10):
        for target_digit in range(10):
            rows = [
                record
                for record in records
                if int(record["source"]) % 10 == source_digit
                and int(record["target"]) % 10 == target_digit
            ]
            catastrophic = sum(
                _metric(record, REYA, "median") >= CATASTROPHIC_THRESHOLD
                for record in rows
            )
            cells.append(
                {
                    "source_ones_digit": source_digit,
                    "target_ones_digit": target_digit,
                    "pair_count": len(rows),
                    "catastrophic_count": catastrophic,
                    "catastrophic_rate": catastrophic / len(rows),
                }
            )
    return {
        "definition": (
            "registration IDs grouped by numeric ones digit; no semantic pose label "
            "is assumed by this computation"
        ),
        "cells": cells,
    }


def _reciprocity(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_pair = {record["pair_id"]: record for record in records}
    categories = Counter()
    catastrophic_reverse_medians = []
    examples = []
    for source in range(100):
        for target in range(source + 1, 100):
            forward = by_pair[f"{source:03d}-to-{target:03d}"]
            reverse = by_pair[f"{target:03d}-to-{source:03d}"]
            forward_median = _metric(forward, REYA, "median")
            reverse_median = _metric(reverse, REYA, "median")
            forward_bad = forward_median >= CATASTROPHIC_THRESHOLD
            reverse_bad = reverse_median >= CATASTROPHIC_THRESHOLD
            if forward_bad and reverse_bad:
                categories["both_directions_catastrophic"] += 1
            elif forward_bad or reverse_bad:
                categories["exactly_one_direction_catastrophic"] += 1
                bad = forward if forward_bad else reverse
                good = reverse if forward_bad else forward
                catastrophic_reverse_medians.append(_metric(good, REYA, "median"))
                examples.append(
                    {
                        "catastrophic_pair": bad["pair_id"],
                        "catastrophic_median": _metric(bad, REYA, "median"),
                        "reverse_pair": good["pair_id"],
                        "reverse_median": _metric(good, REYA, "median"),
                        "absolute_median_gap": abs(forward_median - reverse_median),
                    }
                )
            else:
                categories["neither_direction_catastrophic"] += 1
    return {
        "unordered_pair_counts": dict(sorted(categories.items())),
        "reverse_median_for_one_way_catastrophes": _distribution(
            catastrophic_reverse_medians
        ),
        "largest_one_way_gaps": sorted(
            examples,
            key=lambda item: (-item["absolute_median_gap"], item["catastrophic_pair"]),
        )[:30],
    }


def _selector_features(record: dict[str, Any], candidate_margin: float) -> dict[str, Any]:
    diagnostics = record["diagnostics"]
    refinement = diagnostics["rotation_refinement"]
    selected = int(refinement["selected_candidate_index"])
    margin = _metric_like(diagnostics["alignment_candidate_margin"])
    scores = refinement.get("candidate_scores")
    cycles = refinement.get("candidate_cycle_scores")
    if scores is None or cycles is None or margin > candidate_margin:
        selected_is_cycle_best = None
        candidate_changes_branch = False
        selected_cycle = None
        selected_mutual = None
        selected_forward_unique = None
        selected_reverse_unique = None
    else:
        best = candidate_selected_index(record, candidate_margin)
        selected_is_cycle_best = selected == best
        candidate_changes_branch = selected != best
        selected_cycle = float(cycles[selected])
        selected_mutual = float(refinement["candidate_mutual_fractions"][selected])
        selected_forward_unique = float(
            refinement["candidate_forward_unique_fractions"][selected]
        )
        selected_reverse_unique = float(
            refinement["candidate_reverse_unique_fractions"][selected]
        )
    return {
        "selected_is_initial": selected == int(refinement["initial_candidate_index"]),
        "selected_is_candidate_cycle_best": selected_is_cycle_best,
        "frozen_candidate_changes_branch": candidate_changes_branch,
        "selection_policy": str(refinement["selection_policy"]),
        "alignment_margin_band": (
            "at_most_0.001"
            if margin <= 0.001
            else "0.001_to_0.005"
            if margin <= candidate_margin
            else "above_0.005"
        ),
        "alignment_candidate_margin": margin,
        "selected_cycle_score": selected_cycle,
        "selected_mutual_fraction": selected_mutual,
        "selected_forward_unique_fraction": selected_forward_unique,
        "selected_reverse_unique_fraction": selected_reverse_unique,
    }


def _metric_like(value: Any) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite diagnostic")
    return result


def _class_summary(
    records: list[dict[str, Any]], labels: list[str]
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for record, label in zip(records, labels, strict=True):
        groups.setdefault(label, []).append(record)
    return {key: _subset_summary(groups[key]) for key in sorted(groups)}


def _optional_distribution(values: list[float | None]) -> dict[str, Any]:
    observed = [float(value) for value in values if value is not None]
    return {
        **(_distribution(observed) if observed else {"count": 0, "mean": None, "quantiles": None}),
        "missing": len(values) - len(observed),
    }


def _signal_comparison(
    records: list[dict[str, Any]], selector: list[dict[str, Any]], name: str
) -> dict[str, Any]:
    catastrophic = []
    noncatastrophic = []
    for record, features in zip(records, selector, strict=True):
        target = (
            catastrophic
            if _metric(record, REYA, "median") >= CATASTROPHIC_THRESHOLD
            else noncatastrophic
        )
        target.append(features[name])
    return {
        "catastrophic": _optional_distribution(catastrophic),
        "noncatastrophic": _optional_distribution(noncatastrophic),
    }


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1) + 1.0
        start = stop
    return ranks


def _failure_signal_audit(
    records: list[dict[str, Any]],
    values: list[float | None],
    *,
    risk_direction: str,
) -> dict[str, Any]:
    """Describe post-hoc failure discrimination without training a selector."""
    if risk_direction not in {"lower", "higher"}:
        raise ValueError("failure-signal risk direction must be lower or higher")
    observed = [
        (record, float(value))
        for record, value in zip(records, values, strict=True)
        if value is not None
    ]
    if any(not math.isfinite(value) for _, value in observed):
        raise ValueError("failure-signal audit contains a nonfinite value")
    labels = np.asarray(
        [
            _metric(record, REYA, "median") >= CATASTROPHIC_THRESHOLD
            for record, _ in observed
        ],
        dtype=bool,
    )
    raw = np.asarray([value for _, value in observed], dtype=float)
    if not np.any(labels) or np.all(labels):
        area = None
    else:
        risk = -raw if risk_direction == "lower" else raw
        ranks = _average_ranks(risk)
        positive = int(np.count_nonzero(labels))
        negative = len(labels) - positive
        area = float(
            (ranks[labels].sum() - positive * (positive + 1) / 2.0)
            / (positive * negative)
        )

    def threshold_from(
        rows: list[tuple[dict[str, Any], float]], target_recall: float
    ) -> float | None:
        bad = np.asarray(
            [
                value
                for record, value in rows
                if _metric(record, REYA, "median") >= CATASTROPHIC_THRESHOLD
            ],
            dtype=float,
        )
        if not len(bad):
            return None
        ordered = np.sort(bad) if risk_direction == "lower" else np.sort(bad)[::-1]
        index = min(
            len(ordered) - 1,
            math.ceil(target_recall * len(ordered)) - 1,
        )
        return float(ordered[index])

    def evaluate(
        rows: list[tuple[dict[str, Any], float]], threshold: float | None
    ) -> dict[str, Any]:
        truth = np.asarray(
            [
                _metric(record, REYA, "median") >= CATASTROPHIC_THRESHOLD
                for record, _ in rows
            ],
            dtype=bool,
        )
        measurements = np.asarray([value for _, value in rows], dtype=float)
        flagged = (
            np.zeros(len(rows), dtype=bool)
            if threshold is None
            else measurements <= threshold
            if risk_direction == "lower"
            else measurements >= threshold
        )
        positive = int(np.count_nonzero(truth))
        negative = len(truth) - positive
        return {
            "pair_count": len(rows),
            "catastrophic_count": positive,
            "flagged_count": int(np.count_nonzero(flagged)),
            "catastrophic_recall": (
                None if not positive else float(np.count_nonzero(flagged & truth) / positive)
            ),
            "noncatastrophic_false_positive_rate": (
                None
                if not negative
                else float(np.count_nonzero(flagged & ~truth) / negative)
            ),
        }

    full_thresholds = []
    split_thresholds = []
    development = [row for row in observed if int(row[0]["source"]) < 50]
    holdout = [row for row in observed if int(row[0]["source"]) >= 50]
    for target_recall in (0.80, 0.90, 0.95):
        threshold = threshold_from(observed, target_recall)
        full_thresholds.append(
            {
                "target_recall": target_recall,
                "threshold": threshold,
                "evaluation": evaluate(observed, threshold),
            }
        )
        development_threshold = threshold_from(development, target_recall)
        split_thresholds.append(
            {
                "target_development_recall": target_recall,
                "threshold_fitted_on_sources_000_049": development_threshold,
                "development_sources_000_049": evaluate(
                    development, development_threshold
                ),
                "holdout_sources_050_099": evaluate(
                    holdout, development_threshold
                ),
            }
        )
    return {
        "risk_direction": risk_direction,
        "available_pair_count": len(observed),
        "missing_pair_count": len(records) - len(observed),
        "available_catastrophic_count": int(np.count_nonzero(labels)),
        "roc_auc": area,
        "raw_value_distribution": {
            "catastrophic": _optional_distribution(raw[labels].tolist()),
            "noncatastrophic": _optional_distribution(raw[~labels].tolist()),
        },
        "full_posthoc_thresholds": full_thresholds,
        "source_split_posthoc_threshold_transfer": split_thresholds,
    }


def _worst_rows(
    records: list[dict[str, Any]], selector: list[dict[str, Any]], count: int = 50
) -> list[dict[str, Any]]:
    by_id = {record["pair_id"]: record for record in records}
    features_by_id = {
        record["pair_id"]: features
        for record, features in zip(records, selector, strict=True)
    }
    worst = sorted(
        records,
        key=lambda record: (-_metric(record, REYA, "median"), record["pair_id"]),
    )[:count]
    output = []
    for record in worst:
        reverse_id = f"{record['target']}-to-{record['source']}"
        reverse = by_id[reverse_id]
        output.append(
            {
                "pair_id": record["pair_id"],
                "reya_median": _metric(record, REYA, "median"),
                "reya_pck_0.10": _metric(record, REYA, "pck_0.10"),
                "sphere_median": _metric(record, SPHERE, "median"),
                "reverse_reya_median": _metric(reverse, REYA, "median"),
                "unique_target_fraction": _metric(
                    record, REYA, "unique_target_fraction"
                ),
                **features_by_id[record["pair_id"]],
            }
        )
    return output


def _parameterization_context(
    document: dict[str, Any], records: list[dict[str, Any]]
) -> dict[str, Any]:
    receipts = document.get("parameterizations")
    if not isinstance(receipts, list) or len(receipts) != 100:
        raise ValueError("FAUST aggregate omitted its 100 parameterization receipts")
    by_id: dict[str, dict[str, Any]] = {}
    for receipt in receipts:
        cache = receipt.get("cache") if isinstance(receipt, dict) else None
        if not isinstance(cache, dict):
            raise ValueError("FAUST parameterization receipt is malformed")
        mesh_id = str(cache.get("mesh_id"))
        if mesh_id in by_id:
            raise ValueError(f"FAUST parameterization repeats mesh {mesh_id}")
        by_id[mesh_id] = cache
    expected_ids = {f"{index:03d}" for index in range(100)}
    if set(by_id) != expected_ids:
        raise ValueError("FAUST parameterization receipts do not cover IDs 000-099")

    per_mesh = []
    for mesh_id in sorted(by_id):
        source_rows = [record for record in records if record["source"] == mesh_id]
        target_rows = [record for record in records if record["target"] == mesh_id]
        cache = by_id[mesh_id]
        source_summary = _subset_summary(source_rows)
        target_summary = _subset_summary(target_rows)
        per_mesh.append(
            {
                "registration_id": mesh_id,
                "flash_initializer": cache.get("flash_initializer"),
                "flash_fixed_fraction": cache.get("flash_fixed_fraction"),
                "minimum_spherical_face_area": _metric_like(
                    cache["minimum_spherical_face_area"]
                ),
                "centering_residual": _metric_like(cache["centering_residual"]),
                "as_source": source_summary,
                "as_target": target_summary,
            }
        )

    def initializer(endpoint: str) -> dict[str, Any]:
        return _partition(
            records,
            lambda record: str(by_id[str(record[endpoint])]["flash_initializer"]),
        )

    def correlation(field: str, endpoint: str, outcome: str) -> float:
        preparation = np.asarray(
            [math.log10(_metric_like(row[field])) for row in per_mesh], dtype=float
        )
        observed = np.asarray(
            [float(row[f"as_{endpoint}"][outcome]) for row in per_mesh], dtype=float
        )
        return float(np.corrcoef(preparation, observed)[0, 1])

    return {
        "initializer_pair_strata": {
            "source_initializer": initializer("source"),
            "target_initializer": initializer("target"),
        },
        "log10_preparation_metric_pearson_correlations": {
            field: {
                f"{endpoint}_{outcome}": correlation(field, endpoint, outcome)
                for endpoint in ("source", "target")
                for outcome in ("catastrophic_rate", "median_pair_median")
            }
            for field in ("minimum_spherical_face_area", "centering_residual")
        },
        "per_mesh": per_mesh,
    }


def _candidate_transitions(
    baseline: list[dict[str, Any]], candidate: list[dict[str, Any]]
) -> dict[str, Any]:
    transitions = Counter()
    resolved = []
    new = []
    for before, after in zip(baseline, candidate, strict=True):
        old_bad = _metric(before, REYA, "median") >= CATASTROPHIC_THRESHOLD
        new_bad = _metric(after, REYA, "median") >= CATASTROPHIC_THRESHOLD
        label = (
            "persistent_catastrophic"
            if old_bad and new_bad
            else "resolved_catastrophic"
            if old_bad
            else "new_catastrophic"
            if new_bad
            else "never_catastrophic"
        )
        transitions[label] += 1
        row = {
            "pair_id": before["pair_id"],
            "baseline_median": _metric(before, REYA, "median"),
            "candidate_median": _metric(after, REYA, "median"),
            "baseline_pck_0.10": _metric(before, REYA, "pck_0.10"),
            "candidate_pck_0.10": _metric(after, REYA, "pck_0.10"),
        }
        if label == "resolved_catastrophic":
            resolved.append(row)
        elif label == "new_catastrophic":
            new.append(row)
    return {
        "transition_counts": dict(sorted(transitions.items())),
        "resolved": sorted(
            resolved,
            key=lambda item: (
                item["candidate_median"] - item["baseline_median"],
                item["pair_id"],
            ),
        ),
        "new": sorted(
            new,
            key=lambda item: (
                item["baseline_median"] - item["candidate_median"],
                item["pair_id"],
            ),
        ),
        "candidate_evaluation_modes": dict(
            sorted(
                Counter(
                    str(record.get("candidate_evaluation", {}).get("mode", "full run"))
                    for record in candidate
                ).items()
            )
        ),
    }


def _candidate_selector_change_analysis(
    baseline: list[dict[str, Any]], candidate: list[dict[str, Any]]
) -> dict[str, Any]:
    rows = []
    for before, after in zip(baseline, candidate, strict=True):
        old_refinement = before["diagnostics"]["rotation_refinement"]
        new_refinement = after["diagnostics"]["rotation_refinement"]
        old_index = int(old_refinement["selected_candidate_index"])
        new_index = int(new_refinement["selected_candidate_index"])
        if old_index == new_index:
            continue
        scores = np.asarray(old_refinement["candidate_scores"], dtype=float)
        cycles = np.asarray(old_refinement["candidate_cycle_scores"], dtype=float)
        angular = np.asarray(old_refinement["candidate_angular_medians"], dtype=float)
        if (
            scores.shape != (4,)
            or cycles.shape != (4,)
            or angular.shape != (4,)
            or not np.all(np.isfinite(scores))
            or not np.all(np.isfinite(cycles))
            or not np.all(np.isfinite(angular))
        ):
            raise ValueError(f"{before['pair_id']} has malformed selector diagnostics")
        before_median = _metric(before, REYA, "median")
        after_median = _metric(after, REYA, "median")
        before_bad = before_median >= CATASTROPHIC_THRESHOLD
        after_bad = after_median >= CATASTROPHIC_THRESHOLD
        outcome = (
            "resolved_catastrophic"
            if before_bad and not after_bad
            else "persistent_catastrophic"
            if before_bad
            else "new_catastrophic"
            if after_bad
            else "improved_noncatastrophic"
            if after_median < before_median - 1e-15
            else "degraded_noncatastrophic"
            if after_median > before_median + 1e-15
            else "unchanged_noncatastrophic"
        )
        old_angular = max(float(angular[old_index]), np.finfo(float).tiny)
        before_unique = _metric(before, REYA, "unique_target_fraction")
        after_unique = _metric(after, REYA, "unique_target_fraction")
        rows.append(
            {
                "pair_id": before["pair_id"],
                "outcome": outcome,
                "baseline_candidate_index": old_index,
                "candidate_candidate_index": new_index,
                "alignment_candidate_margin": _metric_like(
                    before["diagnostics"]["alignment_candidate_margin"]
                ),
                "candidate_minus_baseline_median": after_median - before_median,
                "candidate_minus_baseline_pck_0.10": (
                    _metric(after, REYA, "pck_0.10")
                    - _metric(before, REYA, "pck_0.10")
                ),
                "candidate_cycle_gain": float(cycles[new_index] - cycles[old_index]),
                "candidate_charge_score_change": float(
                    scores[new_index] - scores[old_index]
                ),
                "candidate_angular_median_ratio": float(
                    angular[new_index] / old_angular
                ),
                "candidate_minus_baseline_unique_target_fraction": (
                    after_unique - before_unique
                ),
            }
        )

    fields = (
        "alignment_candidate_margin",
        "candidate_minus_baseline_median",
        "candidate_minus_baseline_pck_0.10",
        "candidate_cycle_gain",
        "candidate_charge_score_change",
        "candidate_angular_median_ratio",
        "candidate_minus_baseline_unique_target_fraction",
    )
    by_outcome: dict[str, dict[str, Any]] = {}
    for outcome in sorted({row["outcome"] for row in rows}):
        group = [row for row in rows if row["outcome"] == outcome]
        by_outcome[outcome] = {
            "pair_count": len(group),
            "signals": {
                field: _distribution([float(row[field]) for row in group])
                for field in fields
            },
        }
    return {
        "changed_pair_count": len(rows),
        "outcome_counts": dict(sorted(Counter(row["outcome"] for row in rows).items())),
        "by_outcome": by_outcome,
        "largest_30_median_improvements": sorted(
            rows,
            key=lambda row: (row["candidate_minus_baseline_median"], row["pair_id"]),
        )[:30],
        "largest_30_median_regressions": sorted(
            rows,
            key=lambda row: (-row["candidate_minus_baseline_median"], row["pair_id"]),
        )[:30],
        "interpretation": (
            "These cohorts are post-hoc descriptions of the frozen selector run; "
            "they must not be used to tune another selector without a new holdout."
        ),
    }


def _posthoc_cycle_gain_sensitivity(
    baseline: list[dict[str, Any]], candidate: list[dict[str, Any]]
) -> dict[str, Any]:
    thresholds = (0.0, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05)
    rows = []
    for threshold in thresholds:
        selected_records = []
        switched = 0
        for before, after in zip(baseline, candidate, strict=True):
            old_refinement = before["diagnostics"]["rotation_refinement"]
            new_refinement = after["diagnostics"]["rotation_refinement"]
            old_index = int(old_refinement["selected_candidate_index"])
            new_index = int(new_refinement["selected_candidate_index"])
            use_candidate = False
            if old_index != new_index:
                cycles = np.asarray(old_refinement["candidate_cycle_scores"], dtype=float)
                gain = float(cycles[new_index] - cycles[old_index])
                use_candidate = gain >= threshold
            selected_records.append(after if use_candidate else before)
            switched += int(use_candidate)
        old_medians = np.asarray(
            [_metric(record, REYA, "median") for record in baseline], dtype=float
        )
        new_medians = np.asarray(
            [_metric(record, REYA, "median") for record in selected_records], dtype=float
        )
        rows.append(
            {
                "minimum_cycle_gain": threshold,
                "switched_pair_count": switched,
                **_subset_summary(selected_records),
                "catastrophic_pairs_recovered": int(
                    np.count_nonzero(
                        (old_medians >= CATASTROPHIC_THRESHOLD)
                        & (new_medians < CATASTROPHIC_THRESHOLD)
                    )
                ),
                "new_catastrophic_pairs": int(
                    np.count_nonzero(
                        (old_medians < CATASTROPHIC_THRESHOLD)
                        & (new_medians >= CATASTROPHIC_THRESHOLD)
                    )
                ),
                "pairs_with_higher_median": int(
                    np.count_nonzero(new_medians > old_medians + 1e-15)
                ),
            }
        )
    return {
        "status": "post-hoc diagnostic; not a validated selector sweep",
        "rows": rows,
    }


def analyze(
    baseline_document: dict[str, Any],
    *,
    baseline_path: Path,
    candidate_document: dict[str, Any] | None = None,
    candidate_path: Path | None = None,
) -> dict[str, Any]:
    records = _validate_complete(baseline_document, "baseline")
    candidate_margin = 0.005
    selector = [_selector_features(record, candidate_margin) for record in records]
    catastrophic = [
        record
        for record in records
        if _metric(record, REYA, "median") >= CATASTROPHIC_THRESHOLD
    ]
    noncatastrophic = [
        record
        for record in records
        if _metric(record, REYA, "median") < CATASTROPHIC_THRESHOLD
    ]
    method_contingency = Counter()
    for record in records:
        reya_bad = _metric(record, REYA, "median") >= CATASTROPHIC_THRESHOLD
        sphere_bad = _metric(record, SPHERE, "median") >= CATASTROPHIC_THRESHOLD
        method_contingency[
            "both_catastrophic"
            if reya_bad and sphere_bad
            else "reya_only_catastrophic"
            if reya_bad
            else "sphere_only_catastrophic"
            if sphere_bad
            else "neither_catastrophic"
        ] += 1
    result: dict[str, Any] = {
        "schema_version": 1,
        "benchmark": "FAUST complete-pair REYA failure-mode audit",
        "definition": {
            "catastrophic_pair": "pair median normalized Euclidean error >= 0.50",
            "normalization": "sqrt(target surface area)",
            "pair_space": "all 100*99 directed registered-training-mesh pairs",
        },
        "integrity": {
            "baseline_file": baseline_path.name,
            "baseline_bytes": baseline_path.stat().st_size,
            "baseline_sha256": _sha256(baseline_path),
            "baseline_run_key": baseline_document.get("run_key"),
            "analyzer_code_sha256": _sha256(Path(__file__).resolve()),
        },
        "headline": {
            "total_pairs": len(records),
            "catastrophic_pairs": len(catastrophic),
            "catastrophic_rate": len(catastrophic) / len(records),
            "noncatastrophic_pairs": len(noncatastrophic),
            "severity_counts": {
                f"median_at_least_{threshold:.2f}": sum(
                    _metric(record, REYA, "median") >= threshold for record in records
                )
                for threshold in (0.50, 0.60, 0.70, 0.80, 0.90)
            },
        },
        "method_catastrophe_contingency": dict(sorted(method_contingency.items())),
        "numeric_partitions": {
            "same_vs_different_decade": _partition(
                records,
                lambda record: (
                    "same_numeric_decade"
                    if int(record["source"]) // 10 == int(record["target"]) // 10
                    else "different_numeric_decade"
                ),
            ),
            "decade_block_matrix": _block_matrix(
                records,
                10,
                "registration IDs grouped by floor(integer ID / 10)",
            ),
            "ones_digit_matrix": _ones_digit_matrix(records),
        },
        "endpoint_concentration": {
            "sources_ranked": _endpoint_ranking(records, "source"),
            "targets_ranked": _endpoint_ranking(records, "target"),
        },
        "directionality": _reciprocity(records),
        "selector_mechanism": {
            "selected_is_candidate_cycle_best": _class_summary(
                records,
                [str(features["selected_is_candidate_cycle_best"]) for features in selector],
            ),
            "selected_is_initial": _class_summary(
                records,
                [str(features["selected_is_initial"]) for features in selector],
            ),
            "frozen_candidate_changes_branch": _class_summary(
                records,
                [str(features["frozen_candidate_changes_branch"]) for features in selector],
            ),
            "alignment_margin_band": _class_summary(
                records, [features["alignment_margin_band"] for features in selector]
            ),
            "selection_policy": _class_summary(
                records, [features["selection_policy"] for features in selector]
            ),
        },
        "diagnostic_signal_comparison": {
            name: _signal_comparison(records, selector, name)
            for name in (
                "alignment_candidate_margin",
                "selected_cycle_score",
                "selected_mutual_fraction",
                "selected_forward_unique_fraction",
                "selected_reverse_unique_fraction",
            )
        },
        "mapping_collision_signal": {
            "catastrophic": _distribution(
                [_metric(record, REYA, "unique_target_fraction") for record in catastrophic]
            ),
            "noncatastrophic": _distribution(
                [_metric(record, REYA, "unique_target_fraction") for record in noncatastrophic]
            ),
        },
        "posthoc_failure_detection": {
            "status": (
                "descriptive only; thresholds inspect FAUST labels and are not "
                "validated registration selectors"
            ),
            "signals": {
                "final_unique_target_fraction": _failure_signal_audit(
                    records,
                    [
                        _metric(record, REYA, "unique_target_fraction")
                        for record in records
                    ],
                    risk_direction="lower",
                ),
                "selected_cycle_score": _failure_signal_audit(
                    records,
                    [features["selected_cycle_score"] for features in selector],
                    risk_direction="lower",
                ),
                "mean_angular_error": _failure_signal_audit(
                    records,
                    [
                        _metric_like(record["diagnostics"]["mean_angular_error"])
                        for record in records
                    ],
                    risk_direction="higher",
                ),
                "alignment_candidate_margin": _failure_signal_audit(
                    records,
                    [features["alignment_candidate_margin"] for features in selector],
                    risk_direction="higher",
                ),
            },
        },
        "parameterization_context": _parameterization_context(
            baseline_document, records
        ),
        "worst_50_pairs": _worst_rows(records, selector),
        "interpretation_limits": [
            "This artifact reports associations, not causal effects.",
            "Numeric ID decades and ones digits are archive partitions; semantic subject/pose names require an external dataset specification.",
            "Ground-truth errors are used only after inference and are not selector inputs.",
        ],
    }
    if candidate_document is not None:
        if candidate_path is None:
            raise ValueError("candidate path is required with a candidate document")
        candidate = _validate_complete(candidate_document, "candidate")
        result["integrity"]["candidate_file"] = candidate_path.name
        result["integrity"]["candidate_bytes"] = candidate_path.stat().st_size
        result["integrity"]["candidate_sha256"] = _sha256(candidate_path)
        result["integrity"]["candidate_run_key"] = candidate_document.get("run_key")
        result["candidate_failure_transitions"] = _candidate_transitions(
            records, candidate
        )
        result["candidate_selector_change_analysis"] = (
            _candidate_selector_change_analysis(records, candidate)
        )
        result["posthoc_cycle_gain_sensitivity"] = _posthoc_cycle_gain_sensitivity(
            records, candidate
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    paths = [arguments.baseline.resolve()]
    if arguments.candidate is not None:
        paths.append(arguments.candidate.resolve())
    output = arguments.output.resolve()
    if output in paths:
        parser.error("--output must not overwrite an aggregate")
    try:
        payload = analyze(
            json.loads(paths[0].read_text()),
            baseline_path=paths[0],
            candidate_document=(
                None if len(paths) == 1 else json.loads(paths[1].read_text())
            ),
            candidate_path=None if len(paths) == 1 else paths[1],
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(json.dumps(payload["headline"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
