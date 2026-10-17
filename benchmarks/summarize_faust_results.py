#!/usr/bin/env python3
"""Create a compact, auditable report from a complete FAUST aggregate.

The verified aggregate intentionally retains all 9,900 pair records and is a
large external run artifact.  This script binds that artifact by SHA-256 while
preserving the distributions and failure tails needed for a checked report.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from benchmarks.benchmark_faust_registrations import select_pairs


METHODS = ("reya_density_vertex", "sphere_nearest_vertex_ablation")
METRICS = (
    "mean",
    "median",
    "p75",
    "p90",
    "p95",
    "p99",
    "pck_0.01",
    "pck_0.05",
    "pck_0.10",
    "exact_vertex_fraction",
    "unique_target_fraction",
)
QUANTILES = (
    ("q00", 0.00),
    ("q01", 0.01),
    ("q05", 0.05),
    ("q10", 0.10),
    ("q25", 0.25),
    ("q50", 0.50),
    ("q75", 0.75),
    ("q90", 0.90),
    ("q95", 0.95),
    ("q99", 0.99),
    ("q100", 1.00),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _finite_float(value: Any, context: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"nonfinite value in {context}")
    return result


def _distribution(values: Iterable[float]) -> dict[str, Any]:
    array = np.asarray(list(values), dtype=float)
    if array.ndim != 1 or len(array) == 0 or not np.all(np.isfinite(array)):
        raise ValueError("a reported distribution must contain finite values")
    observed = np.quantile(array, [quantile for _, quantile in QUANTILES])
    return {
        "count": int(len(array)),
        "mean": float(np.mean(array)),
        "quantiles": {
            name: float(value)
            for (name, _), value in zip(QUANTILES, observed, strict=True)
        },
    }


def _optional_receipt_distribution(
    receipts: list[dict[str, Any]], key: str
) -> dict[str, Any]:
    values = [
        _finite_float(receipt[key], key)
        for receipt in receipts
        if receipt.get(key) is not None
    ]
    if not values:
        return {"count": 0, "missing": len(receipts), "mean": None, "quantiles": None}
    return {**_distribution(values), "missing": len(receipts) - len(values)}


def _pair_id(source: str, target: str) -> str:
    return f"{source}-to-{target}"


def _method_values(records: list[dict[str, Any]], method: str, metric: str) -> list[float]:
    return [
        _finite_float(record["methods"][method][metric], f"{record['pair_id']}:{method}:{metric}")
        for record in records
    ]


def _primary(records: list[dict[str, Any]], method: str) -> dict[str, Any]:
    medians = _method_values(records, method, "median")
    pck = _method_values(records, method, "pck_0.10")
    return {
        "pair_count": len(records),
        "mean_pair_median_normalized_euclidean": float(np.mean(medians)),
        "median_pair_median_normalized_euclidean": float(np.median(medians)),
        "worst_pair_median_normalized_euclidean": float(np.max(medians)),
        "macro_pair_pck_0.10": float(np.mean(pck)),
        "median_pair_pck_0.10": float(np.median(pck)),
        "worst_pair_pck_0.10": float(np.min(pck)),
    }


def _threshold_counts(records: list[dict[str, Any]], method: str) -> dict[str, int]:
    medians = np.asarray(_method_values(records, method, "median"))
    pck = np.asarray(_method_values(records, method, "pck_0.10"))
    return {
        "pair_median_at_most_0.025": int(np.count_nonzero(medians <= 0.025)),
        "pair_median_at_most_0.05": int(np.count_nonzero(medians <= 0.05)),
        "pair_median_at_most_0.10": int(np.count_nonzero(medians <= 0.10)),
        "pair_median_at_most_0.20": int(np.count_nonzero(medians <= 0.20)),
        "pair_median_at_least_0.50": int(np.count_nonzero(medians >= 0.50)),
        "pair_pck_0.10_at_least_0.50": int(np.count_nonzero(pck >= 0.50)),
        "pair_pck_0.10_at_least_0.75": int(np.count_nonzero(pck >= 0.75)),
        "pair_pck_0.10_at_least_0.90": int(np.count_nonzero(pck >= 0.90)),
        "pair_pck_0.10_at_least_0.95": int(np.count_nonzero(pck >= 0.95)),
    }


def _paired_method_comparison(records: list[dict[str, Any]]) -> dict[str, Any]:
    reya_median = np.asarray(_method_values(records, METHODS[0], "median"))
    sphere_median = np.asarray(_method_values(records, METHODS[1], "median"))
    reya_pck = np.asarray(_method_values(records, METHODS[0], "pck_0.10"))
    sphere_pck = np.asarray(_method_values(records, METHODS[1], "pck_0.10"))
    ratio = sphere_median / np.maximum(reya_median, np.finfo(float).tiny)
    return {
        "definition": "paired directed-pair comparison; positive changes favor REYA",
        "pairs_reya_has_lower_median": int(np.count_nonzero(reya_median < sphere_median)),
        "pairs_equal_median": int(np.count_nonzero(reya_median == sphere_median)),
        "pairs_reya_has_higher_pck_0.10": int(np.count_nonzero(reya_pck > sphere_pck)),
        "sphere_to_reya_pair_median_ratio": _distribution(ratio),
        "sphere_minus_reya_pair_median": _distribution(sphere_median - reya_median),
        "reya_minus_sphere_pair_pck_0.10": _distribution(reya_pck - sphere_pck),
    }


def _pair_extreme(record: dict[str, Any]) -> dict[str, Any]:
    metric = record["methods"]["reya_density_vertex"]
    return {
        "pair_id": record["pair_id"],
        "median_normalized_euclidean": _finite_float(metric["median"], record["pair_id"]),
        "pck_0.10": _finite_float(metric["pck_0.10"], record["pair_id"]),
    }


def _compact_audit(value: Any) -> Any:
    """Drop long pair-ID inventories while retaining every audit count."""
    if isinstance(value, dict):
        return {
            key: _compact_audit(item)
            for key, item in value.items()
            if key
            not in {
                "persistent_pair_ids",
                "switched_pair_ids_with_higher_median",
            }
        }
    if isinstance(value, list):
        return [_compact_audit(item) for item in value]
    return value


def _group_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {method: _primary(records, method) for method in METHODS}


def _by_numeric_decade(records: list[dict[str, Any]]) -> dict[str, Any]:
    same = [
        record
        for record in records
        if int(record["source"]) // 10 == int(record["target"]) // 10
    ]
    different = [
        record
        for record in records
        if int(record["source"]) // 10 != int(record["target"]) // 10
    ]
    blocks = sorted(
        {
            int(record[endpoint]) // 10
            for record in records
            for endpoint in ("source", "target")
        }
    )
    cells = []
    for source_block in blocks:
        for target_block in blocks:
            cell = [
                record
                for record in records
                if int(record["source"]) // 10 == source_block
                and int(record["target"]) // 10 == target_block
            ]
            cells.append(
                {
                    "source_registration_id_decade": source_block,
                    "target_registration_id_decade": target_block,
                    **_group_summary(cell),
                }
            )
    return {
        "definition": (
            "registration IDs grouped by floor(integer ID / 10); this is a numeric "
            "archive partition and is not used by REYA"
        ),
        "same_decade": _group_summary(same),
        "different_decade": _group_summary(different),
        "directed_block_cells": cells,
    }


def _per_endpoint(
    records: list[dict[str, Any]], endpoint: str, mesh_ids: list[str]
) -> list[dict[str, Any]]:
    other = "target" if endpoint == "source" else "source"
    output = []
    for mesh_id in mesh_ids:
        selected = [record for record in records if record[endpoint] == mesh_id]
        output.append(
            {
                f"{endpoint}_id": mesh_id,
                f"distinct_{other}s": len({record[other] for record in selected}),
                **_group_summary(selected),
            }
        )
    return output


def _reciprocity(
    records: list[dict[str, Any]], mesh_ids: list[str]
) -> dict[str, Any]:
    lookup = {record["pair_id"]: record for record in records}
    rows = []
    for source_index, source in enumerate(mesh_ids):
        for target in mesh_ids[source_index + 1 :]:
            forward = lookup[_pair_id(source, target)]["methods"]["reya_density_vertex"]
            reverse = lookup[_pair_id(target, source)]["methods"]["reya_density_vertex"]
            rows.append(
                {
                    "unordered_pair": f"{source}<->{target}",
                    "absolute_pair_median_difference": abs(
                        _finite_float(forward["median"], f"{source}-to-{target}")
                        - _finite_float(reverse["median"], f"{target}-to-{source}")
                    ),
                    "absolute_pck_0.10_difference": abs(
                        _finite_float(forward["pck_0.10"], f"{source}-to-{target}")
                        - _finite_float(reverse["pck_0.10"], f"{target}-to-{source}")
                    ),
                }
            )
    worst = sorted(
        rows,
        key=lambda row: (-row["absolute_pair_median_difference"], row["unordered_pair"]),
    )[:20]
    return {
        "unordered_pair_count": len(rows),
        "absolute_pair_median_difference": _distribution(
            row["absolute_pair_median_difference"] for row in rows
        ),
        "absolute_pck_0.10_difference": _distribution(
            row["absolute_pck_0.10_difference"] for row in rows
        ),
        "largest_median_asymmetries": worst,
    }


def _refinement(records: list[dict[str, Any]]) -> dict[str, Any]:
    refinements = [record["diagnostics"]["rotation_refinement"] for record in records]
    policies = Counter(str(receipt["selection_policy"]) for receipt in refinements)
    initial = [int(receipt["initial_candidate_index"]) for receipt in refinements]
    selected = [int(receipt["selected_candidate_index"]) for receipt in refinements]
    return {
        "pair_count": len(refinements),
        "changed_sign_branch": sum(a != b for a, b in zip(initial, selected, strict=True)),
        "initial_candidate_counts": dict(sorted(Counter(initial).items())),
        "selected_candidate_counts": dict(sorted(Counter(selected).items())),
        "selection_policy_counts": dict(sorted(policies.items())),
        "candidate_margin": _optional_receipt_distribution(
            refinements, "candidate_margin"
        ),
        "candidate_cycle_margin": _optional_receipt_distribution(
            refinements, "candidate_cycle_margin"
        ),
        "candidate_recovery_ratio": _optional_receipt_distribution(
            refinements, "candidate_recovery_ratio"
        ),
    }


def build_summary(
    aggregate: dict[str, Any],
    source_path: Path,
    *,
    expected_pair_ids: list[str] | None = None,
) -> dict[str, Any]:
    if expected_pair_ids is None:
        expected_pair_ids = [
            _pair_id(source, target)
            for source, target in select_pairs(None, all_pairs=True)
        ]
    records = aggregate.get("records")
    pair_space = aggregate.get("pair_space")
    if not isinstance(records, list) or not isinstance(pair_space, dict):
        raise ValueError("FAUST aggregate omitted records or pair-space receipt")
    observed_ids = [record.get("pair_id") for record in records]
    if (
        pair_space.get("complete") is not True
        or pair_space.get("aggregated_pairs") != len(expected_pair_ids)
        or observed_ids != expected_pair_ids
    ):
        raise ValueError("compact reporting requires the complete ordered FAUST pair space")
    statuses = Counter(str(record.get("status")) for record in records)
    completed = [record for record in records if record.get("status") == "completed"]
    if len(completed) != len(records):
        raise ValueError("compact reporting currently requires every FAUST pair to complete")
    mesh_ids = sorted(
        {
            str(record[endpoint])
            for record in completed
            for endpoint in ("source", "target")
        }
    )

    method_distributions = {}
    for method in METHODS:
        method_distributions[method] = {
            metric: _distribution(_method_values(completed, method, metric))
            for metric in METRICS
        }
        method_distributions[method]["primary"] = _primary(completed, method)
        method_distributions[method]["threshold_counts"] = _threshold_counts(
            completed, method
        )

    by_median = sorted(
        completed,
        key=lambda record: (
            _finite_float(record["methods"]["reya_density_vertex"]["median"], record["pair_id"]),
            record["pair_id"],
        ),
    )
    source_results = aggregate.get("aggregation", {}).get("source_results", [])
    result = {
        "schema_version": 1,
        "benchmark": aggregate.get("benchmark"),
        "scope": aggregate.get("scope"),
        "integrity": {
            "source_aggregate_file": source_path.name,
            "source_aggregate_bytes": source_path.stat().st_size,
            "source_aggregate_sha256": _sha256(source_path),
            "source_aggregate_run_key": aggregate.get("run_key"),
            "summarizer_code_sha256": _sha256(Path(__file__).resolve()),
            "source_shards": [
                {
                    **{key: value for key, value in receipt.items() if key != "path"},
                    "file": Path(receipt["path"]).name,
                }
                for receipt in source_results
            ],
        },
        "run_contract": aggregate.get("run_contract"),
        "archive": aggregate.get("archive"),
        "ground_truth": aggregate.get("ground_truth"),
        "pair_space": pair_space,
        "topology": aggregate.get("topology"),
        "status_counts": dict(sorted(statuses.items())),
        "aggregate_summary": aggregate.get("summary"),
        "method_pair_distributions": method_distributions,
        "paired_method_comparison": _paired_method_comparison(completed),
        "reya_pair_extremes": {
            "best_20_by_median": [_pair_extreme(record) for record in by_median[:20]],
            "worst_20_by_median": [_pair_extreme(record) for record in reversed(by_median[-20:])],
        },
        "numeric_decade_analysis": _by_numeric_decade(completed),
        "per_source": _per_endpoint(completed, "source", mesh_ids),
        "per_target": _per_endpoint(completed, "target", mesh_ids),
        "directed_reciprocity": _reciprocity(completed, mesh_ids),
        "rotation_refinement": _refinement(completed),
        "execution_asset_cache": aggregate.get("execution_asset_cache"),
        "timing": aggregate.get("timing"),
        "peak_memory": aggregate.get("peak_memory"),
        "reporting_policy": {
            "pair_level_quantiles": "NumPy linear quantiles over one scalar metric per directed pair",
            "full_pair_records": "external aggregate retained by filename, byte count, and SHA-256",
            "supervision": "ground truth is evaluated only after REYA inference",
        },
    }
    if "surface_conflict_aggregation" in aggregate:
        result["surface_conflict_aggregation"] = _compact_audit(
            aggregate["surface_conflict_aggregation"]
        )
    if "comparison_to_surface_sampling_baseline" in aggregate:
        result["comparison_to_surface_sampling_baseline"] = _compact_audit(
            aggregate["comparison_to_surface_sampling_baseline"]
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    source = arguments.input.resolve()
    output = arguments.output.resolve()
    if source == output:
        parser.error("--output must not overwrite the full aggregate")
    try:
        aggregate = json.loads(source.read_text())
        summary = build_summary(aggregate, source)
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary["aggregate_summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
