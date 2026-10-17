#!/usr/bin/env python3
"""Summarize label-free selectors already evaluated in FAUST branch audits."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


CATASTROPHIC_THRESHOLD = 0.5


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _validated_rows(document: dict[str, Any], label: str) -> list[dict[str, Any]]:
    rows = document.get("rows")
    declared_count = document.get(
        "input_pair_count", document.get("input_residual_count")
    )
    if (
        document.get("schema_version") != 1
        or not isinstance(rows, list)
        or not rows
        or len(rows) != declared_count
        or len({row.get("pair_id") for row in rows}) != len(rows)
    ):
        raise ValueError(f"{label} is not a complete branch-audit artifact")
    for row in rows:
        current = float(row["aggregate_median"])
        candidates = row["forward_directional"]["candidates"]
        candidate_indices = [candidate.get("candidate_index") for candidate in candidates]
        if (
            not math.isfinite(current)
            or len(candidates) != 4
            or sorted(candidate_indices) != [0, 1, 2, 3]
            or row.get("aggregate_selected_candidate_index") not in candidate_indices
        ):
            raise ValueError(f"{label}:{row.get('pair_id')} is malformed")
        for candidate in candidates:
            metric = candidate["reya_density_vertex"]
            if not math.isfinite(float(metric["median"])) or not 0.0 <= float(
                metric["unique_target_fraction"]
            ) <= 1.0:
                raise ValueError(f"{label}:{row.get('pair_id')} has invalid metrics")
    return rows


def density_coverage_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    current = np.asarray([row["aggregate_median"] for row in rows], dtype=float)
    selected_medians = []
    selected_indices = []
    changed_pair_ids = []
    for row in rows:
        candidates = row["forward_directional"]["candidates"]
        coverage = np.asarray(
            [
                candidate["reya_density_vertex"]["unique_target_fraction"]
                for candidate in candidates
            ],
            dtype=float,
        )
        indices = np.asarray(
            [candidate["candidate_index"] for candidate in candidates], dtype=int
        )
        selected_position = int(np.lexsort((indices, -coverage))[0])
        selected_index = int(indices[selected_position])
        selected_indices.append(selected_index)
        selected_medians.append(
            float(
                candidates[selected_position]["reya_density_vertex"]["median"]
            )
        )
        if selected_index != int(row["aggregate_selected_candidate_index"]):
            changed_pair_ids.append(row["pair_id"])
    recovered = np.asarray(selected_medians, dtype=float)
    old_bad = current >= CATASTROPHIC_THRESHOLD
    new_bad = recovered >= CATASTROPHIC_THRESHOLD
    return {
        "rule": (
            "select the forward-refined sign branch with maximum number of "
            "unique targets in the final density-aware vertex map; candidate "
            "index breaks exact ties"
        ),
        "pair_count": len(rows),
        "changed_branch_count": len(changed_pair_ids),
        "changed_pair_ids": changed_pair_ids,
        "selection_counts": {
            str(index): int(np.count_nonzero(np.asarray(selected_indices) == index))
            for index in range(4)
        },
        "mean_pair_median": float(np.mean(recovered)),
        "median_pair_median": float(np.median(recovered)),
        "catastrophic_count": int(np.count_nonzero(new_bad)),
        "resolved_catastrophic_count": int(np.count_nonzero(old_bad & ~new_bad)),
        "new_catastrophic_count": int(np.count_nonzero(~old_bad & new_bad)),
        "persistent_catastrophic_count": int(np.count_nonzero(old_bad & new_bad)),
        "pairs_with_lower_median": int(np.count_nonzero(recovered < current - 1e-15)),
        "pairs_with_higher_median": int(np.count_nonzero(recovered > current + 1e-15)),
        "pairs_with_equal_median": int(
            np.count_nonzero(np.abs(recovered - current) <= 1e-15)
        ),
    }


def summarize(
    residual: dict[str, Any],
    collision: dict[str, Any],
    *,
    residual_path: Path,
    collision_path: Path,
) -> dict[str, Any]:
    residual_rows = _validated_rows(residual, "residual audit")
    collision_rows = _validated_rows(collision, "collision audit")
    residual_ids = {row["pair_id"] for row in residual_rows}
    collision_ids = {row["pair_id"] for row in collision_rows}
    return {
        "schema_version": 1,
        "benchmark": "FAUST post-hoc density-coverage branch audit",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": (
            "post-inference diagnostic developed after inspecting FAUST failures; "
            "not a production or externally validated selector"
        ),
        "catastrophic_pair_threshold": CATASTROPHIC_THRESHOLD,
        "population_overlap": {
            "residual_pairs_in_collision_warning_population": len(
                residual_ids & collision_ids
            ),
            "residual_pairs_outside_collision_warning_population": len(
                residual_ids - collision_ids
            ),
        },
        "residual_31": density_coverage_summary(residual_rows),
        "collision_warning_population": density_coverage_summary(collision_rows),
        "interpretation_limits": [
            "ground-truth error is used only to evaluate the label-free rule, never to select a branch",
            "the rule and collision-warning cohort were both formed after inspecting FAUST failures",
            "maximum unique-target coverage is sampling-dependent and is not licensed for heterogeneous meshes",
        ],
        "integrity": {
            "residual_audit": {
                "file": residual_path.name,
                "bytes": residual_path.stat().st_size,
                "sha256": _sha256(residual_path),
                "source_integrity": residual.get("integrity"),
            },
            "collision_audit": {
                "file": collision_path.name,
                "bytes": collision_path.stat().st_size,
                "sha256": _sha256(collision_path),
                "source_integrity": collision.get("integrity"),
            },
            "summarizer_code_sha256": _sha256(Path(__file__).resolve()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("residual_audit", type=Path)
    parser.add_argument("collision_audit", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    inputs = [arguments.residual_audit.resolve(), arguments.collision_audit.resolve()]
    output = arguments.output.resolve()
    if output in inputs:
        parser.error("--output must not overwrite an input artifact")
    try:
        payload = summarize(
            json.loads(inputs[0].read_text()),
            json.loads(inputs[1].read_text()),
            residual_path=inputs[0],
            collision_path=inputs[1],
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
