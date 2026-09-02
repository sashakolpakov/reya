#!/usr/bin/env python3
"""Compare a FAUST selector experiment on the smoke and BeCoS external gates."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _finite(value: Any, context: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"nonfinite {context}")
    return result


def _records(document: dict[str, Any], label: str) -> list[dict[str, Any]]:
    records = document.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"{label} omitted records")
    if any(record.get("status") != "completed" for record in records):
        raise ValueError(f"{label} contains an incomplete record")
    pair_ids = [str(record.get("pair_id")) for record in records]
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError(f"{label} repeats a pair ID")
    return records


def _smoke_rows(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> list[dict[str, Any]]:
    old = _records(baseline, "smoke baseline")
    new = _records(candidate, "smoke candidate")
    if [record["pair_id"] for record in old] != [record["pair_id"] for record in new]:
        raise ValueError("smoke pair order changed")
    rows = []
    for before, after in zip(old, new, strict=True):
        old_metric = before["methods"]["full_reya_density_vertex"][
            "normalized_euclidean"
        ]
        new_metric = after["methods"]["full_reya_density_vertex"][
            "normalized_euclidean"
        ]
        old_refinement = before["diagnostics"]["rotation_refinement"]
        new_refinement = after["diagnostics"]["rotation_refinement"]
        rows.append(
            {
                "pair_id": before["pair_id"],
                "baseline_median": _finite(old_metric["median"], "smoke median"),
                "candidate_median": _finite(new_metric["median"], "smoke median"),
                "baseline_pck_0.10": _finite(old_metric["pck_0.10"], "smoke PCK"),
                "candidate_pck_0.10": _finite(new_metric["pck_0.10"], "smoke PCK"),
                "baseline_candidate_index": int(
                    old_refinement["selected_candidate_index"]
                ),
                "candidate_candidate_index": int(
                    new_refinement["selected_candidate_index"]
                ),
                "candidate_quality_gate_passed": bool(
                    after.get("quality_gates", {}).get("passed", False)
                ),
                "candidate_shared_sampling_eligible": new_refinement.get(
                    "symmetric_cycle_retry_shared_sampling_eligible"
                ),
                "candidate_retry_activated": bool(
                    new_refinement.get("symmetric_cycle_retry_activated", False)
                ),
                "candidate_surface_conflict_evaluated": bool(
                    new_refinement.get("surface_conflict_rescue_evaluated", False)
                ),
                "candidate_surface_conflict_switched": bool(
                    new_refinement.get("surface_conflict_rescue_switched", False)
                ),
                "metric_object_exactly_equal": old_metric == new_metric,
            }
        )
    for row in rows:
        row["candidate_minus_baseline_median"] = (
            row["candidate_median"] - row["baseline_median"]
        )
        row["candidate_minus_baseline_pck_0.10"] = (
            row["candidate_pck_0.10"] - row["baseline_pck_0.10"]
        )
    return rows


def _becos_rows(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> list[dict[str, Any]]:
    old = _records(baseline, "BeCoS baseline")
    new = _records(candidate, "BeCoS candidate")
    if [record["pair_id"] for record in old] != [record["pair_id"] for record in new]:
        raise ValueError("BeCoS pair order changed")
    rows = []
    for before, after in zip(old, new, strict=True):
        old_auc = _finite(
            before["evaluation"]["normalized_geodesic"]["auc_x100"], "BeCoS AUC"
        )
        new_auc = _finite(
            after["evaluation"]["normalized_geodesic"]["auc_x100"], "BeCoS AUC"
        )
        old_refinement = before["diagnostics"]["rotation_refinement"]
        new_refinement = after["diagnostics"]["rotation_refinement"]
        rows.append(
            {
                "pair_id": before["pair_id"],
                "baseline_auc_x100": old_auc,
                "candidate_auc_x100": new_auc,
                "candidate_minus_baseline_auc_x100": new_auc - old_auc,
                "baseline_candidate_index": int(
                    old_refinement["selected_candidate_index"]
                ),
                "candidate_candidate_index": int(
                    new_refinement["selected_candidate_index"]
                ),
                "candidate_shared_sampling_eligible": new_refinement.get(
                    "symmetric_cycle_retry_shared_sampling_eligible"
                ),
                "candidate_retry_activated": bool(
                    new_refinement.get("symmetric_cycle_retry_activated", False)
                ),
                "candidate_surface_conflict_evaluated": bool(
                    new_refinement.get("surface_conflict_rescue_evaluated", False)
                ),
                "candidate_surface_conflict_switched": bool(
                    new_refinement.get("surface_conflict_rescue_switched", False)
                ),
                "evaluation_object_exactly_equal": (
                    before["evaluation"] == after["evaluation"]
                ),
            }
        )
    return rows


def compare(
    smoke_baseline: dict[str, Any],
    smoke_candidate: dict[str, Any],
    becos_baseline: dict[str, Any],
    becos_candidate: dict[str, Any],
    *,
    paths: dict[str, Path],
    require_inactive_exact: bool = False,
    candidate_description: str = (
        "raise the all-four cycle-selection margin from 0.001 to 0.005"
    ),
) -> dict[str, Any]:
    smoke = _smoke_rows(smoke_baseline, smoke_candidate)
    becos = _becos_rows(becos_baseline, becos_candidate)
    baseline_auc = _finite(
        becos_baseline["summary"]["macro_pair_auc_x100"], "baseline macro AUC"
    )
    candidate_auc = _finite(
        becos_candidate["summary"]["macro_pair_auc_x100"], "candidate macro AUC"
    )
    smoke_passed = bool(smoke_candidate.get("summary", {}).get("passed", False))
    becos_not_lower = candidate_auc >= baseline_auc
    guarded_dispatch_checks = {
        "smoke_all_shared_sampling_ineligible": all(
            row["candidate_shared_sampling_eligible"] is False for row in smoke
        ),
        "smoke_retry_inactive": all(
            not row["candidate_retry_activated"] for row in smoke
        ),
        "smoke_surface_conflict_inactive": all(
            not row["candidate_surface_conflict_evaluated"] for row in smoke
        ),
        "smoke_metric_objects_exactly_equal": all(
            row["metric_object_exactly_equal"] for row in smoke
        ),
        "becos_all_shared_sampling_ineligible": all(
            row["candidate_shared_sampling_eligible"] is False for row in becos
        ),
        "becos_retry_inactive": all(
            not row["candidate_retry_activated"] for row in becos
        ),
        "becos_surface_conflict_inactive": all(
            not row["candidate_surface_conflict_evaluated"] for row in becos
        ),
        "becos_evaluation_objects_exactly_equal": all(
            row["evaluation_object_exactly_equal"] for row in becos
        ),
    }
    accepted = smoke_passed and becos_not_lower and (
        not require_inactive_exact or all(guarded_dispatch_checks.values())
    )
    acceptance = {
        "smoke_all_declared_quality_gates_passed": smoke_passed,
        "available_becos_macro_auc_not_lower": becos_not_lower,
    }
    if require_inactive_exact:
        acceptance.update(guarded_dispatch_checks)
    acceptance["candidate_accepted_for_production"] = accepted
    return {
        "schema_version": 1,
        "benchmark": "FAUST experimental-policy external regression gates",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "candidate": candidate_description,
        "gate_policy": {
            "require_inactive_exact": require_inactive_exact,
            "interpretation": (
                "all external rows must be ineligible, both shared-template "
                "sign audits inactive, and exactly equal to baseline"
                if require_inactive_exact
                else "smoke quality gates and non-lower available BeCoS macro AUC"
            ),
        },
        "integrity": {
            name: {
                "file": path.name,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for name, path in paths.items()
        },
        "acceptance": acceptance,
        "smoke": {
            "pair_count": len(smoke),
            "baseline_passed": bool(
                smoke_baseline.get("summary", {}).get("passed", False)
            ),
            "candidate_passed": smoke_passed,
            "changed_branch_count": sum(
                row["baseline_candidate_index"] != row["candidate_candidate_index"]
                for row in smoke
            ),
            "rows": smoke,
        },
        "becos": {
            "pair_count": len(becos),
            "baseline_macro_auc_x100": baseline_auc,
            "candidate_macro_auc_x100": candidate_auc,
            "candidate_minus_baseline_macro_auc_x100": candidate_auc - baseline_auc,
            "changed_branch_count": sum(
                row["baseline_candidate_index"] != row["candidate_candidate_index"]
                for row in becos
            ),
            "rows": becos,
        },
        "interpretation": (
            "The guarded candidate clears the available external no-regression "
            "gates; this supports its shared-sampling dispatch rule, not a "
            "claim of improved accuracy on independently remeshed inputs."
            if accepted and require_inactive_exact
            else (
                "The candidate clears the declared available external gates."
                if accepted
                else "The candidate is retained as a negative result. Its FAUST "
                "improvement does not override failed external regression gates."
            )
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-baseline", required=True, type=Path)
    parser.add_argument("--smoke-candidate", required=True, type=Path)
    parser.add_argument("--becos-baseline", required=True, type=Path)
    parser.add_argument("--becos-candidate", required=True, type=Path)
    parser.add_argument(
        "--candidate-description",
        default="raise the all-four cycle-selection margin from 0.001 to 0.005",
    )
    parser.add_argument(
        "--require-inactive-exact",
        action="store_true",
        help=(
            "require every smoke and BeCoS row to be shared-sampling "
            "ineligible, both shared-template sign audits inactive, and "
            "exactly equal to its baseline"
        ),
    )
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    paths = {
        "smoke_baseline": arguments.smoke_baseline.resolve(),
        "smoke_candidate": arguments.smoke_candidate.resolve(),
        "becos_baseline": arguments.becos_baseline.resolve(),
        "becos_candidate": arguments.becos_candidate.resolve(),
    }
    output = arguments.output.resolve()
    if output in paths.values():
        parser.error("--output must not overwrite an input artifact")
    try:
        payload = compare(
            *(json.loads(path.read_text()) for path in paths.values()),
            paths=paths,
            require_inactive_exact=arguments.require_inactive_exact,
            candidate_description=arguments.candidate_description,
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(json.dumps(payload["acceptance"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
