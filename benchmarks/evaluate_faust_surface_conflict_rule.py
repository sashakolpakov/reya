#!/usr/bin/env python3
"""Apply a frozen, label-free FAUST sign rule and audit it by source split."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


SCORE_KEYS = {
    "intrinsic_edge": "candidate_surface_intrinsic_edge_scores",
    "one_ring_metric": "candidate_surface_one_ring_metric_scores",
    "descriptor": "candidate_symmetric_descriptor_residual_scores",
    "angular_median": "candidate_angular_medians",
    "surface_edge": "candidate_conflict_surface_edge_scores",
    "sparse_procrustes": "candidate_surface_sparse_procrustes_scores",
    "dense_procrustes": "candidate_surface_procrustes_scores",
}
THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.50)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _canonical_rows_sha256(rows: list[dict[str, Any]]) -> str:
    encoded = json.dumps(
        rows, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _write(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _scores(row: dict[str, Any]) -> dict[str, np.ndarray]:
    values = {
        name: np.asarray(row[key], dtype=float)
        for name, key in SCORE_KEYS.items()
    }
    if any(value.shape != (4,) for value in values.values()):
        raise ValueError(f"{row.get('pair_id')} does not contain four sign scores")
    if any(not np.all(np.isfinite(value)) for value in values.values()):
        raise ValueError(f"{row.get('pair_id')} contains a non-finite sign score")
    if any(np.any(value <= 0.0) for value in values.values()):
        raise ValueError(f"{row.get('pair_id')} contains a non-positive sign score")
    return values


def _ratios(
    row: dict[str, Any],
) -> tuple[int, int, dict[str, float]]:
    values = _scores(row)
    incumbent = int(row["pre_surface_conflict_rescue_selected_candidate_index"])
    if incumbent not in range(4):
        raise ValueError(f"{row.get('pair_id')} has an invalid incumbent branch")
    proposal = int(np.argmin(values["intrinsic_edge"]))
    recorded = row.get("surface_conflict_rescue_proposed_candidate_index")
    if recorded != proposal:
        raise ValueError(
            f"{row.get('pair_id')} does not reproduce its intrinsic proposal"
        )
    ratios = {
        name: float(scores[proposal] / scores[incumbent])
        for name, scores in values.items()
    }
    return incumbent, proposal, ratios


def _clears(
    ratios: dict[str, float], definition: dict[str, Any]
) -> bool:
    for key, threshold in definition.items():
        if key in {"description", "any_of"}:
            continue
        if key.endswith("_maximum"):
            score = key[: -len("_maximum")]
            if ratios[score] > float(threshold):
                return False
        elif key.endswith("_minimum"):
            score = key[: -len("_minimum")]
            if ratios[score] < float(threshold):
                return False
        else:
            raise ValueError(f"unknown selector threshold {key!r}")
    return True


def _decision(
    row: dict[str, Any], selector: dict[str, Any]
) -> dict[str, Any]:
    incumbent, proposal, ratios = _ratios(row)
    raw_paths: list[str] = []
    if proposal != incumbent:
        for path in selector["path_priority"]:
            definition = selector[path]
            if path == "legacy_dense_guard":
                historical = any(
                    _clears(ratios, candidate)
                    for candidate in definition["any_of"].values()
                )
                selected = historical and _clears(
                    ratios,
                    {
                        "dense_procrustes_maximum": definition[
                            "dense_procrustes_maximum"
                        ]
                    },
                )
            else:
                selected = _clears(ratios, definition)
            if selected:
                raw_paths.append(path)
    assigned_path = raw_paths[0] if raw_paths else None
    selected = proposal if assigned_path is not None else incumbent
    metrics = row["candidate_metrics_by_index"]
    if not isinstance(metrics, list) or len(metrics) != 4:
        raise ValueError(f"{row.get('pair_id')} omits all-four exact metrics")
    current_metrics = row["current_metrics"]
    reproduced = metrics[incumbent]
    if not np.isclose(
        float(reproduced["median"]),
        float(current_metrics["median"]),
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError(f"{row.get('pair_id')} does not reproduce its incumbent")
    return {
        "pair_id": row["pair_id"],
        "source": row["source"],
        "target": row["target"],
        "incumbent_candidate_index": incumbent,
        "proposed_candidate_index": proposal,
        "selected_candidate_index": selected,
        "switched": assigned_path is not None,
        "assigned_path": assigned_path,
        "raw_paths": raw_paths,
        "ratios": ratios,
        "current_metrics": current_metrics,
        "selected_metrics": metrics[selected],
    }


def _resolved_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text())
    protocol = manifest.get("protocol")
    if protocol == "faust-surface-conflict-rule-v1":
        return manifest
    if protocol != "faust-surface-conflict-rule-v2":
        raise ValueError("unsupported selector manifest")
    extension = manifest.get("extends", {})
    base_path = path.parent / str(extension.get("filename", ""))
    if (
        not base_path.is_file()
        or _sha256(base_path) != extension.get("sha256")
    ):
        raise ValueError("v2 selector does not reproduce its frozen v1 base")
    base = json.loads(base_path.read_text())
    if base.get("protocol") != "faust-surface-conflict-rule-v1":
        raise ValueError("v2 selector extends an unsupported base manifest")
    resolved = deepcopy(base)
    resolved["protocol"] = protocol
    resolved["selector_revision"] = manifest["selector_revision"]
    resolved["final_test_acceptance"] = manifest["final_test_acceptance"]
    resolved["_extension_contract"] = manifest
    resolved["_extension_integrity"] = {
        "base_manifest_path": str(base_path.resolve()),
        "base_manifest_sha256": _sha256(base_path),
    }
    return resolved


def _manifest_decision(
    row: dict[str, Any], manifest: dict[str, Any]
) -> dict[str, Any]:
    base = _decision(row, manifest["selector"])
    if manifest["protocol"] == "faust-surface-conflict-rule-v1":
        return base

    revision = manifest["selector_revision"]
    ratios = base["ratios"]
    balanced = base["switched"] and _clears(
        ratios,
        revision["balanced_surface_evidence"]["thresholds"],
    )
    strong_dense = (
        base["proposed_candidate_index"] != base["incumbent_candidate_index"]
        and _clears(
            ratios,
            revision["strong_dense_conflict"]["thresholds"],
        )
    )
    raw_paths = []
    if balanced:
        raw_paths.append("balanced_surface_evidence")
    if strong_dense:
        raw_paths.append("strong_dense_conflict")
    assigned_path = next(
        (path for path in revision["path_priority"] if path in raw_paths),
        None,
    )
    selected = (
        base["proposed_candidate_index"]
        if assigned_path is not None
        else base["incumbent_candidate_index"]
    )
    result = dict(base)
    result.update(
        {
            "selected_candidate_index": selected,
            "switched": assigned_path is not None,
            "assigned_path": assigned_path,
            "raw_paths": raw_paths,
            "v1_assigned_path": base["assigned_path"],
            "v1_raw_paths": base["raw_paths"],
            "selected_metrics": row["candidate_metrics_by_index"][selected],
        }
    )
    return result


def _summary(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    if not decisions:
        return {"pair_count": 0}
    old = np.asarray([row["current_metrics"]["median"] for row in decisions])
    new = np.asarray([row["selected_metrics"]["median"] for row in decisions])
    old_pck = np.asarray(
        [row["current_metrics"]["pck_0.10"] for row in decisions]
    )
    new_pck = np.asarray(
        [row["selected_metrics"]["pck_0.10"] for row in decisions]
    )
    switched = np.asarray([row["switched"] for row in decisions], dtype=bool)
    lower = new < old - 1e-15
    higher = new > old + 1e-15
    path_names = sorted(
        {
            path
            for decision in decisions
            for path in decision["raw_paths"]
        }
    )
    result: dict[str, Any] = {
        "pair_count": len(decisions),
        "switch_count": int(np.count_nonzero(switched)),
        "switches_with_lower_pair_median": int(np.count_nonzero(switched & lower)),
        "switches_with_equal_pair_median": int(
            np.count_nonzero(switched & ~(lower | higher))
        ),
        "switches_with_higher_pair_median": int(np.count_nonzero(switched & higher)),
        "assigned_path_counts": {
            path: sum(row["assigned_path"] == path for row in decisions)
            for path in path_names
        },
        "raw_path_counts": {
            path: sum(path in row["raw_paths"] for row in decisions)
            for path in path_names
        },
        "current_macro_pair_median": float(np.mean(old)),
        "selected_macro_pair_median": float(np.mean(new)),
        "current_median_pair_median": float(np.median(old)),
        "selected_median_pair_median": float(np.median(new)),
        "current_worst_pair_median": float(np.max(old)),
        "selected_worst_pair_median": float(np.max(new)),
        "current_macro_pair_pck_0.10": float(np.mean(old_pck)),
        "selected_macro_pair_pck_0.10": float(np.mean(new_pck)),
        "switched_pair_ids_with_higher_median": [
            row["pair_id"]
            for row, keep in zip(decisions, switched & higher, strict=True)
            if keep
        ],
        "threshold_counts": {},
    }
    for threshold in THRESHOLDS:
        old_bad = old >= threshold
        new_bad = new >= threshold
        result["threshold_counts"][f"median_at_least_{threshold:.2f}"] = {
            "current": int(np.count_nonzero(old_bad)),
            "selected": int(np.count_nonzero(new_bad)),
            "resolved": int(np.count_nonzero(old_bad & ~new_bad)),
            "created": int(np.count_nonzero(~old_bad & new_bad)),
            "persistent_pair_ids": [
                row["pair_id"]
                for row, keep in zip(decisions, old_bad & new_bad, strict=True)
                if keep
            ],
        }
    return result


def _compact_summaries(
    summaries: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Remove long pair-ID lists from the console view, not the receipt."""
    compact = json.loads(json.dumps(summaries, allow_nan=False))
    for summary in compact.values():
        for threshold in summary.get("threshold_counts", {}).values():
            threshold.pop("persistent_pair_ids", None)
    return compact


def _panel_exclusions(
    manifest: dict[str, Any], panel_paths: list[Path]
) -> tuple[set[str], list[dict[str, Any]]]:
    expected = {
        row["filename"]: row for row in manifest["prior_inspected_panels"]
    }
    supplied = {path.name: path for path in panel_paths}
    if supplied.keys() != expected.keys():
        raise ValueError("--prior-panel files do not match the frozen manifest")
    excluded: set[str] = set()
    receipts = []
    for filename, contract in expected.items():
        path = supplied[filename]
        digest = _sha256(path)
        payload = json.loads(path.read_text())
        rows = payload.get("rows")
        if (
            digest != contract["sha256"]
            or not isinstance(rows, list)
            or len(rows) != contract["row_count"]
        ):
            raise ValueError(f"prior panel {filename} violates its frozen contract")
        pair_ids = {row["pair_id"] for row in rows}
        if len(pair_ids) != len(rows):
            raise ValueError(f"prior panel {filename} repeats a pair ID")
        excluded.update(pair_ids)
        receipts.append(
            {
                "path": str(path),
                "sha256": digest,
                "row_count": len(rows),
            }
        )
    if len(excluded) != manifest["prior_panel_union"]["directed_pair_ids"]:
        raise ValueError("prior panels do not reproduce their frozen union")
    excluded.update(
        manifest["split"].get("incidental_prefreeze_validation_exclusions", [])
    )
    return excluded, receipts


def _acceptance(summary: dict[str, Any]) -> dict[str, Any]:
    threshold = summary["threshold_counts"]["median_at_least_0.20"]
    checks = {
        "created_median_at_least_0.20_is_zero": threshold["created"] == 0,
        "switches_with_pair_median_increase_is_zero": summary[
            "switches_with_higher_pair_median"
        ]
        == 0,
        "median_at_least_0.20_decreased": threshold["selected"]
        < threshold["current"],
        "macro_pair_pck_0.10_not_decreased": summary[
            "selected_macro_pair_pck_0.10"
        ]
        >= summary["current_macro_pair_pck_0.10"],
    }
    return {"passed": all(checks.values()), "checks": checks}


def evaluate(
    audit_path: Path,
    manifest_path: Path,
    panel_paths: list[Path],
    *,
    stage: str,
) -> dict[str, Any]:
    manifest = _resolved_manifest(manifest_path)
    audit = json.loads(audit_path.read_text())
    generator = manifest["candidate_generator"]
    integrity = audit.get("integrity", {})
    definition = audit.get("definition", {})
    baseline_hashes = {
        audit.get("baseline_sha256"),
        integrity.get("baseline_sha256"),
    }
    if (
        generator["baseline_sha256"] not in baseline_hashes
        or integrity.get("analyzer_code_sha256")
        != generator["analyzer_code_sha256"]
        or definition.get("minimum_unique_fraction_exclusive")
        != generator["minimum_unique_target_fraction_exclusive"]
        or definition.get("maximum_unique_fraction_inclusive")
        != generator["maximum_unique_target_fraction_inclusive"]
        or definition.get("ground_truth_used_for_selection") is not False
    ):
        raise ValueError(
            "candidate audit does not match its frozen label-free generator"
        )
    rows = audit.get("rows")
    if not isinstance(rows, list):
        raise ValueError("candidate audit omitted its rows")
    pair_ids = [row.get("pair_id") for row in rows]
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError("candidate audit repeats a pair ID")

    split = manifest["split"]
    development_cutoff = int(split["development_maximum_source_exclusive"])
    validation_cutoff = int(split["validation_maximum_source_exclusive"])
    if not 0 < development_cutoff < validation_cutoff <= 100:
        raise ValueError("selector manifest has invalid source boundaries")
    development_rows = [
        row for row in rows if int(row["source"]) < development_cutoff
    ]
    validation_rows = [
        row
        for row in rows
        if development_cutoff <= int(row["source"]) < validation_cutoff
    ]
    test_rows = [
        row for row in rows if int(row["source"]) >= validation_cutoff
    ]
    if len(development_rows) != split["development_candidate_rows"]:
        raise ValueError("candidate audit has an incomplete development split")
    if _canonical_rows_sha256(development_rows) != manifest[
        "development_freeze_state"
    ]["canonical_rows_sha256"]:
        raise ValueError("development rows changed after selector freeze")
    if stage in {"validation", "final"} and len(validation_rows) != split[
        "validation_candidate_rows"
    ]:
        raise ValueError("candidate audit has an incomplete validation split")
    if stage == "final" and len(test_rows) != split["final_test_candidate_rows"]:
        raise ValueError("candidate audit has an incomplete final-test split")

    excluded, panel_receipts = _panel_exclusions(manifest, panel_paths)
    named_rows: dict[str, list[dict[str, Any]]] = {
        "development": development_rows,
    }
    if stage in {"validation", "final"}:
        named_rows["validation"] = validation_rows
        named_rows["novel_validation"] = [
            row for row in validation_rows if row["pair_id"] not in excluded
        ]
    if stage == "final":
        named_rows["final_test"] = test_rows
        named_rows["novel_final_test"] = [
            row for row in test_rows if row["pair_id"] not in excluded
        ]
        named_rows["all_candidates"] = development_rows + validation_rows + test_rows

    decisions = {
        name: [_manifest_decision(row, manifest) for row in selected]
        for name, selected in named_rows.items()
    }
    summaries = {name: _summary(selected) for name, selected in decisions.items()}
    validation_acceptance = None
    final_test_acceptance = None
    deployment_acceptance = None
    if stage in {"validation", "final"}:
        validation_acceptance = _acceptance(summaries["novel_validation"])
    if stage == "final":
        final_test_acceptance = _acceptance(summaries["novel_final_test"])
        # This is deliberately stricter than the sealed scientific test: once
        # unsealed, do not deploy a rule that harms any previously inspected
        # candidate row merely because that row was excluded from inference.
        deployment_acceptance = _acceptance(summaries["all_candidates"])

    output_decisions = decisions[
        "all_candidates" if stage == "final" else stage
    ]
    return {
        "benchmark": "FAUST frozen surface-conflict sign-rule evaluation",
        "stage": stage,
        "integrity": {
            "audit_path": str(audit_path),
            "audit_sha256": _sha256(audit_path),
            "manifest_path": str(manifest_path),
            "manifest_sha256": _sha256(manifest_path),
            "manifest_protocol": manifest["protocol"],
            "evaluator_code_sha256": _sha256(Path(__file__).resolve()),
            **manifest.get("_extension_integrity", {}),
            "prior_panels": panel_receipts,
            "excluded_pair_id_count": len(excluded),
        },
        "candidate_row_counts_present": {
            "development": len(development_rows),
            "validation": len(validation_rows),
            "final_test": len(test_rows),
        },
        "summary": summaries,
        "validation_acceptance": validation_acceptance,
        "final_test_acceptance": final_test_acceptance,
        "deployment_acceptance": deployment_acceptance,
        "decisions": output_decisions,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audit", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--prior-panel", action="append", type=Path, default=[])
    parser.add_argument(
        "--stage", choices=("development", "validation", "final"), required=True
    )
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    try:
        payload = evaluate(
            arguments.audit.resolve(),
            arguments.manifest.resolve(),
            [path.resolve() for path in arguments.prior_panel],
            stage=arguments.stage,
        )
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    _write(arguments.output.resolve(), payload)
    print(
        json.dumps(
            _compact_summaries(payload["summary"]),
            indent=2,
            allow_nan=False,
        )
    )
    acceptance = {
        name: payload[name]
        for name in (
            "validation_acceptance",
            "final_test_acceptance",
            "deployment_acceptance",
        )
        if payload[name] is not None
    }
    if acceptance:
        print(
            json.dumps(
                acceptance,
                indent=2,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
