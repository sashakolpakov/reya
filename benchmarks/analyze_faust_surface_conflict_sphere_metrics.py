#!/usr/bin/env python3
"""Materialize exact sphere-ablation metrics for frozen FAUST sign switches."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any
import zipfile

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from benchmarks.analyze_faust_failures import REYA, _validate_complete
from benchmarks.analyze_faust_residual_branches import _candidate_rotations
from benchmarks.benchmark_faust_registrations import FaustAssetStore, _metric
from reya.registration import (
    _descriptor_consistent_rotation,
    _feature_correspondences,
)


_ASSET_CACHE_CAPACITY = 2


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _write(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _metrics_match(
    observed: dict[str, Any], expected: dict[str, Any], *, tolerance: float = 1e-12
) -> bool:
    """Compare complete benchmark metrics without weakening discrete fields."""
    if observed.keys() != expected.keys():
        return False
    for key, expected_value in expected.items():
        observed_value = observed[key]
        if isinstance(expected_value, float):
            if not isinstance(observed_value, (int, float)) or not math.isclose(
                float(observed_value),
                expected_value,
                rel_tol=0.0,
                abs_tol=tolerance,
            ):
                return False
        elif observed_value != expected_value:
            return False
    return True


def _switch_contract(
    baseline: dict[str, Any],
    candidate_audit: dict[str, Any],
    decision_receipt: dict[str, Any],
    *,
    baseline_path: Path,
    candidate_audit_path: Path,
) -> tuple[
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    records = _validate_complete(baseline, "baseline")
    baseline_by_id = {record["pair_id"]: record for record in records}
    candidate_rows = candidate_audit.get("rows")
    decisions = decision_receipt.get("decisions")
    if (
        not isinstance(candidate_rows, list)
        or not isinstance(decisions, list)
        or decision_receipt.get("stage") != "final"
        or decision_receipt.get("final_test_acceptance", {}).get("passed")
        is not True
        or decision_receipt.get("deployment_acceptance", {}).get("passed")
        is not True
        or decision_receipt.get("integrity", {}).get("audit_sha256")
        != _sha256(candidate_audit_path)
        or candidate_audit.get("integrity", {}).get("baseline_sha256")
        != _sha256(baseline_path)
        or [row.get("pair_id") for row in candidate_rows]
        != [decision.get("pair_id") for decision in decisions]
    ):
        raise ValueError("candidate audit and final decisions do not match")
    candidate_by_id = {row["pair_id"]: row for row in candidate_rows}
    switched = [decision for decision in decisions if decision.get("switched")]
    if any(
        decision["pair_id"] not in baseline_by_id
        or decision["selected_candidate_index"]
        != decision["proposed_candidate_index"]
        or candidate_by_id[decision["pair_id"]][
            "surface_conflict_rescue_proposed_candidate_index"
        ]
        != decision["proposed_candidate_index"]
        for decision in switched
    ):
        raise ValueError("final switch decisions violate their candidate audit")
    return baseline_by_id, switched, candidate_by_id


def analyze(
    baseline: dict[str, Any],
    candidate_audit: dict[str, Any],
    decision_receipt: dict[str, Any],
    *,
    baseline_path: Path,
    candidate_audit_path: Path,
    decision_receipt_path: Path,
    archive_path: Path,
    cache_directory: Path,
    checkpoint_path: Path | None,
    checkpoint_every: int,
) -> dict[str, Any]:
    baseline_by_id, switches, candidate_by_id = _switch_contract(
        baseline,
        candidate_audit,
        decision_receipt,
        baseline_path=baseline_path,
        candidate_audit_path=candidate_audit_path,
    )
    parameterizations = baseline.get("parameterizations")
    if not isinstance(parameterizations, list) or len(parameterizations) != 100:
        raise ValueError("baseline omitted its 100 parameterization receipts")
    mesh_receipts = {
        row["cache"]["mesh_id"]: row["mesh"] for row in parameterizations
    }
    cache_receipts = {
        row["cache"]["mesh_id"]: row["cache"] for row in parameterizations
    }
    options = baseline["run_contract"]["registration_options"]
    descriptor_weight = float(options["correspondence_feature_weight"])
    fraction = float(options["rotation_refinement_fraction"])
    feature_weight = float(options["feature_weight"])

    contract_hashes = {
        "baseline_sha256": _sha256(baseline_path),
        "candidate_audit_sha256": _sha256(candidate_audit_path),
        "decision_receipt_sha256": _sha256(decision_receipt_path),
    }
    rows: list[dict[str, Any]] = []
    if checkpoint_path is not None and checkpoint_path.is_file():
        checkpoint = json.loads(checkpoint_path.read_text())
        if checkpoint.get("contract_hashes") != contract_hashes:
            raise ValueError("sphere-metric checkpoint violates its input contract")
        rows = checkpoint.get("rows", [])
        if not isinstance(rows, list):
            raise ValueError("sphere-metric checkpoint has invalid rows")
    completed = {row["pair_id"] for row in rows}
    switch_ids = {decision["pair_id"] for decision in switches}
    switches_by_id = {decision["pair_id"]: decision for decision in switches}
    if (
        len(completed) != len(rows)
        or not completed <= switch_ids
        or any(
            row.get("selected_candidate_index")
            != switches_by_id[row["pair_id"]]["selected_candidate_index"]
            or not isinstance(row.get("sphere_metrics"), dict)
            for row in rows
        )
    ):
        raise ValueError("sphere-metric checkpoint repeats a pair ID")

    # Historical v6 rows already contain exact sphere metrics for the subset
    # switched by the historical selector. Reuse them only when the frozen v2
    # decision selects that same intrinsic proposal.
    for decision in switches:
        pair_id = decision["pair_id"]
        if pair_id in completed:
            continue
        audit = candidate_by_id[pair_id]
        sphere_metrics = audit.get("candidate_sphere_metrics")
        if (
            sphere_metrics is None
            or audit.get("surface_conflict_rescue_switched") is not True
            or audit.get("selected_candidate_index")
            != decision["selected_candidate_index"]
        ):
            continue
        rows.append(
            {
                "pair_id": pair_id,
                "source": decision["source"],
                "target": decision["target"],
                "selected_candidate_index": decision[
                    "selected_candidate_index"
                ],
                "sphere_metrics": sphere_metrics,
                "source_mode": "reused exact historical candidate metric",
                "elapsed_seconds": 0.0,
            }
        )
        completed.add(pair_id)

    started = time.perf_counter()
    recompute = [
        decision for decision in switches if decision["pair_id"] not in completed
    ]
    with zipfile.ZipFile(archive_path) as archive:
        assets = FaustAssetStore(
            archive,
            mesh_receipts,
            cache_receipts,
            cache_directory,
            capacity=_ASSET_CACHE_CAPACITY,
        )
        for index, decision in enumerate(recompute, start=1):
            pair_started = time.perf_counter()
            pair_id = decision["pair_id"]
            baseline_record = baseline_by_id[pair_id]
            source_id = decision["source"]
            target_id = decision["target"]
            _, _, _, source = assets.load(source_id)
            target_vertices, target_faces, _, target = assets.load(target_id)
            selected = int(decision["selected_candidate_index"])
            candidate = _candidate_rotations(
                source, target, feature_weight
            )[selected]
            refined, diagnostic = _descriptor_consistent_rotation(
                source.sphere_vertices,
                target.sphere_vertices,
                candidate,
                source.vertex_log_scale[:, None],
                target.vertex_log_scale[:, None],
                descriptor_weight,
                fraction,
            )
            if diagnostic is None:
                raise RuntimeError("sphere metric requires candidate refinement")
            density_map, _, geometric_map = _feature_correspondences(
                source.sphere_vertices,
                target.sphere_vertices,
                refined,
                source.vertex_log_scale[:, None],
                target.vertex_log_scale[:, None],
                descriptor_weight,
            )
            density_metrics = _metric(
                target_vertices, target_faces, density_map
            )
            expected = decision["selected_metrics"]
            if not _metrics_match(density_metrics, expected):
                raise ValueError(
                    f"{pair_id} did not reproduce all selected density metrics"
                )
            # The baseline check prevents accidentally applying a candidate to
            # a row whose incumbent no longer matches the audited aggregate.
            if not _metrics_match(
                baseline_record["methods"][REYA], decision["current_metrics"]
            ):
                raise ValueError(f"{pair_id} did not reproduce its baseline")
            rows.append(
                {
                    "pair_id": pair_id,
                    "source": source_id,
                    "target": target_id,
                    "selected_candidate_index": selected,
                    "sphere_metrics": _metric(
                        target_vertices, target_faces, geometric_map
                    ),
                    "source_mode": "single-branch exact recomputation",
                    "elapsed_seconds": time.perf_counter() - pair_started,
                }
            )
            completed.add(pair_id)
            print(
                f"[{index}/{len(recompute)}] {pair_id}: sphere metric complete",
                flush=True,
            )
            if (
                checkpoint_path is not None
                and len(rows) % checkpoint_every == 0
            ):
                _write(
                    checkpoint_path,
                    {"contract_hashes": contract_hashes, "rows": rows},
                )

    by_id = {row["pair_id"]: row for row in rows}
    ordered = [by_id[decision["pair_id"]] for decision in switches]
    payload = {
        "benchmark": "FAUST frozen sign-rule sphere-ablation metrics",
        "contract_hashes": contract_hashes,
        "integrity": {
            "baseline_path": str(baseline_path),
            "candidate_audit_path": str(candidate_audit_path),
            "decision_receipt_path": str(decision_receipt_path),
            "archive_path": str(archive_path),
            "analyzer_code_sha256": _sha256(Path(__file__).resolve()),
        },
        "summary": {
            "switch_count": len(switches),
            "reused_metric_count": sum(
                row["source_mode"].startswith("reused") for row in ordered
            ),
            "recomputed_metric_count": sum(
                row["source_mode"].startswith("single") for row in ordered
            ),
            "worker_count": 1,
            "asset_cache_capacity": _ASSET_CACHE_CAPACITY,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "rows": ordered,
    }
    if checkpoint_path is not None:
        _write(checkpoint_path, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate_audit", type=Path)
    parser.add_argument("decision_receipt", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--cache-directory", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    if arguments.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    paths = [
        arguments.baseline.resolve(),
        arguments.candidate_audit.resolve(),
        arguments.decision_receipt.resolve(),
        arguments.archive.resolve(),
    ]
    output_path = arguments.output.resolve()
    checkpoint_path = (
        None if arguments.checkpoint is None else arguments.checkpoint.resolve()
    )
    if output_path in paths or (
        checkpoint_path is not None
        and (checkpoint_path in paths or checkpoint_path == output_path)
    ):
        parser.error("output, checkpoint, and inputs must differ")
    try:
        payload = analyze(
            json.loads(paths[0].read_text()),
            json.loads(paths[1].read_text()),
            json.loads(paths[2].read_text()),
            baseline_path=paths[0],
            candidate_audit_path=paths[1],
            decision_receipt_path=paths[2],
            archive_path=paths[3],
            cache_directory=arguments.cache_directory.resolve(),
            checkpoint_path=checkpoint_path,
            checkpoint_every=arguments.checkpoint_every,
        )
    except (KeyError, OSError, TypeError, ValueError, zipfile.BadZipFile) as error:
        parser.error(str(error))
    _write(output_path, payload)
    print(json.dumps(payload["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
