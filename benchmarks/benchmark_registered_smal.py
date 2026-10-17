#!/usr/bin/env python3
"""Evaluate REYA on all directed pairs of the registered SMAL cow panel."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from benchmarks.benchmark_faust_registrations import (
    _canonical_digest,
    _metric,
    _parameterization_code_sha256,
    _process_peak_rss_bytes,
    _read_faust_ply,
    _refinement_receipt,
    _write_json,
    parameterize_cached,
)
from benchmarks.prepare_becos_smal_cows import (
    EXPECTED_COWS,
    EXPECTED_FACES,
    EXPECTED_VERTICES,
)
from reya.registration import register_parameterizations


METHOD = "reya_density_vertex"
SPHERE_ABLATION = "sphere_nearest_vertex_ablation"
THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.50)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _runner_code_sha256() -> str:
    paths = sorted((REPOSITORY_ROOT / "reya").glob("*.py")) + [
        REPOSITORY_ROOT / "benchmarks" / "benchmark_faust_registrations.py",
        REPOSITORY_ROOT / "benchmarks" / "prepare_becos_smal_cows.py",
        Path(__file__).resolve(),
    ]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(REPOSITORY_ROOT).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _canonical_faces(faces: np.ndarray) -> np.ndarray:
    triangles = np.sort(np.asarray(faces, dtype=np.int64), axis=1)
    order = np.lexsort((triangles[:, 2], triangles[:, 1], triangles[:, 0]))
    return np.ascontiguousarray(triangles[order])


def _load_assets(
    data_directory: Path,
    cache_directory: Path,
    parameterization_options: dict[str, Any],
) -> tuple[
    dict[str, tuple[np.ndarray, np.ndarray, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    str,
]:
    expected_paths = [data_directory / f"{name}.ply" for name in EXPECTED_COWS]
    missing = [path.name for path in expected_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "registered SMAL panel is incomplete: " + ", ".join(missing)
        )

    raw_assets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    input_receipts = []
    reference_faces = None
    connectivity_hash = None
    for path in expected_paths:
        with path.open("rb") as stream:
            vertices, faces = _read_faust_ply(stream)
        if len(vertices) != EXPECTED_VERTICES or len(faces) != EXPECTED_FACES:
            raise ValueError(
                f"{path.name} has {len(vertices)} vertices/{len(faces)} faces; "
                f"expected {EXPECTED_VERTICES}/{EXPECTED_FACES}"
            )
        canonical = _canonical_faces(faces)
        observed_hash = hashlib.sha256(canonical.tobytes()).hexdigest()
        if reference_faces is None:
            reference_faces = canonical
            connectivity_hash = observed_hash
        elif not np.array_equal(canonical, reference_faces):
            raise ValueError(
                f"{path.name} does not share the registered SMAL connectivity"
            )
        receipt = {
            "mesh_id": path.stem,
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
            "vertices": len(vertices),
            "faces": len(faces),
            "canonical_connectivity_sha256": observed_hash,
        }
        input_receipts.append(receipt)
        raw_assets[path.stem] = (vertices, faces)

    parameterization_hash = _parameterization_code_sha256()
    assets = {}
    parameterization_receipts = []
    for offset, receipt in enumerate(input_receipts, start=1):
        mesh_id = receipt["mesh_id"]
        vertices, faces = raw_assets[mesh_id]
        parameterization, cache = parameterize_cached(
            mesh_id,
            vertices,
            faces,
            receipt,
            parameterization_options,
            cache_directory,
            parameterization_hash,
        )
        if not np.array_equal(_canonical_faces(parameterization.faces), reference_faces):
            raise RuntimeError(f"{mesh_id} parameterization changed connectivity")
        assets[mesh_id] = (vertices, faces, parameterization)
        parameterization_receipts.append(cache)
        print(
            f"[mesh {offset}/{len(input_receipts)}] {mesh_id}: "
            f"cache_hit={cache['cache_hit']}, "
            f"min_face={parameterization.min_spherical_face_area:.3e}",
            flush=True,
        )
    assert connectivity_hash is not None
    return assets, input_receipts, parameterization_receipts, connectivity_hash


def _summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    medians = np.asarray([record["methods"][METHOD]["median"] for record in records])
    pck = np.asarray([record["methods"][METHOD]["pck_0.10"] for record in records])
    refinements = [record["diagnostics"]["rotation_refinement"] for record in records]
    result = {
        "mesh_count": len(EXPECTED_COWS),
        "directed_pair_count": len(records),
        "completed_pairs": len(records),
        "passed": len(records) == len(EXPECTED_COWS) * (len(EXPECTED_COWS) - 1),
        "mean_pair_median_normalized_euclidean": float(np.mean(medians)),
        "median_pair_median_normalized_euclidean": float(np.median(medians)),
        "worst_pair_median_normalized_euclidean": float(np.max(medians)),
        "macro_pair_pck_0.10": float(np.mean(pck)),
        "symmetric_cycle_retry_activated": sum(
            bool(refinement["symmetric_cycle_retry_activated"])
            for refinement in refinements
        ),
        "surface_conflict_evaluated": sum(
            bool(refinement["surface_conflict_rescue_evaluated"])
            for refinement in refinements
        ),
        "surface_conflict_switched": sum(
            bool(refinement["surface_conflict_rescue_switched"])
            for refinement in refinements
        ),
        "surface_collapse_paired_switched": sum(
            bool(refinement["surface_collapse_paired_switched"])
            for refinement in refinements
        ),
        "surface_collapse_charge_area_switched": sum(
            bool(refinement["surface_collapse_charge_area_switched"])
            for refinement in refinements
        ),
        "threshold_counts": {},
    }
    for threshold in THRESHOLDS:
        result["threshold_counts"][f"pair_median_at_least_{threshold:.2f}"] = int(
            np.count_nonzero(medians >= threshold)
        )
    return result


def compare_baseline(
    baseline: dict[str, Any], candidate_records: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compare either the historical audit schema or this runner's schema."""
    baseline_rows = baseline.get("records")
    historical = False
    if not isinstance(baseline_rows, list):
        baseline_rows = baseline.get("rows")
        historical = True
    if not isinstance(baseline_rows, list):
        raise ValueError("registered-SMAL baseline omitted records")
    expected_ids = [record["pair_id"] for record in candidate_records]
    if [row.get("pair_id") for row in baseline_rows] != expected_ids:
        raise ValueError("registered-SMAL baseline changed the directed pair space")
    baseline_metrics = [
        row["current_metrics"]
        if historical
        else row["methods"][METHOD]
        for row in baseline_rows
    ]
    candidate_metrics = [record["methods"][METHOD] for record in candidate_records]
    old_median = np.asarray([metric["median"] for metric in baseline_metrics])
    new_median = np.asarray([metric["median"] for metric in candidate_metrics])
    old_pck = np.asarray([metric["pck_0.10"] for metric in baseline_metrics])
    new_pck = np.asarray([metric["pck_0.10"] for metric in candidate_metrics])
    result = {
        "baseline_schema": "historical audit rows" if historical else "runner records",
        "pair_count": len(candidate_records),
        "exact_metric_object_count": sum(
            old == new
            for old, new in zip(baseline_metrics, candidate_metrics, strict=True)
        ),
        "pairs_with_lower_median": int(np.count_nonzero(new_median < old_median)),
        "pairs_with_equal_median": int(np.count_nonzero(new_median == old_median)),
        "pairs_with_higher_median": int(np.count_nonzero(new_median > old_median)),
        "baseline_mean_pair_median": float(np.mean(old_median)),
        "candidate_mean_pair_median": float(np.mean(new_median)),
        "baseline_macro_pck_0.10": float(np.mean(old_pck)),
        "candidate_macro_pck_0.10": float(np.mean(new_pck)),
    }
    result["no_regression_passed"] = bool(
        result["pairs_with_higher_median"] == 0
        and result["candidate_macro_pck_0.10"]
        >= result["baseline_macro_pck_0.10"]
    )
    return result


def benchmark(
    data_directory: Path,
    cache_directory: Path,
    checkpoint_path: Path | None,
    *,
    flash_fallback_anchor_trials: int,
    symmetric_cycle_threshold: float,
    surface_conflict_threshold: float,
) -> dict[str, Any]:
    benchmark_started = time.perf_counter()
    parameterization_options = {
        "flow_iterations": 80,
        "step_size": 0.1,
        "method": "flash",
        "flash_anchor_trials": 8,
        "flash_fallback_anchor_trials": flash_fallback_anchor_trials,
        "centering_measure": "triangle-3",
    }
    registration_options = {
        "feature_weight": 0.25,
        "correspondence_feature_weight": 1.0,
        "trim_fraction": 1.0,
        "alignment_score_mode": "nearest",
        "rotation_refinement_fraction": 0.7,
        "rotation_candidate_rescore_margin": 0.005,
        "rotation_candidate_recovery_margin": 0.005,
        "rotation_candidate_recovery_ratio": 0.75,
        "rotation_candidate_rescore_policy": "shared-sampling-cycle",
        "rotation_symmetric_cycle_retry_unique_fraction": symmetric_cycle_threshold,
        "rotation_surface_conflict_rescue_unique_fraction": surface_conflict_threshold,
    }
    assets, input_receipts, cache_receipts, connectivity_hash = _load_assets(
        data_directory, cache_directory, parameterization_options
    )
    pair_ids = [
        f"{source}-to-{target}"
        for source in EXPECTED_COWS
        for target in EXPECTED_COWS
        if source != target
    ]
    contract = {
        "method": "registered-SMAL common-template correspondence stress test",
        "runner_code_sha256": _runner_code_sha256(),
        "input_meshes": input_receipts,
        "canonical_connectivity_sha256": connectivity_hash,
        "pair_ids": pair_ids,
        "parameterization_options": parameterization_options,
        "parameterization_code_sha256": _parameterization_code_sha256(),
        "registration_options": registration_options,
        "worker_count": 1,
        "ground_truth_used_for_registration": False,
    }
    run_key = _canonical_digest(contract)
    rows: list[dict[str, Any]] = []
    if checkpoint_path is not None and checkpoint_path.is_file():
        checkpoint = json.loads(checkpoint_path.read_text())
        rows = checkpoint.get("records", [])
        recorded_digests = checkpoint.get("record_sha256", [])
        if (
            checkpoint.get("run_key") != run_key
            or not isinstance(rows, list)
            or not isinstance(recorded_digests, list)
            or recorded_digests
            != [_canonical_digest(row) for row in rows]
            or [row.get("pair_id") for row in rows]
            != pair_ids[: len(rows)]
            or any(
                row.get("status") != "completed"
                or row.get("source") != row["pair_id"].split("-to-", 1)[0]
                or row.get("target") != row["pair_id"].split("-to-", 1)[1]
                for row in rows
            )
        ):
            raise ValueError("registered-SMAL checkpoint violates its run contract")

    registration_started = time.perf_counter()
    for index, pair_id in enumerate(pair_ids[len(rows) :], start=len(rows) + 1):
        source_id, target_id = pair_id.split("-to-", maxsplit=1)
        source_vertices, _, source = assets[source_id]
        target_vertices, target_faces, target = assets[target_id]
        pair_started = time.perf_counter()
        result = register_parameterizations(
            source,
            target,
            target_vertices,
            src_vertices=source_vertices,
            compute_surface_transfer=False,
            **registration_options,
        )
        if result.geometric_src_to_dst is None or result.rotation_refinement is None:
            raise RuntimeError(f"{pair_id} omitted required correspondence diagnostics")
        refinement = _refinement_receipt(result.rotation_refinement)
        assert refinement is not None
        row = {
            "pair_id": pair_id,
            "source": source_id,
            "target": target_id,
            "status": "completed",
            "methods": {
                METHOD: _metric(target_vertices, target_faces, result.src_to_dst),
                SPHERE_ABLATION: _metric(
                    target_vertices, target_faces, result.geometric_src_to_dst
                ),
            },
            "diagnostics": {
                "alignment_candidate_signs": result.alignment.candidate_signs.tolist(),
                "rotation_refinement": refinement,
            },
            "timing": {"elapsed_seconds": time.perf_counter() - pair_started},
        }
        rows.append(row)
        if checkpoint_path is not None:
            _write_json(
                checkpoint_path,
                {
                    "run_key": run_key,
                    "record_sha256": [_canonical_digest(item) for item in rows],
                    "records": rows,
                },
            )
        print(
            f"[pair {index}/{len(pair_ids)}] {pair_id}: "
            f"median={row['methods'][METHOD]['median']:.6f}, "
            f"pck={row['methods'][METHOD]['pck_0.10']:.6f}",
            flush=True,
        )

    return {
        "benchmark": "REYA on all registered-SMAL cow directed pairs",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "all 56 nonidentity directed pairs among eight common-index "
            "registered SMAL cow meshes; not the official BeCoS split"
        ),
        "data_directory": str(data_directory),
        "run_contract": contract,
        "run_key": run_key,
        "ground_truth": {
            "policy": "identity vertex index under verified common connectivity",
            "queries_per_pair": EXPECTED_VERTICES,
            "used_by_registration": False,
        },
        "parameterizations": cache_receipts,
        "records": rows,
        "summary": _summary(rows),
        "timing": {
            "total_current_process_seconds": time.perf_counter()
            - benchmark_started,
            "registration_current_process_seconds": time.perf_counter()
            - registration_started,
            "scope": (
                "current process; resumed pair timings remain attached to "
                "their records"
            ),
        },
        "peak_memory": {"process_peak_rss_bytes": _process_peak_rss_bytes()},
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_directory", type=Path)
    parser.add_argument(
        "--cache-directory",
        type=Path,
        default=Path(tempfile.gettempdir()) / "reya-registered-smal-cache",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--baseline",
        type=Path,
        help="optional prior 56-pair receipt for an exact no-regression comparison",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--flash-fallback-anchor-trials",
        type=int,
        default=128,
        help=(
            "deterministic FLASH anchor budget used only when the first eight "
            "anchors return a harmonic fallback"
        ),
    )
    parser.add_argument(
        "--rotation-symmetric-cycle-retry-unique-fraction",
        type=float,
        default=1.0 / 3.0,
    )
    parser.add_argument(
        "--rotation-surface-conflict-rescue-unique-fraction",
        type=float,
        default=0.48,
    )
    arguments = parser.parse_args()
    if not (
        0.0
        <= arguments.rotation_symmetric_cycle_retry_unique_fraction
        <= arguments.rotation_surface_conflict_rescue_unique_fraction
        <= 1.0
    ):
        parser.error("sign-selector coverage bounds must satisfy 0 <= low <= high <= 1")
    if arguments.flash_fallback_anchor_trials < 1:
        parser.error("--flash-fallback-anchor-trials must be positive")
    data_directory = arguments.data_directory.resolve()
    cache_directory = arguments.cache_directory.resolve()
    checkpoint_path = (
        None if arguments.checkpoint is None else arguments.checkpoint.resolve()
    )
    baseline_path = (
        None if arguments.baseline is None else arguments.baseline.resolve()
    )
    output_path = arguments.output.resolve()
    inputs = {data_directory / f"{name}.ply" for name in EXPECTED_COWS}
    if output_path in inputs or output_path == baseline_path or (
        checkpoint_path is not None
        and (
            checkpoint_path in inputs
            or checkpoint_path == output_path
            or checkpoint_path == baseline_path
        )
    ):
        parser.error("output, checkpoint, baseline, and inputs must differ")
    try:
        result = benchmark(
            data_directory,
            cache_directory,
            checkpoint_path,
            flash_fallback_anchor_trials=(
                arguments.flash_fallback_anchor_trials
            ),
            symmetric_cycle_threshold=(
                arguments.rotation_symmetric_cycle_retry_unique_fraction
            ),
            surface_conflict_threshold=(
                arguments.rotation_surface_conflict_rescue_unique_fraction
            ),
        )
        if baseline_path is not None:
            result["baseline_comparison"] = {
                "integrity": {
                    "file": baseline_path.name,
                    "bytes": baseline_path.stat().st_size,
                    "sha256": _sha256(baseline_path),
                },
                **compare_baseline(
                    json.loads(baseline_path.read_text()), result["records"]
                ),
            }
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    _write_json(output_path, result)
    print(json.dumps(result["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
