#!/usr/bin/env python3
"""Audit the label-free moderate-coverage surface-conflict sign rescue on FAUST."""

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

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from benchmarks.analyze_faust_residual_branches import _candidate_rotations
from benchmarks.analyze_faust_failures import REYA, _validate_complete
from benchmarks.benchmark_faust_registrations import FaustAssetStore, _metric
from reya.registration import (
    _SURFACE_CONFLICT_ANGULAR_RATIO,
    _SURFACE_CONFLICT_DESCRIPTOR_DISAGREEMENT_RATIO,
    _SURFACE_CONFLICT_INTRINSIC_EDGE_FRACTION,
    _SURFACE_CONFLICT_INTRINSIC_EDGE_RATIO,
    _SURFACE_CONFLICT_SURFACE_EDGE_RATIO,
    _SURFACE_CONSENSUS_ANGULAR_RATIO,
    _SURFACE_CONSENSUS_DENSE_PROCRUSTES_RATIO,
    _SURFACE_CONSENSUS_DESCRIPTOR_RATIO,
    _SURFACE_CONSENSUS_INTRINSIC_EDGE_RATIO,
    _SURFACE_CONSENSUS_SPARSE_PROCRUSTES_RATIO,
    _SURFACE_CONSENSUS_SURFACE_EDGE_RATIO,
    _descriptor_consistent_rotation,
    _feature_correspondences,
    _surface_geometry_sign_scores,
    _surface_log_mean_edge_feature,
    _surface_one_ring_metric_feature,
    _surface_sampling_sign_scores,
    _symmetric_trimmed_feature_scores,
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


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, selected in (
        ("full", rows),
        ("development_sources_000_049", [r for r in rows if int(r["source"]) < 50]),
        ("holdout_sources_050_099", [r for r in rows if int(r["source"]) >= 50]),
    ):
        if not selected:
            result[name] = {
                "pair_count": 0,
                "evaluated_count": 0,
                "switch_count": 0,
                "strict_descriptor_conflict_switch_count": 0,
                "surface_consensus_switch_count": 0,
                "improved_count": 0,
                "harmed_count": 0,
                "current_mean_pair_median": None,
                "candidate_mean_pair_median": None,
                "current_macro_pck_0.10": None,
                "candidate_macro_pck_0.10": None,
                "current_median_at_least_0.20": 0,
                "candidate_median_at_least_0.20": 0,
                "current_catastrophic": 0,
                "candidate_catastrophic": 0,
            }
            continue
        old = np.asarray([r["current_metrics"]["median"] for r in selected])
        new = np.asarray([r["candidate_metrics"]["median"] for r in selected])
        old_pck = np.asarray([r["current_metrics"]["pck_0.10"] for r in selected])
        new_pck = np.asarray([r["candidate_metrics"]["pck_0.10"] for r in selected])
        result[name] = {
            "pair_count": len(selected),
            "evaluated_count": sum(r["surface_conflict_rescue_evaluated"] for r in selected),
            "switch_count": sum(r["surface_conflict_rescue_switched"] for r in selected),
            "strict_descriptor_conflict_switch_count": sum(
                r["surface_conflict_rescue_path"]
                == "strict-descriptor-conflict"
                for r in selected
            ),
            "surface_consensus_switch_count": sum(
                r["surface_conflict_rescue_path"] == "surface-consensus"
                for r in selected
            ),
            "improved_count": int(np.sum(new < old - 1e-15)),
            "harmed_count": int(np.sum(new > old + 1e-15)),
            "current_mean_pair_median": float(np.mean(old)),
            "candidate_mean_pair_median": float(np.mean(new)),
            "current_macro_pck_0.10": float(np.mean(old_pck)),
            "candidate_macro_pck_0.10": float(np.mean(new_pck)),
            "current_median_at_least_0.20": int(np.sum(old >= 0.20)),
            "candidate_median_at_least_0.20": int(np.sum(new >= 0.20)),
            "current_catastrophic": int(np.sum(old >= 0.50)),
            "candidate_catastrophic": int(np.sum(new >= 0.50)),
        }
    return result


def analyze(
    baseline: dict[str, Any],
    *,
    baseline_path: Path,
    archive_path: Path,
    cache_directory: Path,
    minimum_unique_fraction: float,
    maximum_unique_fraction: float,
    checkpoint_path: Path | None,
    checkpoint_every: int,
) -> dict[str, Any]:
    records = _validate_complete(baseline, "baseline")
    selected_records = [
        record
        for record in records
        if minimum_unique_fraction
        < float(record["methods"][REYA]["unique_target_fraction"])
        <= maximum_unique_fraction
        and record["diagnostics"]["rotation_refinement"].get("candidate_scores")
        is not None
    ]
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
    rows: list[dict[str, Any]] = []
    if checkpoint_path is not None and checkpoint_path.is_file():
        checkpoint = json.loads(checkpoint_path.read_text())
        if (
            checkpoint.get("baseline_sha256") != _sha256(baseline_path)
            or checkpoint.get("minimum_unique_fraction") != minimum_unique_fraction
            or checkpoint.get("maximum_unique_fraction") != maximum_unique_fraction
        ):
            raise ValueError("checkpoint does not match this audit")
        rows = checkpoint["rows"]
    completed_ids = {row["pair_id"] for row in rows}
    log_mean_edge_features: dict[str, np.ndarray] = {}
    one_ring_metric_features: dict[str, np.ndarray] = {}
    started = time.perf_counter()
    with zipfile.ZipFile(archive_path) as archive:
        assets = FaustAssetStore(
            archive,
            mesh_receipts,
            cache_receipts,
            cache_directory,
            # Keep only the active source/target pair.  Re-reading cached NPZ
            # assets costs time, but bounds resident mesh state and avoids the
            # earlier OOM-prone all-100-asset configuration.
            capacity=_ASSET_CACHE_CAPACITY,
        )
        for offset, record in enumerate(selected_records, start=1):
            if record["pair_id"] in completed_ids:
                continue
            pair_started = time.perf_counter()
            source_id = record["source"]
            target_id = record["target"]
            source_vertices, source_faces, _, source = assets.load(source_id)
            target_vertices, target_faces, _, target = assets.load(target_id)
            if source_id not in log_mean_edge_features:
                log_mean_edge_features[source_id] = _surface_log_mean_edge_feature(
                    source_vertices, source_faces
                )
                one_ring_metric_features[source_id] = (
                    _surface_one_ring_metric_feature(
                        source_vertices, source_faces
                    )
                )
            if target_id not in log_mean_edge_features:
                log_mean_edge_features[target_id] = _surface_log_mean_edge_feature(
                    target_vertices, target_faces
                )
                one_ring_metric_features[target_id] = (
                    _surface_one_ring_metric_feature(
                        target_vertices, target_faces
                    )
                )
            rotations = []
            candidate_refinements = []
            for candidate in _candidate_rotations(source, target, feature_weight):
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
                    raise RuntimeError(
                        "surface conflict audit requires descriptor refinement"
                    )
                rotations.append(refined)
                candidate_refinements.append(
                    {
                        "fraction": diagnostic.fraction,
                        "correspondence_count": diagnostic.correspondence_count,
                        "retained_count": diagnostic.retained_count,
                        "descriptor_residual_threshold": (
                            diagnostic.descriptor_residual_threshold
                        ),
                        "angular_update": diagnostic.angular_update,
                    }
                )
            forward_maps = []
            reverse_maps = []
            geometric_maps = []
            angular_means = []
            angular_medians = []
            for rotation in rotations:
                forward, angular, geometric = _feature_correspondences(
                    source.sphere_vertices,
                    target.sphere_vertices,
                    rotation,
                    source.vertex_log_scale[:, None],
                    target.vertex_log_scale[:, None],
                    descriptor_weight,
                )
                reverse = _feature_correspondences(
                    target.sphere_vertices,
                    source.sphere_vertices,
                    rotation.T,
                    target.vertex_log_scale[:, None],
                    source.vertex_log_scale[:, None],
                    descriptor_weight,
                )[0]
                forward_maps.append(forward)
                reverse_maps.append(reverse)
                geometric_maps.append(geometric)
                angular_means.append(float(np.mean(angular)))
                angular_medians.append(float(np.median(angular)))
            intrinsic = _symmetric_trimmed_feature_scores(
                log_mean_edge_features[source_id],
                log_mean_edge_features[target_id],
                forward_maps,
                reverse_maps,
                fraction=_SURFACE_CONFLICT_INTRINSIC_EDGE_FRACTION,
            )
            descriptor = _symmetric_trimmed_feature_scores(
                source.vertex_log_scale[:, None],
                target.vertex_log_scale[:, None],
                forward_maps,
                reverse_maps,
                fraction=_SURFACE_CONFLICT_INTRINSIC_EDGE_FRACTION,
            )
            one_ring_metric = _symmetric_trimmed_feature_scores(
                one_ring_metric_features[source_id],
                one_ring_metric_features[target_id],
                forward_maps,
                reverse_maps,
                fraction=_SURFACE_CONFLICT_INTRINSIC_EDGE_FRACTION,
            )
            surface_edge, surface_procrustes = _surface_geometry_sign_scores(
                source_vertices,
                source_faces,
                target_vertices,
                target_faces,
                forward_maps,
            )
            sparse_surface_procrustes, surface_area = _surface_sampling_sign_scores(
                source_vertices,
                source_faces,
                target_vertices,
                target_faces,
                forward_maps,
            )
            angular = np.asarray(angular_medians)
            refinement = record["diagnostics"]["rotation_refinement"]
            current = int(refinement["selected_candidate_index"])
            proposal = int(np.argmin(intrinsic))
            observed = float(len(np.unique(forward_maps[current])) / len(forward_maps[current]))
            expected_observed = float(record["methods"][REYA]["unique_target_fraction"])
            if not math.isclose(observed, expected_observed, rel_tol=0.0, abs_tol=1e-15):
                raise ValueError(
                    f"{record['pair_id']} directional map did not reproduce coverage"
                )
            strict_descriptor_conflict = bool(
                proposal != current
                and intrinsic[proposal]
                <= intrinsic[current] * _SURFACE_CONFLICT_INTRINSIC_EDGE_RATIO
                and descriptor[proposal]
                >= descriptor[current]
                * _SURFACE_CONFLICT_DESCRIPTOR_DISAGREEMENT_RATIO
                and angular[proposal]
                >= angular[current] * _SURFACE_CONFLICT_ANGULAR_RATIO
                and surface_edge[proposal]
                <= surface_edge[current] * _SURFACE_CONFLICT_SURFACE_EDGE_RATIO
            )
            surface_consensus = bool(
                proposal != current
                and intrinsic[proposal]
                <= intrinsic[current] * _SURFACE_CONSENSUS_INTRINSIC_EDGE_RATIO
                and descriptor[proposal]
                >= descriptor[current] * _SURFACE_CONSENSUS_DESCRIPTOR_RATIO
                and angular[proposal]
                >= angular[current] * _SURFACE_CONSENSUS_ANGULAR_RATIO
                and surface_edge[proposal]
                <= surface_edge[current] * _SURFACE_CONSENSUS_SURFACE_EDGE_RATIO
                and sparse_surface_procrustes[proposal]
                <= sparse_surface_procrustes[current]
                * _SURFACE_CONSENSUS_SPARSE_PROCRUSTES_RATIO
                and surface_procrustes[proposal]
                <= surface_procrustes[current]
                * _SURFACE_CONSENSUS_DENSE_PROCRUSTES_RATIO
            )
            switched = strict_descriptor_conflict or surface_consensus
            conflict_path = (
                "strict-descriptor-conflict"
                if strict_descriptor_conflict
                else ("surface-consensus" if surface_consensus else None)
            )
            current_metrics = record["methods"][REYA]
            # Ground truth is evaluated only after the frozen selector above.
            # Retaining all four exact candidate metrics makes this a complete
            # selector audit: later threshold studies can count false positives
            # over easy controls as well as rescues over the failure tail.
            candidate_metrics_by_index = [
                _metric(target_vertices, target_faces, candidate_map)
                for candidate_map in forward_maps
            ]
            reproduced = candidate_metrics_by_index[current]
            if not math.isclose(
                float(reproduced["median"]),
                float(current_metrics["median"]),
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    f"{record['pair_id']} directional map did not reproduce median"
                )
            candidate_metrics = current_metrics
            candidate_sphere_metrics = None
            if switched:
                candidate_metrics = candidate_metrics_by_index[proposal]
                candidate_sphere_metrics = _metric(
                    target_vertices,
                    target_faces,
                    geometric_maps[proposal],
                )
            rows.append(
                {
                    "pair_id": record["pair_id"],
                    "source": source_id,
                    "target": target_id,
                    "observed_unique_target_fraction": observed,
                    "pre_surface_conflict_rescue_selected_candidate_index": current,
                    "surface_conflict_rescue_proposed_candidate_index": proposal,
                    "selected_candidate_index": proposal if switched else current,
                    "surface_conflict_rescue_evaluated": True,
                    "surface_conflict_rescue_switched": switched,
                    "surface_conflict_rescue_path": conflict_path,
                    "candidate_surface_intrinsic_edge_scores": intrinsic.tolist(),
                    "candidate_surface_one_ring_metric_scores": (
                        one_ring_metric.tolist()
                    ),
                    "candidate_symmetric_descriptor_residual_scores": descriptor.tolist(),
                    "candidate_conflict_surface_edge_scores": surface_edge.tolist(),
                    "candidate_surface_procrustes_scores": (
                        surface_procrustes.tolist()
                    ),
                    "candidate_surface_sparse_procrustes_scores": (
                        sparse_surface_procrustes.tolist()
                    ),
                    "candidate_surface_area_scores": surface_area.tolist(),
                    "candidate_refinements": candidate_refinements,
                    "candidate_angular_means": angular_means,
                    "candidate_angular_medians": angular.tolist(),
                    "current_metrics": current_metrics,
                    "candidate_metrics": candidate_metrics,
                    "candidate_sphere_metrics": candidate_sphere_metrics,
                    "candidate_metrics_by_index": candidate_metrics_by_index,
                    "elapsed_seconds": time.perf_counter() - pair_started,
                }
            )
            if offset % 25 == 0 or switched:
                print(
                    f"[{offset}/{len(selected_records)}] {record['pair_id']}: "
                    f"switch={switched}, {current_metrics['median']:.6f}->"
                    f"{candidate_metrics['median']:.6f}",
                    flush=True,
                )
            if (
                checkpoint_path is not None
                and len(rows) % checkpoint_every == 0
            ):
                _write(
                    checkpoint_path,
                    {
                        "baseline_sha256": _sha256(baseline_path),
                        "minimum_unique_fraction": minimum_unique_fraction,
                        "maximum_unique_fraction": maximum_unique_fraction,
                        "rows": rows,
                    },
                )
    payload = {
        "benchmark": "FAUST moderate-coverage surface-conflict rescue audit",
        "definition": {
            "minimum_unique_fraction_exclusive": minimum_unique_fraction,
            "maximum_unique_fraction_inclusive": maximum_unique_fraction,
            "intrinsic_edge_ratio": _SURFACE_CONFLICT_INTRINSIC_EDGE_RATIO,
            "descriptor_disagreement_ratio": (
                _SURFACE_CONFLICT_DESCRIPTOR_DISAGREEMENT_RATIO
            ),
            "angular_ratio": _SURFACE_CONFLICT_ANGULAR_RATIO,
            "surface_edge_ratio": _SURFACE_CONFLICT_SURFACE_EDGE_RATIO,
            "surface_consensus": {
                "intrinsic_edge_ratio": _SURFACE_CONSENSUS_INTRINSIC_EDGE_RATIO,
                "descriptor_ratio": _SURFACE_CONSENSUS_DESCRIPTOR_RATIO,
                "angular_ratio": _SURFACE_CONSENSUS_ANGULAR_RATIO,
                "surface_edge_ratio": _SURFACE_CONSENSUS_SURFACE_EDGE_RATIO,
                "sparse_procrustes_ratio": (
                    _SURFACE_CONSENSUS_SPARSE_PROCRUSTES_RATIO
                ),
                "dense_procrustes_ratio": (
                    _SURFACE_CONSENSUS_DENSE_PROCRUSTES_RATIO
                ),
            },
            "all_candidate_ground_truth_metrics_retained": True,
            "diagnostic_candidate_features": [
                "five-coordinate one-ring metric signature",
                "70%-trimmed proper surface Procrustes residual",
                "30%-trimmed proper surface Procrustes residual",
                "70%-trimmed vertex-area residual",
            ],
            "ground_truth_used_for_selection": False,
        },
        # Keep the resume contract at top level as well as in ``definition``.
        # A completed checkpoint can then be re-opened idempotently.
        "minimum_unique_fraction": minimum_unique_fraction,
        "maximum_unique_fraction": maximum_unique_fraction,
        "integrity": {
            "baseline_path": str(baseline_path),
            "baseline_sha256": _sha256(baseline_path),
            "baseline_run_key": baseline.get("run_key"),
            "archive_path": str(archive_path),
            "analyzer_code_sha256": _sha256(Path(__file__).resolve()),
        },
        "timing": {
            "elapsed_seconds": time.perf_counter() - started,
            "worker_count": 1,
            "asset_cache_capacity": _ASSET_CACHE_CAPACITY,
        },
        "summary": _summary(rows),
        "rows": rows,
    }
    if checkpoint_path is not None:
        _write(checkpoint_path, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--cache-directory", required=True, type=Path)
    parser.add_argument("--minimum-unique-fraction", type=float, default=1.0 / 3.0)
    parser.add_argument("--maximum-unique-fraction", type=float, default=0.45)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    if not (
        0.0 <= arguments.minimum_unique_fraction
        < arguments.maximum_unique_fraction <= 1.0
    ):
        parser.error("coverage bounds must satisfy 0 <= minimum < maximum <= 1")
    if arguments.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    baseline_path = arguments.baseline.resolve()
    output_path = arguments.output.resolve()
    checkpoint_path = (
        None if arguments.checkpoint is None else arguments.checkpoint.resolve()
    )
    if output_path in {baseline_path, checkpoint_path}:
        parser.error("output, baseline, and checkpoint paths must differ")
    try:
        payload = analyze(
            json.loads(baseline_path.read_text()),
            baseline_path=baseline_path,
            archive_path=arguments.archive.resolve(),
            cache_directory=arguments.cache_directory.resolve(),
            minimum_unique_fraction=arguments.minimum_unique_fraction,
            maximum_unique_fraction=arguments.maximum_unique_fraction,
            checkpoint_path=checkpoint_path,
            checkpoint_every=arguments.checkpoint_every,
        )
    except (KeyError, OSError, TypeError, ValueError, zipfile.BadZipFile) as error:
        parser.error(str(error))
    _write(output_path, payload)
    print(json.dumps(payload["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
