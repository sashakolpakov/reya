#!/usr/bin/env python3
"""Evaluate all four refined sign branches for named registered-SCAPE pairs.

This is a label-only failure-analysis tool.  It reuses the frozen registered-
SCAPE preprocessing receipts and production registration options, but vertex
identity is consulted only by ``_raw_metric`` after every branch prediction
has been computed.  Its output must therefore never be used as an inference-
time selector score or described as holdout evaluation.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from benchmarks.benchmark_registered_scape import (
    REGISTRATION_OPTIONS,
    ScapeAssetStore,
    _raw_metric,
)
from reya.registration import (
    _descriptor_consistent_rotation,
    _feature_correspondences,
    _normalized_surface_geometry,
    _surface_log_mean_edge_feature,
    _surface_conflict_sign_scores,
    _surface_one_ring_metric_feature,
    _symmetric_trimmed_feature_scores,
    _symmetric_descriptor_rotation,
    _trimmed_surface_procrustes_score,
    register_parameterizations,
)
from reya._validation import triangle_areas


THREAD_ENVIRONMENT = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(rendered)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _validate_threads() -> None:
    observed = {name: os.environ.get(name) for name in THREAD_ENVIRONMENT}
    if observed != THREAD_ENVIRONMENT:
        raise ValueError(
            f"thread environment must be {THREAD_ENVIRONMENT}, observed {observed}"
        )


def _preparation_receipts(shard: dict[str, Any]) -> dict[str, dict[str, Any]]:
    preparation = shard.get("preparation")
    if not isinstance(preparation, list) or len(preparation) != 71:
        raise ValueError("expected one frozen preparation receipt for each SCAPE mesh")
    receipts = {str(item["mesh_id"]): item for item in preparation}
    if len(receipts) != len(preparation):
        raise ValueError("registered-SCAPE preparation contains duplicate mesh IDs")
    return receipts


def _branch_prediction(
    source: Any,
    target: Any,
    rotation: np.ndarray,
    *,
    symmetric_retry: bool,
) -> tuple[np.ndarray, Any, np.ndarray]:
    refinement = (
        _symmetric_descriptor_rotation
        if symmetric_retry
        else _descriptor_consistent_rotation
    )
    refined, diagnostic = refinement(
        source.parameterization.sphere_vertices,
        target.parameterization.sphere_vertices,
        rotation,
        source.parameterization.vertex_log_scale[:, None],
        target.parameterization.vertex_log_scale[:, None],
        REGISTRATION_OPTIONS["correspondence_feature_weight"],
        REGISTRATION_OPTIONS["rotation_refinement_fraction"],
    )
    if diagnostic is None:
        raise RuntimeError("candidate branch omitted descriptor-consistent refinement")
    prediction, _, _ = _feature_correspondences(
        source.parameterization.sphere_vertices,
        target.parameterization.sphere_vertices,
        refined,
        source.parameterization.vertex_log_scale[:, None],
        target.parameterization.vertex_log_scale[:, None],
        REGISTRATION_OPTIONS["correspondence_feature_weight"],
    )
    return prediction, diagnostic, refined


def _local_area_score_variants(
    source: Any,
    target: Any,
    forward_maps: list[np.ndarray],
    *,
    fractions: tuple[float, ...],
) -> dict[str, list[float]]:
    """Score trimmed local sampling area without correspondence labels."""
    normalized_source, source_faces, normalized_target, target_faces = (
        _normalized_surface_geometry(
            source.vertices,
            source.faces,
            target.vertices,
            target.faces,
        )
    )

    def log_vertex_area(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        values = np.zeros(len(vertices), dtype=float)
        areas = triangle_areas(vertices, faces)
        np.add.at(values, faces.ravel(), np.repeat(areas / 3.0, 3))
        values /= np.sum(values)
        return np.log(np.maximum(values, np.finfo(float).tiny))

    source_area = log_vertex_area(normalized_source, source_faces)
    target_area = log_vertex_area(normalized_target, target_faces)
    area_scale = float(np.std(np.concatenate((source_area, target_area))))
    if not np.isfinite(area_scale) or area_scale < 1e-12:
        area_scale = 1.0

    local_area: dict[str, list[float]] = {}
    for fraction in fractions:
        key = f"trimmed_fraction_{fraction:.2f}"
        keep = max(4, int(np.ceil(fraction * len(normalized_source))))
        local_area[key] = []
        for mapping in forward_maps:
            residual = np.abs(source_area - target_area[mapping]) / area_scale
            retained = np.argsort(residual, kind="stable")[:keep]
            local_area[key].append(float(np.mean(residual[retained])))
    return local_area


def _score_variants(
    source: Any,
    target: Any,
    forward_maps: list[np.ndarray],
    refined_rotations: list[np.ndarray],
) -> dict[str, Any]:
    """Re-score fixed branch maps without consulting registered identities."""
    source_descriptor = source.parameterization.vertex_log_scale[:, None]
    target_descriptor = target.parameterization.vertex_log_scale[:, None]
    reverse_maps = [
        _feature_correspondences(
            target.parameterization.sphere_vertices,
            source.parameterization.sphere_vertices,
            rotation.T,
            target_descriptor,
            source_descriptor,
            REGISTRATION_OPTIONS["correspondence_feature_weight"],
        )[0]
        for rotation in refined_rotations
    ]
    features = {
        "mean_edge": (
            _surface_log_mean_edge_feature(source.vertices, source.faces),
            _surface_log_mean_edge_feature(target.vertices, target.faces),
        ),
        "one_ring": (
            _surface_one_ring_metric_feature(source.vertices, source.faces),
            _surface_one_ring_metric_feature(target.vertices, target.faces),
        ),
        "descriptor": (source_descriptor, target_descriptor),
    }


def _production_score_set(
    source: Any,
    target: Any,
    forward_maps: list[np.ndarray],
    refined_rotations: list[np.ndarray],
) -> dict[str, list[float]]:
    """Compute exactly the production 70%-trimmed conflict score family."""
    source_descriptor = source.parameterization.vertex_log_scale[:, None]
    target_descriptor = target.parameterization.vertex_log_scale[:, None]
    reverse_maps = [
        _feature_correspondences(
            target.parameterization.sphere_vertices,
            source.parameterization.sphere_vertices,
            rotation.T,
            target_descriptor,
            source_descriptor,
            REGISTRATION_OPTIONS["correspondence_feature_weight"],
        )[0]
        for rotation in refined_rotations
    ]
    (
        intrinsic,
        one_ring,
        descriptor,
        edge,
        dense_procrustes,
        sparse_procrustes,
        local_area,
    ) = _surface_conflict_sign_scores(
        source.vertices,
        source.faces,
        target.vertices,
        target.faces,
        source_descriptor,
        target_descriptor,
        forward_maps,
        reverse_maps,
    )
    return {
        "intrinsic_edge": intrinsic.tolist(),
        "one_ring": one_ring.tolist(),
        "descriptor": descriptor.tolist(),
        "surface_edge": edge.tolist(),
        "dense_procrustes": dense_procrustes.tolist(),
        "sparse_procrustes": sparse_procrustes.tolist(),
        "local_vertex_area": local_area.tolist(),
        "unique_target_fraction": [
            float(len(np.unique(mapping)) / len(mapping))
            for mapping in forward_maps
        ],
    }
    feature_scores = {
        name: {
            f"trimmed_fraction_{fraction:.2f}": (
                _symmetric_trimmed_feature_scores(
                    source_values,
                    target_values,
                    forward_maps,
                    reverse_maps,
                    fraction=fraction,
                ).tolist()
            )
            for fraction in (0.70, 0.85, 1.00)
        }
        for name, (source_values, target_values) in features.items()
    }
    normalized_source, source_faces, normalized_target, target_faces = (
        _normalized_surface_geometry(
            source.vertices,
            source.faces,
            target.vertices,
            target.faces,
        )
    )

    procrustes: dict[str, list[float]] = {}
    for fraction in (0.70, 0.85, 1.00):
        key = f"trimmed_fraction_{fraction:.2f}"
        procrustes[key] = [
            _trimmed_surface_procrustes_score(
                normalized_source,
                normalized_target[mapping],
                fraction=fraction,
            )
            for mapping in forward_maps
        ]

    return {
        "symmetric_features": feature_scores,
        "surface_procrustes": procrustes,
        "local_vertex_area": _local_area_score_variants(
            source,
            target,
            forward_maps,
            fractions=(0.70, 0.85, 1.00),
        ),
    }


def _audit_pair(
    pair_id: str,
    assets: ScapeAssetStore,
    *,
    score_variants: bool = False,
    area_score_only: bool = False,
    production_score_set: bool = False,
) -> dict[str, Any]:
    source_id, separator, target_id = pair_id.partition("-to-")
    if not separator or source_id == target_id:
        raise ValueError(f"invalid directed pair ID: {pair_id}")
    source = assets.load(source_id)
    target = assets.load(target_id)
    started = time.perf_counter()
    result = register_parameterizations(
        source.parameterization,
        target.parameterization,
        target.vertices,
        src_vertices=source.vertices,
        compute_surface_transfer=False,
        **REGISTRATION_OPTIONS,
    )
    refinement = result.rotation_refinement
    rotations = np.asarray(result.alignment.candidate_rotations, dtype=float)
    if refinement is None or rotations.shape != (4, 3, 3):
        raise RuntimeError(f"{pair_id} did not expose four refined sign candidates")
    symmetric_retry = bool(refinement.symmetric_cycle_retry_activated)

    branches = []
    forward_maps = []
    refined_rotations = []
    for index, rotation in enumerate(rotations):
        prediction, diagnostic, refined = _branch_prediction(
            source,
            target,
            rotation,
            symmetric_retry=symmetric_retry,
        )
        forward_maps.append(prediction)
        refined_rotations.append(refined)
        metric = _raw_metric(target, prediction)
        branches.append(
            {
                "candidate_index": index,
                "metric": metric,
                "refinement": {
                    "angular_update": float(diagnostic.angular_update),
                    "retained_count": int(diagnostic.retained_count),
                },
            }
        )

    selected = int(refinement.selected_candidate_index)
    selected_metric = _raw_metric(target, result.src_to_dst)
    branch_selected_metric = branches[selected]["metric"]
    for field in ("mean", "median", "pck_0.10", "unique_target_fraction"):
        if abs(selected_metric[field] - branch_selected_metric[field]) > 1e-12:
            raise RuntimeError(
                f"{pair_id} selected-map reconstruction changed for metric {field}"
            )
    oracle = min(
        range(4),
        key=lambda index: (branches[index]["metric"]["median"], index),
    )
    return {
        "pair_id": pair_id,
        "source": source_id,
        "target": target_id,
        "production_selected_candidate_index": selected,
        "branch_refinement_mode": (
            "symmetric_forward_reverse" if symmetric_retry else "forward_descriptor"
        ),
        "oracle_minimum_median_candidate_index": oracle,
        "production_selected_is_oracle": selected == oracle,
        "production_selected_metric": selected_metric,
        "oracle_metric": branches[oracle]["metric"],
        "candidate_branches": branches,
        "label_free_alignment_scores": {
            "selected_candidate_index": int(
                result.alignment.selected_candidate_index
            ),
            "active": np.asarray(
                result.alignment.candidate_scores, dtype=float
            ).tolist(),
            "moments": np.asarray(
                result.alignment.moment_candidate_scores, dtype=float
            ).tolist(),
            "nearest": (
                None
                if result.alignment.nearest_candidate_scores is None
                else np.asarray(
                    result.alignment.nearest_candidate_scores, dtype=float
                ).tolist()
            ),
        },
        "label_free_score_variants": (
            _score_variants(source, target, forward_maps, refined_rotations)
            if score_variants
            else (
                {
                    "local_vertex_area": _local_area_score_variants(
                        source,
                        target,
                        forward_maps,
                        fractions=(0.70,),
                    )
                }
                if area_score_only
                else None
            )
        ),
        "label_free_production_score_set": (
            _production_score_set(
                source,
                target,
                forward_maps,
                refined_rotations,
            )
            if production_score_set
            else None
        ),
        "label_usage": (
            "registered vertex identity used only to score completed branch maps"
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("shard_receipt", type=Path)
    parser.add_argument("--cache-directory", required=True, type=Path)
    parser.add_argument("--pair", action="append", default=[])
    parser.add_argument("--pair-file", type=Path)
    parser.add_argument(
        "--pair-kind",
        choices=("all", "geometry", "sampling"),
        default="all",
    )
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--output", required=True, type=Path)
    score_group = parser.add_mutually_exclusive_group()
    score_group.add_argument(
        "--score-variants",
        action="store_true",
        help="also store 70%%, 85%%, and untrimmed bidirectional local scores",
    )
    score_group.add_argument(
        "--area-score-only",
        action="store_true",
        help="store only the production 70%%-trimmed local-area scores",
    )
    score_group.add_argument(
        "--production-score-set",
        action="store_true",
        help="store the exact production 70%%-trimmed conflict score family",
    )
    arguments = parser.parse_args()
    _validate_threads()

    shard_path = arguments.shard_receipt.resolve()
    cache_directory = arguments.cache_directory.resolve()
    output_path = arguments.output.resolve()
    if (
        not shard_path.is_file()
        or not cache_directory.is_dir()
        or output_path == shard_path
        or output_path.is_relative_to(cache_directory)
    ):
        parser.error("receipt, cache, and output paths must be valid and distinct")
    shard = json.loads(shard_path.read_text())
    pair_ids = list(arguments.pair)
    if arguments.pair_file is not None:
        pair_payload = json.loads(arguments.pair_file.resolve().read_text())
        if not isinstance(pair_payload, dict):
            parser.error("pair file must contain a JSON object")
        keys = (
            ("geometry_pairs", "sampling_pairs")
            if arguments.pair_kind == "all"
            else (f"{arguments.pair_kind}_pairs",)
        )
        for key in keys:
            values = pair_payload.get(key)
            if not isinstance(values, list) or not all(
                isinstance(value, str) for value in values
            ):
                parser.error(f"pair file is missing a string list named {key}")
            pair_ids.extend(values)
    pair_ids = list(dict.fromkeys(pair_ids))
    if (
        not pair_ids
        or arguments.shard_count < 1
        or not 0 <= arguments.shard_index < arguments.shard_count
    ):
        parser.error("at least one pair and a valid shard partition are required")
    selected_pair_ids = [
        pair_id
        for index, pair_id in enumerate(pair_ids)
        if index % arguments.shard_count == arguments.shard_index
    ]
    if not selected_pair_ids:
        parser.error("the requested shard contains no pairs")
    assets = ScapeAssetStore(
        _preparation_receipts(shard), cache_directory, capacity=2
    )
    records = []
    for index, pair_id in enumerate(selected_pair_ids, start=1):
        row = _audit_pair(
            pair_id,
            assets,
            score_variants=arguments.score_variants,
            area_score_only=arguments.area_score_only,
            production_score_set=arguments.production_score_set,
        )
        records.append(row)
        print(
            f"[pair {index}/{len(selected_pair_ids)}] {pair_id}: "
            f"selected={row['production_selected_candidate_index']}, "
            f"oracle={row['oracle_minimum_median_candidate_index']}",
            flush=True,
        )
    payload = {
        "analysis": "registered-SCAPE four-sign-branch labeled residual audit",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_status": (
            "post-exposure diagnostic; not an independent holdout and not an "
            "inference-time selection rule"
        ),
        "registration_options": REGISTRATION_OPTIONS,
        "partition": {
            "global_pair_count": len(pair_ids),
            "shard_count": arguments.shard_count,
            "shard_index": arguments.shard_index,
            "selected_pair_count": len(selected_pair_ids),
            "selected_pair_ids": selected_pair_ids,
        },
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "threads": THREAD_ENVIRONMENT,
        },
        "records": records,
        "asset_store": assets.receipt(),
    }
    _write_json(output_path, payload)
    print(
        json.dumps(
            [
                {
                    "pair_id": row["pair_id"],
                    "selected": row["production_selected_candidate_index"],
                    "oracle": row["oracle_minimum_median_candidate_index"],
                    "selected_median": row["production_selected_metric"]["median"],
                    "oracle_median": row["oracle_metric"]["median"],
                }
                for row in records
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
