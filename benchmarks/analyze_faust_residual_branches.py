#!/usr/bin/env python3
"""Audit all legal refined rotations for residual FAUST failures.

This is deliberately a post-inference diagnostic.  FAUST's shared template
indices are used only to score rotations after they have been constructed
from label-free spherical positions and conformal-scale descriptors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable
import zipfile

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from benchmarks.analyze_faust_failures import (
    CATASTROPHIC_THRESHOLD,
    REYA,
    _validate_complete,
)
from benchmarks.benchmark_faust_registrations import FaustAssetStore, _metric
from reya.inertia import register_weighted_sphere
from reya.parameterization import ParameterizationResult
from reya.registration import (
    _bidirectional_correspondence_diagnostics,
    _cycle_coverage,
    _descriptor_consistent_rotation,
    _feature_correspondences,
    _standardized_features,
    _symmetric_descriptor_rotation as _production_symmetric_descriptor_rotation,
)


def _sparse_landmark_indices(
    points: np.ndarray,
    features: np.ndarray,
    count: int,
    *,
    spacing_feature_weight: float = 0.25,
) -> np.ndarray:
    """Choose a rotation-equivariant joint sphere/descriptor FPS coreset.

    The seed is the most descriptor-salient vertex and every later landmark
    maximizes distance to the selected set.  The construction uses neither
    correspondence labels nor a coordinate axis, so rotating the sphere does
    not change the selected coreset.  Stable index tie-breaking is diagnostic;
    the subsequent assignment treats the landmarks as an unordered set.
    """
    observed = np.asarray(points, dtype=float)
    values = np.asarray(features, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if (
        observed.ndim != 2
        or observed.shape[1] != 3
        or values.shape[0] != len(observed)
        or count < 1
        or count > len(observed)
        or spacing_feature_weight < 0.0
        or not np.all(np.isfinite(observed))
        or not np.all(np.isfinite(values))
    ):
        raise ValueError("invalid sparse landmark input")
    scale = np.std(values, axis=0)
    scale[scale < 1e-12] = 1.0
    standardized = (values - np.median(values, axis=0)) / scale
    salience = np.linalg.norm(standardized, axis=1)
    selected = np.empty(count, dtype=np.int64)
    selected[0] = int(np.argmax(salience))
    minimum_distance = np.full(len(observed), np.inf)
    for offset in range(count):
        landmark = selected[offset]
        spatial = np.sum((observed - observed[landmark]) ** 2, axis=1)
        descriptor = np.sum(
            (standardized - standardized[landmark]) ** 2, axis=1
        )
        minimum_distance = np.minimum(
            minimum_distance,
            spatial + spacing_feature_weight**2 * descriptor,
        )
        minimum_distance[selected[: offset + 1]] = -np.inf
        if offset + 1 < count:
            selected[offset + 1] = int(np.argmax(minimum_distance))
    return selected


def _sparse_assignment_score(
    source_points: np.ndarray,
    target_points: np.ndarray,
    source_features: np.ndarray,
    target_features: np.ndarray,
    rotation: np.ndarray,
    source_landmarks: np.ndarray,
    target_landmarks: np.ndarray,
    feature_weight: float,
) -> float:
    """Return a one-to-one sparse sign score for an already-refined rotation."""
    if feature_weight < 0.0:
        raise ValueError("sparse assignment feature weight must be non-negative")
    source_values, target_values = _standardized_features(
        source_features, target_features, len(source_points), len(target_points)
    )
    aligned = source_points[source_landmarks] @ rotation.T
    target = target_points[target_landmarks]
    spatial = np.sum((aligned[:, None] - target[None, :]) ** 2, axis=2)
    descriptor = np.sum(
        (
            source_values[source_landmarks, None, :]
            - target_values[None, target_landmarks, :]
        )
        ** 2,
        axis=2,
    )
    cost = spatial + feature_weight**2 * descriptor
    source_match, target_match = linear_sum_assignment(cost)
    return float(np.mean(cost[source_match, target_match]))


def _sparse_cycle_score(
    source_points: np.ndarray,
    target_points: np.ndarray,
    source_features: np.ndarray,
    target_features: np.ndarray,
    rotation: np.ndarray,
    source_landmarks: np.ndarray,
    target_landmarks: np.ndarray,
    feature_weight: float,
) -> tuple[float, float, float, float]:
    """Measure round-trip coverage after equivariant coreset sparsification."""
    if feature_weight < 0.0:
        raise ValueError("sparse cycle feature weight must be non-negative")
    source_values, target_values = _standardized_features(
        source_features, target_features, len(source_points), len(target_points)
    )
    aligned = source_points[source_landmarks] @ rotation.T
    target = target_points[target_landmarks]
    if feature_weight == 0.0:
        source_query = aligned
        target_query = target
    else:
        source_query = np.hstack(
            (aligned, feature_weight * source_values[source_landmarks])
        )
        target_query = np.hstack(
            (target, feature_weight * target_values[target_landmarks])
        )
    forward = cKDTree(target_query).query(source_query)[1].astype(np.int64)
    reverse = cKDTree(source_query).query(target_query)[1].astype(np.int64)
    return _cycle_coverage(forward, reverse)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _candidate_rotations(
    source: ParameterizationResult,
    target: ParameterizationResult,
    feature_weight: float,
) -> np.ndarray:
    """Recover the deterministic four E-Init rotations without NN scoring."""
    alignment = register_weighted_sphere(
        source.charge_points,
        target.charge_points,
        source.charge_weights,
        target.charge_weights,
        source_features=source.charge_features[:, None],
        target_features=target.charge_features[:, None],
        feature_weight=feature_weight,
        score_mode="moments",
    )
    rotations = np.asarray(alignment.candidate_rotations, dtype=float)
    if rotations.shape != (4, 3, 3):
        raise RuntimeError("weighted E-Init omitted its four SO(3) candidates")
    return rotations


def _directional_refinements(
    source: ParameterizationResult,
    target: ParameterizationResult,
    rotations: np.ndarray,
    feature_weight: float,
    fraction: float,
) -> list[np.ndarray]:
    output = []
    for rotation in rotations:
        refined, diagnostic = _descriptor_consistent_rotation(
            source.sphere_vertices,
            target.sphere_vertices,
            rotation,
            source.vertex_log_scale[:, None],
            target.vertex_log_scale[:, None],
            feature_weight,
            fraction,
        )
        if diagnostic is None:
            raise RuntimeError("descriptor refinement omitted diagnostics")
        output.append(refined)
    return output


def _symmetric_descriptor_rotation(
    source: np.ndarray,
    target: np.ndarray,
    rotation: np.ndarray,
    source_features: np.ndarray,
    target_features: np.ndarray,
    feature_weight: float,
    fraction: float,
) -> np.ndarray:
    """Audit wrapper around the production symmetric refinement primitive."""
    return _production_symmetric_descriptor_rotation(
        source,
        target,
        rotation,
        source_features,
        target_features,
        feature_weight,
        fraction,
    )[0]


def _proper_rotation_mean(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the equal-weight chordal mean of two nearby SO(3) matrices."""
    left, singular_values, right_transpose = np.linalg.svd(first + second)
    if singular_values[-1] <= 64.0 * np.finfo(float).eps * singular_values[0]:
        raise ValueError("directional rotation mean is rank deficient")
    mean = left @ right_transpose
    if np.linalg.det(mean) < 0.0:
        left[:, -1] *= -1.0
        mean = left @ right_transpose
    if not np.allclose(mean.T @ mean, np.eye(3), atol=1e-8) or np.linalg.det(
        mean
    ) < 1.0 - 1e-8:
        raise RuntimeError("directional rotation mean returned invalid SO(3)")
    return mean


def _match_reverse_candidates(
    forward_base: np.ndarray,
    reverse_base_inverted: np.ndarray,
    reverse_refined_inverted: list[np.ndarray],
) -> list[np.ndarray]:
    """Match inverse reverse candidates to the same inertia-sign branches."""
    distances = np.linalg.norm(
        forward_base[:, None] - reverse_base_inverted[None, :], axis=(2, 3)
    )
    forward_indices, reverse_indices = linear_sum_assignment(distances)
    if not np.array_equal(forward_indices, np.arange(4)):
        raise RuntimeError("candidate assignment omitted a forward sign branch")
    if np.max(distances[forward_indices, reverse_indices]) > 1e-8:
        raise RuntimeError("forward/reverse inertia candidates do not match")
    return [reverse_refined_inverted[index] for index in reverse_indices]


def _evaluate(
    source: ParameterizationResult,
    target: ParameterizationResult,
    target_vertices: np.ndarray,
    target_faces: np.ndarray,
    rotations: list[np.ndarray],
    feature_weight: float,
    mapping_feature_weights: tuple[float, ...],
    sparse_landmark_counts: tuple[int, ...],
    sparse_feature_weights: tuple[float, ...],
) -> dict[str, Any]:
    def weight_key(value: float) -> str:
        return f"{value:.12g}"

    maximum_landmarks = max(sparse_landmark_counts)
    source_landmarks = _sparse_landmark_indices(
        source.sphere_vertices,
        source.vertex_log_scale[:, None],
        maximum_landmarks,
    )
    target_landmarks = _sparse_landmark_indices(
        target.sphere_vertices,
        target.vertex_log_scale[:, None],
        maximum_landmarks,
    )
    candidates = []
    for index, rotation in enumerate(rotations):
        mapping_results = {}
        geometric = None
        for mapping_weight in mapping_feature_weights:
            selected, angular, observed_geometric = _feature_correspondences(
                source.sphere_vertices,
                target.sphere_vertices,
                rotation,
                source.vertex_log_scale[:, None],
                target.vertex_log_scale[:, None],
                mapping_weight,
            )
            if geometric is None:
                geometric = observed_geometric
            elif not np.array_equal(geometric, observed_geometric):
                raise RuntimeError("geometric map changed across feature weights")
            mapping_results[weight_key(mapping_weight)] = {
                "mean_angular_error": float(np.mean(angular)),
                "median_angular_error": float(np.median(angular)),
                "metrics": _metric(target_vertices, target_faces, selected),
            }
        assert geometric is not None
        configured = mapping_results[weight_key(feature_weight)]
        _, _, cycle = _bidirectional_correspondence_diagnostics(
            source.sphere_vertices,
            target.sphere_vertices,
            rotation,
        )
        candidates.append(
            {
                "candidate_index": index,
                "mean_angular_error": configured["mean_angular_error"],
                "median_angular_error": configured["median_angular_error"],
                "forward_unique_fraction": cycle[0],
                "reverse_unique_fraction": cycle[1],
                "mutual_fraction": cycle[2],
                "cycle_score": cycle[3],
                "reya_density_vertex": configured["metrics"],
                "sphere_nearest_vertex_ablation": _metric(
                    target_vertices, target_faces, geometric
                ),
                "mapping_weight_results": mapping_results,
                "sparse_assignment_scores": {
                    f"{count}:w{weight:.12g}": _sparse_assignment_score(
                        source.sphere_vertices,
                        target.sphere_vertices,
                        source.vertex_log_scale[:, None],
                        target.vertex_log_scale[:, None],
                        rotation,
                        source_landmarks[:count],
                        target_landmarks[:count],
                        weight,
                    )
                    for count in sparse_landmark_counts
                    for weight in sparse_feature_weights
                },
                "sparse_cycle_scores": {
                    f"{count}:w{weight:.12g}": _sparse_cycle_score(
                        source.sphere_vertices,
                        target.sphere_vertices,
                        source.vertex_log_scale[:, None],
                        target.vertex_log_scale[:, None],
                        rotation,
                        source_landmarks[:count],
                        target_landmarks[:count],
                        weight,
                    )[3]
                    for count in sparse_landmark_counts
                    for weight in sparse_feature_weights
                },
            }
        )
    cycles = np.asarray([row["cycle_score"] for row in candidates])
    angular = np.asarray([row["median_angular_error"] for row in candidates])
    medians = np.asarray(
        [row["reya_density_vertex"]["median"] for row in candidates]
    )
    cycle_selected = int(np.lexsort((angular, -cycles))[0])
    angular_selected = int(np.argmin(angular))
    oracle_selected = int(np.argmin(medians))
    weight_sensitivity = {}
    for mapping_weight in mapping_feature_weights:
        key = weight_key(mapping_weight)
        weight_medians = np.asarray(
            [row["mapping_weight_results"][key]["metrics"]["median"] for row in candidates]
        )
        weight_sensitivity[key] = {
            "cycle_selected_median": float(weight_medians[cycle_selected]),
            "branch_oracle_median": float(np.min(weight_medians)),
            "branch_oracle_index": int(np.argmin(weight_medians)),
            "all_four_catastrophic": bool(
                np.all(weight_medians >= CATASTROPHIC_THRESHOLD)
            ),
        }
    sparse_assignment_sensitivity = {}
    for key in candidates[0]["sparse_assignment_scores"]:
        scores = np.asarray(
            [candidate["sparse_assignment_scores"][key] for candidate in candidates]
        )
        order = np.argsort(scores, kind="stable")
        selected = int(order[0])
        sparse_assignment_sensitivity[key] = {
            "selected_index": selected,
            "selected_median": float(medians[selected]),
            "scores": scores.tolist(),
            "absolute_margin": float(scores[order[1]] - scores[order[0]]),
            "relative_margin": float(
                (scores[order[1]] - scores[order[0]])
                / max(abs(scores[order[0]]), np.finfo(float).tiny)
            ),
        }
    sparse_cycle_sensitivity = {}
    for key in candidates[0]["sparse_cycle_scores"]:
        scores = np.asarray(
            [candidate["sparse_cycle_scores"][key] for candidate in candidates]
        )
        order = np.argsort(-scores, kind="stable")
        selected = int(order[0])
        sparse_cycle_sensitivity[key] = {
            "selected_index": selected,
            "selected_median": float(medians[selected]),
            "scores": scores.tolist(),
            "absolute_margin": float(scores[order[0]] - scores[order[1]]),
            "relative_margin": float(
                (scores[order[0]] - scores[order[1]])
                / max(abs(scores[order[0]]), np.finfo(float).tiny)
            ),
        }
    return {
        "candidates": candidates,
        "cycle_selected_index": cycle_selected,
        "angular_selected_index": angular_selected,
        "oracle_selected_index": oracle_selected,
        "cycle_selected_median": float(medians[cycle_selected]),
        "angular_selected_median": float(medians[angular_selected]),
        "oracle_median": float(medians[oracle_selected]),
        "all_four_catastrophic": bool(
            np.all(medians >= CATASTROPHIC_THRESHOLD)
        ),
        "mapping_weight_sensitivity": weight_sensitivity,
        "sparse_assignment_sensitivity": sparse_assignment_sensitivity,
        "sparse_cycle_sensitivity": sparse_cycle_sensitivity,
    }


def _strategy_summary(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    def summary(
        selector: str, selected_rows: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        population = rows if selected_rows is None else selected_rows
        medians = np.asarray(
            [row[name][selector] for row in population], dtype=float
        )
        return {
            "pair_count": len(population),
            "mean_pair_median": float(np.mean(medians)),
            "median_pair_median": float(np.median(medians)),
            "catastrophic_count": int(
                np.count_nonzero(medians >= CATASTROPHIC_THRESHOLD)
            ),
        }

    weight_keys = list(rows[0][name]["mapping_weight_sensitivity"])
    result = {
        "cycle_selected": summary("cycle_selected_median"),
        "angular_selected": summary("angular_selected_median"),
        "branch_oracle": summary("oracle_median"),
        "all_four_catastrophic_count": sum(
            row[name]["all_four_catastrophic"] for row in rows
        ),
        "mapping_weight_sensitivity": {
            key: {
                selector: {
                    "pair_count": len(rows),
                    "mean_pair_median": float(np.mean(values)),
                    "median_pair_median": float(np.median(values)),
                    "catastrophic_count": int(
                        np.count_nonzero(
                            np.asarray(values) >= CATASTROPHIC_THRESHOLD
                        )
                    ),
                }
                for selector, values in (
                    (
                        "cycle_selected",
                        [
                            row[name]["mapping_weight_sensitivity"][key][
                                "cycle_selected_median"
                            ]
                            for row in rows
                        ],
                    ),
                    (
                        "branch_oracle",
                        [
                            row[name]["mapping_weight_sensitivity"][key][
                                "branch_oracle_median"
                            ]
                            for row in rows
                        ],
                    ),
                )
            }
            for key in weight_keys
        },
        "sparse_assignment_sensitivity": {
            key: {
                "pair_count": len(rows),
                "mean_pair_median": float(np.mean(values)),
                "median_pair_median": float(np.median(values)),
                "catastrophic_count": int(
                    np.count_nonzero(
                        np.asarray(values) >= CATASTROPHIC_THRESHOLD
                    )
                ),
                "selected_is_oracle_count": sum(
                    row[name]["sparse_assignment_sensitivity"][key][
                        "selected_index"
                    ]
                    == row[name]["oracle_selected_index"]
                    for row in rows
                ),
                "median_relative_margin": float(
                    np.median(
                        [
                            row[name]["sparse_assignment_sensitivity"][key][
                                "relative_margin"
                            ]
                            for row in rows
                        ]
                    )
                ),
            }
            for key in rows[0][name]["sparse_assignment_sensitivity"]
            for values in (
                [
                    row[name]["sparse_assignment_sensitivity"][key][
                        "selected_median"
                    ]
                    for row in rows
                ],
            )
        },
        "sparse_cycle_sensitivity": {
            key: {
                "pair_count": len(rows),
                "mean_pair_median": float(np.mean(values)),
                "median_pair_median": float(np.median(values)),
                "catastrophic_count": int(
                    np.count_nonzero(
                        np.asarray(values) >= CATASTROPHIC_THRESHOLD
                    )
                ),
                "selected_is_oracle_count": sum(
                    row[name]["sparse_cycle_sensitivity"][key]["selected_index"]
                    == row[name]["oracle_selected_index"]
                    for row in rows
                ),
                "median_relative_margin": float(
                    np.median(
                        [
                            row[name]["sparse_cycle_sensitivity"][key][
                                "relative_margin"
                            ]
                            for row in rows
                        ]
                    )
                ),
            }
            for key in rows[0][name]["sparse_cycle_sensitivity"]
            for values in (
                [
                    row[name]["sparse_cycle_sensitivity"][key][
                        "selected_median"
                    ]
                    for row in rows
                ],
            )
        },
    }
    for label, selector in (
        ("stored_charge_selected", "stored_charge_selected_median"),
        ("initial_branch", "initial_branch_median"),
    ):
        available = [row for row in rows if selector in row[name]]
        if available:
            result[label] = {
                **summary(selector, available),
                "missing_pair_count": len(rows) - len(available),
            }
    return result


def _posthoc_collision_recovery_summary(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    current = np.asarray([row["aggregate_median"] for row in rows], dtype=float)
    selected = []
    selection_counts: dict[str, int] = {}
    for row in rows:
        forward = row["forward_directional"]
        reverse = row["reverse_directional_inverted"]
        if forward["cycle_selected_index"] != reverse["cycle_selected_index"]:
            strategy = "reverse_directional_inverted"
        else:
            strategy = "symmetric_bidirectional"
        selection_counts[strategy] = selection_counts.get(strategy, 0) + 1
        selected.append(row[strategy]["cycle_selected_median"])
    recovered = np.asarray(selected, dtype=float)
    old_bad = current >= CATASTROPHIC_THRESHOLD
    new_bad = recovered >= CATASTROPHIC_THRESHOLD
    return {
        "status": (
            "post-hoc label-free rule formed after inspecting the 31 residual "
            "FAUST failures; false-positive and external validation are required"
        ),
        "rule": (
            "use inverse-reverse cycle selection when forward/reverse cycle "
            "branches disagree; otherwise use symmetric-Procrustes cycle selection"
        ),
        "pair_count": len(rows),
        "selection_counts": dict(sorted(selection_counts.items())),
        "mean_pair_median": float(np.mean(recovered)),
        "median_pair_median": float(np.median(recovered)),
        "catastrophic_count": int(np.count_nonzero(new_bad)),
        "resolved_catastrophic_count": int(np.count_nonzero(old_bad & ~new_bad)),
        "new_catastrophic_count": int(np.count_nonzero(~old_bad & new_bad)),
        "pairs_with_lower_median": int(np.count_nonzero(recovered < current - 1e-15)),
        "pairs_with_higher_median": int(np.count_nonzero(recovered > current + 1e-15)),
    }


def analyze(
    aggregate: dict[str, Any],
    *,
    aggregate_path: Path,
    archive_path: Path,
    cache_directory: Path,
    threshold: float | None,
    maximum_unique_target_fraction: float | None,
    pair_ids: frozenset[str] | None,
    mapping_feature_weights: tuple[float, ...],
    sparse_landmark_counts: tuple[int, ...],
    sparse_feature_weights: tuple[float, ...],
) -> dict[str, Any]:
    records = _validate_complete(aggregate, "aggregate")
    if sum(
        option is not None
        for option in (threshold, maximum_unique_target_fraction, pair_ids)
    ) != 1:
        raise ValueError(
            "select failures, a maximum unique-target fraction, or pair IDs"
        )
    if threshold is not None:
        selected_records = [
            record
            for record in records
            if float(record["methods"][REYA]["median"]) >= threshold
        ]
        input_selection = f"pair median normalized error >= {threshold}"
    elif maximum_unique_target_fraction is not None:
        assert maximum_unique_target_fraction is not None
        selected_records = [
            record
            for record in records
            if float(record["methods"][REYA]["unique_target_fraction"])
            <= maximum_unique_target_fraction
        ]
        input_selection = (
            "final unique-target fraction <= "
            f"{maximum_unique_target_fraction}"
        )
    else:
        assert pair_ids is not None
        known = {record["pair_id"] for record in records}
        missing = sorted(pair_ids - known)
        if missing:
            raise ValueError(f"pair selection contains unknown IDs: {missing[:5]}")
        selected_records = [
            record for record in records if record["pair_id"] in pair_ids
        ]
        input_selection = f"explicit label-free pair manifest ({len(pair_ids)} pairs)"
    if not selected_records:
        raise ValueError("aggregate has no pairs under the requested selection")
    parameterizations = aggregate.get("parameterizations")
    if not isinstance(parameterizations, list) or len(parameterizations) != 100:
        raise ValueError("aggregate omitted its 100 parameterization receipts")
    mesh_receipts = {
        row["cache"]["mesh_id"]: row["mesh"] for row in parameterizations
    }
    cache_receipts = {
        row["cache"]["mesh_id"]: row["cache"] for row in parameterizations
    }
    options = aggregate["run_contract"]["registration_options"]
    descriptor_weight = float(options["correspondence_feature_weight"])
    fraction = float(options["rotation_refinement_fraction"])
    if descriptor_weight not in mapping_feature_weights:
        raise ValueError(
            "mapping feature weights must include the aggregate's configured weight"
        )

    output_rows = []
    with zipfile.ZipFile(archive_path) as archive:
        assets = FaustAssetStore(
            archive,
            mesh_receipts,
            cache_receipts,
            cache_directory,
            capacity=2,
        )
        for index, record in enumerate(selected_records, start=1):
            started = time.perf_counter()
            source_id = record["source"]
            target_id = record["target"]
            _, _, _, source = assets.load(source_id)
            target_vertices, target_faces, _, target = assets.load(target_id)

            forward_base = _candidate_rotations(
                source, target, float(options["feature_weight"])
            )
            forward = _directional_refinements(
                source, target, forward_base, descriptor_weight, fraction
            )
            reverse_base = _candidate_rotations(
                target, source, float(options["feature_weight"])
            )
            reverse_unmatched = [
                rotation.T
                for rotation in _directional_refinements(
                    target, source, reverse_base, descriptor_weight, fraction
                )
            ]
            reverse = _match_reverse_candidates(
                forward_base,
                np.transpose(reverse_base, (0, 2, 1)),
                reverse_unmatched,
            )
            directional_mean = [
                _proper_rotation_mean(forward_rotation, reverse_rotation)
                for forward_rotation, reverse_rotation in zip(
                    forward, reverse, strict=True
                )
            ]
            symmetric = [
                _symmetric_descriptor_rotation(
                    source.sphere_vertices,
                    target.sphere_vertices,
                    rotation,
                    source.vertex_log_scale[:, None],
                    target.vertex_log_scale[:, None],
                    descriptor_weight,
                    fraction,
                )
                for rotation in forward_base
            ]
            forward_evaluation = _evaluate(
                source,
                target,
                target_vertices,
                target_faces,
                forward,
                descriptor_weight,
                mapping_feature_weights,
                sparse_landmark_counts,
                sparse_feature_weights,
            )
            refinement = record["diagnostics"]["rotation_refinement"]
            initial_branch = int(refinement["initial_candidate_index"])
            candidate_medians = [
                candidate["reya_density_vertex"]["median"]
                for candidate in forward_evaluation["candidates"]
            ]
            forward_evaluation.update(
                {
                    "initial_branch_index": initial_branch,
                    "initial_branch_median": float(candidate_medians[initial_branch]),
                }
            )
            stored_charge_scores = refinement.get("candidate_scores")
            if stored_charge_scores is not None:
                stored_charge_scores = np.asarray(stored_charge_scores, dtype=float)
                if stored_charge_scores.shape != (4,) or not np.all(
                    np.isfinite(stored_charge_scores)
                ):
                    raise ValueError(
                        f"{record['pair_id']} has malformed stored charge scores"
                    )
                stored_charge_selected = int(np.argmin(stored_charge_scores))
                forward_evaluation.update(
                    {
                        "stored_charge_scores": stored_charge_scores.tolist(),
                        "stored_charge_selected_index": stored_charge_selected,
                        "stored_charge_selected_median": float(
                            candidate_medians[stored_charge_selected]
                        ),
                    }
                )
            row = {
                "pair_id": record["pair_id"],
                "aggregate_median": float(record["methods"][REYA]["median"]),
                "aggregate_selected_candidate_index": int(
                    record["diagnostics"]["rotation_refinement"][
                        "selected_candidate_index"
                    ]
                ),
                "forward_directional": forward_evaluation,
                "reverse_directional_inverted": _evaluate(
                    source,
                    target,
                    target_vertices,
                    target_faces,
                    reverse,
                    descriptor_weight,
                    mapping_feature_weights,
                    sparse_landmark_counts,
                    sparse_feature_weights,
                ),
                "directional_rotation_mean": _evaluate(
                    source,
                    target,
                    target_vertices,
                    target_faces,
                    directional_mean,
                    descriptor_weight,
                    mapping_feature_weights,
                    sparse_landmark_counts,
                    sparse_feature_weights,
                ),
                "symmetric_bidirectional": _evaluate(
                    source,
                    target,
                    target_vertices,
                    target_faces,
                    symmetric,
                    descriptor_weight,
                    mapping_feature_weights,
                    sparse_landmark_counts,
                    sparse_feature_weights,
                ),
                "elapsed_seconds": time.perf_counter() - started,
            }
            selected = row["aggregate_selected_candidate_index"]
            observed = row["forward_directional"]["candidates"][selected][
                "reya_density_vertex"
            ]["median"]
            if not math.isclose(
                observed, row["aggregate_median"], rel_tol=0.0, abs_tol=1e-12
            ):
                raise ValueError(
                    f"{record['pair_id']} forward branch did not reproduce aggregate: "
                    f"{observed} != {row['aggregate_median']}"
                )
            output_rows.append(row)
            print(
                f"[{index}/{len(selected_records)}] {record['pair_id']}: "
                f"current={row['aggregate_median']:.6f}, "
                f"forward-oracle={row['forward_directional']['oracle_median']:.6f}, "
                f"mean-cycle={row['directional_rotation_mean']['cycle_selected_median']:.6f}",
                flush=True,
            )

    result = {
        "schema_version": 1,
        "benchmark": "FAUST residual all-branch and directionality audit",
        "status": "post-inference diagnostic; ground truth is never a selector input",
        "definition": {
            "input_selection": input_selection,
            "input_failure_threshold": threshold,
            "input_maximum_unique_target_fraction": (
                maximum_unique_target_fraction
            ),
            "input_explicit_pair_count": (
                len(pair_ids) if pair_ids is not None else None
            ),
            "catastrophic_pair_threshold": CATASTROPHIC_THRESHOLD,
            "mapping_feature_weights": list(mapping_feature_weights),
            "sparse_landmark_counts": list(sparse_landmark_counts),
            "sparse_feature_weights": list(sparse_feature_weights),
            "sparse_assignment": (
                "rotation-equivariant descriptor-seeded joint sphere/feature "
                "farthest-point coresets with one-to-one linear assignment"
            ),
            "sparse_cycle": (
                "bidirectional nearest-neighbor cycle coverage on the same "
                "rotation-equivariant farthest-point coresets"
            ),
            "forward_directional": "current source-to-target trimmed Procrustes update",
            "reverse_directional_inverted": "target-to-source update inverted after inference",
            "directional_rotation_mean": (
                "equal-weight SO(3) chordal mean of matched forward and "
                "inverse-reverse directional updates"
            ),
            "symmetric_bidirectional": "experimental equal-weight forward/reverse trimmed Procrustes update",
            "stored_charge_selection": (
                "argmin of the aggregate's label-free continuous-charge scores "
                "for the four forward-directional refinements"
            ),
        },
        "integrity": {
            "aggregate_file": aggregate_path.name,
            "aggregate_sha256": _sha256(aggregate_path),
            "aggregate_run_key": aggregate.get("run_key"),
            "archive_file": archive_path.name,
            "archive_sha256": _sha256(archive_path),
            "analyzer_code_sha256": _sha256(Path(__file__).resolve()),
        },
        "input_pair_count": len(selected_records),
        "input_catastrophic_count": sum(
            row["aggregate_median"] >= CATASTROPHIC_THRESHOLD
            for row in output_rows
        ),
        "strategy_summaries": {
            name: _strategy_summary(output_rows, name)
            for name in (
                "forward_directional",
                "reverse_directional_inverted",
                "directional_rotation_mean",
                "symmetric_bidirectional",
            )
        },
        "posthoc_collision_recovery": _posthoc_collision_recovery_summary(
            output_rows
        ),
        "rows": output_rows,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--cache-directory", required=True, type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--failure-threshold", type=float)
    selection.add_argument("--maximum-unique-target-fraction", type=float)
    selection.add_argument("--pair-file", type=Path)
    parser.add_argument(
        "--mapping-feature-weights",
        nargs="+",
        type=float,
        default=(0.0, 0.25, 0.5, 0.75, 1.0),
    )
    parser.add_argument(
        "--sparse-landmark-counts",
        nargs="+",
        type=int,
        default=(16, 32, 64, 128),
    )
    parser.add_argument(
        "--sparse-feature-weights",
        nargs="+",
        type=float,
        default=(0.0, 0.25, 0.5, 1.0),
    )
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    failure_threshold = (
        CATASTROPHIC_THRESHOLD
        if arguments.failure_threshold is None
        and arguments.maximum_unique_target_fraction is None
        and arguments.pair_file is None
        else arguments.failure_threshold
    )
    if (
        failure_threshold is not None
        and failure_threshold < CATASTROPHIC_THRESHOLD
    ):
        parser.error(
            f"--failure-threshold must be at least {CATASTROPHIC_THRESHOLD}"
        )
    if (
        arguments.maximum_unique_target_fraction is not None
        and not 0.0 <= arguments.maximum_unique_target_fraction <= 1.0
    ):
        parser.error("--maximum-unique-target-fraction must be in [0, 1]")
    mapping_feature_weights = tuple(dict.fromkeys(arguments.mapping_feature_weights))
    if not mapping_feature_weights or any(
        not math.isfinite(value) or value < 0.0 for value in mapping_feature_weights
    ):
        parser.error("--mapping-feature-weights must be finite and non-negative")
    sparse_landmark_counts = tuple(dict.fromkeys(arguments.sparse_landmark_counts))
    if not sparse_landmark_counts or any(
        count < 3 for count in sparse_landmark_counts
    ):
        parser.error("--sparse-landmark-counts must be integers of at least three")
    sparse_feature_weights = tuple(
        dict.fromkeys(arguments.sparse_feature_weights)
    )
    pair_ids = None
    if arguments.pair_file is not None:
        try:
            raw_pair_ids = json.loads(arguments.pair_file.read_text())
        except (OSError, json.JSONDecodeError) as error:
            parser.error(f"cannot read pair file: {error}")
        if (
            not isinstance(raw_pair_ids, list)
            or not raw_pair_ids
            or not all(isinstance(pair_id, str) and pair_id for pair_id in raw_pair_ids)
            or len(set(raw_pair_ids)) != len(raw_pair_ids)
        ):
            parser.error("--pair-file must contain a non-empty JSON list of unique IDs")
        pair_ids = frozenset(raw_pair_ids)
    if not sparse_feature_weights or any(
        not math.isfinite(value) or value < 0.0
        for value in sparse_feature_weights
    ):
        parser.error("--sparse-feature-weights must be finite and non-negative")
    try:
        payload = analyze(
            json.loads(arguments.aggregate.read_text()),
            aggregate_path=arguments.aggregate.resolve(),
            archive_path=arguments.archive.resolve(),
            cache_directory=arguments.cache_directory.resolve(),
            threshold=failure_threshold,
            maximum_unique_target_fraction=(
                arguments.maximum_unique_target_fraction
            ),
            pair_ids=pair_ids,
            mapping_feature_weights=mapping_feature_weights,
            sparse_landmark_counts=sparse_landmark_counts,
            sparse_feature_weights=sparse_feature_weights,
        )
    except (KeyError, OSError, TypeError, ValueError, zipfile.BadZipFile, json.JSONDecodeError) as error:
        parser.error(str(error))
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(json.dumps(payload["strategy_summaries"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
