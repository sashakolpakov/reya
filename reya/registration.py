"""Spherical gauge alignment and non-rigid surface correspondence."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from ._validation import as_faces, as_points, triangle_areas
from .inertia import InertiaAlignment, register_weighted_sphere
from .mobius import apply_mobius_sequence, mobius_center
from .parameterization import ParameterizationResult, spherical_parameterize
from .transfer import SurfaceTransfer, locate_spherical_points


@dataclass(frozen=True)
class RegistrationResult:
    """Registration outputs with explicit discrete and continuous maps.

    ``src_to_dst`` is the density-aware target-vertex correspondence.
    ``geometric_src_to_dst`` is its sphere-only nearest-neighbour ablation.
    ``surface_transfer`` is the smooth, piecewise-barycentric target-surface
    map and is therefore deliberately independent of the discrete density
    tie-breaker.

    An opt-in low-coverage retry is available only for shared sampling. It
    combines independently trimmed forward and reverse Procrustes evidence for
    all four signs and selects by dense nearest-neighbour two-cycle coverage.
    Mesh entry points verify canonical unoriented connectivity; the general
    default keeps the retry disabled.

    By default, positive three-point triangle quadrature determines hyperbolic
    centering and the charge measure used by symmetric nearest-charge scoring.
    The selected inertia sign receives one descriptor-consistent vertex
    Procrustes update. A tight initial score margin activates continuous-charge
    re-scoring of all four signs. A wider audit band permits branch recovery
    only after a conservative robust-angular improvement. No ground-truth
    correspondence labels drive alignment.
    """

    rotation: np.ndarray
    src_to_dst: np.ndarray
    angular_distances: np.ndarray
    source_sphere: np.ndarray
    target_sphere: np.ndarray
    source_parameterization: ParameterizationResult | None = None
    target_parameterization: ParameterizationResult | None = None
    alignment: InertiaAlignment | None = None
    surface_transfer: SurfaceTransfer | None = None
    geometric_src_to_dst: np.ndarray | None = None
    rotation_refinement: RotationRefinement | None = None

    source_features: np.ndarray | None = None
    target_features: np.ndarray | None = None
    correspondence_feature_weight: float = 1.0

    def soft_correspondence(self, k: int = 8) -> csr_matrix:
        """Return row-normalized inverse-square weights on up to k targets.

        Uses the final rotation and hard match metric. Exact matches share
        all mass among coincident neighbors. Multiply by target vertex data
        to interpolate it onto source vertices.
        """
        shape = (len(self.source_sphere), len(self.target_sphere))
        k = _neighbor_count(k, shape[1])
        if k == 1:
            return csr_matrix(
                (np.ones(shape[0]), self.src_to_dst, np.arange(shape[0] + 1)),
                shape=shape,
            )
        source, target = _query_coordinates(
            self.source_sphere, self.target_sphere, self.rotation,
            self.source_features, self.target_features,
            self.correspondence_feature_weight,
        )
        return _soft_neighbors(source, target, k)

    @property
    def mean_angular_error(self) -> float:
        return float(np.mean(self.angular_distances))


@dataclass(frozen=True)
class RotationRefinement:
    """Diagnostics for descriptor-consistent SO(3) refinement and sign retry."""

    fraction: float
    correspondence_count: int
    retained_count: int
    descriptor_residual_threshold: float
    angular_update: float
    initial_candidate_index: int | None = None
    selected_candidate_index: int | None = None
    candidate_scores: np.ndarray | None = None
    candidate_refined_rotations: np.ndarray | None = None
    candidate_margin: float | None = None
    candidate_angular_updates: np.ndarray | None = None
    candidate_angular_medians: np.ndarray | None = None
    candidate_forward_unique_fractions: np.ndarray | None = None
    candidate_reverse_unique_fractions: np.ndarray | None = None
    candidate_mutual_fractions: np.ndarray | None = None
    candidate_cycle_scores: np.ndarray | None = None
    candidate_cycle_margin: float | None = None
    score_measure: str | None = None
    selection_policy: str | None = None
    candidate_rescore_margin_threshold: float | None = None
    candidate_recovery_margin_threshold: float | None = None
    candidate_recovery_ratio_threshold: float | None = None
    candidate_recovery_ratio: float | None = None
    symmetric_cycle_retry_unique_fraction_threshold: float | None = None
    pre_retry_selected_candidate_index: int | None = None
    observed_unique_target_fraction: float | None = None
    symmetric_cycle_retry_shared_sampling_eligible: bool | None = None
    symmetric_cycle_retry_activated: bool = False
    candidate_surface_edge_scores: np.ndarray | None = None
    candidate_surface_procrustes_scores: np.ndarray | None = None
    candidate_surface_sparse_procrustes_scores: np.ndarray | None = None
    candidate_surface_area_scores: np.ndarray | None = None
    surface_geometry_guard_edge_tolerance: float | None = None
    surface_geometry_guard_cycle_ratio: float | None = None
    surface_geometry_guard_procrustes_ratio: float | None = None
    surface_geometry_guard_area_ratio: float | None = None
    pre_geometry_guard_selected_candidate_index: int | None = None
    surface_geometry_guard_proposed_candidate_index: int | None = None
    surface_geometry_guard_evaluated: bool = False
    surface_geometry_guard_switched: bool = False
    surface_sampling_area_ratio: float | None = None
    surface_sampling_sparse_procrustes_ratio: float | None = None
    surface_sampling_dense_procrustes_ratio: float | None = None
    surface_sampling_edge_ratio: float | None = None
    surface_sampling_cycle_ratio: float | None = None
    pre_surface_sampling_guard_selected_candidate_index: int | None = None
    surface_sampling_guard_proposed_candidate_index: int | None = None
    surface_sampling_guard_evaluated: bool = False
    surface_sampling_guard_switched: bool = False
    surface_collapse_paired_selector_version: str | None = None
    surface_collapse_paired_edge_ratio: float | None = None
    surface_collapse_paired_sparse_procrustes_ratio: float | None = None
    surface_collapse_paired_dense_procrustes_ratio: float | None = None
    surface_collapse_paired_area_ratio: float | None = None
    surface_collapse_paired_cycle_ratio: float | None = None
    pre_surface_collapse_paired_selected_candidate_index: int | None = None
    surface_collapse_paired_proposed_candidate_index: int | None = None
    surface_collapse_paired_evaluated: bool = False
    surface_collapse_paired_switched: bool = False
    surface_collapse_charge_area_selector_version: str | None = None
    surface_collapse_charge_area_charge_ratio: float | None = None
    surface_collapse_charge_area_edge_ratio: float | None = None
    surface_collapse_charge_area_area_ratio: float | None = None
    surface_collapse_charge_area_cycle_ratio: float | None = None
    pre_surface_collapse_charge_area_selected_candidate_index: int | None = None
    surface_collapse_charge_area_proposed_candidate_index: int | None = None
    surface_collapse_charge_area_evaluated: bool = False
    surface_collapse_charge_area_switched: bool = False
    surface_conflict_rescue_minimum_unique_fraction_threshold: float | None = None
    surface_conflict_rescue_unique_fraction_threshold: float | None = None
    surface_conflict_rescue_shared_sampling_eligible: bool | None = None
    surface_conflict_rescue_observed_unique_target_fraction: float | None = None
    candidate_surface_intrinsic_edge_scores: np.ndarray | None = None
    candidate_surface_one_ring_metric_scores: np.ndarray | None = None
    candidate_symmetric_descriptor_residual_scores: np.ndarray | None = None
    candidate_conflict_surface_edge_scores: np.ndarray | None = None
    candidate_conflict_surface_procrustes_scores: np.ndarray | None = None
    candidate_conflict_surface_sparse_procrustes_scores: np.ndarray | None = None
    candidate_surface_conflict_unique_target_fractions: np.ndarray | None = None
    surface_conflict_intrinsic_edge_ratio: float | None = None
    surface_conflict_descriptor_disagreement_ratio: float | None = None
    surface_conflict_angular_ratio: float | None = None
    surface_conflict_surface_edge_ratio: float | None = None
    surface_consensus_intrinsic_edge_ratio: float | None = None
    surface_consensus_descriptor_ratio: float | None = None
    surface_consensus_angular_ratio: float | None = None
    surface_consensus_surface_edge_ratio: float | None = None
    surface_consensus_sparse_procrustes_ratio: float | None = None
    surface_consensus_dense_procrustes_ratio: float | None = None
    surface_conflict_selector_version: str | None = None
    surface_conflict_v1_path: str | None = None
    surface_conflict_v1_raw_paths: tuple[str, ...] = ()
    surface_conflict_v2_path: str | None = None
    surface_conflict_v2_raw_paths: tuple[str, ...] = ()
    surface_conflict_balanced_descriptor_ratio: float | None = None
    surface_conflict_balanced_sparse_procrustes_ratio: float | None = None
    surface_conflict_balanced_dense_procrustes_ratio: float | None = None
    surface_conflict_strong_dense_one_ring_ratio: float | None = None
    surface_conflict_strong_dense_descriptor_ratio: float | None = None
    surface_conflict_strong_dense_procrustes_ratio: float | None = None
    surface_conflict_minimum_unique_target_ratio: float | None = None
    surface_conflict_observed_unique_target_ratio: float | None = None
    pre_surface_conflict_rescue_selected_candidate_index: int | None = None
    surface_conflict_rescue_proposed_candidate_index: int | None = None
    surface_conflict_rescue_path: str | None = None
    surface_conflict_rescue_evaluated: bool = False
    surface_conflict_rescue_switched: bool = False
    pre_collection_sign_selected_candidate_index: int | None = None
    collection_sign_selected_candidate_index: int | None = None
    collection_sign_selection_reason: str | None = None
    collection_sign_switched: bool = False


_SURFACE_GEOMETRY_EDGE_TOLERANCE = 1.02
_SURFACE_GEOMETRY_CYCLE_RATIO = 0.90
_SURFACE_GEOMETRY_PROCRUSTES_RATIO = 0.85
_SURFACE_GEOMETRY_AREA_RATIO = 0.95
_SURFACE_GEOMETRY_PROCRUSTES_FRACTION = 0.70
_SURFACE_SAMPLING_AREA_FRACTION = 0.70
_SURFACE_SAMPLING_AREA_RATIO = 0.95
_SURFACE_SAMPLING_SPARSE_PROCRUSTES_FRACTION = 0.30
_SURFACE_SAMPLING_SPARSE_PROCRUSTES_RATIO = 0.90
_SURFACE_SAMPLING_DENSE_PROCRUSTES_RATIO = 1.00
_SURFACE_SAMPLING_EDGE_RATIO = 1.02
_SURFACE_SAMPLING_CYCLE_RATIO = 0.85
_SURFACE_COLLAPSE_PAIRED_SELECTOR_VERSION = "v1-smal-posthoc"
_SURFACE_COLLAPSE_PAIRED_EDGE_RATIO = 1.10
_SURFACE_COLLAPSE_PAIRED_SPARSE_PROCRUSTES_RATIO = 0.81
_SURFACE_COLLAPSE_PAIRED_DENSE_PROCRUSTES_RATIO = 0.65
_SURFACE_COLLAPSE_PAIRED_AREA_RATIO = 1.12
_SURFACE_COLLAPSE_PAIRED_CYCLE_RATIO = 0.85
_SURFACE_COLLAPSE_CHARGE_AREA_SELECTOR_VERSION = "v1-smal-posthoc"
_SURFACE_COLLAPSE_CHARGE_AREA_CHARGE_RATIO = 0.90
_SURFACE_COLLAPSE_CHARGE_AREA_EDGE_RATIO = 1.10
_SURFACE_COLLAPSE_CHARGE_AREA_AREA_RATIO = 0.98
_SURFACE_COLLAPSE_CHARGE_AREA_CYCLE_RATIO = 0.85
_SURFACE_CONFLICT_INTRINSIC_EDGE_FRACTION = 0.70
_SURFACE_CONFLICT_INTRINSIC_EDGE_RATIO = 0.99
_SURFACE_CONFLICT_DESCRIPTOR_DISAGREEMENT_RATIO = 1.20
_SURFACE_CONFLICT_ANGULAR_RATIO = 1.00
_SURFACE_CONFLICT_SURFACE_EDGE_RATIO = 1.04
_SURFACE_CONSENSUS_INTRINSIC_EDGE_RATIO = 0.97
_SURFACE_CONSENSUS_DESCRIPTOR_RATIO = 1.00
_SURFACE_CONSENSUS_ANGULAR_RATIO = 0.90
_SURFACE_CONSENSUS_SURFACE_EDGE_RATIO = 1.00
_SURFACE_CONSENSUS_SPARSE_PROCRUSTES_RATIO = 1.20
_SURFACE_CONSENSUS_DENSE_PROCRUSTES_RATIO = 1.20
_SURFACE_CONFLICT_DENSE_GUARD_RATIO = 1.00
_SURFACE_CONFLICT_DENSE_DOMINANCE_INTRINSIC_RATIO = 0.97
_SURFACE_CONFLICT_DENSE_DOMINANCE_ONE_RING_RATIO = 0.97
_SURFACE_CONFLICT_DENSE_DOMINANCE_EDGE_RATIO = 1.00
_SURFACE_CONFLICT_DENSE_DOMINANCE_SPARSE_RATIO = 1.00
_SURFACE_CONFLICT_DENSE_DOMINANCE_DENSE_RATIO = 1.00
_SURFACE_CONFLICT_DESCRIPTOR_EXTENSION_INTRINSIC_RATIO = 0.97
_SURFACE_CONFLICT_DESCRIPTOR_EXTENSION_ONE_RING_RATIO = 1.00
_SURFACE_CONFLICT_DESCRIPTOR_EXTENSION_DESCRIPTOR_RATIO = 1.10
_SURFACE_CONFLICT_DESCRIPTOR_EXTENSION_ANGULAR_RATIO = 0.80
_SURFACE_CONFLICT_DESCRIPTOR_EXTENSION_EDGE_RATIO = 1.04
_SURFACE_CONFLICT_DESCRIPTOR_EXTENSION_SPARSE_RATIO = 1.20
_SURFACE_CONFLICT_DESCRIPTOR_EXTENSION_DENSE_RATIO = 1.00
_SURFACE_CONFLICT_STRONG_SPARSE_INTRINSIC_RATIO = 0.92
_SURFACE_CONFLICT_STRONG_SPARSE_DESCRIPTOR_RATIO = 1.00
_SURFACE_CONFLICT_STRONG_SPARSE_ANGULAR_RATIO = 0.80
_SURFACE_CONFLICT_STRONG_SPARSE_EDGE_RATIO = 1.04
_SURFACE_CONFLICT_STRONG_SPARSE_SPARSE_RATIO = 1.00
_SURFACE_CONFLICT_STRONG_SPARSE_DENSE_RATIO = 1.20
_SURFACE_CONFLICT_BALANCED_DESCRIPTOR_RATIO = 1.05
_SURFACE_CONFLICT_BALANCED_SPARSE_PROCRUSTES_RATIO = 1.00
_SURFACE_CONFLICT_BALANCED_DENSE_PROCRUSTES_RATIO = 1.00
_SURFACE_CONFLICT_STRONG_DENSE_ONE_RING_RATIO = 1.00
_SURFACE_CONFLICT_STRONG_DENSE_DESCRIPTOR_RATIO = 1.10
_SURFACE_CONFLICT_STRONG_DENSE_PROCRUSTES_RATIO = 0.90
_SURFACE_CONFLICT_MINIMUM_UNIQUE_TARGET_RATIO = 0.98
_SURFACE_CONFLICT_NEAR_COLLAPSE_MAXIMUM_UNIQUE_FRACTION = 0.35
_SURFACE_CONFLICT_NEAR_COLLAPSE_INTRINSIC_RATIO = 0.95
_SURFACE_CONFLICT_NEAR_COLLAPSE_ONE_RING_RATIO = 0.95
_SURFACE_CONFLICT_NEAR_COLLAPSE_EDGE_RATIO = 1.02
_SURFACE_CONFLICT_NEAR_COLLAPSE_SPARSE_RATIO = 0.75
_SURFACE_CONFLICT_NEAR_COLLAPSE_DENSE_RATIO = 0.75
_SURFACE_CONFLICT_NEAR_COLLAPSE_AREA_RATIO = 1.0
_SURFACE_CONFLICT_NEAR_COLLAPSE_UNIQUE_TARGET_RATIO = 0.80
_SURFACE_CONFLICT_PAIRED_AREA_INTRINSIC_RATIO = 0.98
_SURFACE_CONFLICT_PAIRED_AREA_ONE_RING_RATIO = 0.98
_SURFACE_CONFLICT_PAIRED_AREA_UNIQUE_TARGET_RATIO = 0.95
_SURFACE_CONFLICT_PAIRED_AREA_MINIMUM_ONE_RING_SCORE = 1.0
_SURFACE_CONFLICT_PAIRED_AREA_RATIO = 1.0
_SURFACE_CONFLICT_PAIRED_RIGID_INTRINSIC_RATIO = 0.99
_SURFACE_CONFLICT_PAIRED_RIGID_ONE_RING_RATIO = 0.99
_SURFACE_CONFLICT_PAIRED_RIGID_UNIQUE_TARGET_RATIO = 0.90
_SURFACE_CONFLICT_PAIRED_RIGID_EDGE_RATIO = 0.98
_SURFACE_CONFLICT_PAIRED_RIGID_SPARSE_RATIO = 1.0
_SURFACE_CONFLICT_PAIRED_RIGID_DENSE_RATIO = 0.85
_SURFACE_CONFLICT_PAIRED_DESCRIPTOR_INTRINSIC_RATIO = 0.99
_SURFACE_CONFLICT_PAIRED_DESCRIPTOR_ONE_RING_RATIO = 1.0
_SURFACE_CONFLICT_PAIRED_DESCRIPTOR_RATIO = 1.30
_SURFACE_CONFLICT_PAIRED_DESCRIPTOR_EDGE_RATIO = 1.08
_SURFACE_CONFLICT_PAIRED_DESCRIPTOR_DENSE_RATIO = 1.0
_SURFACE_CONFLICT_PAIRED_DESCRIPTOR_AREA_RATIO = 1.0
_SURFACE_CONFLICT_PAIRED_DESCRIPTOR_UNIQUE_TARGET_RATIO = 0.85
_SURFACE_CONFLICT_OVERFLOW_MINIMUM_UNIQUE_FRACTION = 0.45
_SURFACE_CONFLICT_OVERFLOW_INTRINSIC_RATIO = 0.90
_SURFACE_CONFLICT_OVERFLOW_ONE_RING_RATIO = 0.94
_SURFACE_CONFLICT_OVERFLOW_EDGE_RATIO = 0.96
_SURFACE_CONFLICT_OVERFLOW_SPARSE_RATIO = 0.78
_SURFACE_CONFLICT_OVERFLOW_AREA_RATIO = 0.92
_SURFACE_CONFLICT_OVERFLOW_UNIQUE_TARGET_RATIO = 0.93
_SURFACE_CONFLICT_SELECTOR_VERSION = "v5-near-collapse-sparse"


@dataclass(frozen=True)
class _SurfaceConflictDecision:
    proposal: int
    v1_path: str | None
    v1_raw_paths: tuple[str, ...]
    v2_path: str | None
    v2_raw_paths: tuple[str, ...]
    selected_path: str | None
    unique_target_ratio: float


def _unit(points: np.ndarray, name: str) -> np.ndarray:
    result = np.asarray(points, dtype=float)
    if result.ndim != 2 or result.shape[1] != 3 or len(result) < 4:
        raise ValueError(f"{name} must have shape (n, 3), with n >= 4")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    norms = np.linalg.norm(result, axis=1)
    if np.any(norms <= 1e-15):
        raise ValueError(f"{name} contains a zero point")
    return result / norms[:, None]


def _align(
    source: np.ndarray,
    target: np.ndarray,
    *,
    source_weights: np.ndarray,
    target_weights: np.ndarray,
    src_features: np.ndarray | None,
    dst_features: np.ndarray | None,
    feature_weight: float,
    trim_fraction: float,
    alignment_score_mode: str,
) -> InertiaAlignment:
    alignment = register_weighted_sphere(
        source,
        target,
        source_weights,
        target_weights,
        source_features=src_features,
        target_features=dst_features,
        feature_weight=feature_weight,
        trim_fraction=trim_fraction,
        score_mode=alignment_score_mode,
    )
    rotation = alignment.rotation
    # Reject any accidental translation/scaling: the residual spherical gauge is SO(3).
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8):
        raise RuntimeError("weighted E-Init returned a non-orthogonal spherical alignment")
    if np.linalg.det(rotation) < 1.0 - 1e-8:
        raise RuntimeError("weighted E-Init returned an orientation-reversing alignment")
    return alignment


def _nearest_correspondences(
    source: np.ndarray, target: np.ndarray, rotation: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    aligned = source @ rotation.T
    chord_distances, indices = cKDTree(target).query(aligned)
    angular = 2.0 * np.arcsin(np.clip(chord_distances / 2.0, 0.0, 1.0))
    return indices.astype(np.int64), angular


def _standardized_features(
    source_features: np.ndarray,
    target_features: np.ndarray,
    source_count: int,
    target_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    source_values = np.asarray(source_features, dtype=float)
    target_values = np.asarray(target_features, dtype=float)
    if source_values.ndim == 1:
        source_values = source_values[:, None]
    if target_values.ndim == 1:
        target_values = target_values[:, None]
    if (
        source_values.shape[0] != source_count
        or target_values.shape[0] != target_count
        or source_values.shape[1] != target_values.shape[1]
    ):
        raise ValueError("feature arrays must match their points and each other")
    if not np.all(np.isfinite(source_values)) or not np.all(np.isfinite(target_values)):
        raise ValueError("feature arrays must contain only finite values")
    scale = np.std(np.vstack((source_values, target_values)), axis=0)
    scale[scale < 1e-12] = 1.0
    return source_values / scale, target_values / scale


def _query_coordinates(
    source: np.ndarray,
    target: np.ndarray,
    rotation: np.ndarray,
    source_features: np.ndarray | None,
    target_features: np.ndarray | None,
    feature_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    aligned = source @ rotation.T
    if source_features is None or feature_weight == 0.0:
        return aligned, target
    source_values, target_values = _standardized_features(
        source_features, target_features, len(source), len(target)
    )
    return (
        np.hstack((aligned, feature_weight * source_values)),
        np.hstack((target, feature_weight * target_values)),
    )


def _neighbor_count(k: int, target_size: int) -> int:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    return min(int(k), target_size)


def _soft_neighbors(source: np.ndarray, target: np.ndarray, k: int) -> csr_matrix:
    """Row-stochastic inverse-square interpolation in query coordinates."""
    k = _neighbor_count(k, len(target))
    distances, indices = cKDTree(target).query(source, k=k)
    distances = distances.reshape(len(source), k)
    # Scaling before squaring avoids overflow. For coincident neighbors only
    # the zero distances get weight, divided equally between those neighbors.
    weights = np.divide(
        distances[:, :1], distances, out=np.ones_like(distances), where=distances > 0,
    ) ** 2
    weights /= weights.sum(axis=1, keepdims=True)
    matrix = csr_matrix(
        (weights.ravel(), indices.ravel(), np.arange(len(source) + 1) * k),
        shape=(len(source), len(target)),
    )
    matrix.eliminate_zeros()
    return matrix


def _feature_correspondences(
    source: np.ndarray,
    target: np.ndarray,
    rotation: np.ndarray,
    source_features: np.ndarray | None,
    target_features: np.ndarray | None,
    feature_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if feature_weight < 0.0:
        raise ValueError("correspondence_feature_weight must be non-negative")
    geometric, _ = _nearest_correspondences(source, target, rotation)
    if source_features is None or feature_weight == 0.0:
        selected = geometric
    else:
        source_query, target_query = _query_coordinates(
            source, target, rotation, source_features, target_features, feature_weight,
        )
        selected = cKDTree(target_query).query(source_query)[1].astype(np.int64)
    aligned = source @ rotation.T
    chord = np.linalg.norm(aligned - target[selected], axis=1)
    angular = 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
    return selected, angular, geometric


def _cycle_coverage(
    forward: np.ndarray, reverse: np.ndarray
) -> tuple[float, float, float, float]:
    """Return label-free coverage and two-cycle consistency diagnostics.

    ``forward`` maps every source query to a target index and ``reverse`` maps
    every target query back to a source index. The score averages forward and
    reverse uniqueness with the symmetric fraction of exact two-cycles. It is
    maximized by a bijection whose two maps are inverses, without consulting
    benchmark correspondence labels.
    """
    forward_map = np.asarray(forward, dtype=np.int64)
    reverse_map = np.asarray(reverse, dtype=np.int64)
    if forward_map.ndim != 1 or reverse_map.ndim != 1:
        raise ValueError("cycle maps must be one-dimensional")
    if len(forward_map) == 0 or len(reverse_map) == 0:
        raise ValueError("cycle maps must be non-empty")
    if (
        np.any(forward_map < 0)
        or np.any(forward_map >= len(reverse_map))
        or np.any(reverse_map < 0)
        or np.any(reverse_map >= len(forward_map))
    ):
        raise ValueError("cycle maps contain out-of-range indices")

    forward_unique = float(len(np.unique(forward_map)) / len(forward_map))
    reverse_unique = float(len(np.unique(reverse_map)) / len(reverse_map))
    forward_mutual = np.mean(
        reverse_map[forward_map] == np.arange(len(forward_map))
    )
    reverse_mutual = np.mean(
        forward_map[reverse_map] == np.arange(len(reverse_map))
    )
    mutual = float(0.5 * (forward_mutual + reverse_mutual))
    score = float(np.mean((forward_unique, reverse_unique, mutual)))
    return forward_unique, reverse_unique, mutual, score


def _same_sampling_connectivity(
    source_faces: np.ndarray,
    target_faces: np.ndarray,
    source_count: int,
    target_count: int,
) -> bool:
    """Return whether two meshes use the same unoriented indexed triangles."""
    if source_count != target_count:
        return False
    source = np.asarray(source_faces, dtype=np.int64)
    target = np.asarray(target_faces, dtype=np.int64)
    if source.ndim != 2 or source.shape[1] != 3 or target.shape != source.shape:
        return False

    def canonical(faces: np.ndarray) -> np.ndarray:
        rows = np.sort(faces, axis=1)
        return rows[np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))]

    return np.array_equal(canonical(source), canonical(target))


def _proper_procrustes_transform(
    source: np.ndarray, target: np.ndarray
) -> np.ndarray:
    """Return the proper orthogonal row-vector fit from source to target."""
    left, _, right_transpose = np.linalg.svd(source.T @ target)
    transform = left @ right_transpose
    if np.linalg.det(transform) < 0.0:
        left[:, -1] *= -1.0
        transform = left @ right_transpose
    return transform


def _trimmed_surface_procrustes_score(
    source: np.ndarray,
    target: np.ndarray,
    *,
    fraction: float = _SURFACE_GEOMETRY_PROCRUSTES_FRACTION,
    iterations: int = 3,
) -> float:
    """Measure robust proper-rigid consistency of an inferred surface map."""
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("surface Procrustes inputs must have equal shape (n, 3)")
    if not 0.0 < fraction <= 1.0 or iterations < 1:
        raise ValueError("surface Procrustes controls are invalid")
    retained_count = max(4, int(np.ceil(fraction * len(source))))
    retained = np.arange(len(source))
    for _ in range(iterations):
        source_center = np.mean(source[retained], axis=0)
        target_center = np.mean(target[retained], axis=0)
        transform = _proper_procrustes_transform(
            source[retained] - source_center,
            target[retained] - target_center,
        )
        residual = np.linalg.norm(
            (source - source_center) @ transform - (target - target_center),
            axis=1,
        )
        retained = np.argsort(residual, kind="stable")[:retained_count]

    source_center = np.mean(source[retained], axis=0)
    target_center = np.mean(target[retained], axis=0)
    transform = _proper_procrustes_transform(
        source[retained] - source_center,
        target[retained] - target_center,
    )
    residual = np.linalg.norm(
        (source[retained] - source_center) @ transform
        - (target[retained] - target_center),
        axis=1,
    )
    return float(np.sqrt(np.mean(residual**2)))


def _normalized_surface_geometry(
    source_vertices: np.ndarray,
    source_faces: np.ndarray,
    target_vertices: np.ndarray,
    target_faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    source = as_points(source_vertices, name="source_surface_vertices")
    target = as_points(target_vertices, name="target_surface_vertices")
    source_triangles = as_faces(source_faces, len(source))
    target_triangles = as_faces(target_faces, len(target))
    source_area = float(np.sum(triangle_areas(source, source_triangles)))
    target_area = float(np.sum(triangle_areas(target, target_triangles)))
    if source_area <= 0.0 or target_area <= 0.0:
        raise ValueError("surface geometry guard requires positive surface areas")
    return (
        source / np.sqrt(source_area),
        source_triangles,
        target / np.sqrt(target_area),
        target_triangles,
    )


def _surface_edge_distortion_scores(
    source_vertices: np.ndarray,
    source_faces: np.ndarray,
    target_vertices: np.ndarray,
    target_faces: np.ndarray,
    candidate_maps: list[np.ndarray],
) -> np.ndarray:
    """Return clipped source-edge distortion for each proposed surface map."""
    source, source_triangles, target, _ = _normalized_surface_geometry(
        source_vertices, source_faces, target_vertices, target_faces
    )

    edges = np.vstack(
        (
            source_triangles[:, :2],
            source_triangles[:, 1:],
            source_triangles[:, [2, 0]],
        )
    )
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    source_lengths = np.linalg.norm(
        source[edges[:, 0]] - source[edges[:, 1]], axis=1
    )
    length_floor = 0.05 * float(np.median(source_lengths))
    if not np.isfinite(length_floor) or length_floor <= 0.0:
        raise ValueError("surface geometry guard found collapsed source edges")

    edge_scores = []
    for candidate_map in candidate_maps:
        prediction = np.asarray(candidate_map, dtype=np.int64)
        if (
            prediction.shape != (len(source),)
            or np.any(prediction < 0)
            or np.any(prediction >= len(target))
        ):
            raise ValueError("surface geometry guard received an invalid map")
        mapped = target[prediction]
        mapped_lengths = np.linalg.norm(
            mapped[edges[:, 0]] - mapped[edges[:, 1]], axis=1
        )
        absolute_log_distortion = np.abs(
            np.log(
                np.maximum(mapped_lengths, length_floor)
                / np.maximum(source_lengths, length_floor)
            )
        )
        edge_scores.append(
            float(np.mean(np.minimum(absolute_log_distortion, np.log(8.0))))
        )
    return np.asarray(edge_scores)


def _surface_geometry_sign_scores(
    source_vertices: np.ndarray,
    source_faces: np.ndarray,
    target_vertices: np.ndarray,
    target_faces: np.ndarray,
    candidate_maps: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Score sign branches using label-free local and robust global geometry."""
    source, _, target, _ = _normalized_surface_geometry(
        source_vertices, source_faces, target_vertices, target_faces
    )
    edge_scores = _surface_edge_distortion_scores(
        source_vertices,
        source_faces,
        target_vertices,
        target_faces,
        candidate_maps,
    )
    procrustes_scores = []
    for candidate_map in candidate_maps:
        prediction = np.asarray(candidate_map, dtype=np.int64)
        if (
            prediction.shape != (len(source),)
            or np.any(prediction < 0)
            or np.any(prediction >= len(target))
        ):
            raise ValueError("surface geometry guard received an invalid map")
        mapped = target[prediction]
        procrustes_scores.append(
            _trimmed_surface_procrustes_score(source, mapped)
        )
    return edge_scores, np.asarray(procrustes_scores)


def _surface_sampling_sign_scores(
    source_vertices: np.ndarray,
    source_faces: np.ndarray,
    target_vertices: np.ndarray,
    target_faces: np.ndarray,
    candidate_maps: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Score sparse rigid cores and local sampling area for sign branches."""
    source = as_points(source_vertices, name="source_surface_vertices")
    target = as_points(target_vertices, name="target_surface_vertices")
    source_triangles = as_faces(source_faces, len(source))
    target_triangles = as_faces(target_faces, len(target))
    source_face_areas = triangle_areas(source, source_triangles)
    target_face_areas = triangle_areas(target, target_triangles)
    source_area = float(np.sum(source_face_areas))
    target_area = float(np.sum(target_face_areas))
    if source_area <= 0.0 or target_area <= 0.0:
        raise ValueError("surface sampling guard requires positive surface areas")
    normalized_source = source / np.sqrt(source_area)
    normalized_target = target / np.sqrt(target_area)

    def log_vertex_area(
        count: int, triangles: np.ndarray, face_areas: np.ndarray
    ) -> np.ndarray:
        weights = np.zeros(count, dtype=float)
        np.add.at(weights, triangles.ravel(), np.repeat(face_areas / 3.0, 3))
        weights /= np.sum(weights)
        return np.log(np.maximum(weights, np.finfo(float).tiny))

    source_log_area = log_vertex_area(
        len(source), source_triangles, source_face_areas
    )
    target_log_area = log_vertex_area(
        len(target), target_triangles, target_face_areas
    )
    area_scale = float(np.std(np.concatenate((source_log_area, target_log_area))))
    if not np.isfinite(area_scale) or area_scale < 1e-12:
        area_scale = 1.0

    retained_count = max(
        4, int(np.ceil(_SURFACE_SAMPLING_AREA_FRACTION * len(source)))
    )
    sparse_procrustes_scores = []
    area_scores = []
    for candidate_map in candidate_maps:
        prediction = np.asarray(candidate_map, dtype=np.int64)
        if (
            prediction.shape != (len(source),)
            or np.any(prediction < 0)
            or np.any(prediction >= len(target))
        ):
            raise ValueError("surface sampling guard received an invalid map")
        sparse_procrustes_scores.append(
            _trimmed_surface_procrustes_score(
                normalized_source,
                normalized_target[prediction],
                fraction=_SURFACE_SAMPLING_SPARSE_PROCRUSTES_FRACTION,
            )
        )
        area_residual = np.abs(
            source_log_area - target_log_area[prediction]
        ) / area_scale
        retained = np.argsort(area_residual, kind="stable")[:retained_count]
        area_scores.append(float(np.mean(area_residual[retained])))
    return np.asarray(sparse_procrustes_scores), np.asarray(area_scores)


def _surface_collapse_paired_candidate(
    incumbent: int,
    edge: np.ndarray,
    sparse_procrustes: np.ndarray,
    dense_procrustes: np.ndarray,
    area: np.ndarray,
    cycle: np.ndarray,
) -> int | None:
    """Return a strongly supported paired sign in the severe-collapse band.

    The proper E-Init candidates are ordered so ``3 - incumbent`` is the
    unresolved first/second-axis half turn.  This narrow rule requires that
    branch to improve both a 30% sparse rigid core and the 70% dense fit by
    large margins, while bounding mapped-edge, local-area, and spherical-cycle
    degradation.  It was formed post-hoc on registered SMAL; FAUST and SCAPE
    severe-collapse controls are therefore reported separately.
    """
    if not isinstance(incumbent, (int, np.integer)) or int(incumbent) not in range(4):
        raise ValueError("surface-collapse incumbent must be an integer in [0, 3]")
    arrays = tuple(
        np.asarray(values, dtype=float)
        for values in (edge, sparse_procrustes, dense_procrustes, area, cycle)
    )
    if any(
        values.shape != (4,)
        or np.any(values <= 0.0)
        or not np.all(np.isfinite(values))
        for values in arrays
    ):
        raise ValueError(
            "surface-collapse scores must contain four finite positive values"
        )
    edge, sparse_procrustes, dense_procrustes, area, cycle = arrays
    incumbent = int(incumbent)
    paired = 3 - incumbent
    accepted = bool(
        edge[paired] / edge[incumbent]
        <= _SURFACE_COLLAPSE_PAIRED_EDGE_RATIO
        and sparse_procrustes[paired] / sparse_procrustes[incumbent]
        <= _SURFACE_COLLAPSE_PAIRED_SPARSE_PROCRUSTES_RATIO
        and dense_procrustes[paired] / dense_procrustes[incumbent]
        <= _SURFACE_COLLAPSE_PAIRED_DENSE_PROCRUSTES_RATIO
        and area[paired] / area[incumbent]
        <= _SURFACE_COLLAPSE_PAIRED_AREA_RATIO
        and cycle[paired] / cycle[incumbent]
        >= _SURFACE_COLLAPSE_PAIRED_CYCLE_RATIO
    )
    return paired if accepted else None


def _surface_collapse_charge_area_candidate(
    incumbent: int,
    charge: np.ndarray,
    edge: np.ndarray,
    area: np.ndarray,
    cycle: np.ndarray,
) -> int | None:
    """Restore a paired sign with strong charge and local-area agreement.

    Dense cycle coverage can separate the wrong bilateral copy on a shared
    sampling lattice, but it is also sampling-dependent.  After the stronger
    rigid-core rule declines, this narrow fallback restores ``3 - incumbent``
    only when the continuous charge score improves by at least ten percent,
    the local-area residual improves by at least two percent, mapped edges
    remain within ten percent, and at least 85 percent of cycle coverage is
    retained.  The rule was formed post-hoc on registered SMAL; independently
    audited FAUST/SCAPE controls and every activation are therefore reported.
    """
    if not isinstance(incumbent, (int, np.integer)) or int(incumbent) not in range(4):
        raise ValueError("surface-collapse incumbent must be an integer in [0, 3]")
    arrays = tuple(
        np.asarray(values, dtype=float) for values in (charge, edge, area, cycle)
    )
    if any(
        values.shape != (4,)
        or np.any(values < 0.0)
        or not np.all(np.isfinite(values))
        for values in arrays
    ):
        raise ValueError(
            "surface-collapse charge/area scores must contain four finite "
            "non-negative values"
        )
    charge, edge, area, cycle = arrays
    incumbent = int(incumbent)
    paired = 3 - incumbent
    if min(charge[incumbent], edge[incumbent], area[incumbent], cycle[incumbent]) <= 0.0:
        return None
    accepted = bool(
        charge[paired] / charge[incumbent]
        <= _SURFACE_COLLAPSE_CHARGE_AREA_CHARGE_RATIO
        and edge[paired] / edge[incumbent]
        <= _SURFACE_COLLAPSE_CHARGE_AREA_EDGE_RATIO
        and area[paired] / area[incumbent]
        <= _SURFACE_COLLAPSE_CHARGE_AREA_AREA_RATIO
        and cycle[paired] / cycle[incumbent]
        >= _SURFACE_COLLAPSE_CHARGE_AREA_CYCLE_RATIO
    )
    return paired if accepted else None


def _symmetric_trimmed_feature_scores(
    source_features: np.ndarray,
    target_features: np.ndarray,
    forward_maps: list[np.ndarray],
    reverse_maps: list[np.ndarray],
    *,
    fraction: float,
) -> np.ndarray:
    """Score paired scalar/vector features in both nearest-neighbour directions."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("symmetric trimmed feature fraction must be in (0, 1]")
    source, target = _standardized_features(
        source_features,
        target_features,
        len(source_features),
        len(target_features),
    )
    if len(forward_maps) != len(reverse_maps):
        raise ValueError("forward and reverse candidate maps must have equal length")
    source_count = max(4, int(np.ceil(fraction * len(source))))
    target_count = max(4, int(np.ceil(fraction * len(target))))
    scores = []
    for forward_map, reverse_map in zip(forward_maps, reverse_maps, strict=True):
        forward = np.asarray(forward_map, dtype=np.int64)
        reverse = np.asarray(reverse_map, dtype=np.int64)
        if (
            forward.shape != (len(source),)
            or reverse.shape != (len(target),)
            or np.any(forward < 0)
            or np.any(forward >= len(target))
            or np.any(reverse < 0)
            or np.any(reverse >= len(source))
        ):
            raise ValueError("surface conflict rescue received an invalid map")
        forward_residual = np.linalg.norm(source - target[forward], axis=1)
        reverse_residual = np.linalg.norm(target - source[reverse], axis=1)
        forward_keep = np.argsort(forward_residual, kind="stable")[:source_count]
        reverse_keep = np.argsort(reverse_residual, kind="stable")[:target_count]
        scores.append(
            0.5
            * (
                float(np.mean(forward_residual[forward_keep]))
                + float(np.mean(reverse_residual[reverse_keep]))
            )
        )
    return np.asarray(scores)


def _surface_log_mean_edge_feature(
    vertices: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    """Return a scale-invariant one-ring edge-length feature per vertex."""
    points = as_points(vertices, name="surface_conflict_vertices")
    triangles = as_faces(faces, len(points))
    area = float(np.sum(triangle_areas(points, triangles)))
    if not np.isfinite(area) or area <= 0.0:
        raise ValueError("surface conflict rescue requires positive surface area")
    points = points / np.sqrt(area)
    edges = np.vstack(
        (triangles[:, :2], triangles[:, 1:], triangles[:, [2, 0]])
    )
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    length_sum = np.zeros(len(points), dtype=float)
    degree = np.zeros(len(points), dtype=float)
    for endpoint in (0, 1):
        np.add.at(length_sum, edges[:, endpoint], lengths)
        np.add.at(degree, edges[:, endpoint], 1.0)
    if np.any(degree == 0.0):
        raise ValueError("surface conflict rescue found an isolated vertex")
    mean_length = length_sum / degree
    if np.any(mean_length <= 0.0) or not np.all(np.isfinite(mean_length)):
        raise ValueError("surface conflict rescue found collapsed incident edges")
    return np.log(mean_length)[:, None]


def _surface_one_ring_metric_feature(
    vertices: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    """Return a scale-invariant local metric signature at every vertex.

    The five coordinates summarize only measured one-ring geometry: mean,
    minimum, maximum, and RMS incident-edge length plus barycentric vertex
    area.  They deliberately omit vertex degree and raw indices, so common
    connectivity grants eligibility without becoming a correspondence label.
    """
    points = as_points(vertices, name="surface_one_ring_vertices")
    triangles = as_faces(faces, len(points))
    face_areas = triangle_areas(points, triangles)
    area = float(np.sum(face_areas))
    if not np.isfinite(area) or area <= 0.0:
        raise ValueError("one-ring metric feature requires positive surface area")
    scale = np.sqrt(area)
    points = points / scale
    face_areas = face_areas / area
    edges = np.vstack(
        (triangles[:, :2], triangles[:, 1:], triangles[:, [2, 0]])
    )
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    if np.any(lengths <= 0.0) or not np.all(np.isfinite(lengths)):
        raise ValueError("one-ring metric feature found a collapsed edge")

    length_sum = np.zeros(len(points), dtype=float)
    squared_sum = np.zeros(len(points), dtype=float)
    minimum = np.full(len(points), np.inf)
    maximum = np.zeros(len(points), dtype=float)
    degree = np.zeros(len(points), dtype=float)
    for endpoint in (0, 1):
        indices = edges[:, endpoint]
        np.add.at(length_sum, indices, lengths)
        np.add.at(squared_sum, indices, lengths**2)
        np.minimum.at(minimum, indices, lengths)
        np.maximum.at(maximum, indices, lengths)
        np.add.at(degree, indices, 1.0)
    if np.any(degree == 0.0):
        raise ValueError("one-ring metric feature found an isolated vertex")

    vertex_area = np.zeros(len(points), dtype=float)
    np.add.at(vertex_area, triangles.ravel(), np.repeat(face_areas / 3.0, 3))
    mean = length_sum / degree
    rms = np.sqrt(squared_sum / degree)
    values = np.column_stack((mean, minimum, maximum, rms, vertex_area))
    if np.any(values <= 0.0) or not np.all(np.isfinite(values)):
        raise ValueError("one-ring metric feature found degenerate local geometry")
    return np.log(values)


def _surface_conflict_sign_scores(
    source_vertices: np.ndarray,
    source_faces: np.ndarray,
    target_vertices: np.ndarray,
    target_faces: np.ndarray,
    source_descriptor: np.ndarray,
    target_descriptor: np.ndarray,
    forward_maps: list[np.ndarray],
    reverse_maps: list[np.ndarray],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Score a moderate-collapse sign conflict using bidirectional local geometry."""
    intrinsic_edge_scores = _symmetric_trimmed_feature_scores(
        _surface_log_mean_edge_feature(source_vertices, source_faces),
        _surface_log_mean_edge_feature(target_vertices, target_faces),
        forward_maps,
        reverse_maps,
        fraction=_SURFACE_CONFLICT_INTRINSIC_EDGE_FRACTION,
    )
    one_ring_metric_scores = _symmetric_trimmed_feature_scores(
        _surface_one_ring_metric_feature(source_vertices, source_faces),
        _surface_one_ring_metric_feature(target_vertices, target_faces),
        forward_maps,
        reverse_maps,
        fraction=_SURFACE_CONFLICT_INTRINSIC_EDGE_FRACTION,
    )
    descriptor_scores = _symmetric_trimmed_feature_scores(
        source_descriptor,
        target_descriptor,
        forward_maps,
        reverse_maps,
        fraction=_SURFACE_CONFLICT_INTRINSIC_EDGE_FRACTION,
    )
    surface_edge_scores, surface_procrustes_scores = _surface_geometry_sign_scores(
        source_vertices,
        source_faces,
        target_vertices,
        target_faces,
        forward_maps,
    )
    sparse_procrustes_scores, area_scores = _surface_sampling_sign_scores(
        source_vertices,
        source_faces,
        target_vertices,
        target_faces,
        forward_maps,
    )
    return (
        intrinsic_edge_scores,
        one_ring_metric_scores,
        descriptor_scores,
        surface_edge_scores,
        surface_procrustes_scores,
        sparse_procrustes_scores,
        area_scores,
    )


def _surface_conflict_rule_v3_decision(
    incumbent: int,
    intrinsic: np.ndarray,
    one_ring: np.ndarray,
    descriptor: np.ndarray,
    angular: np.ndarray,
    surface_edge: np.ndarray,
    sparse_procrustes: np.ndarray,
    dense_procrustes: np.ndarray,
    unique_target_fractions: np.ndarray,
) -> _SurfaceConflictDecision:
    """Apply the frozen v1/v2 paths and the v3 collision-budget guard."""
    arrays = tuple(
        np.asarray(values, dtype=float)
        for values in (
            intrinsic,
            one_ring,
            descriptor,
            angular,
            surface_edge,
            sparse_procrustes,
            dense_procrustes,
            unique_target_fractions,
        )
    )
    if incumbent not in range(4):
        raise ValueError("surface-conflict incumbent must be one of four signs")
    if any(values.shape != (4,) for values in arrays):
        raise ValueError("surface-conflict scores must contain four signs")
    if any(
        np.any(values <= 0.0) or not np.all(np.isfinite(values))
        for values in arrays
    ):
        raise ValueError("surface-conflict scores must be finite and positive")
    (
        intrinsic,
        one_ring,
        descriptor,
        angular,
        surface_edge,
        sparse_procrustes,
        dense_procrustes,
        unique_target_fractions,
    ) = arrays
    proposal = int(np.argmin(intrinsic))
    if proposal == incumbent:
        return _SurfaceConflictDecision(
            proposal=proposal,
            v1_path=None,
            v1_raw_paths=(),
            v2_path=None,
            v2_raw_paths=(),
            selected_path=None,
            unique_target_ratio=1.0,
        )

    strict_descriptor_conflict = bool(
        intrinsic[proposal]
        <= intrinsic[incumbent] * _SURFACE_CONFLICT_INTRINSIC_EDGE_RATIO
        and descriptor[proposal]
        >= descriptor[incumbent]
        * _SURFACE_CONFLICT_DESCRIPTOR_DISAGREEMENT_RATIO
        and angular[proposal]
        >= angular[incumbent] * _SURFACE_CONFLICT_ANGULAR_RATIO
        and surface_edge[proposal]
        <= surface_edge[incumbent] * _SURFACE_CONFLICT_SURFACE_EDGE_RATIO
    )
    surface_consensus = bool(
        intrinsic[proposal]
        <= intrinsic[incumbent] * _SURFACE_CONSENSUS_INTRINSIC_EDGE_RATIO
        and descriptor[proposal]
        >= descriptor[incumbent] * _SURFACE_CONSENSUS_DESCRIPTOR_RATIO
        and angular[proposal]
        >= angular[incumbent] * _SURFACE_CONSENSUS_ANGULAR_RATIO
        and surface_edge[proposal]
        <= surface_edge[incumbent] * _SURFACE_CONSENSUS_SURFACE_EDGE_RATIO
        and sparse_procrustes[proposal]
        <= sparse_procrustes[incumbent]
        * _SURFACE_CONSENSUS_SPARSE_PROCRUSTES_RATIO
        and dense_procrustes[proposal]
        <= dense_procrustes[incumbent]
        * _SURFACE_CONSENSUS_DENSE_PROCRUSTES_RATIO
    )
    v1_raw_paths: list[str] = []
    if (
        (strict_descriptor_conflict or surface_consensus)
        and dense_procrustes[proposal]
        <= dense_procrustes[incumbent] * _SURFACE_CONFLICT_DENSE_GUARD_RATIO
    ):
        v1_raw_paths.append("legacy_dense_guard")
    if (
        intrinsic[proposal]
        <= intrinsic[incumbent]
        * _SURFACE_CONFLICT_DENSE_DOMINANCE_INTRINSIC_RATIO
        and one_ring[proposal]
        <= one_ring[incumbent]
        * _SURFACE_CONFLICT_DENSE_DOMINANCE_ONE_RING_RATIO
        and surface_edge[proposal]
        <= surface_edge[incumbent]
        * _SURFACE_CONFLICT_DENSE_DOMINANCE_EDGE_RATIO
        and sparse_procrustes[proposal]
        <= sparse_procrustes[incumbent]
        * _SURFACE_CONFLICT_DENSE_DOMINANCE_SPARSE_RATIO
        and dense_procrustes[proposal]
        <= dense_procrustes[incumbent]
        * _SURFACE_CONFLICT_DENSE_DOMINANCE_DENSE_RATIO
    ):
        v1_raw_paths.append("dense_surface_dominance")
    if (
        intrinsic[proposal]
        <= intrinsic[incumbent]
        * _SURFACE_CONFLICT_DESCRIPTOR_EXTENSION_INTRINSIC_RATIO
        and one_ring[proposal]
        <= one_ring[incumbent]
        * _SURFACE_CONFLICT_DESCRIPTOR_EXTENSION_ONE_RING_RATIO
        and descriptor[proposal]
        >= descriptor[incumbent]
        * _SURFACE_CONFLICT_DESCRIPTOR_EXTENSION_DESCRIPTOR_RATIO
        and angular[proposal]
        >= angular[incumbent]
        * _SURFACE_CONFLICT_DESCRIPTOR_EXTENSION_ANGULAR_RATIO
        and surface_edge[proposal]
        <= surface_edge[incumbent]
        * _SURFACE_CONFLICT_DESCRIPTOR_EXTENSION_EDGE_RATIO
        and sparse_procrustes[proposal]
        <= sparse_procrustes[incumbent]
        * _SURFACE_CONFLICT_DESCRIPTOR_EXTENSION_SPARSE_RATIO
        and dense_procrustes[proposal]
        <= dense_procrustes[incumbent]
        * _SURFACE_CONFLICT_DESCRIPTOR_EXTENSION_DENSE_RATIO
    ):
        v1_raw_paths.append("descriptor_conflict_extension")
    if (
        intrinsic[proposal]
        <= intrinsic[incumbent] * _SURFACE_CONFLICT_STRONG_SPARSE_INTRINSIC_RATIO
        and descriptor[proposal]
        >= descriptor[incumbent]
        * _SURFACE_CONFLICT_STRONG_SPARSE_DESCRIPTOR_RATIO
        and angular[proposal]
        >= angular[incumbent] * _SURFACE_CONFLICT_STRONG_SPARSE_ANGULAR_RATIO
        and surface_edge[proposal]
        <= surface_edge[incumbent] * _SURFACE_CONFLICT_STRONG_SPARSE_EDGE_RATIO
        and sparse_procrustes[proposal]
        <= sparse_procrustes[incumbent]
        * _SURFACE_CONFLICT_STRONG_SPARSE_SPARSE_RATIO
        and dense_procrustes[proposal]
        <= dense_procrustes[incumbent]
        * _SURFACE_CONFLICT_STRONG_SPARSE_DENSE_RATIO
    ):
        v1_raw_paths.append("strong_sparse_core")
    v1_path = v1_raw_paths[0] if v1_raw_paths else None

    v2_raw_paths: list[str] = []
    if (
        v1_path is not None
        and descriptor[proposal]
        >= descriptor[incumbent] * _SURFACE_CONFLICT_BALANCED_DESCRIPTOR_RATIO
        and sparse_procrustes[proposal]
        <= sparse_procrustes[incumbent]
        * _SURFACE_CONFLICT_BALANCED_SPARSE_PROCRUSTES_RATIO
        and dense_procrustes[proposal]
        <= dense_procrustes[incumbent]
        * _SURFACE_CONFLICT_BALANCED_DENSE_PROCRUSTES_RATIO
    ):
        v2_raw_paths.append("balanced_surface_evidence")
    if (
        one_ring[proposal]
        <= one_ring[incumbent] * _SURFACE_CONFLICT_STRONG_DENSE_ONE_RING_RATIO
        and descriptor[proposal]
        >= descriptor[incumbent] * _SURFACE_CONFLICT_STRONG_DENSE_DESCRIPTOR_RATIO
        and dense_procrustes[proposal]
        <= dense_procrustes[incumbent]
        * _SURFACE_CONFLICT_STRONG_DENSE_PROCRUSTES_RATIO
    ):
        v2_raw_paths.append("strong_dense_conflict")
    v2_path = v2_raw_paths[0] if v2_raw_paths else None
    unique_target_ratio = float(
        unique_target_fractions[proposal] / unique_target_fractions[incumbent]
    )
    selected_path = (
        v2_path
        if v2_path is not None
        and unique_target_ratio >= _SURFACE_CONFLICT_MINIMUM_UNIQUE_TARGET_RATIO
        else None
    )
    return _SurfaceConflictDecision(
        proposal=proposal,
        v1_path=v1_path,
        v1_raw_paths=tuple(v1_raw_paths),
        v2_path=v2_path,
        v2_raw_paths=tuple(v2_raw_paths),
        selected_path=selected_path,
        unique_target_ratio=unique_target_ratio,
    )


def _surface_conflict_rule_v4_decision(
    incumbent: int,
    intrinsic: np.ndarray,
    one_ring: np.ndarray,
    descriptor: np.ndarray,
    angular: np.ndarray,
    surface_edge: np.ndarray,
    sparse_procrustes: np.ndarray,
    dense_procrustes: np.ndarray,
    area: np.ndarray,
    unique_target_fractions: np.ndarray,
    observed_unique_target_fraction: float,
) -> _SurfaceConflictDecision:
    """Extend frozen v3 with conservative algebraic paired-sign evidence.

    The four proper E-Init signs are ordered so ``3 - incumbent`` is the
    branch obtained by the unresolved first/second-axis half turn. The v4
    paths inspect that branch directly, but only after the frozen v3 selector
    declines to switch. Every score and trigger is label-free.
    """
    base = _surface_conflict_rule_v3_decision(
        incumbent,
        intrinsic,
        one_ring,
        descriptor,
        angular,
        surface_edge,
        sparse_procrustes,
        dense_procrustes,
        unique_target_fractions,
    )
    area = np.asarray(area, dtype=float)
    if area.shape != (4,) or np.any(area <= 0.0) or not np.all(np.isfinite(area)):
        raise ValueError("surface-conflict area scores must be finite and positive")
    if not 0.0 <= observed_unique_target_fraction <= 1.0:
        raise ValueError("observed unique-target fraction must be in [0, 1]")
    if base.selected_path is not None:
        return base

    arrays = tuple(
        np.asarray(values, dtype=float)
        for values in (
            intrinsic,
            one_ring,
            descriptor,
            surface_edge,
            sparse_procrustes,
            dense_procrustes,
            unique_target_fractions,
        )
    )
    (
        intrinsic,
        one_ring,
        descriptor,
        surface_edge,
        sparse_procrustes,
        dense_procrustes,
        unique_target_fractions,
    ) = arrays
    paired = 3 - incumbent

    def ratio(values: np.ndarray) -> float:
        return float(values[paired] / values[incumbent])

    intrinsic_ratio = ratio(intrinsic)
    one_ring_ratio = ratio(one_ring)
    descriptor_ratio = ratio(descriptor)
    surface_edge_ratio = ratio(surface_edge)
    sparse_ratio = ratio(sparse_procrustes)
    dense_ratio = ratio(dense_procrustes)
    area_ratio = ratio(area)
    unique_target_ratio = ratio(unique_target_fractions)

    paired_area_consensus = bool(
        observed_unique_target_fraction
        <= _SURFACE_CONFLICT_OVERFLOW_MINIMUM_UNIQUE_FRACTION
        and intrinsic_ratio <= _SURFACE_CONFLICT_PAIRED_AREA_INTRINSIC_RATIO
        and one_ring_ratio <= _SURFACE_CONFLICT_PAIRED_AREA_ONE_RING_RATIO
        and unique_target_ratio
        >= _SURFACE_CONFLICT_PAIRED_AREA_UNIQUE_TARGET_RATIO
        and one_ring[incumbent]
        >= _SURFACE_CONFLICT_PAIRED_AREA_MINIMUM_ONE_RING_SCORE
        and area_ratio <= _SURFACE_CONFLICT_PAIRED_AREA_RATIO
    )
    paired_overflow_consensus = bool(
        observed_unique_target_fraction
        > _SURFACE_CONFLICT_OVERFLOW_MINIMUM_UNIQUE_FRACTION
        and intrinsic_ratio <= _SURFACE_CONFLICT_OVERFLOW_INTRINSIC_RATIO
        and one_ring_ratio <= _SURFACE_CONFLICT_OVERFLOW_ONE_RING_RATIO
        and surface_edge_ratio <= _SURFACE_CONFLICT_OVERFLOW_EDGE_RATIO
        and sparse_ratio <= _SURFACE_CONFLICT_OVERFLOW_SPARSE_RATIO
        and area_ratio <= _SURFACE_CONFLICT_OVERFLOW_AREA_RATIO
        and unique_target_ratio
        >= _SURFACE_CONFLICT_OVERFLOW_UNIQUE_TARGET_RATIO
    )
    paired_rigid_consensus = bool(
        intrinsic_ratio <= _SURFACE_CONFLICT_PAIRED_RIGID_INTRINSIC_RATIO
        and one_ring_ratio <= _SURFACE_CONFLICT_PAIRED_RIGID_ONE_RING_RATIO
        and unique_target_ratio
        >= _SURFACE_CONFLICT_PAIRED_RIGID_UNIQUE_TARGET_RATIO
        and surface_edge_ratio <= _SURFACE_CONFLICT_PAIRED_RIGID_EDGE_RATIO
        and sparse_ratio <= _SURFACE_CONFLICT_PAIRED_RIGID_SPARSE_RATIO
        and dense_ratio <= _SURFACE_CONFLICT_PAIRED_RIGID_DENSE_RATIO
    )
    paired_descriptor_conflict = bool(
        intrinsic_ratio <= _SURFACE_CONFLICT_PAIRED_DESCRIPTOR_INTRINSIC_RATIO
        and one_ring_ratio
        <= _SURFACE_CONFLICT_PAIRED_DESCRIPTOR_ONE_RING_RATIO
        and descriptor_ratio >= _SURFACE_CONFLICT_PAIRED_DESCRIPTOR_RATIO
        and surface_edge_ratio
        <= _SURFACE_CONFLICT_PAIRED_DESCRIPTOR_EDGE_RATIO
        and dense_ratio <= _SURFACE_CONFLICT_PAIRED_DESCRIPTOR_DENSE_RATIO
        and area_ratio <= _SURFACE_CONFLICT_PAIRED_DESCRIPTOR_AREA_RATIO
        and unique_target_ratio
        >= _SURFACE_CONFLICT_PAIRED_DESCRIPTOR_UNIQUE_TARGET_RATIO
    )
    selected_path = next(
        (
            path
            for path, accepted in (
                ("paired_sparse_area_consensus", paired_area_consensus),
                ("paired_overflow_sparse_consensus", paired_overflow_consensus),
                ("paired_rigid_core_consensus", paired_rigid_consensus),
                ("paired_descriptor_conflict", paired_descriptor_conflict),
            )
            if accepted
        ),
        None,
    )
    if selected_path is None:
        return base
    return _SurfaceConflictDecision(
        proposal=paired,
        v1_path=base.v1_path,
        v1_raw_paths=base.v1_raw_paths,
        v2_path=base.v2_path,
        v2_raw_paths=base.v2_raw_paths,
        selected_path=selected_path,
        unique_target_ratio=unique_target_ratio,
    )


def _surface_conflict_rule_v5_decision(
    incumbent: int,
    intrinsic: np.ndarray,
    one_ring: np.ndarray,
    descriptor: np.ndarray,
    angular: np.ndarray,
    surface_edge: np.ndarray,
    sparse_procrustes: np.ndarray,
    dense_procrustes: np.ndarray,
    area: np.ndarray,
    unique_target_fractions: np.ndarray,
    observed_unique_target_fraction: float,
) -> _SurfaceConflictDecision:
    """Extend frozen v4 at the narrow severe/moderate coverage boundary."""
    base = _surface_conflict_rule_v4_decision(
        incumbent,
        intrinsic,
        one_ring,
        descriptor,
        angular,
        surface_edge,
        sparse_procrustes,
        dense_procrustes,
        area,
        unique_target_fractions,
        observed_unique_target_fraction,
    )
    if base.selected_path is not None:
        return base
    paired = 3 - incumbent

    def ratio(values: np.ndarray) -> float:
        array = np.asarray(values, dtype=float)
        return float(array[paired] / array[incumbent])

    unique_target_ratio = ratio(unique_target_fractions)
    accepted = bool(
        observed_unique_target_fraction
        <= _SURFACE_CONFLICT_NEAR_COLLAPSE_MAXIMUM_UNIQUE_FRACTION
        and ratio(intrinsic)
        <= _SURFACE_CONFLICT_NEAR_COLLAPSE_INTRINSIC_RATIO
        and ratio(one_ring)
        <= _SURFACE_CONFLICT_NEAR_COLLAPSE_ONE_RING_RATIO
        and ratio(surface_edge)
        <= _SURFACE_CONFLICT_NEAR_COLLAPSE_EDGE_RATIO
        and ratio(sparse_procrustes)
        <= _SURFACE_CONFLICT_NEAR_COLLAPSE_SPARSE_RATIO
        and ratio(dense_procrustes)
        <= _SURFACE_CONFLICT_NEAR_COLLAPSE_DENSE_RATIO
        and ratio(area) <= _SURFACE_CONFLICT_NEAR_COLLAPSE_AREA_RATIO
        and unique_target_ratio
        >= _SURFACE_CONFLICT_NEAR_COLLAPSE_UNIQUE_TARGET_RATIO
    )
    if not accepted:
        return base
    return _SurfaceConflictDecision(
        proposal=paired,
        v1_path=base.v1_path,
        v1_raw_paths=base.v1_raw_paths,
        v2_path=base.v2_path,
        v2_raw_paths=base.v2_raw_paths,
        selected_path="paired_near_collapse_sparse_core",
        unique_target_ratio=unique_target_ratio,
    )


def _bidirectional_correspondence_diagnostics(
    source: np.ndarray,
    target: np.ndarray,
    rotation: np.ndarray,
    *,
    target_tree: cKDTree | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """Build label-free spherical maps and their cycle diagnostics."""
    aligned = source @ rotation.T
    if target_tree is None:
        target_tree = cKDTree(target)
    forward = target_tree.query(aligned)[1].astype(np.int64)
    reverse = cKDTree(aligned).query(target)[1].astype(np.int64)
    return forward, reverse, _cycle_coverage(forward, reverse)


def _weighted_trimmed_mean(
    values: np.ndarray, weights: np.ndarray, keep: float
) -> float:
    order = np.argsort(values, kind="stable")
    ordered_values = values[order]
    ordered_weights = weights[order]
    remaining = keep
    total = 0.0
    used = 0.0
    for value, weight in zip(ordered_values, ordered_weights, strict=True):
        take = min(float(weight), remaining)
        total += take * float(value)
        used += take
        remaining -= take
        if remaining <= 1e-15:
            break
    return total / max(used, np.finfo(float).tiny)


def _symmetric_rotation_score(
    source: np.ndarray,
    target: np.ndarray,
    rotation: np.ndarray,
    source_weights: np.ndarray,
    target_weights: np.ndarray,
    source_features: np.ndarray | None,
    target_features: np.ndarray | None,
    feature_weight: float,
    trim_fraction: float,
) -> float:
    """Score an arbitrary SO(3) transform by the registered charge mismatch."""
    if feature_weight < 0.0:
        raise ValueError("feature_weight must be non-negative")
    if not 0.0 < trim_fraction <= 1.0:
        raise ValueError("trim_fraction must be in (0, 1]")
    source_weight = np.asarray(source_weights, dtype=float)
    target_weight = np.asarray(target_weights, dtype=float)
    if (
        source_weight.shape != (len(source),)
        or target_weight.shape != (len(target),)
        or np.any(source_weight <= 0.0)
        or np.any(target_weight <= 0.0)
        or not np.all(np.isfinite(source_weight))
        or not np.all(np.isfinite(target_weight))
    ):
        raise ValueError("rotation score weights must be finite and positive")
    source_weight = source_weight / source_weight.sum()
    target_weight = target_weight / target_weight.sum()

    aligned = source @ rotation.T
    if source_features is None and target_features is None:
        source_query = aligned
        target_query = target
    elif source_features is None or target_features is None:
        raise ValueError("rotation score features must be provided together")
    else:
        source_values, target_values = _standardized_features(
            source_features, target_features, len(source), len(target)
        )
        source_query = np.hstack((aligned, feature_weight * source_values))
        target_query = np.hstack((target, feature_weight * target_values))
    forward = cKDTree(target_query).query(source_query)[0] ** 2
    reverse = cKDTree(source_query).query(target_query)[0] ** 2
    return _weighted_trimmed_mean(
        forward, source_weight, trim_fraction
    ) + _weighted_trimmed_mean(reverse, target_weight, trim_fraction)


def _descriptor_consistent_rotation(
    source: np.ndarray,
    target: np.ndarray,
    rotation: np.ndarray,
    source_features: np.ndarray | None,
    target_features: np.ndarray | None,
    feature_weight: float,
    fraction: float,
) -> tuple[np.ndarray, RotationRefinement | None]:
    if fraction == 0.0:
        return rotation, None
    if not 0.0 < fraction <= 1.0:
        raise ValueError("rotation_refinement_fraction must be zero or in (0, 1]")
    if source_features is None or target_features is None or feature_weight == 0.0:
        return rotation, None

    initial, _, _ = _feature_correspondences(
        source,
        target,
        rotation,
        source_features,
        target_features,
        feature_weight,
    )
    source_values, target_values = _standardized_features(
        source_features, target_features, len(source), len(target)
    )
    residuals = np.linalg.norm(source_values - target_values[initial], axis=1)
    retained_count = max(3, int(np.ceil(fraction * len(source))))
    retained = np.argsort(residuals, kind="stable")[:retained_count]

    covariance = source[retained].T @ target[initial[retained]]
    left, singular_values, right_transpose = np.linalg.svd(covariance)
    if singular_values[-1] <= 64.0 * np.finfo(float).eps * singular_values[0]:
        raise ValueError("descriptor-consistent rotation refinement is rank deficient")
    refined = right_transpose.T @ left.T
    if np.linalg.det(refined) < 0.0:
        right_transpose[-1] *= -1.0
        refined = right_transpose.T @ left.T
    if not np.allclose(refined.T @ refined, np.eye(3), atol=1e-8) or np.linalg.det(
        refined
    ) < 1.0 - 1e-8:
        raise RuntimeError("descriptor-consistent refinement returned an invalid rotation")
    update = refined @ rotation.T
    angular_update = float(
        np.arccos(np.clip((np.trace(update) - 1.0) / 2.0, -1.0, 1.0))
    )
    return refined, RotationRefinement(
        fraction=fraction,
        correspondence_count=len(source),
        retained_count=retained_count,
        descriptor_residual_threshold=float(residuals[retained[-1]]),
        angular_update=angular_update,
    )


def _symmetric_descriptor_rotation(
    source: np.ndarray,
    target: np.ndarray,
    rotation: np.ndarray,
    source_features: np.ndarray | None,
    target_features: np.ndarray | None,
    feature_weight: float,
    fraction: float,
) -> tuple[np.ndarray, RotationRefinement | None]:
    """Fit one SO(3) update from equally weighted forward and reverse pairs."""
    if fraction == 0.0:
        return rotation, None
    if not 0.0 < fraction <= 1.0:
        raise ValueError("rotation_refinement_fraction must be zero or in (0, 1]")
    if source_features is None or target_features is None or feature_weight == 0.0:
        return rotation, None

    source_values, target_values = _standardized_features(
        source_features, target_features, len(source), len(target)
    )
    aligned = source @ rotation.T
    source_query = np.hstack((aligned, feature_weight * source_values))
    target_query = np.hstack((target, feature_weight * target_values))
    forward = cKDTree(target_query).query(source_query)[1].astype(np.int64)
    reverse = cKDTree(source_query).query(target_query)[1].astype(np.int64)

    forward_residuals = np.linalg.norm(
        source_values - target_values[forward], axis=1
    )
    reverse_residuals = np.linalg.norm(
        target_values - source_values[reverse], axis=1
    )
    forward_count = max(3, int(np.ceil(fraction * len(source))))
    reverse_count = max(3, int(np.ceil(fraction * len(target))))
    forward_keep = np.argsort(forward_residuals, kind="stable")[:forward_count]
    reverse_keep = np.argsort(reverse_residuals, kind="stable")[:reverse_count]

    # Normalize the two covariance terms independently so neither sampling
    # direction dominates merely because it contains more vertices.
    covariance = (
        source[forward_keep].T @ target[forward[forward_keep]] / forward_count
        + source[reverse[reverse_keep]].T @ target[reverse_keep] / reverse_count
    )
    left, singular_values, right_transpose = np.linalg.svd(covariance)
    if singular_values[-1] <= 64.0 * np.finfo(float).eps * singular_values[0]:
        raise ValueError("symmetric descriptor refinement is rank deficient")
    refined = right_transpose.T @ left.T
    if np.linalg.det(refined) < 0.0:
        right_transpose[-1] *= -1.0
        refined = right_transpose.T @ left.T
    if not np.allclose(refined.T @ refined, np.eye(3), atol=1e-8) or np.linalg.det(
        refined
    ) < 1.0 - 1e-8:
        raise RuntimeError("symmetric descriptor refinement returned an invalid rotation")
    update = refined @ rotation.T
    angular_update = float(
        np.arccos(np.clip((np.trace(update) - 1.0) / 2.0, -1.0, 1.0))
    )
    return refined, RotationRefinement(
        fraction=fraction,
        correspondence_count=len(source) + len(target),
        retained_count=forward_count + reverse_count,
        descriptor_residual_threshold=float(
            max(
                forward_residuals[forward_keep[-1]],
                reverse_residuals[reverse_keep[-1]],
            )
        ),
        angular_update=angular_update,
    )


def _symmetric_cycle_retry(
    alignment: InertiaAlignment,
    source: np.ndarray,
    target: np.ndarray,
    source_features: np.ndarray | None,
    target_features: np.ndarray | None,
    feature_weight: float,
    fraction: float,
    current_rotation: np.ndarray,
    current_refinement: RotationRefinement | None,
    current_indices: np.ndarray,
    maximum_unique_target_fraction: float,
    *,
    shared_sampling_eligible: bool,
    source_surface_vertices: np.ndarray | None = None,
    target_surface_vertices: np.ndarray | None = None,
    source_faces: np.ndarray | None = None,
    target_faces: np.ndarray | None = None,
) -> tuple[np.ndarray, RotationRefinement | None]:
    """Retry all sign branches when the current density map visibly collapses.

    The trigger and selector are label-free.  A retry refines every inertia
    sign with equal forward/reverse Procrustes evidence, then maximizes dense
    nearest-neighbour two-cycle coverage with robust angular error as a stable
    tie-break. When both original surfaces are available, a conservative
    label-free geometry guard may override that branch: candidates must retain
    at least 90% of the best cycle score and lie within 2% of the best clipped
    edge-distortion score, improve 70%-trimmed proper-Procrustes residual by
    at least 15%, and improve the independently trimmed local-area residual by
    at least 5%. A second conservative shared-sampling tie-break uses the best
    70% local vertex-area matches and a 30% sparse rigid core, while requiring
    the dense fit not to worsen and the area residual to improve by at least
    5%. A zero threshold disables the additional work.
    """
    if not 0.0 <= maximum_unique_target_fraction <= 1.0:
        raise ValueError(
            "rotation_symmetric_cycle_retry_unique_fraction must be in [0, 1]"
        )
    if maximum_unique_target_fraction == 0.0:
        return current_rotation, current_refinement

    indices = np.asarray(current_indices, dtype=np.int64)
    if indices.ndim != 1 or len(indices) != len(source):
        raise ValueError("current correspondence map must match the source points")
    observed = float(len(np.unique(indices)) / len(indices))
    if current_refinement is None:
        if not shared_sampling_eligible or observed > maximum_unique_target_fraction:
            return current_rotation, None
        raise ValueError(
            "an activated symmetric cycle retry requires descriptor rotation "
            "refinement"
        )
    pre_retry = current_refinement.selected_candidate_index
    if pre_retry is None:
        pre_retry = alignment.selected_candidate_index
    inactive = replace(
        current_refinement,
        symmetric_cycle_retry_unique_fraction_threshold=(
            maximum_unique_target_fraction
        ),
        pre_retry_selected_candidate_index=pre_retry,
        observed_unique_target_fraction=observed,
        symmetric_cycle_retry_shared_sampling_eligible=shared_sampling_eligible,
        symmetric_cycle_retry_activated=False,
    )
    # Coverage bands dispatch from the incumbent map. A moderate-band surface
    # audit is therefore final even when its accepted proposal lands just
    # below the severe-collapse threshold; chaining a second selector would
    # violate the frozen rule that was actually audited.
    if current_refinement.surface_conflict_rescue_evaluated:
        return current_rotation, inactive
    if not shared_sampling_eligible or observed > maximum_unique_target_fraction:
        return current_rotation, inactive

    candidate_rotations = np.asarray(alignment.candidate_rotations, dtype=float)
    if candidate_rotations.shape != (4, 3, 3):
        raise RuntimeError("weighted E-Init omitted its four SO(3) candidates")
    target_tree = cKDTree(target)
    refined_rotations = []
    refinements = []
    angular_medians = []
    forward_unique_fractions = []
    reverse_unique_fractions = []
    mutual_fractions = []
    cycle_scores = []
    candidate_maps = []
    for candidate in candidate_rotations:
        refined, diagnostic = _symmetric_descriptor_rotation(
            source,
            target,
            candidate,
            source_features,
            target_features,
            feature_weight,
            fraction,
        )
        if diagnostic is None:
            raise ValueError(
                "symmetric cycle retry requires paired nonzero-weight features"
            )
        refined_rotations.append(refined)
        refinements.append(diagnostic)
        candidate_map, angular, _ = _feature_correspondences(
            source,
            target,
            refined,
            source_features,
            target_features,
            feature_weight,
        )
        candidate_maps.append(candidate_map)
        _, _, cycle = _bidirectional_correspondence_diagnostics(
            source, target, refined, target_tree=target_tree
        )
        angular_medians.append(float(np.median(angular)))
        forward_unique_fractions.append(cycle[0])
        reverse_unique_fractions.append(cycle[1])
        mutual_fractions.append(cycle[2])
        cycle_scores.append(cycle[3])

    angular_median_array = np.asarray(angular_medians)
    forward_unique_array = np.asarray(forward_unique_fractions)
    reverse_unique_array = np.asarray(reverse_unique_fractions)
    mutual_array = np.asarray(mutual_fractions)
    cycle_score_array = np.asarray(cycle_scores)
    selected = int(
        np.lexsort((angular_median_array, -cycle_score_array))[0]
    )
    cycle_selected = selected
    geometry_inputs = (
        source_surface_vertices,
        target_surface_vertices,
        source_faces,
        target_faces,
    )
    geometry_available = all(value is not None for value in geometry_inputs)
    if any(value is not None for value in geometry_inputs) and not geometry_available:
        raise ValueError(
            "surface geometry guard requires both surfaces and both face arrays"
        )
    edge_score_array = None
    procrustes_score_array = None
    sparse_procrustes_score_array = None
    area_score_array = None
    geometry_proposal = None
    geometry_switched = False
    pre_sampling_selected = None
    sampling_proposal = None
    sampling_switched = False
    pre_collapse_paired_selected = None
    collapse_paired_proposal = None
    collapse_paired_switched = False
    pre_collapse_charge_area_selected = None
    collapse_charge_area_proposal = None
    collapse_charge_area_evaluated = False
    collapse_charge_area_switched = False
    if geometry_available:
        assert source_surface_vertices is not None
        assert target_surface_vertices is not None
        assert source_faces is not None
        assert target_faces is not None
        edge_score_array, procrustes_score_array = _surface_geometry_sign_scores(
            source_surface_vertices,
            source_faces,
            target_surface_vertices,
            target_faces,
            candidate_maps,
        )
        sparse_procrustes_score_array, area_score_array = (
            _surface_sampling_sign_scores(
                source_surface_vertices,
                source_faces,
                target_surface_vertices,
                target_faces,
                candidate_maps,
            )
        )
        eligible = np.flatnonzero(
            (edge_score_array <= edge_score_array.min() * _SURFACE_GEOMETRY_EDGE_TOLERANCE)
            & (
                cycle_score_array
                >= cycle_score_array.max() * _SURFACE_GEOMETRY_CYCLE_RATIO
            )
        )
        if len(eligible):
            geometry_proposal = int(
                eligible[np.argmin(procrustes_score_array[eligible])]
            )
            if (
                geometry_proposal != cycle_selected
                and procrustes_score_array[geometry_proposal]
                <= procrustes_score_array[cycle_selected]
                * _SURFACE_GEOMETRY_PROCRUSTES_RATIO
                and area_score_array[geometry_proposal]
                <= area_score_array[cycle_selected]
                * _SURFACE_GEOMETRY_AREA_RATIO
            ):
                selected = geometry_proposal
                geometry_switched = True
        pre_sampling_selected = selected
        sampling_proposal = int(np.argmin(area_score_array))
        if (
            sampling_proposal != pre_sampling_selected
            and area_score_array[sampling_proposal]
            <= area_score_array[pre_sampling_selected]
            * _SURFACE_SAMPLING_AREA_RATIO
            and sparse_procrustes_score_array[sampling_proposal]
            <= sparse_procrustes_score_array[pre_sampling_selected]
            * _SURFACE_SAMPLING_SPARSE_PROCRUSTES_RATIO
            and procrustes_score_array[sampling_proposal]
            <= procrustes_score_array[pre_sampling_selected]
            * _SURFACE_SAMPLING_DENSE_PROCRUSTES_RATIO
            and edge_score_array[sampling_proposal]
            <= edge_score_array[pre_sampling_selected]
            * _SURFACE_SAMPLING_EDGE_RATIO
            and cycle_score_array[sampling_proposal]
            >= cycle_score_array[pre_sampling_selected]
            * _SURFACE_SAMPLING_CYCLE_RATIO
        ):
            selected = sampling_proposal
            sampling_switched = True
        pre_collapse_paired_selected = selected
        collapse_paired_proposal = _surface_collapse_paired_candidate(
            selected,
            edge_score_array,
            sparse_procrustes_score_array,
            procrustes_score_array,
            area_score_array,
            cycle_score_array,
        )
        if collapse_paired_proposal is not None:
            selected = collapse_paired_proposal
            collapse_paired_switched = True
        pre_collapse_charge_area_selected = selected
        charge_scores = current_refinement.candidate_scores
        collapse_charge_area_evaluated = bool(
            not collapse_paired_switched and charge_scores is not None
        )
        if collapse_charge_area_evaluated:
            assert charge_scores is not None
            collapse_charge_area_proposal = (
                _surface_collapse_charge_area_candidate(
                    selected,
                    charge_scores,
                    edge_score_array,
                    area_score_array,
                    cycle_score_array,
                )
            )
            if collapse_charge_area_proposal is not None:
                selected = collapse_charge_area_proposal
                collapse_charge_area_switched = True
    selection_policy = (
        "low-coverage symmetric forward/reverse refinement followed by "
        "maximum dense two-cycle coverage with robust angular tie-break"
        if not geometry_available
        else (
            "maximum dense two-cycle coverage, overridden only by the "
            "shared-surface 2%-edge/90%-cycle filter and at least 15% "
            "70%-trimmed proper-Procrustes and 5% local-area improvement, "
            "then by a shared-sampling area proposal only with 5% area, 10% "
            "sparse Procrustes, non-worse dense Procrustes, 2% edge, and 85% "
            "cycle guards"
        )
    )
    if collapse_paired_switched:
        selection_policy += (
            ", then by the v1 severe-collapse paired sign only with 35% "
            "dense and 19% sparse rigid-core improvement plus bounded edge, "
            "area, and cycle degradation"
        )
    if collapse_charge_area_switched:
        selection_policy += (
            ", then by the v1 severe-collapse charge/area sign only with 10% "
            "continuous-charge and 2% local-area improvement plus bounded "
            "edge and cycle degradation"
        )
    ordered_cycle = np.sort(cycle_score_array)
    chosen = refinements[selected]
    return refined_rotations[selected], replace(
        inactive,
        fraction=chosen.fraction,
        correspondence_count=chosen.correspondence_count,
        retained_count=chosen.retained_count,
        descriptor_residual_threshold=chosen.descriptor_residual_threshold,
        angular_update=chosen.angular_update,
        selected_candidate_index=selected,
        candidate_refined_rotations=np.asarray(refined_rotations),
        candidate_angular_updates=np.asarray(
            [diagnostic.angular_update for diagnostic in refinements]
        ),
        candidate_angular_medians=angular_median_array,
        candidate_forward_unique_fractions=forward_unique_array,
        candidate_reverse_unique_fractions=reverse_unique_array,
        candidate_mutual_fractions=mutual_array,
        candidate_cycle_scores=cycle_score_array,
        candidate_cycle_margin=float(ordered_cycle[-1] - ordered_cycle[-2]),
        score_measure=(
            "dense centered-vertex bidirectional cycle coverage"
            if not geometry_available
            else (
                "dense centered-vertex bidirectional cycle coverage with "
                "label-free original-surface geometry guard"
            )
        ),
        selection_policy=selection_policy,
        candidate_recovery_ratio=None,
        symmetric_cycle_retry_activated=True,
        candidate_surface_edge_scores=edge_score_array,
        candidate_surface_procrustes_scores=procrustes_score_array,
        candidate_surface_sparse_procrustes_scores=(
            sparse_procrustes_score_array
        ),
        candidate_surface_area_scores=area_score_array,
        surface_geometry_guard_edge_tolerance=(
            _SURFACE_GEOMETRY_EDGE_TOLERANCE if geometry_available else None
        ),
        surface_geometry_guard_cycle_ratio=(
            _SURFACE_GEOMETRY_CYCLE_RATIO if geometry_available else None
        ),
        surface_geometry_guard_procrustes_ratio=(
            _SURFACE_GEOMETRY_PROCRUSTES_RATIO if geometry_available else None
        ),
        surface_geometry_guard_area_ratio=(
            _SURFACE_GEOMETRY_AREA_RATIO if geometry_available else None
        ),
        pre_geometry_guard_selected_candidate_index=(
            cycle_selected if geometry_available else None
        ),
        surface_geometry_guard_proposed_candidate_index=geometry_proposal,
        surface_geometry_guard_evaluated=geometry_available,
        surface_geometry_guard_switched=geometry_switched,
        surface_sampling_area_ratio=(
            _SURFACE_SAMPLING_AREA_RATIO if geometry_available else None
        ),
        surface_sampling_sparse_procrustes_ratio=(
            _SURFACE_SAMPLING_SPARSE_PROCRUSTES_RATIO
            if geometry_available
            else None
        ),
        surface_sampling_dense_procrustes_ratio=(
            _SURFACE_SAMPLING_DENSE_PROCRUSTES_RATIO
            if geometry_available
            else None
        ),
        surface_sampling_edge_ratio=(
            _SURFACE_SAMPLING_EDGE_RATIO if geometry_available else None
        ),
        surface_sampling_cycle_ratio=(
            _SURFACE_SAMPLING_CYCLE_RATIO if geometry_available else None
        ),
        pre_surface_sampling_guard_selected_candidate_index=(
            pre_sampling_selected
        ),
        surface_sampling_guard_proposed_candidate_index=sampling_proposal,
        surface_sampling_guard_evaluated=geometry_available,
        surface_sampling_guard_switched=sampling_switched,
        surface_collapse_paired_selector_version=(
            _SURFACE_COLLAPSE_PAIRED_SELECTOR_VERSION
            if geometry_available
            else None
        ),
        surface_collapse_paired_edge_ratio=(
            _SURFACE_COLLAPSE_PAIRED_EDGE_RATIO if geometry_available else None
        ),
        surface_collapse_paired_sparse_procrustes_ratio=(
            _SURFACE_COLLAPSE_PAIRED_SPARSE_PROCRUSTES_RATIO
            if geometry_available
            else None
        ),
        surface_collapse_paired_dense_procrustes_ratio=(
            _SURFACE_COLLAPSE_PAIRED_DENSE_PROCRUSTES_RATIO
            if geometry_available
            else None
        ),
        surface_collapse_paired_area_ratio=(
            _SURFACE_COLLAPSE_PAIRED_AREA_RATIO if geometry_available else None
        ),
        surface_collapse_paired_cycle_ratio=(
            _SURFACE_COLLAPSE_PAIRED_CYCLE_RATIO if geometry_available else None
        ),
        pre_surface_collapse_paired_selected_candidate_index=(
            pre_collapse_paired_selected
        ),
        surface_collapse_paired_proposed_candidate_index=(
            collapse_paired_proposal
        ),
        surface_collapse_paired_evaluated=geometry_available,
        surface_collapse_paired_switched=collapse_paired_switched,
        surface_collapse_charge_area_selector_version=(
            _SURFACE_COLLAPSE_CHARGE_AREA_SELECTOR_VERSION
            if geometry_available
            else None
        ),
        surface_collapse_charge_area_charge_ratio=(
            _SURFACE_COLLAPSE_CHARGE_AREA_CHARGE_RATIO
            if geometry_available
            else None
        ),
        surface_collapse_charge_area_edge_ratio=(
            _SURFACE_COLLAPSE_CHARGE_AREA_EDGE_RATIO
            if geometry_available
            else None
        ),
        surface_collapse_charge_area_area_ratio=(
            _SURFACE_COLLAPSE_CHARGE_AREA_AREA_RATIO
            if geometry_available
            else None
        ),
        surface_collapse_charge_area_cycle_ratio=(
            _SURFACE_COLLAPSE_CHARGE_AREA_CYCLE_RATIO
            if geometry_available
            else None
        ),
        pre_surface_collapse_charge_area_selected_candidate_index=(
            pre_collapse_charge_area_selected
        ),
        surface_collapse_charge_area_proposed_candidate_index=(
            collapse_charge_area_proposal
        ),
        surface_collapse_charge_area_evaluated=(
            collapse_charge_area_evaluated
        ),
        surface_collapse_charge_area_switched=collapse_charge_area_switched,
    )


def _refine_rotation_candidates(
    alignment: InertiaAlignment,
    refinement_source: np.ndarray,
    refinement_target: np.ndarray,
    refinement_source_features: np.ndarray | None,
    refinement_target_features: np.ndarray | None,
    correspondence_feature_weight: float,
    fraction: float,
    candidate_rescore_margin: float,
    *,
    candidate_recovery_margin: float = 5e-3,
    candidate_recovery_ratio: float = 0.75,
    candidate_rescore_policy: str = "charge",
    score_source: np.ndarray,
    score_target: np.ndarray,
    score_source_weights: np.ndarray,
    score_target_weights: np.ndarray,
    score_source_features: np.ndarray | None,
    score_target_features: np.ndarray | None,
    score_feature_weight: float,
    trim_fraction: float,
    score_measure: str,
    shared_sampling_eligible: bool = False,
    source_surface_vertices: np.ndarray | None = None,
    target_surface_vertices: np.ndarray | None = None,
    source_faces: np.ndarray | None = None,
    target_faces: np.ndarray | None = None,
    surface_conflict_rescue_minimum_unique_fraction: float = 0.0,
    surface_conflict_rescue_unique_fraction: float = 0.0,
) -> tuple[np.ndarray, RotationRefinement | None]:
    """Refine one clear sign branch, or re-score all four when ambiguous."""
    if candidate_rescore_margin < 0.0:
        raise ValueError("rotation_candidate_rescore_margin must be non-negative")
    if candidate_recovery_margin < 0.0:
        raise ValueError("rotation_candidate_recovery_margin must be non-negative")
    if not 0.0 < candidate_recovery_ratio <= 1.0:
        raise ValueError("rotation_candidate_recovery_ratio must be in (0, 1]")
    if candidate_rescore_policy not in {"charge", "shared-sampling-cycle"}:
        raise ValueError(
            "rotation_candidate_rescore_policy must be 'charge' or "
            "'shared-sampling-cycle'"
        )
    if not 0.0 <= surface_conflict_rescue_minimum_unique_fraction <= 1.0:
        raise ValueError(
            "surface conflict rescue minimum unique fraction must be in [0, 1]"
        )
    if not 0.0 <= surface_conflict_rescue_unique_fraction <= 1.0:
        raise ValueError("surface conflict rescue unique fraction must be in [0, 1]")
    if (
        surface_conflict_rescue_unique_fraction > 0.0
        and surface_conflict_rescue_unique_fraction
        < surface_conflict_rescue_minimum_unique_fraction
    ):
        raise ValueError(
            "surface conflict rescue maximum unique fraction must not be below "
            "its minimum"
        )
    geometry_inputs = (
        source_surface_vertices,
        target_surface_vertices,
        source_faces,
        target_faces,
    )
    geometry_available = all(value is not None for value in geometry_inputs)
    if any(value is not None for value in geometry_inputs) and not geometry_available:
        raise ValueError(
            "surface conflict rescue requires both surfaces and both face arrays"
        )
    if (
        candidate_rescore_policy == "shared-sampling-cycle"
        and len(refinement_source) != len(refinement_target)
    ):
        raise ValueError(
            "shared-sampling cycle selection requires equal source and target "
            "sample counts"
        )
    if fraction == 0.0:
        return alignment.rotation, None
    if not 0.0 < fraction <= 1.0:
        raise ValueError("rotation_refinement_fraction must be zero or in (0, 1]")
    if (
        refinement_source_features is None
        or refinement_target_features is None
        or correspondence_feature_weight == 0.0
    ):
        return alignment.rotation, None

    charge_rescore = (
        alignment.score_mode == "nearest"
        and candidate_rescore_margin > 0.0
        and alignment.candidate_margin <= candidate_rescore_margin
    )
    recovery_audit = (
        alignment.score_mode == "nearest"
        and candidate_recovery_margin > 0.0
        and alignment.candidate_margin <= candidate_recovery_margin
    )
    coverage_conflict_audit = False
    if not charge_rescore and not recovery_audit:
        refined, diagnostic = _descriptor_consistent_rotation(
            refinement_source,
            refinement_target,
            alignment.rotation,
            refinement_source_features,
            refinement_target_features,
            correspondence_feature_weight,
            fraction,
        )
        if diagnostic is None:
            raise RuntimeError("descriptor rotation refinement omitted diagnostics")
        single_branch = RotationRefinement(
            fraction=diagnostic.fraction,
            correspondence_count=diagnostic.correspondence_count,
            retained_count=diagnostic.retained_count,
            descriptor_residual_threshold=(
                diagnostic.descriptor_residual_threshold
            ),
            angular_update=diagnostic.angular_update,
            initial_candidate_index=alignment.selected_candidate_index,
            selected_candidate_index=alignment.selected_candidate_index,
            score_measure=(
                "initial alignment score; score mode or candidate margin did "
                "not activate post-refinement candidate auditing"
            ),
            selection_policy="refine the initially selected sign branch",
            candidate_rescore_margin_threshold=candidate_rescore_margin,
            candidate_recovery_margin_threshold=candidate_recovery_margin,
            candidate_recovery_ratio_threshold=candidate_recovery_ratio,
        )
        if (
            surface_conflict_rescue_unique_fraction > 0.0
            and shared_sampling_eligible
            and geometry_available
        ):
            initial_map = _feature_correspondences(
                refinement_source,
                refinement_target,
                refined,
                refinement_source_features,
                refinement_target_features,
                correspondence_feature_weight,
            )[0]
            initial_unique_fraction = float(
                len(np.unique(initial_map)) / len(initial_map)
            )
            coverage_conflict_audit = bool(
                initial_unique_fraction
                > surface_conflict_rescue_minimum_unique_fraction
                and initial_unique_fraction
                <= surface_conflict_rescue_unique_fraction
            )
        if not coverage_conflict_audit:
            return refined, single_branch

    candidate_rotations = np.asarray(alignment.candidate_rotations, dtype=float)
    if candidate_rotations.shape != (4, 3, 3):
        raise RuntimeError("weighted E-Init omitted its four SO(3) candidates")
    refined_rotations = []
    refinements = []
    scores = []
    angular_medians = []
    forward_unique_fractions = []
    reverse_unique_fractions = []
    mutual_fractions = []
    cycle_scores = []
    candidate_maps = []
    target_tree = cKDTree(refinement_target)
    for candidate in candidate_rotations:
        refined, diagnostic = _descriptor_consistent_rotation(
            refinement_source,
            refinement_target,
            candidate,
            refinement_source_features,
            refinement_target_features,
            correspondence_feature_weight,
            fraction,
        )
        if diagnostic is None:
            raise RuntimeError("descriptor candidate refinement omitted diagnostics")
        refined_rotations.append(refined)
        refinements.append(diagnostic)
        candidate_map, angular, _ = _feature_correspondences(
            refinement_source,
            refinement_target,
            refined,
            refinement_source_features,
            refinement_target_features,
            correspondence_feature_weight,
        )
        candidate_maps.append(candidate_map)
        _, _, cycle = _bidirectional_correspondence_diagnostics(
            refinement_source,
            refinement_target,
            refined,
            target_tree=target_tree,
        )
        angular_medians.append(float(np.median(angular)))
        forward_unique_fractions.append(cycle[0])
        reverse_unique_fractions.append(cycle[1])
        mutual_fractions.append(cycle[2])
        cycle_scores.append(cycle[3])
        scores.append(
            _symmetric_rotation_score(
                score_source,
                score_target,
                refined,
                score_source_weights,
                score_target_weights,
                score_source_features,
                score_target_features,
                score_feature_weight,
                trim_fraction,
            )
        )
    score_array = np.asarray(scores)
    angular_median_array = np.asarray(angular_medians)
    forward_unique_array = np.asarray(forward_unique_fractions)
    reverse_unique_array = np.asarray(reverse_unique_fractions)
    mutual_array = np.asarray(mutual_fractions)
    cycle_score_array = np.asarray(cycle_scores)
    initial = alignment.selected_candidate_index
    recovery_candidate = int(np.argmin(angular_median_array))
    initial_angular_median = float(angular_median_array[initial])
    recovery_ratio = float(
        angular_median_array[recovery_candidate]
        / max(initial_angular_median, np.finfo(float).tiny)
    )
    if charge_rescore:
        if candidate_rescore_policy == "charge":
            selected = int(np.argmin(score_array))
            selection_policy = "minimum continuous symmetric charge score"
        else:
            selected = int(np.lexsort((score_array, -cycle_score_array))[0])
            selection_policy = (
                "maximum bidirectional cycle coverage with continuous "
                "symmetric charge score tie-break"
            )
    elif coverage_conflict_audit:
        selected = initial
        recovery_ratio = None
        selection_policy = (
            "retain the clear-margin initial sign branch while low unique-target "
            "coverage activates the shared-surface conflict audit"
        )
    else:
        recovery_ratios = angular_median_array / max(
            initial_angular_median, np.finfo(float).tiny
        )
        eligible = np.flatnonzero(
            (np.arange(len(candidate_rotations)) != initial)
            & (recovery_ratios <= candidate_recovery_ratio)
        )
        if len(eligible):
            order = np.lexsort(
                (angular_median_array[eligible], -cycle_score_array[eligible])
            )
            selected = int(eligible[order[0]])
            recovery_ratio = float(recovery_ratios[selected])
        else:
            selected = initial
    if coverage_conflict_audit:
        pass
    elif not charge_rescore and selected != initial:
        selection_policy = (
            "robust angular-gated recovery by maximum bidirectional cycle "
            "coverage with angular tie-break"
        )
    elif not charge_rescore:
        selection_policy = (
            "retain the initial sign branch; robust angular recovery did not "
            "clear its improvement threshold"
        )
    pre_conflict_selected = selected
    conflict_observed = float(
        len(np.unique(candidate_maps[selected])) / len(candidate_maps[selected])
    )
    intrinsic_edge_scores = None
    one_ring_metric_scores = None
    symmetric_descriptor_scores = None
    conflict_surface_edge_scores = None
    conflict_surface_procrustes_scores = None
    conflict_surface_sparse_procrustes_scores = None
    conflict_surface_area_scores = None
    conflict_unique_target_fractions = None
    conflict_proposal = None
    conflict_path = None
    conflict_v1_path = None
    conflict_v1_raw_paths: tuple[str, ...] = ()
    conflict_v2_path = None
    conflict_v2_raw_paths: tuple[str, ...] = ()
    conflict_unique_target_ratio = None
    conflict_evaluated = False
    conflict_switched = False
    conflict_eligible = (
        surface_conflict_rescue_unique_fraction > 0.0
        and shared_sampling_eligible
        and geometry_available
        and conflict_observed > surface_conflict_rescue_minimum_unique_fraction
        and conflict_observed <= surface_conflict_rescue_unique_fraction
    )
    if conflict_eligible:
        assert refinement_source_features is not None
        assert refinement_target_features is not None
        assert source_surface_vertices is not None
        assert target_surface_vertices is not None
        assert source_faces is not None
        assert target_faces is not None
        reverse_maps = [
            _feature_correspondences(
                refinement_target,
                refinement_source,
                candidate.T,
                refinement_target_features,
                refinement_source_features,
                correspondence_feature_weight,
            )[0]
            for candidate in refined_rotations
        ]
        (
            intrinsic_edge_scores,
            one_ring_metric_scores,
            symmetric_descriptor_scores,
            conflict_surface_edge_scores,
            conflict_surface_procrustes_scores,
            conflict_surface_sparse_procrustes_scores,
            conflict_surface_area_scores,
        ) = _surface_conflict_sign_scores(
            source_surface_vertices,
            source_faces,
            target_surface_vertices,
            target_faces,
            refinement_source_features,
            refinement_target_features,
            candidate_maps,
            reverse_maps,
        )
        conflict_evaluated = True
        conflict_unique_target_fractions = np.asarray(
            [len(np.unique(mapping)) / len(mapping) for mapping in candidate_maps]
        )
        decision = _surface_conflict_rule_v5_decision(
            pre_conflict_selected,
            intrinsic_edge_scores,
            one_ring_metric_scores,
            symmetric_descriptor_scores,
            angular_median_array,
            conflict_surface_edge_scores,
            conflict_surface_sparse_procrustes_scores,
            conflict_surface_procrustes_scores,
            conflict_surface_area_scores,
            conflict_unique_target_fractions,
            conflict_observed,
        )
        conflict_proposal = decision.proposal
        conflict_v1_path = decision.v1_path
        conflict_v1_raw_paths = decision.v1_raw_paths
        conflict_v2_path = decision.v2_path
        conflict_v2_raw_paths = decision.v2_raw_paths
        conflict_unique_target_ratio = decision.unique_target_ratio
        if decision.selected_path is not None:
            selected = conflict_proposal
            conflict_switched = True
            conflict_path = decision.selected_path
            selection_policy = (
                f"{selection_policy}, overridden by v5 shared-surface conflict "
                "selector with paired sparse-geometry guards"
            )
            score_measure = (
                f"{score_measure} with bidirectional local surface evidence "
                "and forward unique-target retention"
            )
    ordered = np.sort(score_array)
    ordered_cycle = np.sort(cycle_score_array)
    chosen = refinements[selected]
    return refined_rotations[selected], RotationRefinement(
        fraction=chosen.fraction,
        correspondence_count=chosen.correspondence_count,
        retained_count=chosen.retained_count,
        descriptor_residual_threshold=chosen.descriptor_residual_threshold,
        angular_update=chosen.angular_update,
        initial_candidate_index=alignment.selected_candidate_index,
        selected_candidate_index=selected,
        candidate_scores=score_array,
        candidate_refined_rotations=np.asarray(refined_rotations),
        candidate_margin=float(ordered[1] - ordered[0]),
        candidate_angular_updates=np.asarray(
            [diagnostic.angular_update for diagnostic in refinements]
        ),
        candidate_angular_medians=angular_median_array,
        candidate_forward_unique_fractions=forward_unique_array,
        candidate_reverse_unique_fractions=reverse_unique_array,
        candidate_mutual_fractions=mutual_array,
        candidate_cycle_scores=cycle_score_array,
        candidate_cycle_margin=float(ordered_cycle[-1] - ordered_cycle[-2]),
        score_measure=score_measure,
        selection_policy=selection_policy,
        candidate_rescore_margin_threshold=candidate_rescore_margin,
        candidate_recovery_margin_threshold=candidate_recovery_margin,
        candidate_recovery_ratio_threshold=candidate_recovery_ratio,
        candidate_recovery_ratio=recovery_ratio,
        surface_conflict_rescue_minimum_unique_fraction_threshold=(
            surface_conflict_rescue_minimum_unique_fraction
        ),
        surface_conflict_rescue_unique_fraction_threshold=(
            surface_conflict_rescue_unique_fraction
        ),
        surface_conflict_rescue_shared_sampling_eligible=shared_sampling_eligible,
        surface_conflict_rescue_observed_unique_target_fraction=conflict_observed,
        candidate_surface_intrinsic_edge_scores=intrinsic_edge_scores,
        candidate_surface_one_ring_metric_scores=one_ring_metric_scores,
        candidate_symmetric_descriptor_residual_scores=(
            symmetric_descriptor_scores
        ),
        candidate_conflict_surface_edge_scores=conflict_surface_edge_scores,
        candidate_conflict_surface_procrustes_scores=(
            conflict_surface_procrustes_scores
        ),
        candidate_conflict_surface_sparse_procrustes_scores=(
            conflict_surface_sparse_procrustes_scores
        ),
        candidate_surface_area_scores=conflict_surface_area_scores,
        candidate_surface_conflict_unique_target_fractions=(
            conflict_unique_target_fractions
        ),
        surface_conflict_intrinsic_edge_ratio=(
            _SURFACE_CONFLICT_INTRINSIC_EDGE_RATIO if conflict_evaluated else None
        ),
        surface_conflict_descriptor_disagreement_ratio=(
            _SURFACE_CONFLICT_DESCRIPTOR_DISAGREEMENT_RATIO
            if conflict_evaluated
            else None
        ),
        surface_conflict_angular_ratio=(
            _SURFACE_CONFLICT_ANGULAR_RATIO if conflict_evaluated else None
        ),
        surface_conflict_surface_edge_ratio=(
            _SURFACE_CONFLICT_SURFACE_EDGE_RATIO if conflict_evaluated else None
        ),
        surface_consensus_intrinsic_edge_ratio=(
            _SURFACE_CONSENSUS_INTRINSIC_EDGE_RATIO
            if conflict_evaluated
            else None
        ),
        surface_consensus_descriptor_ratio=(
            _SURFACE_CONSENSUS_DESCRIPTOR_RATIO if conflict_evaluated else None
        ),
        surface_consensus_angular_ratio=(
            _SURFACE_CONSENSUS_ANGULAR_RATIO if conflict_evaluated else None
        ),
        surface_consensus_surface_edge_ratio=(
            _SURFACE_CONSENSUS_SURFACE_EDGE_RATIO
            if conflict_evaluated
            else None
        ),
        surface_consensus_sparse_procrustes_ratio=(
            _SURFACE_CONSENSUS_SPARSE_PROCRUSTES_RATIO
            if conflict_evaluated
            else None
        ),
        surface_consensus_dense_procrustes_ratio=(
            _SURFACE_CONSENSUS_DENSE_PROCRUSTES_RATIO
            if conflict_evaluated
            else None
        ),
        surface_conflict_selector_version=(
            _SURFACE_CONFLICT_SELECTOR_VERSION if conflict_evaluated else None
        ),
        surface_conflict_v1_path=conflict_v1_path,
        surface_conflict_v1_raw_paths=conflict_v1_raw_paths,
        surface_conflict_v2_path=conflict_v2_path,
        surface_conflict_v2_raw_paths=conflict_v2_raw_paths,
        surface_conflict_balanced_descriptor_ratio=(
            _SURFACE_CONFLICT_BALANCED_DESCRIPTOR_RATIO
            if conflict_evaluated
            else None
        ),
        surface_conflict_balanced_sparse_procrustes_ratio=(
            _SURFACE_CONFLICT_BALANCED_SPARSE_PROCRUSTES_RATIO
            if conflict_evaluated
            else None
        ),
        surface_conflict_balanced_dense_procrustes_ratio=(
            _SURFACE_CONFLICT_BALANCED_DENSE_PROCRUSTES_RATIO
            if conflict_evaluated
            else None
        ),
        surface_conflict_strong_dense_one_ring_ratio=(
            _SURFACE_CONFLICT_STRONG_DENSE_ONE_RING_RATIO
            if conflict_evaluated
            else None
        ),
        surface_conflict_strong_dense_descriptor_ratio=(
            _SURFACE_CONFLICT_STRONG_DENSE_DESCRIPTOR_RATIO
            if conflict_evaluated
            else None
        ),
        surface_conflict_strong_dense_procrustes_ratio=(
            _SURFACE_CONFLICT_STRONG_DENSE_PROCRUSTES_RATIO
            if conflict_evaluated
            else None
        ),
        surface_conflict_minimum_unique_target_ratio=(
            _SURFACE_CONFLICT_MINIMUM_UNIQUE_TARGET_RATIO
            if conflict_evaluated
            else None
        ),
        surface_conflict_observed_unique_target_ratio=(
            conflict_unique_target_ratio
        ),
        pre_surface_conflict_rescue_selected_candidate_index=(
            pre_conflict_selected if conflict_evaluated else None
        ),
        surface_conflict_rescue_proposed_candidate_index=conflict_proposal,
        surface_conflict_rescue_path=conflict_path,
        surface_conflict_rescue_evaluated=conflict_evaluated,
        surface_conflict_rescue_switched=conflict_switched,
    )


def register_spherical_maps(
    src_points: np.ndarray,
    dst_points: np.ndarray,
    *,
    src_weights: np.ndarray | None = None,
    dst_weights: np.ndarray | None = None,
    src_features: np.ndarray | None = None,
    dst_features: np.ndarray | None = None,
    feature_weight: float = 0.25,
    correspondence_feature_weight: float = 1.0,
    trim_fraction: float = 1.0,
    alignment_score_mode: str = "nearest",
    rotation_refinement_fraction: float = 0.7,
    rotation_candidate_rescore_margin: float = 1e-3,
    rotation_candidate_recovery_margin: float = 5e-3,
    rotation_candidate_recovery_ratio: float = 0.75,
    rotation_candidate_rescore_policy: str = "charge",
    rotation_symmetric_cycle_retry_unique_fraction: float = 0.0,
    centering_tolerance: float = 1e-10,
) -> RegistrationResult:
    """Canonically center and align two point measures on S².

    If the two inputs differ by a Möbius map, conformal centering reduces that
    ambiguity to a proper rotation. ``einit`` resolves the rotation and its
    discrete sign ambiguity. When features are supplied, the selected branch
    receives one descriptor-consistent rotation update. A very small initial
    margin activates charge re-scoring of all four branches; a wider audit band
    permits a different branch only after a conservative robust-angular
    improvement. An opt-in low-coverage threshold can retry every sign using
    symmetric forward/reverse refinement and dense two-cycle coverage.
    ``src_to_dst`` then uses nearest neighbours in augmented sphere-and-feature
    coordinates while
    ``geometric_src_to_dst`` records the sphere-only result.
    """
    source = _unit(src_points, "src_points")
    target = _unit(dst_points, "dst_points")
    src_centered = mobius_center(
        source, src_weights, tolerance=centering_tolerance
    )
    dst_centered = mobius_center(
        target, dst_weights, tolerance=centering_tolerance
    )
    if not src_centered.converged or not dst_centered.converged:
        raise RuntimeError("conformal centering failed to converge")

    use_features = src_features is not None or dst_features is not None
    if use_features and (src_features is None or dst_features is None):
        raise ValueError("src_features and dst_features must be provided together")
    alignment = _align(
        src_centered.points,
        dst_centered.points,
        source_weights=(np.ones(len(source)) if src_weights is None else src_weights),
        target_weights=(np.ones(len(target)) if dst_weights is None else dst_weights),
        src_features=src_features,
        dst_features=dst_features,
        feature_weight=feature_weight,
        trim_fraction=trim_fraction,
        alignment_score_mode=alignment_score_mode,
    )
    source_score_weights = (
        np.ones(len(source)) if src_weights is None else np.asarray(src_weights)
    )
    target_score_weights = (
        np.ones(len(target)) if dst_weights is None else np.asarray(dst_weights)
    )
    rotation, refinement = _refine_rotation_candidates(
        alignment,
        src_centered.points,
        dst_centered.points,
        src_features,
        dst_features,
        correspondence_feature_weight,
        rotation_refinement_fraction,
        rotation_candidate_rescore_margin,
        candidate_recovery_margin=rotation_candidate_recovery_margin,
        candidate_recovery_ratio=rotation_candidate_recovery_ratio,
        candidate_rescore_policy=rotation_candidate_rescore_policy,
        score_source=src_centered.points,
        score_target=dst_centered.points,
        score_source_weights=source_score_weights,
        score_target_weights=target_score_weights,
        score_source_features=src_features,
        score_target_features=dst_features,
        score_feature_weight=feature_weight,
        trim_fraction=trim_fraction,
        score_measure="centered input point charge",
    )
    indices, angular, geometric = _feature_correspondences(
        src_centered.points,
        dst_centered.points,
        rotation,
        src_features,
        dst_features,
        correspondence_feature_weight,
    )
    rotation, refinement = _symmetric_cycle_retry(
        alignment,
        src_centered.points,
        dst_centered.points,
        src_features,
        dst_features,
        correspondence_feature_weight,
        rotation_refinement_fraction,
        rotation,
        refinement,
        indices,
        rotation_symmetric_cycle_retry_unique_fraction,
        shared_sampling_eligible=len(source) == len(target),
    )
    if refinement is not None and refinement.symmetric_cycle_retry_activated:
        indices, angular, geometric = _feature_correspondences(
            src_centered.points,
            dst_centered.points,
            rotation,
            src_features,
            dst_features,
            correspondence_feature_weight,
        )
    return RegistrationResult(
        rotation=rotation,
        source_features=src_features,
        target_features=dst_features,
        correspondence_feature_weight=correspondence_feature_weight,
        src_to_dst=indices,
        angular_distances=angular,
        source_sphere=src_centered.points,
        target_sphere=dst_centered.points,
        alignment=alignment,
        geometric_src_to_dst=geometric,
        rotation_refinement=refinement,
    )


def register_parameterizations(
    source: ParameterizationResult,
    target: ParameterizationResult,
    dst_vertices: np.ndarray | None = None,
    *,
    src_vertices: np.ndarray | None = None,
    feature_weight: float = 0.25,
    correspondence_feature_weight: float = 1.0,
    trim_fraction: float = 1.0,
    alignment_score_mode: str = "nearest",
    rotation_refinement_fraction: float = 0.7,
    rotation_candidate_rescore_margin: float = 1e-3,
    rotation_candidate_recovery_margin: float = 5e-3,
    rotation_candidate_recovery_ratio: float = 0.75,
    rotation_candidate_rescore_policy: str = "charge",
    rotation_symmetric_cycle_retry_unique_fraction: float = 0.0,
    rotation_surface_conflict_rescue_unique_fraction: float = 0.0,
    compute_surface_transfer: bool = True,
) -> RegistrationResult:
    """Register two already-computed Full REYA parameterizations.

    The returned ``src_to_dst`` uses spherical position and standardized log
    conformal scale. ``surface_transfer`` is instead a smooth barycentric map
    induced solely by the aligned spherical triangulation. Keeping both makes
    the pointwise density gain and the continuous-map limitation auditable.

    This boundary keeps uniformization timing separate from registration in
    reproducibility runners without duplicating any correspondence logic.
    ``rotation_symmetric_cycle_retry_unique_fraction`` is disabled at zero.
    A positive value can activate only when both parameterizations have the
    same vertex population and canonical unoriented indexed triangles. When
    both ``src_vertices`` and ``dst_vertices`` are supplied, the activated
    retry also applies the conservative original-surface geometry guard.
    An independent ``rotation_surface_conflict_rescue_unique_fraction`` can
    audit moderately collapsed, already-computed directional candidates using
    bidirectional local surface evidence. The frozen v3 selector also requires
    the proposal to retain at least 98% of the incumbent's unique target
    coverage. It is likewise restricted to exact shared connectivity and
    requires both original surfaces. The threshold was developed post-hoc on
    registered FAUST and is opt-in pending its registered-SCAPE holdout.
    """
    if (
        source.charge_points is None
        or source.charge_weights is None
        or source.charge_features is None
        or target.charge_points is None
        or target.charge_weights is None
        or target.charge_features is None
    ):
        raise RuntimeError("parameterization did not return its alignment charge")
    shared_sampling_eligible = _same_sampling_connectivity(
        source.faces,
        target.faces,
        len(source.sphere_vertices),
        len(target.sphere_vertices),
    )
    # The charge proposes and scores the four global sign branches. A fixed
    # descriptor-consistent vertex pass updates the selected branch, or all
    # four when the initial margin is ambiguous; no benchmark labels enter.
    alignment = _align(
        source.charge_points,
        target.charge_points,
        source_weights=source.charge_weights,
        target_weights=target.charge_weights,
        src_features=source.charge_features[:, None],
        dst_features=target.charge_features[:, None],
        feature_weight=feature_weight,
        trim_fraction=trim_fraction,
        alignment_score_mode=alignment_score_mode,
    )
    rotation, refinement = _refine_rotation_candidates(
        alignment,
        source.sphere_vertices,
        target.sphere_vertices,
        source.vertex_log_scale[:, None],
        target.vertex_log_scale[:, None],
        correspondence_feature_weight,
        rotation_refinement_fraction,
        rotation_candidate_rescore_margin,
        candidate_recovery_margin=rotation_candidate_recovery_margin,
        candidate_recovery_ratio=rotation_candidate_recovery_ratio,
        candidate_rescore_policy=rotation_candidate_rescore_policy,
        score_source=source.charge_points,
        score_target=target.charge_points,
        score_source_weights=source.charge_weights,
        score_target_weights=target.charge_weights,
        score_source_features=source.charge_features[:, None],
        score_target_features=target.charge_features[:, None],
        score_feature_weight=feature_weight,
        trim_fraction=trim_fraction,
        score_measure="continuous original-area parameterization charge",
        shared_sampling_eligible=shared_sampling_eligible,
        source_surface_vertices=src_vertices,
        target_surface_vertices=(dst_vertices if src_vertices is not None else None),
        source_faces=(source.faces if src_vertices is not None else None),
        target_faces=(target.faces if src_vertices is not None else None),
        surface_conflict_rescue_minimum_unique_fraction=(
            rotation_symmetric_cycle_retry_unique_fraction
        ),
        surface_conflict_rescue_unique_fraction=(
            rotation_surface_conflict_rescue_unique_fraction
        ),
    )
    indices, angular, geometric = _feature_correspondences(
        source.sphere_vertices,
        target.sphere_vertices,
        rotation,
        source.vertex_log_scale[:, None],
        target.vertex_log_scale[:, None],
        correspondence_feature_weight,
    )
    rotation, refinement = _symmetric_cycle_retry(
        alignment,
        source.sphere_vertices,
        target.sphere_vertices,
        source.vertex_log_scale[:, None],
        target.vertex_log_scale[:, None],
        correspondence_feature_weight,
        rotation_refinement_fraction,
        rotation,
        refinement,
        indices,
        rotation_symmetric_cycle_retry_unique_fraction,
        shared_sampling_eligible=shared_sampling_eligible,
        source_surface_vertices=src_vertices,
        target_surface_vertices=(dst_vertices if src_vertices is not None else None),
        source_faces=(source.faces if src_vertices is not None else None),
        target_faces=(target.faces if src_vertices is not None else None),
    )
    if refinement is not None and refinement.symmetric_cycle_retry_activated:
        indices, angular, geometric = _feature_correspondences(
            source.sphere_vertices,
            target.sphere_vertices,
            rotation,
            source.vertex_log_scale[:, None],
            target.vertex_log_scale[:, None],
            correspondence_feature_weight,
        )
    transfer = None
    if compute_surface_transfer:
        if dst_vertices is None:
            raise ValueError(
                "dst_vertices are required when compute_surface_transfer is true"
            )
        if target.precenter_sphere_vertices is None:
            raise RuntimeError("target parameterization omitted its certified base mesh")
        centered_queries = source.sphere_vertices @ rotation.T
        precenter_queries, _ = apply_mobius_sequence(
            centered_queries,
            target.centering.transform_centers,
            inverse=True,
        )
        transfer = locate_spherical_points(
            target.precenter_sphere_vertices,
            target.faces,
            precenter_queries,
            surface_vertices=np.asarray(dst_vertices, dtype=float),
        )
    return RegistrationResult(
        rotation=rotation,
        source_features=source.vertex_log_scale,
        target_features=target.vertex_log_scale,
        correspondence_feature_weight=correspondence_feature_weight,
        src_to_dst=indices,
        angular_distances=angular,
        source_sphere=source.sphere_vertices,
        target_sphere=target.sphere_vertices,
        source_parameterization=source,
        target_parameterization=target,
        alignment=alignment,
        surface_transfer=transfer,
        geometric_src_to_dst=geometric,
        rotation_refinement=refinement,
    )


def select_registration_sign_candidate(
    result: RegistrationResult,
    candidate_index: int,
    *,
    correspondence_feature_weight: float = 1.0,
    dst_vertices: np.ndarray | None = None,
    selection_reason: str = "label-free collection sign consensus",
) -> RegistrationResult:
    """Materialize one retained refined sign branch of a registration.

    Collection selectors operate on tiny sign indices, while this helper
    rebuilds the corresponding density-aware vertex map (and an existing
    continuous transfer when target vertices are supplied).  It accepts only
    rotations retained during the original label-free four-branch audit; no
    new alignment or correspondence labels enter the operation.
    """
    if not isinstance(candidate_index, (int, np.integer)) or int(
        candidate_index
    ) not in range(4):
        raise ValueError("candidate_index must be an integer in [0, 3]")
    candidate_index = int(candidate_index)
    if correspondence_feature_weight < 0.0:
        raise ValueError("correspondence_feature_weight must be non-negative")
    if not isinstance(selection_reason, str) or not selection_reason.strip():
        raise ValueError("selection_reason must be a non-empty string")
    refinement = result.rotation_refinement
    if refinement is None or refinement.selected_candidate_index is None:
        raise ValueError("registration omitted its selected refined sign")
    if candidate_index == refinement.selected_candidate_index:
        return result
    rotations = refinement.candidate_refined_rotations
    if rotations is None:
        raise ValueError(
            "registration did not audit and retain all refined sign rotations"
        )
    rotations = np.asarray(rotations, dtype=float)
    if rotations.shape != (4, 3, 3) or not np.all(np.isfinite(rotations)):
        raise ValueError("retained refined rotations must have shape (4, 3, 3)")
    source = result.source_parameterization
    target = result.target_parameterization
    if source is None or target is None:
        raise ValueError(
            "materializing a sign candidate requires retained parameterizations"
        )
    rotation = rotations[candidate_index]
    indices, angular, geometric = _feature_correspondences(
        source.sphere_vertices,
        target.sphere_vertices,
        rotation,
        source.vertex_log_scale[:, None],
        target.vertex_log_scale[:, None],
        correspondence_feature_weight,
    )
    transfer = result.surface_transfer
    if transfer is not None:
        if dst_vertices is None:
            raise ValueError(
                "dst_vertices are required to rebuild an existing surface transfer"
            )
        if target.precenter_sphere_vertices is None:
            raise RuntimeError("target parameterization omitted its certified base mesh")
        centered_queries = source.sphere_vertices @ rotation.T
        precenter_queries, _ = apply_mobius_sequence(
            centered_queries,
            target.centering.transform_centers,
            inverse=True,
        )
        transfer = locate_spherical_points(
            target.precenter_sphere_vertices,
            target.faces,
            precenter_queries,
            surface_vertices=np.asarray(dst_vertices, dtype=float),
        )
    policy = refinement.selection_policy or "pairwise refined sign selection"
    updated_refinement = replace(
        refinement,
        selected_candidate_index=candidate_index,
        selection_policy=f"{policy}, then {selection_reason}",
        pre_collection_sign_selected_candidate_index=(
            refinement.selected_candidate_index
        ),
        collection_sign_selected_candidate_index=candidate_index,
        collection_sign_selection_reason=selection_reason,
        collection_sign_switched=True,
    )
    return replace(
        result,
        rotation=rotation,
        source_features=source.vertex_log_scale,
        target_features=target.vertex_log_scale,
        correspondence_feature_weight=correspondence_feature_weight,
        src_to_dst=indices,
        angular_distances=angular,
        surface_transfer=transfer,
        geometric_src_to_dst=geometric,
        rotation_refinement=updated_refinement,
    )


def register_nonrigid(
    src_vertices: np.ndarray,
    src_faces: np.ndarray,
    dst_vertices: np.ndarray,
    dst_faces: np.ndarray,
    *,
    flow_iterations: int = 80,
    step_size: float = 0.1,
    feature_weight: float = 0.25,
    correspondence_feature_weight: float = 1.0,
    trim_fraction: float = 1.0,
    alignment_score_mode: str = "nearest",
    rotation_refinement_fraction: float = 0.7,
    rotation_candidate_rescore_margin: float = 1e-3,
    rotation_candidate_recovery_margin: float = 5e-3,
    rotation_candidate_recovery_ratio: float = 0.75,
    rotation_candidate_rescore_policy: str = "charge",
    rotation_symmetric_cycle_retry_unique_fraction: float = 0.0,
    rotation_surface_conflict_rescue_unique_fraction: float = 0.0,
    compute_surface_transfer: bool = True,
    parameterization_method: str = "flash",
    flash_anchor_trials: int = 8,
    flash_fallback_anchor_trials: int = 8,
    centering_measure: str = "triangle-3",
) -> RegistrationResult:
    """Parameterize and register two closed genus-zero triangle meshes."""
    source = spherical_parameterize(
        src_vertices,
        src_faces,
        flow_iterations=flow_iterations,
        step_size=step_size,
        method=parameterization_method,
        flash_anchor_trials=flash_anchor_trials,
        flash_fallback_anchor_trials=flash_fallback_anchor_trials,
        centering_measure=centering_measure,
    )
    target = spherical_parameterize(
        dst_vertices,
        dst_faces,
        flow_iterations=flow_iterations,
        step_size=step_size,
        method=parameterization_method,
        flash_anchor_trials=flash_anchor_trials,
        flash_fallback_anchor_trials=flash_fallback_anchor_trials,
        centering_measure=centering_measure,
    )
    return register_parameterizations(
        source,
        target,
        dst_vertices,
        src_vertices=src_vertices,
        feature_weight=feature_weight,
        correspondence_feature_weight=correspondence_feature_weight,
        trim_fraction=trim_fraction,
        alignment_score_mode=alignment_score_mode,
        rotation_refinement_fraction=rotation_refinement_fraction,
        rotation_candidate_rescore_margin=rotation_candidate_rescore_margin,
        rotation_candidate_recovery_margin=rotation_candidate_recovery_margin,
        rotation_candidate_recovery_ratio=rotation_candidate_recovery_ratio,
        rotation_candidate_rescore_policy=rotation_candidate_rescore_policy,
        rotation_symmetric_cycle_retry_unique_fraction=(
            rotation_symmetric_cycle_retry_unique_fraction
        ),
        rotation_surface_conflict_rescue_unique_fraction=(
            rotation_surface_conflict_rescue_unique_fraction
        ),
        compute_surface_transfer=compute_surface_transfer,
    )
