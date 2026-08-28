"""Spherical gauge alignment and non-rigid surface correspondence."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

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
        source_values, target_values = _standardized_features(
            source_features, target_features, len(source), len(target)
        )
        aligned = source @ rotation.T
        source_query = np.hstack(
            (aligned, feature_weight * source_values)
        )
        target_query = np.hstack(
            (target, feature_weight * target_values)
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
) -> tuple[np.ndarray, RotationRefinement | None]:
    """Retry all sign branches when the current density map visibly collapses.

    The trigger and selector are label-free.  A retry refines every inertia
    sign with equal forward/reverse Procrustes evidence, then maximizes dense
    nearest-neighbour two-cycle coverage with robust angular error as a stable
    tie-break.  A zero threshold disables the additional work.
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
        _, angular, _ = _feature_correspondences(
            source,
            target,
            refined,
            source_features,
            target_features,
            feature_weight,
        )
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
        candidate_angular_updates=np.asarray(
            [diagnostic.angular_update for diagnostic in refinements]
        ),
        candidate_angular_medians=angular_median_array,
        candidate_forward_unique_fractions=forward_unique_array,
        candidate_reverse_unique_fractions=reverse_unique_array,
        candidate_mutual_fractions=mutual_array,
        candidate_cycle_scores=cycle_score_array,
        candidate_cycle_margin=float(ordered_cycle[-1] - ordered_cycle[-2]),
        score_measure="dense centered-vertex bidirectional cycle coverage",
        selection_policy=(
            "low-coverage symmetric forward/reverse refinement followed by "
            "maximum dense two-cycle coverage with robust angular tie-break"
        ),
        candidate_recovery_ratio=None,
        symmetric_cycle_retry_activated=True,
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
        return refined, RotationRefinement(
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
        _, angular, _ = _feature_correspondences(
            refinement_source,
            refinement_target,
            refined,
            refinement_source_features,
            refinement_target_features,
            correspondence_feature_weight,
        )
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
    if not charge_rescore and selected != initial:
        selection_policy = (
            "robust angular-gated recovery by maximum bidirectional cycle "
            "coverage with angular tie-break"
        )
    elif not charge_rescore:
        selection_policy = (
            "retain the initial sign branch; robust angular recovery did not "
            "clear its improvement threshold"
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
    same vertex population and canonical unoriented indexed triangles.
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
        shared_sampling_eligible=(
            _same_sampling_connectivity(
                source.faces,
                target.faces,
                len(source.sphere_vertices),
                len(target.sphere_vertices),
            )
        ),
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
        compute_surface_transfer=compute_surface_transfer,
    )
