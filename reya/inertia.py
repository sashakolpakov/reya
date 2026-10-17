"""The weighted spherical analogue of E-Init."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
from math import factorial

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class InertiaAlignment:
    rotation: np.ndarray
    score_mode: str
    selected_candidate_index: int
    candidate_scores: np.ndarray
    moment_candidate_scores: np.ndarray
    nearest_candidate_scores: np.ndarray | None
    source_eigenvalues: np.ndarray
    target_eigenvalues: np.ndarray
    source_eigengap: float
    target_eigengap: float
    candidate_margin: float
    candidate_rotations: np.ndarray | None = None
    candidate_signs: np.ndarray | None = None
    score_mode_used: str | None = None
    pre_fallback_candidate_margin: float | None = None
    fine_coverage_candidate: int | None = None
    coarse_coverage_candidate: int | None = None
    moment_fallback_candidate: int | None = None
    moment_fallback_margin: float | None = None


def _measure(points: np.ndarray, weights: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(points, dtype=float)
    w = np.asarray(weights, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or len(x) < 4:
        raise ValueError(f"{name}_points must have shape (n, 3), n >= 4")
    if w.shape != (len(x),) or np.any(w <= 0) or not np.all(np.isfinite(w)):
        raise ValueError(f"{name}_weights must be finite, positive, and have shape (n,)")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name}_points must be finite")
    norms = np.linalg.norm(x, axis=1)
    if np.any(norms <= 1e-15):
        raise ValueError(f"{name}_points contains a zero vector")
    return x / norms[:, None], w / w.sum()


def weighted_inertia(points: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return the second moment of a probability measure on S²."""
    x, w = _measure(points, weights, "sphere")
    return np.einsum("i,ij,ik->jk", w, x, x)


def _prepare_features(
    source: np.ndarray | None,
    target: np.ndarray | None,
    source_count: int,
    target_count: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if source is None and target is None:
        return None, None
    if source is None or target is None:
        raise ValueError("source_features and target_features must be supplied together")
    a = np.asarray(source, dtype=float)
    b = np.asarray(target, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    if a.shape[0] != source_count or b.shape[0] != target_count or a.shape[1] != b.shape[1]:
        raise ValueError("feature arrays must match their points and each other")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("features must be finite")
    scale = np.std(np.vstack((a, b)), axis=0)
    scale[scale < 1e-12] = 1.0
    return a / scale, b / scale


def _weighted_trimmed_mean(values: np.ndarray, weights: np.ndarray, keep: float) -> float:
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    remaining = keep
    total = 0.0
    used = 0.0
    for value, weight in zip(values, weights, strict=True):
        take = min(float(weight), remaining)
        total += take * float(value)
        used += take
        remaining -= take
        if remaining <= 1e-15:
            break
    return total / max(used, np.finfo(float).tiny)


def _systematic_measure_sample(
    points: np.ndarray,
    weights: np.ndarray,
    features: np.ndarray | None,
    limit: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Deterministically sample equal-mass quantiles of a discrete measure."""
    if len(points) <= limit:
        return points, weights, features
    cumulative = np.cumsum(weights)
    quantiles = (np.arange(limit, dtype=float) + 0.5) / limit
    indices = np.searchsorted(cumulative, quantiles, side="left")
    sampled_features = None if features is None else features[indices]
    return points[indices], np.full(limit, 1.0 / limit), sampled_features


def _augmented_coordinates(
    points: np.ndarray,
    features: np.ndarray | None,
    feature_weight: float,
) -> np.ndarray:
    if features is None:
        return points
    return np.hstack((points, feature_weight * features))


def _score_rotation(
    rotation: np.ndarray,
    canonical_transform: np.ndarray,
    source: np.ndarray,
    target_canonical: np.ndarray,
    source_weights: np.ndarray,
    target_weights: np.ndarray,
    source_features: np.ndarray | None,
    target_features: np.ndarray | None,
    feature_weight: float,
    trim_fraction: float,
    target_tree: cKDTree,
    source_canonical_tree: cKDTree,
) -> float:
    aligned = source @ rotation.T
    forward_query = _augmented_coordinates(
        aligned, source_features, feature_weight
    )
    # Expressing the inverse candidate in the source inertia frame avoids
    # rebuilding a tree for every sign (or experimental axis permutation).
    reverse_query = _augmented_coordinates(
        target_canonical @ canonical_transform,
        target_features,
        feature_weight,
    )
    forward = target_tree.query(forward_query)[0] ** 2
    reverse = source_canonical_tree.query(reverse_query)[0] ** 2
    return _weighted_trimmed_mean(forward, source_weights, trim_fraction) + _weighted_trimmed_mean(
        reverse, target_weights, trim_fraction
    )


def _coverage_score(
    rotation: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    source_weights: np.ndarray,
    target_weights: np.ndarray,
    source_features: np.ndarray | None,
    target_features: np.ndarray | None,
    feature_weight: float,
) -> float:
    """Negative symmetric coverage of equal-mass charge quantiles.

    The samples represent triangle-interior mass, not mesh vertices.  Maximizing
    bidirectional coverage favors the proper axis-sign choice that spreads each
    continuous charge across the other instead of piling distinct mass cells
    onto the same nearest cell.
    """
    aligned = source @ rotation.T
    if source_features is None:
        src_query = aligned
        dst_query = target
    else:
        src_query = np.hstack((aligned, feature_weight * source_features))
        dst_query = np.hstack((target, feature_weight * target_features))
    forward = cKDTree(dst_query).query(src_query)[1]
    reverse = cKDTree(src_query).query(dst_query)[1]
    target_coverage = float(np.sum(target_weights[np.unique(forward)]))
    source_coverage = float(np.sum(source_weights[np.unique(reverse)]))
    symmetric_coverage = 2.0 * source_coverage * target_coverage / (
        source_coverage + target_coverage
    )
    return -float(symmetric_coverage)


def _field_score(
    rotation: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    source_weights: np.ndarray,
    target_weights: np.ndarray,
    source_features: np.ndarray | None,
    target_features: np.ndarray | None,
    trim_fraction: float,
) -> float:
    """Compare continuous feature fields after spherical nearest lookup."""
    aligned = source @ rotation.T
    target_index = cKDTree(target).query(aligned)[1]
    source_index = cKDTree(aligned).query(target)[1]
    if source_features is None:
        forward = np.linalg.norm(aligned - target[target_index], axis=1) ** 2
        reverse = np.linalg.norm(target - aligned[source_index], axis=1) ** 2
    else:
        forward = np.sum(
            (source_features - target_features[target_index]) ** 2, axis=1
        )
        reverse = np.sum(
            (target_features - source_features[source_index]) ** 2, axis=1
        )
    return _weighted_trimmed_mean(
        forward, source_weights, trim_fraction
    ) + _weighted_trimmed_mean(reverse, target_weights, trim_fraction)


def _kernel_score(
    rotation: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    source_weights: np.ndarray,
    target_weights: np.ndarray,
    source_features: np.ndarray | None,
    target_features: np.ndarray | None,
    feature_weight: float,
    concentration: float,
) -> float:
    """Negative smooth cross-correlation of two continuous spherical charges."""
    aligned = source @ rotation.T
    correlation = 0.0
    for begin in range(0, len(aligned), 256):
        end = min(begin + 256, len(aligned))
        exponent = concentration * (aligned[begin:end] @ target.T - 1.0)
        if source_features is not None and feature_weight > 0.0:
            difference = (
                source_features[begin:end, None, :] - target_features[None, :, :]
            )
            exponent -= 0.5 * feature_weight**2 * np.sum(difference**2, axis=2)
        kernel = np.exp(exponent)
        correlation += float(
            np.sum(
                source_weights[begin:end, None]
                * target_weights[None, :]
                * kernel
            )
        )
    return -correlation


def _moment_vector(
    points: np.ndarray, weights: np.ndarray, order: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unique entries of a symmetric moment tensor and their multiplicities."""
    exponents = np.asarray(
        [
            (a, b, order - a - b)
            for a in range(order + 1)
            for b in range(order - a + 1)
        ],
        dtype=np.int64,
    )
    powers = [
        [np.ones(len(points))] + [points[:, axis] ** p for p in range(1, order + 1)]
        for axis in range(3)
    ]
    moments = np.asarray(
        [
            np.dot(weights, powers[0][a] * powers[1][b] * powers[2][c])
            for a, b, c in exponents
        ]
    )
    multiplicities = np.asarray(
        [factorial(order) / (factorial(a) * factorial(b) * factorial(c)) for a, b, c in exponents]
    )
    return moments, exponents, multiplicities


def _moment_pairs(
    source: np.ndarray,
    target: np.ndarray,
    source_weights: np.ndarray,
    target_weights: np.ndarray,
    source_features: np.ndarray | None,
    target_features: np.ndarray | None,
    feature_weight: float,
    moment_orders: tuple[int, ...],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
    pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
    for order in moment_orders:
        source_moment, exponents, multiplicities = _moment_vector(
            source, source_weights, order
        )
        target_moment, _, _ = _moment_vector(target, target_weights, order)
        pairs.append((source_moment, target_moment, exponents, multiplicities, 1.0))
        if source_features is not None and feature_weight > 0:
            for column in range(source_features.shape[1]):
                sm, _, _ = _moment_vector(
                    source,
                    source_weights * source_features[:, column],
                    order,
                )
                tm, _, _ = _moment_vector(
                    target,
                    target_weights * target_features[:, column],
                    order,
                )
                pairs.append((sm, tm, exponents, multiplicities, feature_weight))
    return pairs


def _moment_score(
    signs: np.ndarray,
    pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]],
    axis_permutation: tuple[int, int, int] = (0, 1, 2),
) -> float:
    score = 0.0
    for source_moment, target_moment, exponents, multiplicities, coefficient in pairs:
        parity = np.prod(signs[None, :] ** exponents, axis=1)
        if axis_permutation == (0, 1, 2):
            permuted_source_moment = source_moment
        else:
            source_exponents = np.zeros_like(exponents)
            source_exponents[:, axis_permutation] = exponents
            exponent_index = {
                tuple(int(value) for value in exponent): index
                for index, exponent in enumerate(exponents)
            }
            permuted_source_moment = source_moment[
                [
                    exponent_index[tuple(int(value) for value in exponent)]
                    for exponent in source_exponents
                ]
            ]
        aligned_moment = parity * permuted_source_moment
        denominator = np.sum(
            multiplicities * (source_moment**2 + target_moment**2)
        ) + 1e-15
        score += coefficient * float(
            np.sum(multiplicities * (aligned_moment - target_moment) ** 2)
            / denominator
        )
    return score


def _relative_eigengap(eigenvalues: np.ndarray) -> float:
    gaps = np.diff(eigenvalues)
    return float(np.min(gaps) / max(float(eigenvalues[-1]), np.finfo(float).tiny))


def register_weighted_sphere(
    source_points: np.ndarray,
    target_points: np.ndarray,
    source_weights: np.ndarray,
    target_weights: np.ndarray,
    *,
    source_features: np.ndarray | None = None,
    target_features: np.ndarray | None = None,
    feature_weight: float = 0.25,
    trim_fraction: float = 1.0,
    score_mode: str = "moments",
    moment_orders: tuple[int, ...] = (3, 4),
    require_simple_spectrum: bool = True,
    eigengap_tolerance: float = 1e-6,
    nearest_score_samples: int = 16384,
    adaptive_margin_tolerance: float = 0.1,
    coverage_margin_tolerance: float = 0.04,
    moment_fallback_margin_tolerance: float = 0.009,
    kernel_score_samples: int = 1024,
    kernel_concentration: float = 32.0,
    coverage_coarse_samples: int = 8192,
    experimental_axis_permutation_candidates: bool = False,
) -> InertiaAlignment:
    """Align two balanced spherical measures by E-Init candidates.

    Original surface-area weights encode the spherical sampling density. Hence
    the result is invariant to mesh refinement in the continuum limit and does
    not require rasterizing a conformal-factor image.  The default retains the
    four determinant-correct axis-sign candidates.  The experimental option
    additionally considers all six axis permutations, for 24 proper rotations.
    """
    if feature_weight < 0:
        raise ValueError("feature_weight must be non-negative")
    if not 0 < trim_fraction <= 1:
        raise ValueError("trim_fraction must be in (0, 1]")
    if score_mode not in {"moments", "nearest", "hybrid", "adaptive", "coverage", "field", "kernel"}:
        raise ValueError(
            "score_mode must be 'moments', 'nearest', 'hybrid', 'adaptive', 'coverage', 'field', or 'kernel'"
        )
    if not moment_orders or any(order < 3 or order > 10 for order in moment_orders):
        raise ValueError("moment_orders must contain integers between 3 and 10")
    if nearest_score_samples < 4:
        raise ValueError("nearest_score_samples must be at least four")
    if adaptive_margin_tolerance < 0:
        raise ValueError("adaptive_margin_tolerance must be non-negative")
    if coverage_margin_tolerance < 0:
        raise ValueError("coverage_margin_tolerance must be non-negative")
    if moment_fallback_margin_tolerance < 0:
        raise ValueError("moment_fallback_margin_tolerance must be non-negative")
    if kernel_score_samples < 16:
        raise ValueError("kernel_score_samples must be at least sixteen")
    if kernel_concentration <= 0:
        raise ValueError("kernel_concentration must be positive")
    if coverage_coarse_samples < 16:
        raise ValueError("coverage_coarse_samples must be at least sixteen")
    source, sw = _measure(source_points, source_weights, "source")
    target, tw = _measure(target_points, target_weights, "target")
    sf, tf = _prepare_features(source_features, target_features, len(source), len(target))

    source_inertia = np.einsum("i,ij,ik->jk", sw, source, source)
    target_inertia = np.einsum("i,ij,ik->jk", tw, target, target)
    source_eigenvalues, source_axes = np.linalg.eigh(source_inertia)
    target_eigenvalues, target_axes = np.linalg.eigh(target_inertia)
    source_gap = _relative_eigengap(source_eigenvalues)
    target_gap = _relative_eigengap(target_eigenvalues)
    if require_simple_spectrum and min(source_gap, target_gap) <= eigengap_tolerance:
        raise ValueError(
            "balanced spherical inertia does not have a numerically simple spectrum; "
            "the correspondence is unidentifiable from second moments alone"
        )

    base = target_axes @ source_axes.T
    # The default candidates are diagonal signs in eigen-coordinates; the
    # experimental family also permutes the three eigen-axes.
    source_canonical = source @ source_axes
    target_canonical = target @ target_axes
    score_source, score_sw, score_sf = _systematic_measure_sample(
        source, sw, sf, nearest_score_samples
    )
    score_target, score_tw, score_tf = _systematic_measure_sample(
        target, tw, tf, nearest_score_samples
    )
    kernel_source, kernel_sw, kernel_sf = _systematic_measure_sample(
        source, sw, sf, kernel_score_samples
    )
    kernel_target, kernel_tw, kernel_tf = _systematic_measure_sample(
        target, tw, tf, kernel_score_samples
    )
    coarse_source, coarse_sw, coarse_sf = _systematic_measure_sample(
        source, sw, sf, min(coverage_coarse_samples, nearest_score_samples)
    )
    coarse_target, coarse_tw, coarse_tf = _systematic_measure_sample(
        target, tw, tf, min(coverage_coarse_samples, nearest_score_samples)
    )
    moment_pairs = _moment_pairs(
        source_canonical,
        target_canonical,
        sw,
        tw,
        sf,
        tf,
        feature_weight,
        moment_orders,
    )
    score_source_canonical = score_source @ source_axes
    score_target_canonical = score_target @ target_axes

    def nearest_trees() -> tuple[cKDTree, cKDTree]:
        return (
            cKDTree(_augmented_coordinates(score_target, score_tf, feature_weight)),
            cKDTree(
                _augmented_coordinates(
                    score_source_canonical, score_sf, feature_weight
                )
            ),
        )

    reused_nearest_trees = (
        nearest_trees() if score_mode in {"nearest", "hybrid"} else None
    )
    candidates: list[np.ndarray] = []
    candidate_signs: list[np.ndarray] = []
    candidate_axis_permutations: list[tuple[int, int, int]] = []
    candidate_canonical_transforms: list[np.ndarray] = []
    moment_scores: list[float] = []
    nearest_scores: list[float] = []
    scores: list[float] = []
    coarse_coverage_scores: list[float] = []
    axis_permutations = (
        tuple(permutations(range(3)))
        if experimental_axis_permutation_candidates
        else ((0, 1, 2),)
    )
    for axis_permutation in axis_permutations:
        for signs in product((-1.0, 1.0), repeat=3):
            sign_array = np.asarray(signs)
            canonical_transform = np.zeros((3, 3))
            canonical_transform[np.arange(3), axis_permutation] = sign_array
            rotation = target_axes @ canonical_transform @ source_axes.T
            if np.linalg.det(rotation) <= 0:
                continue
            candidates.append(rotation)
            candidate_signs.append(sign_array.copy())
            candidate_axis_permutations.append(axis_permutation)
            candidate_canonical_transforms.append(canonical_transform)
            moment_score = _moment_score(
                sign_array, moment_pairs, axis_permutation
            )
            moment_scores.append(moment_score)
            score = moment_score if score_mode in {"moments", "hybrid", "adaptive"} else 0.0
            if score_mode in {"nearest", "hybrid"}:
                assert reused_nearest_trees is not None
                nearest_score = _score_rotation(
                    rotation,
                    canonical_transform,
                    score_source,
                    score_target_canonical,
                    score_sw,
                    score_tw,
                    score_sf,
                    score_tf,
                    feature_weight,
                    trim_fraction,
                    *reused_nearest_trees,
                )
                nearest_scores.append(nearest_score)
                score = nearest_score if score_mode == "nearest" else score + nearest_score
            if score_mode == "coverage":
                score = _coverage_score(
                    rotation,
                    score_source,
                    score_target,
                    score_sw,
                    score_tw,
                    score_sf,
                    score_tf,
                    feature_weight,
                )
                coarse_coverage_scores.append(
                    _coverage_score(
                        rotation,
                        coarse_source,
                        coarse_target,
                        coarse_sw,
                        coarse_tw,
                        coarse_sf,
                        coarse_tf,
                        feature_weight,
                    )
                )
            if score_mode == "field":
                score = _field_score(
                    rotation,
                    score_source,
                    score_target,
                    score_sw,
                    score_tw,
                    score_sf,
                    score_tf,
                    trim_fraction,
                )
            if score_mode == "kernel":
                score = _kernel_score(
                    rotation,
                    kernel_source,
                    kernel_target,
                    kernel_sw,
                    kernel_tw,
                    kernel_sf,
                    kernel_tf,
                    feature_weight,
                    kernel_concentration,
                )
            scores.append(score)
    expected_candidate_count = 24 if experimental_axis_permutation_candidates else 4
    if len(candidates) != expected_candidate_count or np.linalg.det(base) == 0:
        raise RuntimeError(
            f"failed to construct the {expected_candidate_count} proper E-Init candidates"
        )
    score_mode_used = score_mode
    pre_fallback_margin = float(np.diff(np.sort(np.asarray(scores)))[:1][0])
    fine_coverage_candidate = None
    coarse_coverage_candidate = None
    moment_fallback_candidate = None
    moment_fallback_margin = None
    if score_mode == "adaptive":
        if pre_fallback_margin <= adaptive_margin_tolerance:
            reused_nearest_trees = nearest_trees()
            scores = [
                _score_rotation(
                    rotation,
                    canonical_transform,
                    score_source,
                    score_target_canonical,
                    score_sw,
                    score_tw,
                    score_sf,
                    score_tf,
                    feature_weight,
                    trim_fraction,
                    *reused_nearest_trees,
                )
                for rotation, canonical_transform in zip(
                    candidates, candidate_canonical_transforms, strict=True
                )
            ]
            nearest_scores = list(scores)
            score_mode_used = "nearest fallback"
        else:
            score_mode_used = "moments"
    elif score_mode == "coverage":
        fine_coverage_candidate = int(np.argmin(scores))
        coarse_coverage_candidate = int(np.argmin(coarse_coverage_scores))
        resolution_conflict = fine_coverage_candidate != coarse_coverage_candidate
        if resolution_conflict:
            score_mode_used = (
                "fine continuous-charge coverage retained after a coarse-fine conflict"
            )
        elif pre_fallback_margin <= coverage_margin_tolerance:
            moment_margin = float(
                np.diff(np.sort(np.asarray(moment_scores)))[:1][0]
            )
            moment_fallback_candidate = int(np.argmin(moment_scores))
            moment_fallback_margin = moment_margin
            if moment_margin >= moment_fallback_margin_tolerance:
                scores = moment_scores
                score_mode_used = (
                    "confident moments fallback after ambiguous continuous-charge coverage"
                )
            else:
                score_mode_used = (
                    "continuous-charge coverage retained because both selectors are ambiguous"
                )
        else:
            score_mode_used = "symmetric continuous-charge coverage"
    score_array = np.asarray(scores)
    best = int(np.argmin(score_array))
    ordered_scores = np.sort(score_array)
    return InertiaAlignment(
        rotation=candidates[best],
        score_mode=score_mode,
        selected_candidate_index=best,
        candidate_rotations=np.stack(candidates),
        candidate_signs=np.stack(candidate_signs),
        candidate_scores=score_array,
        moment_candidate_scores=np.asarray(moment_scores),
        nearest_candidate_scores=(
            np.asarray(nearest_scores)
            if len(nearest_scores) == len(candidates)
            else None
        ),
        score_mode_used=score_mode_used,
        source_eigenvalues=source_eigenvalues,
        target_eigenvalues=target_eigenvalues,
        source_eigengap=source_gap,
        target_eigengap=target_gap,
        candidate_margin=float(ordered_scores[1] - ordered_scores[0]),
        pre_fallback_candidate_margin=pre_fallback_margin,
        fine_coverage_candidate=fine_coverage_candidate,
        coarse_coverage_candidate=coarse_coverage_candidate,
        moment_fallback_candidate=moment_fallback_candidate,
        moment_fallback_margin=moment_fallback_margin,
    )
