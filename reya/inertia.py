"""The weighted spherical analogue of E-Init."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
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
    signs: np.ndarray,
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
    forward_query = _augmented_coordinates(aligned, source_features, feature_weight)
    # Applying the inverse candidate to target points and then expressing them
    # in the source inertia frame reduces to this coordinate-wise sign change.
    reverse_query = _augmented_coordinates(
        target_canonical * signs,
        target_features,
        feature_weight,
    )
    forward = target_tree.query(forward_query)[0] ** 2
    reverse = source_canonical_tree.query(reverse_query)[0] ** 2
    return _weighted_trimmed_mean(forward, source_weights, trim_fraction) + _weighted_trimmed_mean(
        reverse, target_weights, trim_fraction
    )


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
) -> float:
    score = 0.0
    for source_moment, target_moment, exponents, multiplicities, coefficient in pairs:
        parity = np.prod(signs[None, :] ** exponents, axis=1)
        aligned_moment = parity * source_moment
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
) -> InertiaAlignment:
    """Align two balanced spherical measures by four E-Init candidates.

    Original surface-area weights encode the spherical sampling density. Hence
    the result is invariant to mesh refinement in the continuum limit and does
    not require rasterizing a conformal-factor image.
    """
    if feature_weight < 0:
        raise ValueError("feature_weight must be non-negative")
    if not 0 < trim_fraction <= 1:
        raise ValueError("trim_fraction must be in (0, 1]")
    if score_mode not in {"moments", "nearest", "hybrid"}:
        raise ValueError("score_mode must be 'moments', 'nearest', or 'hybrid'")
    if not moment_orders or any(order < 3 or order > 10 for order in moment_orders):
        raise ValueError("moment_orders must contain integers between 3 and 10")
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
    # In eigen-coordinates, each candidate is only a diagonal sign matrix.
    source_canonical = source @ source_axes
    target_canonical = target @ target_axes
    # Moment scores are cheap to retain as diagnostics when nearest-charge
    # scoring selects the candidate.  The converse would add four tree queries
    # to the linear-time moment policy, so nearest scores remain optional.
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
    nearest_trees: tuple[cKDTree, cKDTree] | None = None
    if score_mode in {"nearest", "hybrid"}:
        nearest_trees = (
            cKDTree(_augmented_coordinates(target, tf, feature_weight)),
            cKDTree(
                _augmented_coordinates(source_canonical, sf, feature_weight)
            ),
        )
    candidates: list[np.ndarray] = []
    candidate_signs: list[np.ndarray] = []
    moment_scores: list[float] = []
    nearest_scores: list[float] = []
    for signs in product((-1.0, 1.0), repeat=3):
        sign_array = np.asarray(signs)
        rotation = target_axes @ np.diag(sign_array) @ source_axes.T
        if np.linalg.det(rotation) <= 0:
            continue
        candidates.append(rotation)
        candidate_signs.append(sign_array.copy())
        moment_scores.append(_moment_score(sign_array, moment_pairs))
        if score_mode in {"nearest", "hybrid"}:
            assert nearest_trees is not None
            nearest_scores.append(
                _score_rotation(
                    rotation,
                    sign_array,
                    source,
                    target_canonical,
                    sw,
                    tw,
                    sf,
                    tf,
                    feature_weight,
                    trim_fraction,
                    *nearest_trees,
                )
            )
    if len(candidates) != 4 or np.linalg.det(base) == 0:
        raise RuntimeError("failed to construct the four proper E-Init candidates")
    moment_score_array = np.asarray(moment_scores)
    nearest_score_array = (
        np.asarray(nearest_scores) if score_mode in {"nearest", "hybrid"} else None
    )
    if score_mode == "moments":
        score_array = moment_score_array
    elif score_mode == "nearest":
        assert nearest_score_array is not None
        score_array = nearest_score_array
    else:
        assert nearest_score_array is not None
        score_array = moment_score_array + nearest_score_array
    best = int(np.argmin(score_array))
    ordered_scores = np.sort(score_array)
    return InertiaAlignment(
        rotation=candidates[best],
        candidate_rotations=np.asarray(candidates),
        candidate_signs=np.asarray(candidate_signs),
        score_mode=score_mode,
        selected_candidate_index=best,
        candidate_scores=score_array,
        moment_candidate_scores=moment_score_array,
        nearest_candidate_scores=nearest_score_array,
        source_eigenvalues=source_eigenvalues,
        target_eigenvalues=target_eigenvalues,
        source_eigengap=source_gap,
        target_eigengap=target_gap,
        candidate_margin=float(ordered_scores[1] - ordered_scores[0]),
    )
