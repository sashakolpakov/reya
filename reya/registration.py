"""Spherical gauge alignment and non-rigid surface correspondence."""

from __future__ import annotations

from dataclasses import dataclass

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

    By default, positive three-point triangle quadrature determines both
    hyperbolic centering and the charge measure used by symmetric
    nearest-charge candidate scoring. The resulting global transform is then
    evaluated at vertices; vertex pairs do not drive alignment.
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

    @property
    def mean_angular_error(self) -> float:
        return float(np.mean(self.angular_distances))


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
        source_values = np.asarray(source_features, dtype=float)
        target_values = np.asarray(target_features, dtype=float)
        if source_values.ndim == 1:
            source_values = source_values[:, None]
        if target_values.ndim == 1:
            target_values = target_values[:, None]
        if (
            source_values.shape[0] != len(source)
            or target_values.shape[0] != len(target)
            or source_values.shape[1] != target_values.shape[1]
        ):
            raise ValueError("feature arrays must match their points and each other")
        scale = np.std(np.vstack((source_values, target_values)), axis=0)
        scale[scale < 1e-12] = 1.0
        aligned = source @ rotation.T
        source_query = np.hstack(
            (aligned, feature_weight * source_values / scale)
        )
        target_query = np.hstack(
            (target, feature_weight * target_values / scale)
        )
        selected = cKDTree(target_query).query(source_query)[1].astype(np.int64)
    aligned = source @ rotation.T
    chord = np.linalg.norm(aligned - target[selected], axis=1)
    angular = 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
    return selected, angular, geometric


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
    centering_tolerance: float = 1e-10,
) -> RegistrationResult:
    """Canonically center and align two point measures on S².

    If the two inputs differ by a Möbius map, conformal centering reduces that
    ambiguity to a proper rotation. ``einit`` resolves the rotation and its
    discrete sign ambiguity.  When features are supplied, ``src_to_dst`` uses
    nearest neighbours in the augmented sphere-and-feature coordinates while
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
    rotation = alignment.rotation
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
    )


def register_parameterizations(
    source: ParameterizationResult,
    target: ParameterizationResult,
    dst_vertices: np.ndarray,
    *,
    feature_weight: float = 0.25,
    correspondence_feature_weight: float = 1.0,
    trim_fraction: float = 1.0,
    alignment_score_mode: str = "nearest",
) -> RegistrationResult:
    """Register two already-computed Full REYA parameterizations.

    The returned ``src_to_dst`` uses spherical position and standardized log
    conformal scale. ``surface_transfer`` is instead a smooth barycentric map
    induced solely by the aligned spherical triangulation. Keeping both makes
    the pointwise density gain and the continuous-map limitation auditable.

    This boundary keeps uniformization timing separate from registration in
    reproducibility runners without duplicating any correspondence logic.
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
    # The charge determines one global alignment. Correspondences are evaluated
    # only after that solve, at the original mesh vertices below.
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
    rotation = alignment.rotation
    indices, angular, geometric = _feature_correspondences(
        source.sphere_vertices,
        target.sphere_vertices,
        rotation,
        source.vertex_log_scale[:, None],
        target.vertex_log_scale[:, None],
        correspondence_feature_weight,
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
    parameterization_method: str = "flash",
    flash_anchor_trials: int = 8,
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
        centering_measure=centering_measure,
    )
    target = spherical_parameterize(
        dst_vertices,
        dst_faces,
        flow_iterations=flow_iterations,
        step_size=step_size,
        method=parameterization_method,
        flash_anchor_trials=flash_anchor_trials,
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
    )
