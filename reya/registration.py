"""Spherical gauge alignment and non-rigid surface correspondence."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .inertia import InertiaAlignment, register_weighted_sphere
from .mobius import mobius_center
from .parameterization import ParameterizationResult, spherical_parameterize
from .transfer import SurfaceTransfer, locate_spherical_points


@dataclass(frozen=True)
class RegistrationResult:
    rotation: np.ndarray
    src_to_dst: np.ndarray
    angular_distances: np.ndarray
    source_sphere: np.ndarray
    target_sphere: np.ndarray
    source_parameterization: ParameterizationResult | None = None
    target_parameterization: ParameterizationResult | None = None
    alignment: InertiaAlignment | None = None
    surface_transfer: SurfaceTransfer | None = None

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


def register_spherical_maps(
    src_points: np.ndarray,
    dst_points: np.ndarray,
    *,
    src_weights: np.ndarray | None = None,
    dst_weights: np.ndarray | None = None,
    src_features: np.ndarray | None = None,
    dst_features: np.ndarray | None = None,
    feature_weight: float = 0.25,
    trim_fraction: float = 1.0,
    centering_tolerance: float = 1e-10,
) -> RegistrationResult:
    """Canonically center and align two point measures on S².

    If the two inputs differ by a Möbius map, conformal centering reduces that
    ambiguity to a proper rotation. ``einit`` resolves the rotation and its
    discrete sign ambiguity; nearest neighbours then give point correspondences.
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
    )
    rotation = alignment.rotation
    indices, angular = _nearest_correspondences(
        src_centered.points, dst_centered.points, rotation
    )
    return RegistrationResult(
        rotation=rotation,
        src_to_dst=indices,
        angular_distances=angular,
        source_sphere=src_centered.points,
        target_sphere=dst_centered.points,
        alignment=alignment,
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
    trim_fraction: float = 1.0,
) -> RegistrationResult:
    """Find source-vertex to target-vertex correspondences between two surfaces."""
    source = spherical_parameterize(
        src_vertices,
        src_faces,
        flow_iterations=flow_iterations,
        step_size=step_size,
    )
    target = spherical_parameterize(
        dst_vertices,
        dst_faces,
        flow_iterations=flow_iterations,
        step_size=step_size,
    )

    alignment = _align(
        source.sphere_vertices,
        target.sphere_vertices,
        source_weights=source.original_vertex_weights,
        target_weights=target.original_vertex_weights,
        src_features=source.vertex_log_scale[:, None],
        dst_features=target.vertex_log_scale[:, None],
        feature_weight=feature_weight,
        trim_fraction=trim_fraction,
    )
    rotation = alignment.rotation
    indices, angular = _nearest_correspondences(
        source.sphere_vertices, target.sphere_vertices, rotation
    )
    transfer = locate_spherical_points(
        target.sphere_vertices,
        target.faces,
        source.sphere_vertices @ rotation.T,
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
    )
