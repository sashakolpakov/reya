"""Spherical parameterization for closed genus-zero triangle meshes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .conformal import flash_spherical_map
from ._validation import (
    as_faces,
    as_points,
    orient_outward,
    triangle_areas,
    validate_closed_genus_zero,
    vertex_area_weights,
)
from .mobius import CenteringResult, mobius_center


@dataclass(frozen=True)
class ParameterizationResult:
    sphere_vertices: np.ndarray
    faces: np.ndarray
    original_face_areas: np.ndarray
    original_vertex_weights: np.ndarray
    face_log_scale: np.ndarray
    vertex_log_scale: np.ndarray
    flow_iterations: int
    radial_deviation: float
    sphere_area: float
    min_spherical_face_area: float
    centering: CenteringResult
    method: str = "cmcf"
    anchor_attempts: int = 0
    flash_initializer: str | None = None


def _cotangent_laplacian(vertices: np.ndarray, faces: np.ndarray) -> sparse.csr_matrix:
    tri = vertices[faces]
    cotangents = np.empty((len(faces), 3), dtype=float)
    for corner in range(3):
        u = tri[:, (corner + 1) % 3] - tri[:, corner]
        v = tri[:, (corner + 2) % 3] - tri[:, corner]
        cross_norm = np.linalg.norm(np.cross(u, v), axis=1)
        if np.any(cross_norm <= 64 * np.finfo(float).eps):
            raise ValueError("mesh contains a numerically degenerate triangle")
        cotangents[:, corner] = np.einsum("ij,ij->i", u, v) / cross_norm

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    values: list[np.ndarray] = []
    for corner in range(3):
        i = faces[:, (corner + 1) % 3]
        j = faces[:, (corner + 2) % 3]
        weight = 0.5 * cotangents[:, corner]
        rows.extend((i, j, i, j))
        cols.extend((i, j, j, i))
        values.extend((weight, weight, -weight, -weight))
    return sparse.coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(vertices), len(vertices)),
    ).tocsr()


def _mean_value_laplacian(
    vertices: np.ndarray, faces: np.ndarray
) -> sparse.csr_matrix:
    """Return the positive mean-value Laplacian used by FLASH's disk solve.

    Cutting away the anchor triangle turns the sphere into a topological disk.
    Positive mean-value weights put every free vertex at a strict convex
    combination of its neighbours.  With the anchor on a convex triangle this
    is the discrete maximum-principle property needed by the planar initializer;
    cotangent weights lose it as soon as the input contains an obtuse triangle.
    """
    tri = vertices[faces]
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    values: list[np.ndarray] = []
    for corner in range(3):
        u = tri[:, (corner + 1) % 3] - tri[:, corner]
        v = tri[:, (corner + 2) % 3] - tri[:, corner]
        cross_norm = np.linalg.norm(np.cross(u, v), axis=1)
        norm_product = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
        denominator = norm_product + np.einsum("ij,ij->i", u, v)
        edge_length = np.linalg.norm(u - v, axis=1)
        if np.any(cross_norm <= 64 * np.finfo(float).eps * norm_product):
            raise ValueError("mesh contains a numerically degenerate triangle")
        if np.any(denominator <= 0.0) or np.any(edge_length <= 0.0):
            raise ValueError("mesh contains an invalid triangle angle or edge")
        weight = (cross_norm / denominator) / edge_length
        i = faces[:, (corner + 1) % 3]
        j = faces[:, (corner + 2) % 3]
        rows.extend((i, j, i, j))
        cols.extend((i, j, j, i))
        values.extend((weight, weight, -weight, -weight))
    return sparse.coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(vertices), len(vertices)),
    ).tocsr()


def _normalize_pose(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    areas = triangle_areas(vertices, faces)
    total_area = float(areas.sum())
    if not np.isfinite(total_area) or total_area <= 0:
        raise ValueError("mesh has zero or non-finite surface area")
    tri_centers = vertices[faces].mean(axis=1)
    center = np.einsum("i,ij->j", areas / total_area, tri_centers)
    result = vertices - center
    result /= np.sqrt(total_area)
    return result


def _radial_deviation(vertices: np.ndarray, weights: np.ndarray) -> float:
    radii = np.linalg.norm(vertices, axis=1)
    mean = float(np.dot(weights, radii) / weights.sum())
    variance = float(np.dot(weights, (radii - mean) ** 2) / weights.sum())
    return np.sqrt(max(variance, 0.0)) / max(mean, np.finfo(float).tiny)


def _signed_spherical_areas(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = points[faces]
    determinant = np.einsum(
        "ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])
    )
    denominator = 1.0 + np.einsum("ij,ij->i", tri[:, 0], tri[:, 1])
    denominator += np.einsum("ij,ij->i", tri[:, 1], tri[:, 2])
    denominator += np.einsum("ij,ij->i", tri[:, 2], tri[:, 0])
    return 2.0 * np.arctan2(determinant, denominator)


def _face_log_scale(
    sphere_vertices: np.ndarray,
    faces: np.ndarray,
    original_areas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    spherical_areas = _signed_spherical_areas(sphere_vertices, faces)
    if np.any(spherical_areas <= 0):
        raise ValueError("spherical map contains flipped or collapsed faces")
    log_scale = np.log(original_areas) - np.log(spherical_areas)
    # Remove global surface scale, which carries no correspondence information.
    log_scale -= np.dot(original_areas, log_scale) / original_areas.sum()
    return log_scale, spherical_areas


def spherical_parameterize(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    flow_iterations: int = 80,
    step_size: float = 0.1,
    centering_tolerance: float = 1e-10,
    radial_tolerance: float = 0.08,
    radial_convergence_tolerance: float = 5e-3,
    coverage_tolerance: float = 2e-3,
    method: str = "flash",
    flash_anchor_trials: int = 8,
) -> ParameterizationResult:
    """Map a closed genus-zero mesh to S², then remove its Möbius gauge.

    ``method="flash"`` uses the linear FLASH conformal construction and is the
    default. ``method="cmcf"`` retains a dependency-light conformalized
    mean-curvature-flow backend for ablations. Both are deliberately
    fail-closed: topology, degeneracy, spherical face orientation, total
    spherical coverage, and conformal centering are checked before return.

    Neither discrete construction supplies an unconditional injectivity theorem
    for arbitrary input meshes. The postconditions below certify the returned
    piecewise spherical map has no collapsed or orientation-reversed triangle.
    """
    if flow_iterations < 1:
        raise ValueError("flow_iterations must be at least one")
    if (
        step_size <= 0
        or radial_tolerance <= 0
        or radial_convergence_tolerance <= 0
        or coverage_tolerance <= 0
    ):
        raise ValueError("step size and tolerances must be positive")
    if radial_convergence_tolerance > radial_tolerance:
        raise ValueError("radial convergence tolerance cannot exceed radial tolerance")
    if method not in {"flash", "cmcf"}:
        raise ValueError("method must be 'flash' or 'cmcf'")
    if flash_anchor_trials < 1:
        raise ValueError("flash_anchor_trials must be positive")

    v = as_points(vertices, name="vertices")
    f = as_faces(faces, len(v))
    validate_closed_genus_zero(v, f)
    f = orient_outward(v, f)

    original_areas = triangle_areas(v, f)
    scale2 = max(float(np.ptp(v, axis=0).max()) ** 2, 1.0)
    if np.any(original_areas <= 128 * np.finfo(float).eps * scale2):
        raise ValueError("mesh contains a collapsed or near-collapsed triangle")
    original_vertex_weights = vertex_area_weights(v, f, original_areas)

    if method == "flash":
        # Cotangent weights give the conformal FLASH initializer on ordinary
        # meshes.  If an obtuse triangulation makes that chart collapse, retry
        # with positive mean-value weights and their discrete maximum principle.
        flash_initializer = "cotangent"
        try:
            x, anchor_attempts = flash_spherical_map(
                v,
                f,
                _cotangent_laplacian(v, f),
                anchor_trials=flash_anchor_trials,
            )
        except RuntimeError as cotangent_error:
            flash_initializer = "mean-value fallback"
            try:
                x, anchor_attempts = flash_spherical_map(
                    v,
                    f,
                    _mean_value_laplacian(v, f),
                    anchor_trials=flash_anchor_trials,
                )
            except RuntimeError as mean_value_error:
                raise RuntimeError(
                    "FLASH cotangent and mean-value initializers both failed; "
                    f"cotangent: {cotangent_error}; mean-value: {mean_value_error}"
                ) from mean_value_error
        performed_iterations = 0
        radial_deviation = 0.0
    else:
        flash_initializer = None
        anchor_attempts = 0
        x = _normalize_pose(v.copy(), f)
        laplacian = _cotangent_laplacian(x, f)
        best_x: np.ndarray | None = None
        best_radial_deviation = np.inf
        performed_iterations = 0
        stagnant_iterations = 0
        stall_patience = 8
        for iteration in range(flow_iterations):
            current_areas = triangle_areas(x, f)
            if np.any(current_areas <= 256 * np.finfo(float).eps):
                raise RuntimeError("CMCF collapsed a triangle before convergence")
            mass = vertex_area_weights(x, f, current_areas)
            system = sparse.diags(mass) + step_size * laplacian
            rhs = mass[:, None] * x
            x = np.column_stack([spsolve(system, rhs[:, axis]) for axis in range(3)])
            if not np.all(np.isfinite(x)):
                raise RuntimeError("CMCF produced non-finite coordinates")
            x = _normalize_pose(x, f)

            candidate_weights = vertex_area_weights(x, f)
            candidate_deviation = _radial_deviation(x, candidate_weights)
            performed_iterations = iteration + 1
            significant_improvement = candidate_deviation < best_radial_deviation * (1.0 - 1e-4)
            if candidate_deviation < best_radial_deviation:
                best_radial_deviation = candidate_deviation
                best_x = x.copy()
            if significant_improvement:
                stagnant_iterations = 0
            else:
                stagnant_iterations += 1
            if candidate_deviation <= radial_convergence_tolerance:
                break
            if stagnant_iterations >= stall_patience:
                break

        if best_x is None:
            raise RuntimeError("CMCF did not produce a finite candidate")
        # Later flow steps can drift after reaching the spherical fixed point.
        x = best_x
        final_weights = vertex_area_weights(x, f)
        radial_deviation = _radial_deviation(x, final_weights)
        if radial_deviation > radial_tolerance:
            raise RuntimeError(
                "CMCF did not converge close enough to a sphere "
                f"(radial deviation={radial_deviation:.3g}, limit={radial_tolerance:.3g})"
            )
        x -= np.average(x, axis=0, weights=final_weights)
        norms = np.linalg.norm(x, axis=1)
        if np.any(norms <= 1e-14):
            raise RuntimeError("radial projection would collapse a vertex")
        x /= norms[:, None]

    signed_areas = _signed_spherical_areas(x, f)
    if np.median(signed_areas) < 0:
        x = -x
        signed_areas = _signed_spherical_areas(x, f)
    if np.any(signed_areas <= 0.0):
        count = int(np.sum(signed_areas <= 0.0))
        raise RuntimeError(
            f"spherical projection is not locally injective ({count} flipped/collapsed faces)"
        )
    sphere_area = float(signed_areas.sum())
    if abs(sphere_area - 4.0 * np.pi) > coverage_tolerance * 4.0 * np.pi:
        raise RuntimeError(
            "spherical projection does not cover S^2 exactly once "
            f"(area={sphere_area:.12g}, expected={4.0 * np.pi:.12g})"
        )

    # Original-area lumping makes centering invariant to vertex sampling density.
    centering = mobius_center(
        x, original_vertex_weights, tolerance=centering_tolerance
    )
    if not centering.converged:
        raise RuntimeError(
            "Möbius centering failed to converge "
            f"(residual={centering.residual:.3g})"
        )
    x = centering.points

    log_scale, signed_areas = _face_log_scale(x, f, original_areas)
    spherical_vertex_weights = np.zeros(len(x), dtype=float)
    np.add.at(
        spherical_vertex_weights,
        f.ravel(),
        np.repeat(signed_areas / 3.0, 3),
    )
    vertex_log_scale = np.log(original_vertex_weights) - np.log(
        spherical_vertex_weights
    )
    vertex_log_scale -= np.dot(
        original_vertex_weights, vertex_log_scale
    ) / original_vertex_weights.sum()
    sphere_area = float(signed_areas.sum())
    if abs(sphere_area - 4.0 * np.pi) > coverage_tolerance * 4.0 * np.pi:
        raise RuntimeError("Möbius centering damaged spherical coverage")

    return ParameterizationResult(
        sphere_vertices=x,
        faces=f,
        original_face_areas=original_areas,
        original_vertex_weights=original_vertex_weights,
        face_log_scale=log_scale,
        vertex_log_scale=vertex_log_scale,
        flow_iterations=performed_iterations,
        radial_deviation=radial_deviation,
        sphere_area=sphere_area,
        min_spherical_face_area=float(signed_areas.min()),
        centering=centering,
        method=method,
        anchor_attempts=anchor_attempts,
        flash_initializer=flash_initializer,
    )
