"""Linear spherical conformal maps for closed genus-zero triangle meshes.

The implementation follows the FLASH construction of Choi, Lam, and Lui:
one well-shaped triangle fixes a planar harmonic map, stereographic projection
puts that map on the sphere, and a linear Beltrami solve repairs the distortion
near the projection pole.  REYA adds deterministic anchor retries; the caller
still certifies every spherical face before accepting the result.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


_FLASH_FIXED_FRACTIONS = (0.1, 0.2, 0.5, 0.6)
_FLASH_FALLBACK_FIXED_FRACTIONS = (0.7, 0.8)


def _inverse_stereographic(planar: np.ndarray) -> np.ndarray:
    values = np.asarray(planar)
    if np.iscomplexobj(values):
        x = values.real
        y = values.imag
    else:
        x, y = values[:, 0], values[:, 1]
    denominator = 1.0 + x * x + y * y
    return np.column_stack(
        (
            2.0 * x / denominator,
            2.0 * y / denominator,
            (x * x + y * y - 1.0) / denominator,
        )
    )


def _signed_spherical_areas(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = points[faces]
    # The translated triple product is algebraically identical to
    # a dot (b cross c), but avoids catastrophic cancellation when all three
    # unit vectors are nearly coincident.  The sign is a certification
    # predicate, so a cancellation-prone form can falsely reject valid faces.
    determinant = np.einsum(
        "ij,ij->i",
        tri[:, 0],
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]),
    )
    denominator = 1.0 + np.einsum("ij,ij->i", tri[:, 0], tri[:, 1])
    denominator += np.einsum("ij,ij->i", tri[:, 1], tri[:, 2])
    denominator += np.einsum("ij,ij->i", tri[:, 2], tri[:, 0])
    return 2.0 * np.arctan2(determinant, denominator)


def _triangle_quality(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    e01 = tri[:, 1] - tri[:, 0]
    e12 = tri[:, 2] - tri[:, 1]
    e20 = tri[:, 0] - tri[:, 2]
    double_area = np.linalg.norm(np.cross(e01, -e20), axis=1)
    squared_perimeter = np.einsum("ij,ij->i", e01, e01)
    squared_perimeter += np.einsum("ij,ij->i", e12, e12)
    squared_perimeter += np.einsum("ij,ij->i", e20, e20)
    return 2.0 * np.sqrt(3.0) * double_area / squared_perimeter


def _solve_fixed(
    operator: sparse.spmatrix,
    fixed: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """Solve a homogeneous elliptic system with exact Dirichlet values."""
    n = operator.shape[0]
    fixed = np.asarray(fixed, dtype=np.int64)
    free_mask = np.ones(n, dtype=bool)
    free_mask[fixed] = False
    free = np.flatnonzero(free_mask)
    result = np.empty((n,) + np.asarray(values).shape[1:], dtype=np.asarray(values).dtype)
    result[fixed] = values
    rhs = -(operator[free][:, fixed] @ values)
    result[free] = spsolve(operator[free][:, free].tocsc(), rhs)
    if not np.all(np.isfinite(result)):
        raise RuntimeError("linear conformal solve produced non-finite coordinates")
    return result


def _planar_triangle(vertices: np.ndarray, face: np.ndarray) -> np.ndarray:
    p0, p1, p2 = vertices[face]
    first = p1 - p0
    second = p2 - p0
    length2 = float(first @ first)
    if length2 <= np.finfo(float).tiny:
        raise ValueError("anchor triangle has a collapsed edge")
    x2 = float(second @ first) / length2
    y2 = float(np.linalg.norm(np.cross(first, second))) / length2
    return np.array([0.0 + 0.0j, 1.0 + 0.0j, x2 + 1j * y2])


def _beltrami_coefficients(
    planar: np.ndarray,
    faces: np.ndarray,
    surface: np.ndarray,
) -> np.ndarray:
    uv = np.asarray(planar, dtype=float)[faces]
    e0 = uv[:, 2] - uv[:, 1]
    e1 = uv[:, 0] - uv[:, 2]
    e2 = uv[:, 1] - uv[:, 0]
    double_area = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0]
    if np.any(np.abs(double_area) <= np.finfo(float).tiny):
        raise RuntimeError("FLASH pole chart contains a numerically collapsed face")

    rows = np.repeat(np.arange(len(faces)), 3)
    cols = faces.ravel()
    dx_values = np.column_stack((e0[:, 1], e1[:, 1], e2[:, 1])).ravel()
    dy_values = -np.column_stack((e0[:, 0], e1[:, 0], e2[:, 0])).ravel()
    dx = sparse.coo_matrix(
        (dx_values / np.repeat(double_area, 3), (rows, cols)),
        shape=(len(faces), len(planar)),
    ).tocsr()
    dy = sparse.coo_matrix(
        (dy_values / np.repeat(double_area, 3), (rows, cols)),
        shape=(len(faces), len(planar)),
    ).tocsr()
    du = dx @ surface
    dv = dy @ surface
    e = np.einsum("ij,ij->i", du, du)
    g = np.einsum("ij,ij->i", dv, dv)
    f = np.einsum("ij,ij->i", du, dv)
    determinant = np.maximum(e * g - f * f, 0.0)
    denominator = e + g + 2.0 * np.sqrt(determinant)
    if np.any(denominator <= np.finfo(float).tiny):
        raise RuntimeError("FLASH Beltrami metric is singular")
    return (e - g + 2j * f) / denominator


def _linear_beltrami_map(
    planar: np.ndarray,
    faces: np.ndarray,
    coefficient: np.ndarray,
    fixed: np.ndarray,
) -> np.ndarray:
    modulus2 = np.abs(coefficient) ** 2
    denominator = 1.0 - modulus2
    if np.any(denominator <= 128.0 * np.finfo(float).eps):
        raise RuntimeError("FLASH Beltrami coefficient reached unit magnitude")
    a = (1.0 - 2.0 * coefficient.real + modulus2) / denominator
    b = -2.0 * coefficient.imag / denominator
    g = (1.0 + 2.0 * coefficient.real + modulus2) / denominator

    uv = planar[faces]
    ux0 = uv[:, 1, 1] - uv[:, 2, 1]
    uy0 = uv[:, 2, 0] - uv[:, 1, 0]
    ux1 = uv[:, 2, 1] - uv[:, 0, 1]
    uy1 = uv[:, 0, 0] - uv[:, 2, 0]
    ux2 = uv[:, 0, 1] - uv[:, 1, 1]
    uy2 = uv[:, 1, 0] - uv[:, 0, 0]
    double_area = np.abs(
        (uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1])
        - (uv[:, 1, 1] - uv[:, 0, 1]) * (uv[:, 2, 0] - uv[:, 0, 0])
    )
    if np.any(double_area <= np.finfo(float).tiny):
        raise RuntimeError("FLASH Beltrami chart contains a collapsed face")

    def entry(ux_i: np.ndarray, uy_i: np.ndarray, ux_j: np.ndarray, uy_j: np.ndarray) -> np.ndarray:
        return (
            a * ux_i * ux_j
            + b * (ux_i * uy_j + uy_i * ux_j)
            + g * uy_i * uy_j
        ) / double_area

    v00 = entry(ux0, uy0, ux0, uy0)
    v11 = entry(ux1, uy1, ux1, uy1)
    v22 = entry(ux2, uy2, ux2, uy2)
    v01 = entry(ux1, uy1, ux0, uy0)
    v12 = entry(ux2, uy2, ux1, uy1)
    v20 = entry(ux0, uy0, ux2, uy2)
    t0, t1, t2 = faces.T
    rows = np.column_stack((t0, t1, t2, t0, t1, t1, t2, t2, t0)).ravel()
    cols = np.column_stack((t0, t1, t2, t1, t0, t2, t1, t0, t2)).ravel()
    data = np.column_stack((v00, v11, v22, v01, v01, v12, v12, v20, v20)).ravel()
    operator = sparse.coo_matrix(
        (data, (rows, cols)), shape=(len(planar), len(planar))
    ).tocsr()
    return _solve_fixed(operator, fixed, planar[fixed])


def _harmonic_sphere_with_anchor(
    vertices: np.ndarray,
    faces: np.ndarray,
    laplacian: sparse.spmatrix,
    anchor_index: int,
) -> np.ndarray:
    anchor = faces[anchor_index]
    values = _planar_triangle(vertices, anchor)
    z = _solve_fixed(laplacian.astype(complex), anchor, values)
    z -= z.mean()
    sphere = _inverse_stereographic(z)

    north_denominator = 1.0 + sphere[:, 2]
    if np.any(north_denominator <= np.finfo(float).tiny):
        raise RuntimeError("FLASH projection landed exactly on its pole")
    opposite = sphere[:, 0] / north_denominator + 1j * sphere[:, 1] / north_denominator
    inner_order = np.argsort(
        np.abs(z[faces[:, 0]]) + np.abs(z[faces[:, 1]]) + np.abs(z[faces[:, 2]])
    )
    inner_index = int(inner_order[0] if inner_order[0] != anchor_index else inner_order[1])
    north_scale = np.mean(
        np.abs(z[anchor] - np.roll(z[anchor], -1))
    )
    inner = faces[inner_index]
    south_scale = np.mean(
        np.abs(opposite[inner] - np.roll(opposite[inner], -1))
    )
    if north_scale <= 0.0 or south_scale <= 0.0:
        raise RuntimeError("FLASH pole rescaling is singular")
    return _inverse_stereographic(
        z * np.sqrt(north_scale * south_scale) / north_scale
    )


def _flash_with_anchor(
    vertices: np.ndarray,
    faces: np.ndarray,
    laplacian: sparse.spmatrix,
    anchor_index: int,
    fixed_fraction: float,
) -> np.ndarray:
    sphere = _harmonic_sphere_with_anchor(
        vertices, faces, laplacian, anchor_index
    )

    north_denominator = 1.0 + sphere[:, 2]
    if np.any(north_denominator <= np.finfo(float).tiny):
        raise RuntimeError("FLASH correction chart landed exactly on its pole")
    planar = np.column_stack(
        (sphere[:, 0] / north_denominator, sphere[:, 1] / north_denominator)
    )
    fixed_count = max(3, int(round(fixed_fraction * len(vertices))))
    fixed = np.argsort(sphere[:, 2])[:fixed_count]
    coefficient = _beltrami_coefficients(planar, faces, vertices)
    corrected = _linear_beltrami_map(planar, faces, coefficient, fixed)
    return _inverse_stereographic(corrected)


def flash_spherical_map(
    vertices: np.ndarray,
    faces: np.ndarray,
    laplacian: sparse.spmatrix,
    *,
    anchor_trials: int = 8,
    allow_harmonic_fallback: bool = True,
) -> tuple[np.ndarray, int, float | None]:
    """Return a FLASH spherical conformal map and the number of anchor attempts.

    Several high-quality anchor triangles are tried deterministically. A trial
    is eligible only when all faces have one orientation and their signed areas
    sum to one sphere. ``allow_harmonic_fallback`` retains an uncorrected chart
    only after every corrected fraction fails; the high-level API enables that
    path only for its positive mean-value solve. The caller applies stricter
    scale-aware certification.
    """
    if anchor_trials < 1:
        raise ValueError("anchor_trials must be positive")
    quality_order = np.argsort(_triangle_quality(vertices, faces))[::-1]
    candidate_count = min(anchor_trials, len(quality_order))
    errors: list[str] = []
    orientation_rejections = 0
    coverage_rejections = 0

    def search(
        fractions: tuple[float, ...],
    ) -> tuple[float, np.ndarray, int, float | None] | None:
        nonlocal orientation_rejections, coverage_rejections
        best: tuple[float, np.ndarray, int, float | None] | None = None
        for attempt, anchor_index in enumerate(
            quality_order[:candidate_count], start=1
        ):
            for fixed_fraction in fractions:
                try:
                    sphere = _flash_with_anchor(
                        vertices, faces, laplacian, int(anchor_index), fixed_fraction
                    )
                    areas = _signed_spherical_areas(sphere, faces)
                    if np.median(areas) < 0.0:
                        sphere = -sphere
                        areas = -areas
                    if np.any(areas <= 0.0):
                        orientation_rejections += 1
                        continue
                    area_error = abs(float(areas.sum()) - 4.0 * np.pi)
                    if area_error > 1e-6 * 4.0 * np.pi:
                        coverage_rejections += 1
                        continue
                    score = float(np.quantile(areas, 0.001))
                    if best is None or score > best[0]:
                        best = (score, sphere, attempt, fixed_fraction)
                    break
                except (RuntimeError, ValueError) as error:
                    errors.append(str(error))
        return best

    def search_harmonic_fallback() -> tuple[float, np.ndarray, int, float | None] | None:
        """Retain a certified positive harmonic map if correction destabilizes it."""
        nonlocal orientation_rejections, coverage_rejections
        best: tuple[float, np.ndarray, int, float | None] | None = None
        for attempt, anchor_index in enumerate(
            quality_order[:candidate_count], start=1
        ):
            try:
                sphere = _harmonic_sphere_with_anchor(
                    vertices, faces, laplacian, int(anchor_index)
                )
                areas = _signed_spherical_areas(sphere, faces)
                if np.median(areas) < 0.0:
                    sphere = -sphere
                    areas = -areas
                if np.any(areas <= 0.0):
                    orientation_rejections += 1
                    continue
                area_error = abs(float(areas.sum()) - 4.0 * np.pi)
                if area_error > 1e-6 * 4.0 * np.pi:
                    coverage_rejections += 1
                    continue
                score = float(np.quantile(areas, 0.001))
                if best is None or score > best[0]:
                    best = (score, sphere, attempt, None)
            except (RuntimeError, ValueError) as error:
                errors.append(str(error))
        return best

    best = search(_FLASH_FIXED_FRACTIONS)
    if best is None:
        # Preserve every map accepted by the registered schedule.  These extra
        # continuation values are a deterministic last resort for otherwise
        # rejected inputs, rather than new candidates that could silently
        # replace an already reproducible result.
        best = search(_FLASH_FALLBACK_FIXED_FRACTIONS)
    if best is None and allow_harmonic_fallback:
        # The Beltrami correction is a quality refinement, not a validity
        # prerequisite. Positive mean-value harmonic maps already satisfy a
        # discrete maximum principle. Keep one only after every registered
        # corrected schedule failed, and subject it to the same orientation
        # and one-sphere coverage certificates.
        best = search_harmonic_fallback()
    if best is None:
        detail = (
            f"orientation rejects={orientation_rejections}, "
            f"coverage rejects={coverage_rejections}"
        )
        if errors:
            detail += f", last chart error: {errors[-1]}"
        raise RuntimeError(f"FLASH failed all {candidate_count} anchor trials: {detail}")
    return best[1], best[2], best[3]
