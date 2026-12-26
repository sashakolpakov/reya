"""Bidirectional soft refinement of a conformal mesh registration."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import product

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh

from ._validation import as_points, triangle_areas
from .parameterization import (
    ParameterizationResult,
    _cotangent_laplacian,
    _triangle_quadrature,
)
from .registration import (
    RegistrationResult,
    _neighbor_count,
    _query_coordinates,
    _soft_neighbors,
)


@dataclass(frozen=True)
class SoftCorrespondence:
    """Row-stochastic maps and the coarse sign selection diagnostics.

    Apply forward to target data and backward to source data. The two maps
    are fitted together but need not be inverses. Lower candidate scores are
    better. Each score adds the geometric fit, symmetry penalty and optional
    landmark penalty at the coarse stage. These are heuristic costs.
    """

    forward: csr_matrix
    backward: csr_matrix
    selected_candidate: str
    candidate_scores: dict[str, float]
    geometric_scores: dict[str, float] = field(default_factory=dict)
    symmetry_penalties: dict[str, float] = field(default_factory=dict)
    landmark_penalties: dict[str, float] = field(default_factory=dict)

    @property
    def src_to_dst(self) -> np.ndarray:
        return np.asarray(self.forward.argmax(axis=1)).ravel()

    @property
    def dst_to_src(self) -> np.ndarray:
        return np.asarray(self.backward.argmax(axis=1)).ravel()


@dataclass(frozen=True)
class _Surface:
    points: np.ndarray
    mass: np.ndarray
    basis: np.ndarray

    def axes(self) -> np.ndarray:
        return np.linalg.eigh(self.points.T @ (self.mass[:, None] * self.points))[1]


def _surface(vertices: np.ndarray, chart: ParameterizationResult, modes: int) -> _Surface:
    points = as_points(vertices)
    if points.shape != chart.sphere_vertices.shape or not np.allclose(
        triangle_areas(points, chart.faces), chart.original_face_areas, rtol=1e-7, atol=0
    ):
        raise ValueError("vertices must match the original mesh and vertex order")
    area = chart.original_vertex_weights.sum()
    mass = chart.original_vertex_weights / area
    points = (points - mass @ points) / np.sqrt(area)
    # Solve the lumped-mass Laplace-Beltrami eigenproblem in symmetric
    # coordinates. Skip the constant mode on the connected closed surface.
    inverse_root = diags(1 / np.sqrt(mass))
    operator = inverse_root @ _cotangent_laplacian(points, chart.faces) @ inverse_root
    if len(points) <= 2 * (modes + 1):
        _, vectors = np.linalg.eigh(operator.toarray())
    else:
        _, vectors = eigsh(
            operator, k=modes + 1, sigma=-1.0, which="LM",
            v0=np.random.default_rng(0).standard_normal(len(points)),
        )
    return _Surface(points, mass, inverse_root @ vectors[:, 1:modes + 1])


def _seeds(
    result: RegistrationResult, source: _Surface, target: _Surface
) -> Iterator[tuple[str, tuple[np.ndarray, np.ndarray]]]:
    def spherical(rotation):
        return _query_coordinates(
            result.source_sphere, result.target_sphere, rotation,
            result.source_features, result.target_features,
            result.correspondence_feature_weight,
        )

    yield "registration", spherical(result.rotation)
    if result.alignment is not None and result.alignment.candidate_rotations is not None:
        for index, rotation in enumerate(result.alignment.candidate_rotations):
            yield f"sphere-{index}", spherical(rotation)

    # A second, area-weighted E-Init in surface space. Retain all proper
    # signs until each candidate has been tested against intrinsic geometry.
    left, right = source.axes(), target.axes()
    for signs in product((-1, 1), repeat=3):
        rotation = (left * signs) @ right.T
        if np.linalg.det(rotation) > 0:
            label = "".join("+" if s == 1 else "-" for s in signs)
            yield f"surface({label})", (source.points @ rotation, target.points)


def _axis_moments(
    points: np.ndarray, chart: ParameterizationResult
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Principal axes and standardized cubic moments of continuous surface area."""
    samples, mass = _triangle_quadrature(
        points, chart.faces, chart.original_face_areas, "triangle-7"
    )
    mass /= mass.sum()
    samples -= mass @ samples
    values, axes = np.linalg.eigh(samples.T @ (mass[:, None] * samples))
    if values[0] <= 0:
        raise ValueError("soft refinement requires a full-dimensional surface")
    q = (samples @ axes) / np.sqrt(values)
    # Column j of E[q_i^2 q_j] changes sign only when axis j flips.
    moments = (mass[:, None] * q**2).T @ q
    return values / values.sum(), axes, moments


def _orientation_penalties(
    source: _Surface, target: _Surface,
    src: ParameterizationResult, dst: ParameterizationResult,
) -> tuple[np.ndarray, np.ndarray]:
    """Compare all proper signs, discounting unstable axes and changed skew."""
    a, left, u = _axis_moments(source.points, src)
    b, right, v = _axis_moments(target.points, dst)
    signs = np.array(list(product((-1, 1), repeat=3)))
    signs = signs[signs.prod(axis=1) * np.linalg.det(left @ right.T) > 0]
    rotations = (left * signs[:, None, :]) @ right.T

    # Symmetric normalization makes agreement small when a bend amplifies
    # just one column. A vanishing column provides no orientation evidence.
    energy = (u**2 + v**2).sum(axis=0)
    agreement = (u * v).sum(axis=0) / np.maximum(energy, 1e-12)
    support = signs @ agreement
    gap = min(np.diff(a).min(), np.diff(b).min())
    drift = np.max(np.abs(a - b))
    # Heuristic: ignore axis order when spectral drift reaches half a gap.
    stability = max(0.0, 1 - 2 * drift / gap) if gap > 1e-6 else 0.0
    # Mean excess dissimilarity over the three axes, relative to the
    # best proper sign. A tie contributes no penalty between tied signs.
    return rotations, stability * (support.max() - support) / 3


def _landmark_pairs(landmarks: ArrayLike, n: int, m: int) -> np.ndarray:
    pairs = np.asarray(landmarks)
    if (
        pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs)
        or not np.issubdtype(pairs.dtype, np.integer)
        or np.any(pairs < 0) or np.any(pairs >= [n, m])
    ):
        raise ValueError(
            "landmarks must be nonempty pairs of valid source and target vertex indices"
        )
    if any(len(np.unique(column)) != len(pairs) for column in pairs.T):
        raise ValueError("landmarks must pair distinct source and target vertices")
    return pairs.astype(np.intp, copy=False)


@dataclass(frozen=True)
class _Maps:
    forward: csr_matrix
    backward: csr_matrix
    source_mass: np.ndarray
    target_mass: np.ndarray

    def fit(self, x: np.ndarray, y: np.ndarray, *, proper: bool) -> np.ndarray:
        # Each direction contributes half of the Procrustes objective.
        cross = (x * self.source_mass[:, None]).T @ (self.forward @ y)
        cross += (self.backward @ x).T @ (y * self.target_mass[:, None])
        left, _, right = np.linalg.svd(cross)
        if proper and np.linalg.det(left @ right) < 0:
            left[:, -1] *= -1
        return left @ right

    def residual(self, x: np.ndarray, y: np.ndarray, cap: float = np.inf) -> float:
        f = np.linalg.norm(x - self.forward @ y, axis=1)
        b = np.linalg.norm(y - self.backward @ x, axis=1)
        forward = self.source_mass @ np.minimum(f, cap)
        backward = self.target_mass @ np.minimum(b, cap)
        return float((forward + backward) / 2)


def refine_soft_correspondence(
    result: RegistrationResult,
    src_vertices: np.ndarray,
    dst_vertices: np.ndarray,
    *,
    k: int = 8,
    use_symmetry: bool = True,
    landmarks: ArrayLike | None = None,
) -> SoftCorrespondence:
    """Refine a mesh registration using soft matches on both surfaces.

    Supply the original vertex arrays used with register_nonrigid or
    register_parameterizations. The meshes may have different tessellations.
    Each row has at most k neighbors. The original registration and certified
    chart transfer stay unchanged. For symmetric shapes, pass matched vertex
    indices as landmarks=[(src_id, dst_id), ...]. These guide orientation
    selection only and do not force exact interpolation at the landmarks.
    Set use_symmetry=False to isolate the effect of the area moment score.
    """
    src, dst = result.source_parameterization, result.target_parameterization
    if src is None or dst is None:
        raise ValueError("soft refinement requires both mesh parameterizations")
    if not isinstance(use_symmetry, (bool, np.bool_)):
        raise ValueError("use_symmetry must be a boolean")
    _neighbor_count(k, len(result.target_sphere))
    # Compare signs in a common low-frequency space before adding detail.
    # Allow eight samples per mode on coarse meshes, with a minimum of three.
    smaller = min(len(result.source_sphere), len(result.target_sphere))
    modes = min(48, max(3, smaller // 8))
    pairs = None
    if landmarks is not None:
        pairs = _landmark_pairs(
            landmarks, len(result.source_sphere), len(result.target_sphere)
        )
    source = _surface(src_vertices, src, modes)
    target = _surface(dst_vertices, dst, modes)
    if use_symmetry:
        rotations, penalties = _orientation_penalties(source, target, src, dst)

    def match(a: np.ndarray, b: np.ndarray) -> _Maps:
        return _Maps(
            _soft_neighbors(a, b, k), _soft_neighbors(b, a, k),
            source.mass, target.mass,
        )

    def update(maps: _Maps, count: int) -> tuple[_Maps, float]:
        # Spectral bases may change orientation freely. Spatial reflections
        # are forbidden. Balance the two distances by the current fit so a
        # large pose change reduces the influence of the rigid component.
        v = target.basis[:, :count]
        u = source.basis[:, :count]
        u = u @ maps.fit(u, v, proper=False)
        y = target.points
        x = source.points @ maps.fit(source.points, y, proper=True)
        scale = maps.residual(u, v) / max(maps.residual(x, y), 1e-12)
        updated = match(
            np.column_stack((u, scale * x)), np.column_stack((v, scale * y))
        )
        # The basis has unit mass norm per column. Limit the extra spatial
        # penalty to one third to reduce the influence of articulated limbs.
        score = updated.residual(u, v) / np.sqrt(u.shape[1])
        score += updated.residual(x, y, cap=0.1) / 0.3
        return updated, float(score)

    scores: dict[str, float] = {}
    geometry = {}
    symmetry = {}
    anchors = {}
    best = None
    for name, (a, b) in _seeds(result, source, target):
        maps = match(a, b)
        for count in (8, 12, 16):
            maps, score = update(maps, count)
        geometry[name] = score
        symmetry[name] = 0.0
        if use_symmetry:
            # Classify the fitted map. Different seeds can reach the same sign.
            fit = maps.fit(source.points, target.points, proper=True)
            sign = np.argmin(np.linalg.norm(rotations - fit, axis=(1, 2)))
            symmetry[name] = float(penalties[sign])
        anchors[name] = 0.0
        if pairs is not None:
            i, j = pairs.T
            forward = maps.forward[i] @ target.points - target.points[j]
            backward = maps.backward[j] @ source.points - source.points[i]
            anchors[name] = float(0.5 * (
                np.linalg.norm(forward, axis=1).mean()
                + np.linalg.norm(backward, axis=1).mean()
            ))
        scores[name] = score + symmetry[name] + anchors[name]
        if best is None or scores[name] < scores[best]:
            best, best_maps = name, maps

    for count in (20, 24, 32, 40, 48):
        if count > modes:
            break
        best_maps, _ = update(best_maps, count)
    return SoftCorrespondence(
        forward=best_maps.forward,
        backward=best_maps.backward,
        selected_candidate=best,
        candidate_scores=scores,
        geometric_scores=geometry,
        symmetry_penalties=symmetry,
        landmark_penalties=anchors,
    )
