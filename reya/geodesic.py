"""Orientation-aware soft refinement using graph distances on both surfaces."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import solve
from scipy.sparse import csr_matrix, isspmatrix_csr
from scipy.sparse.csgraph import dijkstra

from .parameterization import _cotangent_laplacian
from .registration import _soft_neighbors
from .robust import _Mesh, _cross, _mesh
from .soft import SoftCorrespondence, _Maps, _landmark_pairs


@dataclass(frozen=True)
class MapQuality:
    """Symmetric diagnostics on the final maps, independent of ground truth."""

    spectral_residual: float
    spatial_residual: float
    normal_agreement: float
    nonpositive_area: float
    landmark_error: float

    @property
    def geometric_score(self) -> float:
        return self.spectral_residual + self.spatial_residual + 0.5 * (1 - self.normal_agreement)

    @property
    def score(self) -> float:
        return self.geometric_score + self.landmark_error


@dataclass(frozen=True)
class GeodesicRefinement:
    correspondence: SoftCorrespondence
    initial_quality: MapQuality
    quality: MapQuality
    alternatives: dict[str, MapQuality]
    changed: bool


def _normal_stats(src: _Mesh, dst: _Mesh, weights: csr_matrix) -> tuple[float, float]:
    expected = (weights @ dst.normals)[src.faces].mean(axis=1)
    actual = _cross(weights @ dst.points, src.faces)
    actual /= np.maximum(np.linalg.norm(actual, axis=1, keepdims=True), 1e-12)
    agreement = np.sum(actual * expected, axis=1)
    return float(src.areas @ agreement), float(src.areas @ (agreement <= 0))


def _quality(a: _Mesh, b: _Mesh, maps: _Maps, pairs: np.ndarray | None) -> MapQuality:
    f, g = maps.forward, maps.backward
    af, nf = _normal_stats(a, b, f)
    ag, ng = _normal_stats(b, a, g)
    x, y = a.points, b.points
    u, v = a.basis, b.basis
    spectral = maps.residual(u @ maps.fit(u, v, proper=False), v)
    spatial = maps.residual(x @ maps.fit(x, y, proper=True), y)
    anchor = 0.0
    if pairs is not None:
        i, j = pairs.T
        anchor = float(0.5 * (
            np.linalg.norm(f[i] @ y - y[j], axis=1).mean()
            + np.linalg.norm(g[j] @ x - x[i], axis=1).mean()
        ))
    return MapQuality(
        float(spectral / np.sqrt(u.shape[1])), spatial, (af + ag) / 2, (nf + ng) / 2, anchor
    )


def _extrema(mesh: _Mesh) -> tuple[np.ndarray, np.ndarray] | None:
    """Four separated local maxima of area-averaged edge distance."""
    # On a consistently oriented closed surface each directed edge occurs once.
    i = mesh.faces.ravel()
    j = mesh.faces[:, [1, 2, 0]].ravel()
    lengths = np.linalg.norm(mesh.points[i] - mesh.points[j], axis=1)
    graph = csr_matrix((lengths, (i, j)), shape=(len(mesh.points),) * 2)

    # Quadrature over the Voronoi cells of 24 farthest-point samples avoids
    # an all-pairs distance matrix. Start far from the surface centroid.
    seed = int(np.argmax(np.linalg.norm(mesh.points, axis=1)))
    nearest = np.full(len(mesh.points), np.inf)
    distances = np.empty((24, len(mesh.points)))
    for row in distances:
        row[:] = dijkstra(graph, indices=seed)
        nearest = np.minimum(nearest, row)
        seed = int(np.argmax(nearest))
    cell_mass = np.bincount(distances.argmin(axis=0), weights=mesh.mass, minlength=24)
    average = cell_mass @ distances
    local = np.ones(len(average), dtype=bool)
    local[i[average[i] < average[j]]] = False

    separation = 0.16 * distances.max()
    nearest.fill(np.inf)
    tips, fields = [], []
    for index in np.argsort(-average):
        if not local[index] or nearest[index] < separation:
            continue
        tips.append(index)
        fields.append(dijkstra(graph, indices=int(index)))
        nearest = np.minimum(nearest, fields[-1])
        if len(tips) == 4:
            return np.array(tips), np.column_stack(fields)
    return None


@dataclass(frozen=True)
class _Operators:
    fields: np.ndarray
    frequency: np.ndarray
    multiplication: np.ndarray
    derivative: np.ndarray


def _operators(mesh: _Mesh, distances: np.ndarray) -> _Operators:
    """Project multiplication and orientation-sensitive derivatives onto 24 modes."""
    basis = mesh.basis[:, :24]
    centered = distances - mesh.mass @ distances
    centered /= np.sqrt(mesh.mass @ centered**2)
    coeff = mesh.basis.T @ (mesh.mass[:, None] * centered)
    fields = mesh.basis @ coeff
    lap = _cotangent_laplacian(mesh.points, mesh.faces)
    values = np.diag(basis.T @ (lap @ basis))
    mult = np.array([basis.T @ ((mesh.mass * f)[:, None] * basis) for f in fields.T])

    # Integrate phi_i df wedge d(phi_j) over each oriented triangle. The
    # determinant uses reference coordinates, so no division by face area
    # is needed. A reflection reverses the sign of this operator.
    i, j, k = mesh.faces.T
    integral = (basis[i] + basis[j] + basis[k]) / 6
    du, dv = basis[j] - basis[i], basis[k] - basis[i]
    derivative = np.array([
        integral.T @ ((f[j] - f[i])[:, None] * dv - (f[k] - f[i])[:, None] * du)
        for f in fields.T
    ])
    derivative *= np.sqrt(fields.shape[1] * len(values)) / max(np.linalg.norm(derivative), 1e-12)
    return _Operators(coeff[:24], np.diag(values / values[-1]), mult, derivative)


def _functional_map(a: _Operators, b: _Operators, order: np.ndarray) -> np.ndarray:
    """Fit C taking target functions to source functions in the low modes."""
    u, v = a.fields, b.fields[:, order]
    n = len(u)
    identity = np.eye(n)
    # Row-major normal equations for ||C v - u||^2 + sum w ||X C - C Y||^2.
    # The dense system has fixed size 24^2 regardless of mesh resolution.
    system = np.kron(identity, v @ v.T)
    for left, right, weight in (
        ([a.frequency], [b.frequency], 1.0),
        (a.multiplication, b.multiplication[order], 1 / len(order)),
        (a.derivative, b.derivative[order], 1 / len(order)),
    ):
        for x, y in zip(left, right, strict=True):
            system += weight * (
                np.kron(x.T @ x, identity) + np.kron(identity, y @ y.T)
                - np.kron(x.T, y.T) - np.kron(x, y)
            )
    system.flat[::n * n + 1] += 1e-6
    return solve(system, (u @ v.T).ravel(), assume_a="pos").reshape(n, n)


def _candidates(a: _Mesh, b: _Mesh, k: int):
    if a.basis.shape[1] < 24:
        return
    src, dst = _extrema(a), _extrema(b)
    if src is None or dst is None:
        return
    i, d = src
    j, e = dst
    # Keep alternatives for nearly symmetric distance matrices.
    orders = np.array(list(permutations(range(4))))
    diff = d[i] - e[j][orders[:, :, None], orders[:, None, :]]
    shortlist = np.argsort(np.sum(diff**2, axis=(1, 2)))[:4].tolist()
    # The tips are already sorted by area-averaged distance. This ranking
    # can survive sampling noise that perturbs an individual shortest path.
    if 0 not in shortlist:
        shortlist.append(0)
    left, right = _operators(a, d), _operators(b, e)

    def match(x, y):
        return _Maps(_soft_neighbors(x, y, k), _soft_neighbors(y, x, k), a.mass, b.mass)

    for order in orders[shortlist]:
        c = _functional_map(left, right, order)
        u, s, vt = np.linalg.svd(c)
        # Split the singular values evenly so both queries use the same metric.
        maps = match((a.basis[:, :24] @ u) * np.sqrt(s), (b.basis[:, :24] @ vt.T) * np.sqrt(s))
        for count in (20, 24, 32, 40, 48):
            if count > a.basis.shape[1]:
                break
            x, y = a.basis[:, :count], b.basis[:, :count]
            maps = match(x @ maps.fit(x, y, proper=False), y)
        yield "geodesic(" + ",".join(map(str, order)) + ")", maps


def refine_with_geodesics(
    initial: SoftCorrespondence,
    src_vertices: np.ndarray,
    src_faces: np.ndarray,
    dst_vertices: np.ndarray,
    dst_faces: np.ndarray,
    *,
    landmarks: ArrayLike | None = None,
) -> GeodesicRefinement:
    """Compare a soft map to up to five oriented geodesic initializations.

    Supply the original meshes in the same vertex order. If the initial
    registration used landmarks, pass the same pairs again. The alternative
    maps inherit the largest row size of the input. Retain the initial map
    unless a candidate lowers the final score by more than five percent.
    This heuristic cannot resolve true symmetries or certify injectivity.
    """
    n, m = len(src_vertices), len(dst_vertices)
    for matrix, shape in ((initial.forward, (n, m)), (initial.backward, (m, n))):
        if not isspmatrix_csr(matrix) or matrix.shape != shape:
            raise ValueError("soft maps must be CSR matrices matching the supplied meshes")
        if (not np.isfinite(matrix.data).all() or np.any(matrix.data < 0)
                or not np.allclose(matrix.sum(axis=1), 1, rtol=1e-8, atol=1e-10)):
            raise ValueError("soft maps must have nonnegative finite weights and unit row sums")
    if landmarks is None and any(initial.landmark_penalties.values()):
        raise ValueError("supply the landmarks used for the initial correspondence")
    pairs = None if landmarks is None else _landmark_pairs(landmarks, n, m)
    k = max(np.diff(initial.forward.indptr).max(), np.diff(initial.backward.indptr).max())
    modes = min(48, max(3, min(n, m) // 8))
    a = _mesh(src_vertices, src_faces, modes)
    b = _mesh(dst_vertices, dst_faces, modes)
    start = _quality(a, b, _Maps(initial.forward, initial.backward, a.mass, b.mass), pairs)
    alternatives = {}
    best = None
    for name, maps in _candidates(a, b, k):
        quality = _quality(a, b, maps, pairs)
        alternatives[name] = quality
        if best is None or quality.score < alternatives[best].score:
            best, winner = name, maps
    if best is None or alternatives[best].score >= 0.95 * start.score:
        return GeodesicRefinement(initial, start, start, alternatives, False)

    updated = SoftCorrespondence(
        forward=winner.forward,
        backward=winner.backward,
        selected_candidate=best,
        candidate_scores={name: q.score for name, q in alternatives.items()},
        geometric_scores={name: q.geometric_score for name, q in alternatives.items()},
        landmark_penalties={name: q.landmark_error for name, q in alternatives.items()},
    )
    return GeodesicRefinement(updated, start, alternatives[best], alternatives, True)
