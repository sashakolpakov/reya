"""Optional soft registration with explicit recovery for a failed FLASH chart."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh

from ._validation import (
    as_faces, as_points, orient_outward, triangle_areas, validate_closed_genus_zero,
    vertex_area_weights,
)
from .parameterization import _cotangent_laplacian
from .registration import RegistrationResult, _neighbor_count, _soft_neighbors, register_nonrigid
from .soft import SoftCorrespondence, _Maps, _landmark_pairs, refine_soft_correspondence


@dataclass(frozen=True)
class SoftRegistration:
    """The conformal registration is absent when the intrinsic route was used."""

    correspondence: SoftCorrespondence
    registration: RegistrationResult | None
    flash_failure: str | None

    @property
    def method(self) -> str:
        return "intrinsic" if self.registration is None else "flash"


@dataclass(frozen=True)
class _Mesh:
    points: np.ndarray
    faces: np.ndarray
    areas: np.ndarray
    normals: np.ndarray
    mass: np.ndarray
    basis: np.ndarray


def _cross(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def _mesh(vertices, faces, modes):
    # Either endpoint could have failed first. Check both independently.
    points = as_points(vertices)
    faces = as_faces(faces, len(points))
    validate_closed_genus_zero(points, faces)
    faces = orient_outward(points, faces)
    areas = triangle_areas(points, faces)
    scale2 = max(float(np.ptp(points, axis=0).max()) ** 2, 1.0)
    if np.any(areas <= 128 * np.finfo(float).eps * scale2):
        raise ValueError("mesh contains a collapsed or near-collapsed triangle")
    mass = vertex_area_weights(points, faces, areas) / areas.sum()
    points = (points - mass @ points) / np.sqrt(areas.sum())
    normals = np.zeros_like(points)
    cross = _cross(points, faces)
    for column in faces.T:
        np.add.at(normals, column, cross)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

    laplacian = _cotangent_laplacian(points, faces)
    if len(points) <= 2 * (modes + 1):
        from scipy.linalg import eigh

        _, basis = eigh(laplacian.toarray(), np.diag(mass))
    else:
        _, basis = eigsh(
            laplacian, k=modes + 1, M=diags(mass), sigma=-1.0, which="LM",
            v0=np.random.default_rng(0).standard_normal(len(points)),
        )
    return _Mesh(points, faces, areas / areas.sum(), normals, mass, basis[:, 1:modes + 1])


def _orientation(src, dst, weights):
    """Compare normals induced by the map to interpolated outward normals."""
    expected = (weights @ dst.normals)[src.faces].mean(axis=1)
    actual = _cross(weights @ dst.points, src.faces)
    actual /= np.maximum(np.linalg.norm(actual, axis=1, keepdims=True), 1e-12)
    return float(src.areas @ np.sum(actual * expected, axis=1))


def _intrinsic(source, target, k, pairs):
    def match(u, v):
        return _Maps(
            _soft_neighbors(u, v, k), _soft_neighbors(v, u, k),
            source.mass, target.mass,
        )

    def step(maps, count, *, spatial=False):
        u = source.basis[:, :count]
        v = target.basis[:, :count]
        u = u @ maps.fit(u, v, proper=False)
        if spatial:
            x, y = source.points, target.points
            aligned = x @ maps.fit(x, y, proper=True)
            scale = maps.residual(u, v) / max(maps.residual(aligned, y), 1e-12)
            return match(np.c_[u, scale * aligned], np.c_[v, scale * y]), u, v
        return match(u, v), u, v

    x, y = source.points, target.points
    radius = np.sqrt(0.5 * (
        source.mass @ np.sum(x**2, axis=1) + target.mass @ np.sum(y**2, axis=1)
    ))
    scores, geometry, anchors = {}, {}, {}
    best = None
    # Eigenfunctions have arbitrary signs. Unlike physical axes, the first
    # three do not come with a handedness, so consider all eight choices.
    for signs in product((-1, 1), repeat=3):
        name = "intrinsic(" + "".join("+" if s == 1 else "-" for s in signs) + ")"
        maps = match(source.basis[:, :3] * signs, target.basis[:, :3])
        # One spatial update helps break reflections. Subsequent updates
        # stay intrinsic so a bent limb can move away from its rigid fit.
        for count in (8, 12, 16):
            maps, u, v = step(maps, count, spatial=count == 8)
        orientation = 0.5 * (
            _orientation(source, target, maps.forward)
            + _orientation(target, source, maps.backward)
        )
        aligned = x @ maps.fit(x, y, proper=True)
        geometry[name] = float(
            maps.residual(u, v) / np.sqrt(u.shape[1])
            + maps.residual(aligned, y) / radius + 0.5 * (1 - orientation)
        )
        anchors[name] = 0.0
        if pairs is not None:
            i, j = pairs.T
            f = np.linalg.norm(maps.forward[i] @ y - y[j], axis=1)
            b = np.linalg.norm(maps.backward[j] @ x - x[i], axis=1)
            anchors[name] = float((f.mean() + b.mean()) / (2 * radius))
        scores[name] = geometry[name] + anchors[name]
        if best is None or scores[name] < scores[best]:
            best, winner = name, maps
    for count in (20, 24, 32, 40, 48):
        if count > source.basis.shape[1]:
            break
        winner, _, _ = step(winner, count)
    return SoftCorrespondence(
        forward=winner.forward, backward=winner.backward,
        selected_candidate=best, candidate_scores=scores,
        geometric_scores=geometry, landmark_penalties=anchors,
    )


def register_soft_nonrigid(
    src_vertices: np.ndarray,
    src_faces: np.ndarray,
    dst_vertices: np.ndarray,
    dst_faces: np.ndarray,
    *,
    k: int = 8,
    landmarks: ArrayLike | None = None,
) -> SoftRegistration:
    """Register closed genus-zero meshes with a chart-free fallback.

    Only exhaustion of both FLASH initializers activates intrinsic recovery.
    All other failures propagate. Inspect method and flash_failure before
    using correspondence. The intrinsic route provides no spherical chart,
    injectivity certificate or barycentric surface transfer.
    """
    try:
        result = register_nonrigid(
            src_vertices, src_faces, dst_vertices, dst_faces,
            compute_surface_transfer=False,
        )
    except RuntimeError as error:
        if not str(error).startswith("FLASH cotangent and mean-value initializers both failed;"):
            raise
        failure = str(error)
    else:
        matches = refine_soft_correspondence(
            result, src_vertices, dst_vertices, k=k, landmarks=landmarks
        )
        return SoftRegistration(matches, result, None)

    n, m = len(src_vertices), len(dst_vertices)
    _neighbor_count(k, m)
    pairs = None if landmarks is None else _landmark_pairs(landmarks, n, m)
    modes = min(48, max(3, min(n, m) // 8))
    source = _mesh(src_vertices, src_faces, modes)
    target = _mesh(dst_vertices, dst_faces, modes)
    return SoftRegistration(_intrinsic(source, target, k, pairs), None, failure)
