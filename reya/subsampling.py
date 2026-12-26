"""Resolve close soft-map choices with independent samples of local surface patches."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix, isspmatrix_csr
from scipy.spatial import cKDTree

from .geodesic import GeodesicRefinement, _candidates, _quality
from .robust import _Mesh, _mesh
from .soft import SoftCorrespondence, _Maps, _landmark_pairs


@dataclass(frozen=True)
class SubsampledRefinement:
    """The map, geodesic decision and paired patch comparisons.

    Scores average the local distortion over all draws and both directions.
    Each alternative earns a vote when it beats the geodesic choice in both
    directions on the same draw. Empty dictionaries mean there was no contest.
    """

    correspondence: SoftCorrespondence
    geodesic: GeodesicRefinement
    votes: dict[str, int]
    scores: dict[str, float]
    changed: bool


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _patches(mesh: _Mesh, rng: np.random.Generator) -> tuple[csr_matrix, np.ndarray]:
    # Choose triangles by area and points uniformly within triangles. This
    # samples the surface even when the vertex density varies dramatically.
    faces = rng.choice(len(mesh.faces), size=256, p=mesh.areas)
    weights = rng.dirichlet([1, 1, 1], len(faces))
    samples = csr_matrix(
        (weights.ravel(), mesh.faces[faces].ravel(), 3 * np.arange(len(faces) + 1)),
        shape=(len(faces), len(mesh.points)),
    )
    # Intrinsic neighborhoods keep a folded limb separate from nearby skin.
    # Discount high frequencies to reduce sensitivity to triangulation.
    coords = (samples @ mesh.basis[:, :24]) / np.arange(1, 25)**0.7
    neighbors = cKDTree(coords).query(coords, k=13)[1][:, 1:]
    return samples, neighbors


def _patch_errors(src: _Mesh, dst: _Mesh, maps: list[csr_matrix], rng) -> list[float]:
    samples, neighbors = _patches(src, rng)
    points = samples @ src.points
    normals = _unit(samples @ src.normals)
    u = points[neighbors] - points[:, None]
    size = np.linalg.norm(u, axis=2).sum(axis=1)
    errors = []
    for weights in maps:
        target = samples @ (weights @ dst.points)
        expected = _unit(samples @ (weights @ dst.normals))
        v = target[neighbors] - target[:, None]
        # Fit a different proper rotation to each local star. The normal
        # at its center is held out of the fit to test the orientation.
        left, _, right = np.linalg.svd(u.transpose(0, 2, 1) @ v)
        left[:, :, -1] *= np.sign(np.linalg.det(left @ right))[:, None]
        rotation = left @ right
        displacement = np.linalg.norm(u @ rotation - v, axis=2).sum(axis=1)
        scale = size + np.linalg.norm(v, axis=2).sum(axis=1)
        normal = (normals[:, None] @ rotation)[:, 0]
        mismatch = np.linalg.norm(normal - expected, axis=1)
        errors.append(float(np.mean(displacement / np.maximum(scale, 1e-12) + 0.5 * mismatch)))
    return errors


def _compare(a: _Mesh, b: _Mesh, candidates: dict[str, _Maps], rng):
    """The first entry is the incumbent. Use paired votes to avoid splitting ties."""
    forward = [maps.forward for maps in candidates.values()]
    backward = [maps.backward for maps in candidates.values()]
    errors = np.array([
        (_patch_errors(a, b, forward, rng), _patch_errors(b, a, backward, rng))
        for _ in range(9)
    ])
    # Exact rigid symmetries can differ by floating-point roundoff alone.
    wins = np.all(errors + 1e-12 < errors[:, :, :1], axis=1).sum(axis=0)
    votes = dict(zip(candidates, map(int, wins), strict=True))
    scores = dict(zip(candidates, map(float, errors.mean(axis=(0, 1))), strict=True))
    incumbent = next(iter(candidates))
    winner = min(scores, key=scores.get)
    if votes[winner] < 8 or scores[winner] >= 0.97 * scores[incumbent]:
        winner = incumbent
    return winner, votes, scores


def _geodesic_choice(initial, a, b, k, pairs):
    """Retain the matrices from the v2 comparison so they need only one solve."""
    start = _Maps(initial.forward, initial.backward, a.mass, b.mass)
    quality = _quality(a, b, start, pairs)
    maps = dict(_candidates(a, b, k))
    fits = {name: _quality(a, b, m, pairs) for name, m in maps.items()}
    scores = {name: q.score for name, q in fits.items()}
    if not scores or min(scores.values()) >= 0.95 * quality.score:
        return GeodesicRefinement(initial, quality, quality, fits, False), maps
    best = min(scores, key=scores.get)
    correspondence = SoftCorrespondence(
        forward=maps[best].forward, backward=maps[best].backward,
        selected_candidate=best, candidate_scores=scores,
        geometric_scores={name: q.geometric_score for name, q in fits.items()},
        landmark_penalties={name: q.landmark_error for name, q in fits.items()},
    )
    return GeodesicRefinement(correspondence, quality, fits[best], fits, True), maps


def refine_with_subsampling(
    initial: SoftCorrespondence,
    src_vertices: np.ndarray,
    src_faces: np.ndarray,
    dst_vertices: np.ndarray,
    dst_faces: np.ndarray,
    *,
    landmarks: ArrayLike | None = None,
    seed: int = 0,
) -> SubsampledRefinement:
    """Run geodesic refinement and check close alternatives on sampled patches.

    Pass the initial soft registration, original meshes and any original
    landmarks. Nine repeatable draws each sample 256 points independently on
    each surface. All candidates in a draw use the same samples. Switching
    requires eight paired wins and a mean distortion reduction above 3%.
    These votes measure sampling stability, not a probability of correctness.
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
    rng = np.random.default_rng(seed)
    k = max(np.diff(initial.forward.indptr).max(), np.diff(initial.backward.indptr).max())
    modes = min(48, max(3, min(n, m) // 8))
    a = _mesh(src_vertices, src_faces, modes)
    b = _mesh(dst_vertices, dst_faces, modes)
    base, maps = _geodesic_choice(initial, a, b, k, pairs)
    original = base.correspondence
    selected = original.selected_candidate
    pool = {selected: _Maps(original.forward, original.backward, a.mass, b.mass)}
    for name, quality in base.alternatives.items():
        if (name != selected and quality.score <= 1.05 * base.quality.score
                and quality.landmark_error <= base.quality.landmark_error):
            pool[name] = maps[name]
    if len(pool) == 1:
        return SubsampledRefinement(original, base, {}, {}, False)

    best, votes, scores = _compare(a, b, pool, rng)
    if best == selected:
        return SubsampledRefinement(original, base, votes, scores, False)
    updated = SoftCorrespondence(
        forward=pool[best].forward, backward=pool[best].backward,
        selected_candidate=best, candidate_scores=scores.copy(), geometric_scores=scores.copy(),
    )
    return SubsampledRefinement(updated, base, votes, scores, True)
