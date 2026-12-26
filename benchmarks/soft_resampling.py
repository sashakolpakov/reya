"""Deterministic resampling of registered meshes for correspondence diagnostics."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from reya._validation import as_faces, as_points, orient_outward, validate_closed_genus_zero


def _normals(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def _safe(before, after):
    # Retain at least 10% of each triangle's old oriented projected area.
    return np.sum(before * after, axis=1) >= 0.1 * np.sum(before**2, axis=1)


def _decimate(points, faces, count, rng):
    """Collapse short edges in batches with disjoint deleted-vertex stars."""
    n = len(points)
    while n > count:
        edges = np.concatenate((faces[:, :2], faces[:, 1:], faces[:, [2, 0]]))
        neighbors = [set() for _ in points]
        for u, v in edges.tolist():
            neighbors[u].add(v)
        delta = points[edges[:, 0]] - points[edges[:, 1]]
        cost = np.sum(delta**2, axis=1) * rng.uniform(0.75, 1.25, len(edges))
        reserved = set()
        collapse = np.arange(len(points))
        chosen = []
        for u, v in edges[np.argsort(cost)].tolist():
            if u in reserved or not neighbors[u].isdisjoint(reserved):
                continue
            # On a closed triangulated sphere larger than a tetrahedron,
            # the only shared neighbors must be the two opposite vertices.
            if len(neighbors[u] & neighbors[v]) != 2:
                continue
            collapse[u] = v
            chosen.append(u)
            reserved.update(neighbors[u])
            reserved.add(u)

        proposed = collapse[faces]
        survives = (proposed != np.roll(proposed, 1, axis=1)).all(axis=1)
        valid = _safe(_normals(points, faces), _normals(points, proposed))
        rejected = set(faces[survives & ~valid].ravel())
        accepted = [u for u in chosen if u not in rejected][:n - count]
        if not accepted:
            raise ValueError("no safe edge collapse found at the requested resolution")

        # Restore all unselected stars. Each face contains at most one deletion.
        removed = np.zeros(len(points), dtype=bool)
        removed[accepted] = True
        affected = removed[faces].any(axis=1)
        faces = np.where(affected[:, None], proposed, faces)[survives | ~affected]
        n -= len(accepted)
    return faces


def resample(
    vertices: np.ndarray, faces: np.ndarray, count: int, seed: int
) -> tuple[np.ndarray, np.ndarray, csr_matrix]:
    """Return a reduced mesh and its barycentric map to the original vertices.

    Each output sample lies inside a single original triangle. Multiplying the
    weights by another registered mesh's coordinates gives its template truth.
    Checks cover topology and local orientation, not global self-intersection.
    """
    vertices = as_points(vertices)
    faces = as_faces(faces, len(vertices))
    if not isinstance(count, (int, np.integer)) or not 4 <= count <= len(vertices):
        raise ValueError("count must be an integer between 4 and the vertex count")
    validate_closed_genus_zero(vertices, faces)
    faces = orient_outward(vertices, faces)
    if np.any(np.linalg.norm(_normals(vertices, faces), axis=1) == 0):
        raise ValueError("degenerate input triangle")
    rng = np.random.default_rng(seed)
    reduced = _decimate(vertices, faces, int(count), rng)

    order = rng.permutation(np.unique(reduced))
    inverse = np.empty(len(vertices), dtype=np.int64)
    inverse[order] = np.arange(count)
    output_faces = inverse[rng.permutation(reduced)]

    # Pick an original incident triangle per survivor, with that vertex first.
    corners = np.concatenate([np.roll(faces, k, axis=1) for k in range(3)])
    corners = rng.permutation(corners)
    _, first = np.unique(corners[:, 0], return_index=True)
    support = corners[first[order]]
    offsets = rng.uniform(0.03, 0.09, size=(count, 2))
    before = _normals(vertices[order], output_faces)
    for _ in range(20):
        bary = np.column_stack((1.0 - offsets.sum(axis=1), offsets))
        weights = csr_matrix(
            (bary.ravel(), support.ravel(), np.arange(count + 1) * 3),
            shape=(count, len(vertices)),
        )
        points = weights @ vertices
        if np.all(_safe(before, _normals(points, output_faces))):
            validate_closed_genus_zero(points, output_faces)
            return points, output_faces, weights
        offsets *= 0.5
    raise ValueError("could not perturb the survivors without reversing a face")
