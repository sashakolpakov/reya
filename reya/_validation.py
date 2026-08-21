"""Input and topology checks shared by reya's numerical routines."""

from __future__ import annotations

import numpy as np


def as_points(points: np.ndarray, *, name: str = "points") -> np.ndarray:
    result = np.asarray(points, dtype=float)
    if result.ndim != 2 or result.shape[1] != 3:
        raise ValueError(f"{name} must have shape (n, 3)")
    if len(result) < 4:
        raise ValueError(f"{name} must contain at least four points")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result


def as_faces(faces: np.ndarray, n_vertices: int, *, name: str = "faces") -> np.ndarray:
    result = np.asarray(faces)
    if result.ndim != 2 or result.shape[1] != 3:
        raise ValueError(f"{name} must have shape (m, 3)")
    if not np.issubdtype(result.dtype, np.integer):
        if not np.all(result == np.floor(result)):
            raise ValueError(f"{name} must contain integer vertex indices")
        result = result.astype(np.int64)
    else:
        result = result.astype(np.int64, copy=False)
    if len(result) < 4:
        raise ValueError(f"{name} must contain at least four triangles")
    if result.min(initial=0) < 0 or result.max(initial=-1) >= n_vertices:
        raise ValueError(f"{name} contains an out-of-range vertex index")
    if np.any(
        (result[:, 0] == result[:, 1])
        | (result[:, 1] == result[:, 2])
        | (result[:, 2] == result[:, 0])
    ):
        raise ValueError(f"{name} contains a triangle with repeated vertices")
    return result


def validate_closed_genus_zero(vertices: np.ndarray, faces: np.ndarray) -> None:
    """Fail closed unless a mesh is connected, closed, manifold, and genus zero."""
    n_vertices = len(vertices)
    directed = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0
    )
    edges = np.sort(directed, axis=1)
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    if np.any(counts != 2):
        boundary = int(np.sum(counts == 1))
        nonmanifold = int(np.sum(counts > 2))
        raise ValueError(
            "faces must describe a closed edge-manifold mesh "
            f"(boundary edges={boundary}, non-manifold edges={nonmanifold})"
        )

    used = np.unique(faces)
    if len(used) != n_vertices:
        raise ValueError("every vertex must belong to at least one face")

    parent = np.arange(n_vertices)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for a, b in unique_edges:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra
    if len({find(int(i)) for i in used}) != 1:
        raise ValueError("mesh must have exactly one connected component")

    chi = n_vertices - len(unique_edges) + len(faces)
    if chi != 2:
        raise ValueError(
            "spherical parameterization requires a closed orientable genus-zero "
            f"mesh (Euler characteristic is {chi}, expected 2)"
        )


def triangle_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    return 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )


def vertex_area_weights(
    vertices: np.ndarray, faces: np.ndarray, areas: np.ndarray | None = None
) -> np.ndarray:
    if areas is None:
        areas = triangle_areas(vertices, faces)
    weights = np.zeros(len(vertices), dtype=float)
    np.add.at(weights, faces.ravel(), np.repeat(areas / 3.0, 3))
    return weights


def orient_outward(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return consistently outward faces; reject locally inconsistent winding."""
    directed: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for face_index, (a, b, c) in enumerate(faces):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (min(int(u), int(v)), max(int(u), int(v)))
            directed.setdefault(key, []).append((face_index, int(u) < int(v)))

    adjacency: list[list[tuple[int, bool]]] = [[] for _ in range(len(faces))]
    for incidences in directed.values():
        if len(incidences) != 2:
            continue
        (f0, d0), (f1, d1) = incidences
        # Adjacent oriented faces must traverse their common edge oppositely.
        different_flip = d0 == d1
        adjacency[f0].append((f1, different_flip))
        adjacency[f1].append((f0, different_flip))

    flips = np.full(len(faces), -1, dtype=np.int8)
    flips[0] = 0
    stack = [0]
    while stack:
        f = stack.pop()
        for g, different in adjacency[f]:
            expected = int(flips[f]) ^ int(different)
            if flips[g] < 0:
                flips[g] = expected
                stack.append(g)
            elif flips[g] != expected:
                raise ValueError("mesh is not consistently orientable")

    result = faces.copy()
    mask = flips.astype(bool)
    result[mask] = result[mask][:, [0, 2, 1]]
    tri = vertices[result]
    signed_volume = np.sum(
        np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))
    ) / 6.0
    if abs(signed_volume) <= np.finfo(float).eps * max(1.0, np.ptp(vertices, axis=0).max() ** 3):
        raise ValueError("mesh has numerically zero enclosed volume")
    if signed_volume < 0:
        result = result[:, [0, 2, 1]]
    return result
