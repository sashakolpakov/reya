"""Explicit, audited completion of small boundary loops.

REYA's spherical parameterizer deliberately accepts only closed genus-zero
meshes.  This module provides a separate opt-in adapter for otherwise manifold
meshes with small holes.  It never repairs non-manifold edges, and it records
the geometric size of everything it caps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._validation import (
    as_faces,
    as_points,
    orient_outward,
    triangle_areas,
    validate_closed_genus_zero,
)


@dataclass(frozen=True)
class BoundaryCompletion:
    vertices: np.ndarray
    faces: np.ndarray
    original_vertex_count: int
    boundary_edges: int
    boundary_loops: int
    added_vertices: int
    added_faces: int
    total_boundary_length: float
    boundary_length_fraction: float
    max_loop_length: float


def _directed_boundary(faces: np.ndarray) -> np.ndarray:
    directed = np.vstack(
        (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])
    )
    undirected = np.sort(directed, axis=1)
    _, inverse, counts = np.unique(
        undirected, axis=0, return_inverse=True, return_counts=True
    )
    if np.any(counts > 2):
        raise ValueError("boundary completion refuses non-manifold edges")
    return directed[counts[inverse] == 1]


def _boundary_loops(boundary: np.ndarray) -> list[list[int]]:
    outgoing: dict[int, int] = {}
    incoming: dict[int, int] = {}
    for a, b in boundary:
        a, b = int(a), int(b)
        if a in outgoing or b in incoming:
            raise ValueError("boundary is not a disjoint union of oriented loops")
        outgoing[a] = b
        incoming[b] = a
    if outgoing.keys() != incoming.keys():
        raise ValueError("boundary orientation does not close into loops")

    unseen = set(outgoing)
    loops: list[list[int]] = []
    while unseen:
        start = min(unseen)
        loop: list[int] = []
        current = start
        while current in unseen:
            unseen.remove(current)
            loop.append(current)
            current = outgoing[current]
        if current != start or len(loop) < 3:
            raise ValueError("boundary contains an open chain or a short cycle")
        loops.append(loop)
    return loops


def cap_boundary_loops(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    max_boundary_length_fraction: float = 0.25,
    max_boundary_edges: int = 512,
) -> BoundaryCompletion:
    """Close small manifold boundary loops with one centroid fan per loop.

    The dimensionless length fraction is total boundary length divided by the
    square root of original surface area.  The operation is rejected if either
    registered limit is exceeded.  Added vertices have no semantic
    correspondence and should be excluded from benchmark ground truth.
    """
    if max_boundary_length_fraction <= 0.0:
        raise ValueError("max_boundary_length_fraction must be positive")
    if max_boundary_edges < 3:
        raise ValueError("max_boundary_edges must be at least three")
    v = as_points(vertices, name="vertices")
    f = as_faces(faces, len(v))
    areas = triangle_areas(v, f)
    if np.any(areas <= 0.0):
        raise ValueError("boundary completion requires positive-area triangles")

    boundary = _directed_boundary(f)
    if len(boundary) == 0:
        validate_closed_genus_zero(v, f)
        return BoundaryCompletion(
            vertices=v.copy(),
            faces=f.copy(),
            original_vertex_count=len(v),
            boundary_edges=0,
            boundary_loops=0,
            added_vertices=0,
            added_faces=0,
            total_boundary_length=0.0,
            boundary_length_fraction=0.0,
            max_loop_length=0.0,
        )
    if len(boundary) > max_boundary_edges:
        raise ValueError(
            f"boundary has {len(boundary)} edges, exceeding the registered "
            f"limit {max_boundary_edges}"
        )

    # Consistent winding makes every boundary edge point around its loop.
    oriented = orient_outward(v, f)
    boundary = _directed_boundary(oriented)
    loops = _boundary_loops(boundary)
    loop_lengths = []
    for loop in loops:
        points = v[np.asarray(loop)]
        loop_lengths.append(
            float(np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1).sum())
        )
    total_length = float(sum(loop_lengths))
    length_fraction = total_length / float(np.sqrt(areas.sum()))
    if length_fraction > max_boundary_length_fraction:
        raise ValueError(
            "boundary is too large for registered automatic completion "
            f"({length_fraction:.6g} > {max_boundary_length_fraction:.6g})"
        )

    completed_vertices = [*v]
    cap_faces: list[tuple[int, int, int]] = []
    for loop in loops:
        center_index = len(completed_vertices)
        completed_vertices.append(np.mean(v[np.asarray(loop)], axis=0))
        for index, a in enumerate(loop):
            b = loop[(index + 1) % len(loop)]
            cap_faces.append((b, a, center_index))
    completed_v = np.asarray(completed_vertices, dtype=float)
    completed_f = np.vstack((oriented, np.asarray(cap_faces, dtype=np.int64)))
    if np.any(triangle_areas(completed_v, completed_f[-len(cap_faces) :]) <= 0.0):
        raise ValueError("centroid fan produced a degenerate cap")
    validate_closed_genus_zero(completed_v, completed_f)

    return BoundaryCompletion(
        vertices=completed_v,
        faces=completed_f,
        original_vertex_count=len(v),
        boundary_edges=len(boundary),
        boundary_loops=len(loops),
        added_vertices=len(loops),
        added_faces=len(cap_faces),
        total_boundary_length=total_length,
        boundary_length_fraction=length_fraction,
        max_loop_length=max(loop_lengths),
    )
