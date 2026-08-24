"""Triangulation-independent transfer through a spherical parameterization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ._validation import as_faces, as_points


@dataclass(frozen=True)
class SurfaceTransfer:
    """Piecewise-linear target locations for points represented on the sphere."""

    face_indices: np.ndarray
    barycentric: np.ndarray
    sphere_points: np.ndarray
    surface_points: np.ndarray | None
    locator_used_global_fallback: np.ndarray | None = None
    preclip_min_barycentric: np.ndarray | None = None
    selected_face_chord_cross_norm: np.ndarray | None = None
    selected_face_gram_condition_number: np.ndarray | None = None
    ray_plane_abs_cosine: np.ndarray | None = None
    minimum_oriented_edge_margin: np.ndarray | None = None


def _unit(points: np.ndarray, name: str) -> np.ndarray:
    result = as_points(points, name=name)
    norms = np.linalg.norm(result, axis=1)
    if np.any(norms <= 1e-15):
        raise ValueError(f"{name} contains a zero point")
    return result / norms[:, None]


def _face_adjacency(faces: np.ndarray) -> np.ndarray:
    """Return the face across each directed edge (a,b), (b,c), (c,a)."""
    adjacency = np.full((len(faces), 3), -1, dtype=np.int64)
    owner: dict[tuple[int, int], tuple[int, int]] = {}
    for face_index, (a, b, c) in enumerate(faces):
        for edge_index, (u, v) in enumerate(((a, b), (b, c), (c, a))):
            key = (min(int(u), int(v)), max(int(u), int(v)))
            if key in owner:
                other_face, other_edge = owner.pop(key)
                adjacency[face_index, edge_index] = other_face
                adjacency[other_face, other_edge] = face_index
            else:
                owner[key] = (face_index, edge_index)
    if owner or np.any(adjacency < 0):
        raise ValueError("faces must form a closed edge-manifold triangulation")
    return adjacency


def _edge_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    normals = np.stack(
        (
            np.cross(tri[:, 0], tri[:, 1]),
            np.cross(tri[:, 1], tri[:, 2]),
            np.cross(tri[:, 2], tri[:, 0]),
        ),
        axis=1,
    )
    lengths = np.linalg.norm(normals, axis=2)
    if np.any(lengths <= 1e-15):
        raise ValueError("spherical triangulation contains a collapsed edge")
    return normals / lengths[:, :, None]


def _locate_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
    queries: np.ndarray,
    *,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    adjacency = _face_adjacency(faces)
    edge_normals = _edge_normals(vertices, faces)
    centers = vertices[faces].sum(axis=1)
    center_norms = np.linalg.norm(centers, axis=1)
    if np.any(center_norms <= 1e-15):
        raise ValueError("spherical triangulation contains a non-minor face")
    centers /= center_norms[:, None]
    current = cKDTree(centers).query(queries)[1].astype(np.int64)

    located = np.empty(len(queries), dtype=np.int64)
    used_global_fallback = np.zeros(len(queries), dtype=bool)
    minimum_oriented_edge_margin = np.empty(len(queries), dtype=float)
    for query_index, point in enumerate(queries):
        face_index = int(current[query_index])
        visited: set[int] = set()
        found = False
        # Crossing the most violated oriented edge is a spherical triangle walk.
        for _ in range(len(faces)):
            signed = edge_normals[face_index] @ point
            edge_index = int(np.argmin(signed))
            if signed[edge_index] >= -tolerance:
                found = True
                break
            if face_index in visited:
                break
            visited.add(face_index)
            face_index = int(adjacency[face_index, edge_index])

        if not found:
            # Numerical fallback: select the face with the least violated edge.
            signed = np.einsum("fek,k->fe", edge_normals, point)
            minima = signed.min(axis=1)
            face_index = int(np.argmax(minima))
            if minima[face_index] < -32.0 * tolerance:
                raise RuntimeError(
                    "query could not be located in the spherical triangulation; "
                    "the map may overlap or contain a flipped face"
                )
            used_global_fallback[query_index] = True
        located[query_index] = face_index
        minimum_oriented_edge_margin[query_index] = float(
            np.min(edge_normals[face_index] @ point)
        )
    return located, used_global_fallback, minimum_oriented_edge_margin


def _ray_barycentric(
    vertices: np.ndarray,
    faces: np.ndarray,
    queries: np.ndarray,
    face_indices: np.ndarray,
    *,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    tri = vertices[faces[face_indices]]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    plane_normals = np.cross(b - a, c - a)
    chord_cross_norm = np.linalg.norm(plane_normals, axis=1)
    denominators = np.einsum("ij,ij->i", plane_normals, queries)
    numerators = np.einsum("ij,ij->i", plane_normals, a)
    if np.any(np.abs(denominators) <= 1e-15):
        raise RuntimeError("a query ray is parallel to its target triangle")
    scale = numerators / denominators
    intersections = queries * scale[:, None]

    v0, v1, v2 = b - a, c - a, intersections - a
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    d20 = np.einsum("ij,ij->i", v2, v0)
    d21 = np.einsum("ij,ij->i", v2, v1)
    denominator = d00 * d11 - d01 * d01
    if np.any(denominator <= 1e-20):
        raise RuntimeError("target spherical triangulation contains a degenerate face")
    beta = (d11 * d20 - d01 * d21) / denominator
    gamma = (d00 * d21 - d01 * d20) / denominator
    barycentric = np.column_stack((1.0 - beta - gamma, beta, gamma))
    preclip_min_barycentric = barycentric.min(axis=1)
    if np.any(barycentric < -32.0 * tolerance):
        raise RuntimeError("spherical face location produced an exterior barycentric point")
    barycentric = np.maximum(barycentric, 0.0)
    barycentric /= barycentric.sum(axis=1, keepdims=True)
    intersections = np.einsum("ni,nij->nj", barycentric, tri)
    trace = d00 + d11
    discriminant = np.sqrt(np.maximum((d00 - d11) ** 2 + 4.0 * d01**2, 0.0))
    largest = 0.5 * (trace + discriminant)
    smallest = denominator / largest
    gram_condition = largest / smallest
    diagnostics = {
        "preclip_min_barycentric": preclip_min_barycentric,
        "selected_face_chord_cross_norm": chord_cross_norm,
        "selected_face_gram_condition_number": gram_condition,
        "ray_plane_abs_cosine": np.abs(denominators) / chord_cross_norm,
    }
    return barycentric, intersections, diagnostics


def locate_spherical_points(
    sphere_vertices: np.ndarray,
    faces: np.ndarray,
    queries: np.ndarray,
    *,
    surface_vertices: np.ndarray | None = None,
    tolerance: float = 1e-10,
) -> SurfaceTransfer:
    """Locate directions in a closed spherical mesh and interpolate its surface.

    Each query direction intersects one planar target triangle. The returned
    barycentric coordinates therefore transfer it to the corresponding triangle
    of the original target mesh, without requiring matching vertices or faces.
    """
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    sphere = _unit(sphere_vertices, "sphere_vertices")
    f = as_faces(faces, len(sphere))
    q = _unit(queries, "queries")
    target_surface = None
    if surface_vertices is not None:
        target_surface = as_points(surface_vertices, name="surface_vertices")
        if len(target_surface) != len(sphere):
            raise ValueError("surface_vertices and sphere_vertices must have equal length")

    (
        face_indices,
        used_global_fallback,
        minimum_oriented_edge_margin,
    ) = _locate_faces(sphere, f, q, tolerance=tolerance)
    barycentric, sphere_points, diagnostics = _ray_barycentric(
        sphere, f, q, face_indices, tolerance=tolerance
    )
    surface_points = None
    if target_surface is not None:
        surface_triangles = target_surface[f[face_indices]]
        surface_points = np.einsum("ni,nij->nj", barycentric, surface_triangles)
    return SurfaceTransfer(
        face_indices=face_indices,
        barycentric=barycentric,
        sphere_points=sphere_points,
        surface_points=surface_points,
        locator_used_global_fallback=used_global_fallback,
        minimum_oriented_edge_margin=minimum_oriented_edge_margin,
        **diagnostics,
    )
