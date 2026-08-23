from __future__ import annotations

import numpy as np
import pytest

from reya import compress_handles, normalize_vertex_links
from reya._validation import triangle_areas, validate_closed_genus_zero

from ._meshes import octasphere


def _pinched_sphere() -> tuple[np.ndarray, np.ndarray]:
    vertices, faces = octasphere(2)
    neighbors = [set() for _ in range(len(vertices))]
    for face in faces:
        for index, vertex in enumerate(face):
            neighbors[int(vertex)].update(
                int(value) for offset, value in enumerate(face) if offset != index
            )
    pair = next(
        (first, second)
        for first in range(len(vertices))
        for second in range(first + 1, len(vertices))
        if second not in neighbors[first]
        and neighbors[first].isdisjoint(neighbors[second])
    )
    keep, remove = pair
    pinched_faces = faces.copy()
    pinched_faces[pinched_faces == remove] = keep
    pinched_faces[pinched_faces > remove] -= 1
    return np.delete(vertices, remove, axis=0), pinched_faces


def _double_pinched_sphere() -> tuple[np.ndarray, np.ndarray]:
    vertices, faces = octasphere(2)
    for _ in range(2):
        neighbors = [set() for _ in range(len(vertices))]
        for face in faces:
            for vertex in face:
                neighbors[int(vertex)].update(
                    int(value) for value in face if int(value) != int(vertex)
                )
        keep, remove = next(
            (first, second)
            for first in range(len(vertices))
            for second in range(first + 1, len(vertices))
            if second not in neighbors[first]
            and neighbors[first].isdisjoint(neighbors[second])
        )
        faces = faces.copy()
        faces[faces == remove] = keep
        faces[faces > remove] -= 1
        vertices = np.delete(vertices, remove, axis=0)
    return vertices, faces


def _torus(n_major: int = 10, n_minor: int = 6) -> tuple[np.ndarray, np.ndarray]:
    vertices = []
    for major in range(n_major):
        u = 2.0 * np.pi * major / n_major
        for minor in range(n_minor):
            v = 2.0 * np.pi * minor / n_minor
            radius = 2.0 + 0.6 * np.cos(v)
            vertices.append(
                [radius * np.cos(u), radius * np.sin(u), 0.6 * np.sin(v)]
            )
    faces = []
    index = lambda major, minor: (major % n_major) * n_minor + minor % n_minor
    for major in range(n_major):
        for minor in range(n_minor):
            a = index(major, minor)
            b = index(major + 1, minor)
            c = index(major + 1, minor + 1)
            d = index(major, minor + 1)
            faces.extend(([a, b, c], [a, c, d]))
    return np.asarray(vertices), np.asarray(faces, dtype=np.int64)


def test_vertex_link_normalization_splits_only_the_smaller_link_component() -> None:
    vertices, faces = _pinched_sphere()

    first = normalize_vertex_links(vertices, faces)
    second = normalize_vertex_links(vertices, faces)

    validate_closed_genus_zero(first.vertices, first.faces)
    assert len(first.vertices) == len(vertices) + 1
    assert len(first.faces) == len(faces)
    assert np.array_equal(first.vertices[: len(vertices)], vertices)
    assert np.array_equal(triangle_areas(first.vertices, first.faces), triangle_areas(vertices, faces))
    assert np.array_equal(first.vertices, second.vertices)
    assert np.array_equal(first.faces, second.faces)
    assert first.splits == second.splits
    assert first.repaired_to_original[-1] == first.splits[0].original_vertex


def test_vertex_link_normalization_rejects_a_clean_sphere() -> None:
    vertices, faces = octasphere(1)
    with pytest.raises(ValueError, match="found no disconnected"):
        normalize_vertex_links(vertices, faces)


def test_handle_compression_is_deterministic_and_preserves_the_raw_prefix() -> None:
    vertices, faces = _torus()

    first = compress_handles(
        vertices,
        faces,
        max_generator_cycle_edges=64,
        max_cut_boundary_length_fraction=5.0,
    )
    second = compress_handles(
        vertices,
        faces,
        max_generator_cycle_edges=64,
        max_cut_boundary_length_fraction=5.0,
    )

    validate_closed_genus_zero(first.vertices, first.faces)
    cycle_edges = len(first.selected_cycle.vertices)
    assert np.array_equal(first.vertices[: len(vertices)], vertices)
    assert len(first.vertices) == len(vertices) + cycle_edges + 2
    assert len(first.faces) == len(faces) + 2 * cycle_edges
    assert first.cut_boundary_edges == 2 * cycle_edges
    assert first.cut_boundary_loops == 2
    assert np.array_equal(first.vertices, second.vertices)
    assert np.array_equal(first.faces, second.faces)
    assert first.selected_cycle == second.selected_cycle


def test_handle_compression_rejects_a_sphere_and_tight_policy() -> None:
    sphere_vertices, sphere_faces = octasphere(1)
    with pytest.raises(ValueError, match="genus-one"):
        compress_handles(sphere_vertices, sphere_faces)

    torus_vertices, torus_faces = _torus()
    with pytest.raises(RuntimeError, match="rejected every generator"):
        compress_handles(
            torus_vertices,
            torus_faces,
            max_generator_cycle_edges=3,
            max_cut_boundary_length_fraction=1e-8,
        )


def test_handle_compression_rejects_chi_zero_with_disconnected_vertex_links() -> None:
    vertices, faces = _double_pinched_sphere()

    with pytest.raises(ValueError, match="one simple cyclic link"):
        compress_handles(vertices, faces)
