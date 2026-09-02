from __future__ import annotations

import numpy as np
import pytest

from reya import (
    compress_handles,
    normalize_canceling_face_pairs,
    normalize_degenerate_faces,
    normalize_vertex_links,
)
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


def _sphere_with_canceling_flap() -> tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.0, 1e-3],
        ]
    )
    faces = np.asarray(
        [
            [0, 2, 1],
            [0, 1, 3],
            [1, 2, 3],
            [2, 0, 3],
            [0, 1, 4],
            [1, 0, 4],
        ],
        dtype=np.int64,
    )
    return vertices, faces


def _sphere_with_collapsed_face() -> tuple[np.ndarray, np.ndarray]:
    vertices, faces = octasphere(1)
    vertices = vertices.copy()
    first, second, collapsed = faces[0]
    vertices[collapsed] = 0.5 * (vertices[first] + vertices[second])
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
    assert np.array_equal(
        triangle_areas(first.vertices, first.faces), triangle_areas(vertices, faces)
    )
    assert np.array_equal(first.vertices, second.vertices)
    assert np.array_equal(first.faces, second.faces)
    assert first.splits == second.splits
    assert first.repaired_to_original[-1] == first.splits[0].original_vertex


def test_vertex_link_normalization_rejects_a_clean_sphere() -> None:
    vertices, faces = octasphere(1)
    with pytest.raises(ValueError, match="found no disconnected"):
        normalize_vertex_links(vertices, faces)


def test_canceling_face_normalization_is_deterministic_and_count_preserving() -> None:
    vertices, faces = _sphere_with_canceling_flap()

    first = normalize_canceling_face_pairs(vertices, faces)
    second = normalize_canceling_face_pairs(vertices, faces)

    validate_closed_genus_zero(first.vertices, first.faces)
    assert np.array_equal(first.vertices, vertices)
    assert len(first.faces) == len(faces)
    assert np.all(triangle_areas(first.vertices, first.faces) > 0.0)
    assert np.array_equal(first.faces, second.faces)
    assert first.repairs == second.repairs
    assert first.repairs[0].removed_faces == (4, 5)
    assert first.repairs[0].apex_vertex == 4
    assert first.repairs[0].base_edge == (0, 1)


def test_canceling_face_normalization_enforces_geometric_policy() -> None:
    vertices, faces = _sphere_with_canceling_flap()

    with pytest.raises(ValueError, match="too far from its base edge"):
        normalize_canceling_face_pairs(
            vertices,
            faces,
            max_apex_base_distance_fraction=1e-6,
        )

    clean_vertices, clean_faces = octasphere(1)
    with pytest.raises(ValueError, match="found no eligible"):
        normalize_canceling_face_pairs(clean_vertices, clean_faces)


def test_canceling_face_normalization_does_not_depend_on_face_row_order() -> None:
    vertices, faces = _sphere_with_canceling_flap()
    # Interleave the two flap rows with the legitimate faces incident on their
    # base edge. This guards the bookkeeping that repurposes those four rows.
    order = np.asarray([4, 2, 1, 5, 0, 3])

    repaired = normalize_canceling_face_pairs(vertices, faces[order])

    validate_closed_genus_zero(repaired.vertices, repaired.faces)
    assert len(repaired.faces) == len(faces)
    assert np.all(triangle_areas(repaired.vertices, repaired.faces) > 0.0)


def test_degenerate_face_normalization_is_bounded_and_prefix_preserving() -> None:
    vertices, faces = _sphere_with_collapsed_face()

    first = normalize_degenerate_faces(vertices, faces)
    second = normalize_degenerate_faces(vertices, faces)

    validate_closed_genus_zero(first.vertices, first.faces)
    assert np.array_equal(first.vertices, vertices)
    assert len(first.faces) == len(faces)
    assert np.all(triangle_areas(first.vertices, first.faces) > 0.0)
    assert np.array_equal(first.faces, second.faces)
    assert first.repairs == second.repairs
    assert len(first.repairs) == 1
    assert first.repairs[0].inserted_diagonal_ratio <= 2.5


def test_degenerate_face_normalization_fails_closed_outside_policy() -> None:
    vertices, faces = _sphere_with_collapsed_face()
    with pytest.raises(ValueError, match="no bounded legal edge flip"):
        normalize_degenerate_faces(
            vertices,
            faces,
            max_inserted_diagonal_ratio=0.1,
        )

    clean_vertices, clean_faces = octasphere(1)
    with pytest.raises(ValueError, match="found no collapsed"):
        normalize_degenerate_faces(clean_vertices, clean_faces)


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
