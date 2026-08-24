from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import reya.bulk as bulk
import reya.bulk_hierarchy as bulk_hierarchy
import reya.bulk_reduction as bulk_reduction
from reya import cap_boundary_loops, normalize_vertex_links
from reya.bulk import (
    BULK_CHARGE_SIZE,
    BulkProxy,
    CarrierCells,
    fixed_bulk_charge,
    identity_bulk_proxy,
    map_proxy_points_to_sheet,
    map_sheet_points_to_proxy,
    raw_corner_proxy_locations,
    register_continuous_bulk,
    sheeted_surface_from_repair,
    uniformize_bulk,
    validate_carrier,
)
from reya.bulk_reduction import reduce_bulk_one_round

from ._meshes import asymmetric_surface, octasphere, rotation


def _bipyramid(vertex_count: int) -> tuple[np.ndarray, np.ndarray]:
    angles = 2.0 * np.pi * np.arange(vertex_count) / vertex_count
    radii = 1.0 + 0.08 * np.sin(angles + 0.37) + 0.03 * np.cos(2.0 * angles)
    ring = np.column_stack(
        (
            radii * np.cos(angles),
            radii * np.sin(angles),
            0.04 * np.sin(3.0 * angles + 0.2),
        )
    )
    vertices = np.vstack(
        (ring, [0.03, -0.02, 0.16], [-0.07, 0.05, -4.0 * vertex_count])
    )
    top, bottom = vertex_count, vertex_count + 1
    faces = []
    for index in range(vertex_count):
        following = (index + 1) % vertex_count
        faces.append((top, index, following))
        faces.append((bottom, following, index))
    faces = bulk.orient_outward(vertices, np.asarray(faces, dtype=np.int64))
    return vertices, faces


def _pinched_sphere() -> tuple[np.ndarray, np.ndarray]:
    vertices, faces = octasphere(2)
    neighbors = [set() for _ in vertices]
    for face in faces:
        for vertex in face:
            neighbors[int(vertex)].update(
                int(value) for value in face if value != vertex
            )
    keep, remove = next(
        (first, second)
        for first in range(len(vertices))
        for second in range(first + 1, len(vertices))
        if second not in neighbors[first]
        and neighbors[first].isdisjoint(neighbors[second])
    )
    pinched_faces = faces.copy()
    pinched_faces[pinched_faces == remove] = keep
    pinched_faces[pinched_faces > remove] -= 1
    return np.delete(vertices, remove, axis=0), pinched_faces


def test_sheet_adapter_records_split_corner_sheets_and_primary_sheet() -> None:
    raw_vertices, raw_faces = _pinched_sphere()
    repair = normalize_vertex_links(raw_vertices, raw_faces)

    surface = sheeted_surface_from_repair(
        raw_vertices,
        raw_faces,
        repair.vertices,
        repair.faces,
        repaired_to_raw_vertex=repair.repaired_to_original,
    )

    split = repair.splits[0]
    start = surface.raw_vertex_sheet_offsets[split.original_vertex]
    stop = surface.raw_vertex_sheet_offsets[split.original_vertex + 1]
    sheets = surface.raw_vertex_sheet_ids[start:stop]
    assert np.array_equal(sheets, [split.original_vertex, split.repaired_vertex])
    for face_index in split.incident_faces:
        corner = int(np.flatnonzero(raw_faces[face_index] == split.original_vertex)[0])
        assert surface.raw_corner_to_sheet_vertex[face_index, corner] == split.repaired_vertex
    raw_triangles = raw_vertices[raw_faces]
    raw_areas = np.linalg.norm(
        np.cross(
            raw_triangles[:, 1] - raw_triangles[:, 0],
            raw_triangles[:, 2] - raw_triangles[:, 0],
        ),
        axis=1,
    ) / 2.0
    scores = {
        int(sheet): sum(
            raw_areas[face_index]
            for face_index in range(len(raw_faces))
            for corner in range(3)
            if raw_faces[face_index, corner] == split.original_vertex
            and surface.raw_corner_to_sheet_vertex[face_index, corner] == sheet
        )
        for sheet in sheets
    }
    expected_primary = min(scores, key=lambda value: (-scores[value], value))
    assert surface.primary_sheet_vertex[split.original_vertex] == expected_primary
    changed_vertices = repair.vertices.copy()
    changed_vertices[split.repaired_vertex, 0] += 1e-6
    with pytest.raises(ValueError, match="raw geometry"):
        sheeted_surface_from_repair(
            raw_vertices,
            raw_faces,
            changed_vertices,
            repair.faces,
            repaired_to_raw_vertex=repair.repaired_to_original,
        )


def test_identity_proxy_certifies_all_faces_and_round_trips_barycentrics() -> None:
    vertices, faces = asymmetric_surface()
    surface = sheeted_surface_from_repair(vertices, faces, vertices, faces)
    proxy = identity_bulk_proxy(surface)
    certificate = validate_carrier(proxy)

    rng = np.random.default_rng(23)
    query_faces = rng.integers(0, len(faces), size=100)
    barycentric = rng.dirichlet(np.ones(3), size=100)
    forward = map_sheet_points_to_proxy(proxy, query_faces, barycentric)
    reverse = map_proxy_points_to_sheet(
        proxy, forward.face_indices, forward.barycentric
    )

    assert proxy.construction == "identity-common-refinement-v1"
    assert certificate.carrier_cells == len(faces)
    assert certificate.sheet_faces == certificate.proxy_faces == len(faces)
    assert np.array_equal(reverse.face_indices, query_faces)
    assert np.allclose(reverse.barycentric, barycentric, atol=1e-12)
    corners = raw_corner_proxy_locations(proxy)
    assert len(corners.face_indices) == 3 * len(faces)


def test_genuinely_coarser_proxy_has_a_certified_common_refinement() -> None:
    coarse_vertices, coarse_faces = octasphere(0)
    fine_vertices, fine_faces = octasphere(1)
    surface = sheeted_surface_from_repair(
        fine_vertices, fine_faces, fine_vertices, fine_faces
    )
    identity = np.broadcast_to(np.eye(3), (len(fine_faces), 3, 3)).copy()
    e0, e1, e2 = np.eye(3)
    ab = 0.5 * (e0 + e1)
    bc = 0.5 * (e1 + e2)
    ca = 0.5 * (e2 + e0)
    subdivision = np.asarray(
        [
            [e0, ab, ca],
            [ab, e1, bc],
            [ca, bc, e2],
            [ab, bc, ca],
        ]
    )
    proxy_barycentric = np.tile(subdivision, (len(coarse_faces), 1, 1))
    carrier = CarrierCells(
        carrier_vertex_count=len(fine_vertices),
        cell_vertex_indices=fine_faces.copy(),
        sheet_face_indices=np.arange(len(fine_faces), dtype=np.int64),
        proxy_face_indices=np.repeat(
            np.arange(len(coarse_faces), dtype=np.int64), 4
        ),
        sheet_barycentric=identity,
        proxy_barycentric=proxy_barycentric,
    )
    coarse_mass = np.zeros(len(coarse_faces), dtype=float)
    np.add.at(
        coarse_mass,
        carrier.proxy_face_indices,
        surface.sheet_face_raw_area,
    )
    proxy = BulkProxy(
        sheeted_surface=surface,
        vertices=coarse_vertices,
        faces=coarse_faces,
        carrier=carrier,
        face_raw_area=coarse_mass,
        construction="synthetic-octa-coarsening-fixture",
    )

    certificate = validate_carrier(proxy)
    changed_mass = coarse_mass.copy()
    delta = 0.25 * min(changed_mass[0], changed_mass[1])
    changed_mass[0] += delta
    changed_mass[1] -= delta
    with pytest.raises(ValueError, match="carrier-cell raw mass"):
        validate_carrier(replace(proxy, face_raw_area=changed_mass))
    query_faces = np.arange(len(fine_faces), dtype=np.int64)
    barycentric = np.full((len(fine_faces), 3), 1.0 / 3.0)
    forward = map_sheet_points_to_proxy(proxy, query_faces, barycentric)
    reverse = map_proxy_points_to_sheet(
        proxy, forward.face_indices, forward.barycentric
    )

    assert len(coarse_faces) < len(fine_faces)
    assert certificate.sheet_faces == len(fine_faces)
    assert certificate.proxy_faces == len(coarse_faces)
    assert certificate.carrier_cells == len(fine_faces)
    assert np.array_equal(reverse.face_indices, query_faces)
    assert np.allclose(reverse.barycentric, barycentric, atol=1e-12)


def test_boundary_caps_have_zero_raw_mass_but_remain_in_the_carrier() -> None:
    vertices, faces = octasphere(2)
    open_faces = faces[1:]
    completion = cap_boundary_loops(
        vertices,
        open_faces,
        max_boundary_length_fraction=10.0,
        max_boundary_edges=100,
    )
    surface = sheeted_surface_from_repair(
        vertices, open_faces, completion.vertices, completion.faces
    )
    proxy = identity_bulk_proxy(surface)

    assert np.all(surface.sheet_face_raw_area[: len(open_faces)] > 0.0)
    assert np.all(surface.sheet_face_raw_area[len(open_faces) :] == 0.0)
    assert len(proxy.carrier.sheet_face_indices) == len(completion.faces)
    assert proxy.face_raw_area.sum() == pytest.approx(
        np.sum(np.linalg.norm(
            np.cross(
                vertices[open_faces][:, 1] - vertices[open_faces][:, 0],
                vertices[open_faces][:, 2] - vertices[open_faces][:, 0],
            ),
            axis=1,
        ) / 2.0)
    )
    with pytest.raises(RuntimeError, match="zero-mass closure"):
        bulk._require_physical_sheet_faces(
            proxy, np.array([len(completion.faces) - 1])
        )


@pytest.mark.parametrize("link_size", [3, 4, 7, 64])
def test_one_round_reducer_removes_general_stars_and_certifies_counts(
    link_size: int,
) -> None:
    vertices, faces = _bipyramid(link_size)
    surface = sheeted_surface_from_repair(vertices, faces, vertices, faces)
    proxy = reduce_bulk_one_round(surface)
    certificate = validate_carrier(proxy)
    removed = len(vertices) - len(proxy.vertices)

    sheet_edges = 3 * len(faces) // 2
    proxy_edges = 3 * len(proxy.faces) // 2
    assert removed == 1
    assert not np.any(
        np.all(np.isclose(proxy.vertices, vertices[link_size]), axis=1)
    )
    assert len(proxy.faces) == len(faces) - 2 * removed
    assert proxy_edges == sheet_edges - 3 * removed
    assert certificate.proxy_faces == len(proxy.faces)
    assert proxy.construction == "independent-balanced-star-overlay-v1"

    rng = np.random.default_rng(101)
    query_faces = np.repeat(np.arange(len(faces), dtype=np.int64), 3)
    barycentric = rng.dirichlet(np.ones(3), size=len(query_faces))
    forward = map_sheet_points_to_proxy(proxy, query_faces, barycentric)
    reverse = map_proxy_points_to_sheet(
        proxy, forward.face_indices, forward.barycentric
    )
    assert np.array_equal(reverse.face_indices, query_faces)
    assert np.allclose(reverse.barycentric, barycentric, atol=2e-10)


def test_one_round_reducer_selects_simultaneous_stars() -> None:
    vertices, faces = asymmetric_surface(2)
    surface = sheeted_surface_from_repair(vertices, faces, vertices, faces)
    proxy = reduce_bulk_one_round(surface)
    removed = len(vertices) - len(proxy.vertices)
    adjacency = [set() for _ in vertices]
    for face in faces:
        for vertex in face:
            adjacency[int(vertex)].update(
                int(other) for other in face if other != vertex
            )
    retained = {
        index
        for index, point in enumerate(vertices)
        if np.any(np.all(np.isclose(proxy.vertices, point), axis=1))
    }
    removed_ids = sorted(set(range(len(vertices))) - retained)

    assert removed >= 2
    for position, first in enumerate(removed_ids):
        first_closed = {first, *adjacency[first]}
        for second in removed_ids[position + 1 :]:
            assert first_closed.isdisjoint({second, *adjacency[second]})
    assert len(proxy.faces) == len(faces) - 2 * removed
    validate_carrier(proxy)


def test_one_round_reducer_resolves_shared_diagonal_conflict_once() -> None:
    vertices, faces = _bipyramid(4)
    surface = sheeted_surface_from_repair(vertices, faces, vertices, faces)
    proxy = reduce_bulk_one_round(surface)

    assert len(vertices) - len(proxy.vertices) == 1
    assert len(faces) - len(proxy.faces) == 2
    validate_carrier(proxy)


@pytest.mark.parametrize("cyclic_shift", [0, 3])
def test_one_round_reducer_is_rigid_permutation_and_scale_equivariant(
    cyclic_shift: int,
) -> None:
    vertices, faces = _bipyramid(7)
    source = sheeted_surface_from_repair(vertices, faces, vertices, faces)
    source_proxy = reduce_bulk_one_round(source)
    rng = np.random.default_rng(103)
    if cyclic_shift:
        permutation = np.concatenate(
            (
                np.roll(np.arange(7, dtype=np.int64), cyclic_shift),
                np.arange(7, len(vertices), dtype=np.int64),
            )
        )
    else:
        permutation = rng.permutation(len(vertices))
    inverse = np.argsort(permutation)
    transform = rotation(0.41)
    scale = 2.7
    target_vertices = (scale * (vertices @ transform.T))[permutation]
    target_faces = inverse[faces]
    target = sheeted_surface_from_repair(
        target_vertices, target_faces, target_vertices, target_faces
    )
    target_proxy = reduce_bulk_one_round(target)

    barycentric = np.full((len(faces), 3), 1.0 / 3.0)
    face_indices = np.arange(len(faces), dtype=np.int64)
    source_location = map_sheet_points_to_proxy(
        source_proxy, face_indices, barycentric
    )
    target_location = map_sheet_points_to_proxy(
        target_proxy, face_indices, barycentric
    )
    source_points = np.einsum(
        "ni,nij->nj",
        source_location.barycentric,
        source_proxy.vertices[source_proxy.faces[source_location.face_indices]],
    )
    target_points = np.einsum(
        "ni,nij->nj",
        target_location.barycentric,
        target_proxy.vertices[target_proxy.faces[target_location.face_indices]],
    )
    assert len(source_proxy.vertices) == len(target_proxy.vertices)
    assert len(source_proxy.faces) == len(target_proxy.faces)
    assert np.allclose(target_points, scale * (source_points @ transform.T), atol=2e-10)


def test_one_round_reducer_preserves_zero_mass_cap_carrier() -> None:
    vertices, faces = _bipyramid(4)
    bottom = len(vertices) - 1
    raw_faces = faces[np.any(faces == bottom, axis=1)].copy()
    top = len(vertices) - 2
    raw_vertices = np.delete(vertices, top, axis=0)
    raw_faces[raw_faces > top] -= 1
    completion = cap_boundary_loops(
        raw_vertices,
        raw_faces,
        max_boundary_length_fraction=10.0,
        max_boundary_edges=100,
    )
    surface = sheeted_surface_from_repair(
        raw_vertices, raw_faces, completion.vertices, completion.faces
    )
    proxy = reduce_bulk_one_round(surface)
    cap_center = len(raw_vertices)

    assert not np.any(np.all(np.isclose(proxy.vertices, completion.vertices[cap_center]), axis=1))
    assert proxy.face_raw_area.sum() == pytest.approx(
        surface.sheet_face_raw_area.sum()
    )
    cap_cells = proxy.carrier.sheet_face_indices >= len(raw_faces)
    cell_mass = bulk._carrier_cell_raw_mass(proxy)
    assert np.any(cap_cells)
    assert np.all(cell_mass[cap_cells] == 0.0)
    validate_carrier(proxy)


def test_one_round_reducer_rejects_unresolved_symmetry() -> None:
    vertices, faces = octasphere(0)
    surface = sheeted_surface_from_repair(vertices, faces, vertices, faces)

    with pytest.raises(ValueError, match="no unambiguous"):
        reduce_bulk_one_round(surface)


def test_one_round_reducer_keeps_opposite_octahedron_closed_stars_disjoint() -> None:
    vertices, faces = octasphere(0)
    vertices = vertices * np.asarray(
        [1.01, 1.19, 0.91, 1.31, 0.83, 1.43]
    )[:, None]
    faces = bulk.orient_outward(vertices, faces)
    surface = sheeted_surface_from_repair(vertices, faces, vertices, faces)
    proxy = reduce_bulk_one_round(surface)
    removed = {
        index
        for index, point in enumerate(vertices)
        if not np.any(np.all(np.isclose(proxy.vertices, point), axis=1))
    }

    assert not ({0, 1} <= removed)
    assert not ({2, 3} <= removed)
    assert not ({4, 5} <= removed)
    validate_carrier(proxy)


def test_one_round_reducer_rejects_a_complement_existing_diagonal() -> None:
    ring, _ = _bipyramid(4)
    ring = ring[:4]
    apex = np.array([[0.03, -0.02, 0.11]])
    vertices = np.vstack((ring, apex))
    fan = [(4, index, (index + 1) % 4) for index in range(4)]
    cap = [(0, 2, 1), (0, 3, 2)]
    faces = bulk.orient_outward(
        vertices, np.asarray([*fan, *cap], dtype=np.int64)
    )
    surface = sheeted_surface_from_repair(vertices, faces, vertices, faces)
    link = (0, 1, 2, 3)
    proposal = bulk_reduction._StarProposal(
        center=4,
        signature=(0,),
        link=link,
        removed_faces=(0, 1, 2, 3),
        triangles=bulk_reduction._balanced_triangulation(link),
        diagonals=frozenset({(0, 2)}),
    )

    assert bulk_reduction._admissible_proposals(surface, {4: proposal}) == {}
    with pytest.raises(ValueError, match="pre-existing diagonal"):
        bulk_reduction._validate_selected(surface, (proposal,))


def test_one_round_reducer_rejects_a_complement_duplicate_face_before_selection() -> None:
    vertices = np.asarray(
        [
            [1.11, 0.91, 1.03],
            [-0.97, -1.17, 0.83],
            [-1.09, 1.23, -0.79],
            [0.89, -0.73, -1.31],
        ]
    )
    faces = bulk.orient_outward(
        vertices,
        np.asarray(
            [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)],
            dtype=np.int64,
        ),
    )
    surface = sheeted_surface_from_repair(vertices, faces, vertices, faces)
    center = 0
    removed_faces = tuple(
        index for index, face in enumerate(faces) if center in face
    )
    opposite = tuple(int(value) for value in faces[np.all(faces != center, axis=1)][0])
    proposal = bulk_reduction._StarProposal(
        center=center,
        signature=(0,),
        link=opposite,
        removed_faces=removed_faces,
        triangles=(opposite,),
        diagonals=frozenset(),
    )

    assert bulk_reduction._admissible_proposals(surface, {center: proposal}) == {}


def test_one_round_reducer_rejects_a_degenerate_replacement_before_selection() -> None:
    vertices, faces = _bipyramid(5)
    vertices[[0, 2, 4]] = np.asarray(
        [[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    )
    faces = bulk.orient_outward(vertices, faces)
    surface = sheeted_surface_from_repair(vertices, faces, vertices, faces)
    center = 5
    link = (0, 1, 2, 3, 4)
    proposal = bulk_reduction._StarProposal(
        center=center,
        signature=(0,),
        link=link,
        removed_faces=tuple(
            index for index, face in enumerate(faces) if center in face
        ),
        triangles=bulk_reduction._balanced_triangulation(link),
        diagonals=frozenset({(0, 2), (2, 4)}),
    )

    assert bulk_reduction._admissible_proposals(surface, {center: proposal}) == {}
    with pytest.raises(ValueError, match="degenerate triangle"):
        bulk_reduction._validate_selected(surface, (proposal,))


def test_carrier_validator_rejects_a_nonphysical_barycentric_edit() -> None:
    vertices, faces = asymmetric_surface()
    surface = sheeted_surface_from_repair(vertices, faces, vertices, faces)
    proxy = identity_bulk_proxy(surface)
    changed = proxy.carrier.sheet_barycentric.copy()
    changed[0, 0] = [0.8, 0.3, -0.1]
    broken = replace(proxy, carrier=replace(proxy.carrier, sheet_barycentric=changed))

    with pytest.raises(ValueError, match="identity carrier"):
        validate_carrier(broken)


def test_fixed_nearest_score_uses_the_untrimmed_weighted_mean() -> None:
    values = np.array([1.0, 2.0, 100.0])
    weights = np.array([0.2, 0.3, 0.5])

    assert bulk._weighted_mean(values, weights) == pytest.approx(50.8)


def test_tied_fixed_nearest_candidates_are_rejected() -> None:
    with pytest.raises(ValueError, match="ambiguous"):
        bulk._select_candidate(np.ones(4))


def test_scale_free_ray_barycentric_accepts_a_tiny_well_shaped_face() -> None:
    base = np.ones(3)
    base /= np.linalg.norm(base)
    first = np.array([1.0, -1.0, 0.0])
    first /= np.linalg.norm(first)
    second = np.cross(base, first)
    epsilon = 1e-11
    vertices = np.asarray(
        [
            base,
            (base + epsilon * first) / np.linalg.norm(base + epsilon * first),
            (base + epsilon * second) / np.linalg.norm(base + epsilon * second),
        ]
    )
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    expected = np.array([[0.2, 0.3, 0.5]])
    affine = expected @ vertices
    query = affine / np.linalg.norm(affine, axis=1)[:, None]

    observed = bulk._stable_ray_barycentric(
        vertices,
        faces,
        query,
        np.array([0]),
        tolerance=1e-10,
    )

    assert np.allclose(observed, expected, atol=2e-5)


def test_scale_free_ray_barycentric_rejects_an_ill_conditioned_face() -> None:
    base = np.ones(3)
    base /= np.linalg.norm(base)
    first = np.array([1.0, -1.0, 0.0])
    first /= np.linalg.norm(first)
    second = np.cross(base, first)
    epsilon = 1e-8
    vertices = np.asarray(
        [
            base,
            (base + epsilon * first) / np.linalg.norm(base + epsilon * first),
            (base + epsilon * first + epsilon * 1e-9 * second)
            / np.linalg.norm(base + epsilon * first + epsilon * 1e-9 * second),
        ]
    )

    with pytest.raises(RuntimeError, match="scale-free|ill-conditioned"):
        bulk._stable_ray_barycentric(
            vertices,
            np.array([[0, 1, 2]], dtype=np.int64),
            np.array([base]),
            np.array([0]),
            tolerance=1e-10,
        )


def test_fixed_bulk_charge_has_constant_size_and_one_uniformizer_path(
    monkeypatch,
) -> None:
    vertices, faces = asymmetric_surface()
    surface = sheeted_surface_from_repair(vertices, faces, vertices, faces)
    proxy = identity_bulk_proxy(surface)
    calls = {"mean_value": 0, "solve": 0}
    original_mean_value = bulk._mean_value_laplacian
    original_solve = bulk._solve_fixed

    def counted_mean_value(*args):
        calls["mean_value"] += 1
        return original_mean_value(*args)

    def counted_solve(*args):
        calls["solve"] += 1
        assert np.asarray(args[2]).ndim == 2
        assert np.asarray(args[2]).shape[1] == 2
        return original_solve(*args)

    monkeypatch.setattr(bulk, "_mean_value_laplacian", counted_mean_value)
    monkeypatch.setattr(bulk, "_solve_fixed", counted_solve)
    mapping = uniformize_bulk(proxy)
    signed = np.abs(
        np.asarray(
            [
                2.0
                * np.arctan2(
                    np.dot(a, np.cross(b - a, c - a)),
                    1.0 + np.dot(a, b) + np.dot(b, c) + np.dot(c, a),
                )
                for a, b, c in mapping.precenter_sphere_vertices[faces]
            ]
        )
    )
    charge = fixed_bulk_charge(proxy, mapping.precenter_sphere_vertices)

    rng = np.random.default_rng(31)
    face_permutation = rng.permutation(len(faces))
    reordered_faces = faces[face_permutation]
    reordered_surface = sheeted_surface_from_repair(
        vertices, reordered_faces, vertices, reordered_faces
    )
    reordered_proxy = identity_bulk_proxy(reordered_surface)
    reordered_charge = fixed_bulk_charge(
        reordered_proxy, mapping.precenter_sphere_vertices
    )

    assert mapping.algorithm == "single-positive-mean-value-tutte-v1"
    assert mapping.anchor_vertex >= 0
    assert calls == {"mean_value": 1, "solve": 1}
    assert len(charge.points) == BULK_CHARGE_SIZE
    assert len(charge.weights) == BULK_CHARGE_SIZE
    assert np.all(charge.weights > 0.0)
    assert charge.weights.sum() == pytest.approx(proxy.face_raw_area.sum())
    assert np.allclose(np.linalg.norm(charge.points, axis=1), 1.0)
    assert np.allclose(reordered_charge.points, charge.points, atol=2e-14)
    assert np.allclose(reordered_charge.weights, charge.weights, atol=0.0)
    assert np.allclose(reordered_charge.features, charge.features, atol=2e-13)
    assert charge.cell_indices.shape == (BULK_CHARGE_SIZE,)
    assert charge.proxy_barycentric.shape == (BULK_CHARGE_SIZE, 3)


def test_experimental_bulk_path_is_rotation_and_permutation_equivariant(
    monkeypatch,
) -> None:
    monkeypatch.setattr(bulk_hierarchy, "_HIERARCHY_FACE_BUDGET", 112)
    vertices, faces = asymmetric_surface()
    expected_rotation = rotation()
    rng = np.random.default_rng(7)
    permutation = rng.permutation(len(vertices))
    inverse = np.argsort(permutation)
    target_vertices = (vertices @ expected_rotation.T)[permutation]
    target_faces = inverse[faces]
    source = sheeted_surface_from_repair(vertices, faces, vertices, faces)
    target = sheeted_surface_from_repair(
        target_vertices, target_faces, target_vertices, target_faces
    )

    result = register_continuous_bulk(source, target)

    assert len(result.source_map.hierarchy.transitions) >= 2
    assert len(result.target_map.hierarchy.transitions) >= 2
    assert result.alignment.algorithm == "fixed-nearest-charge-v1"
    assert result.alignment.charge_size == BULK_CHARGE_SIZE
    assert result.alignment.relative_candidate_margin > 1e-6
    assert np.allclose(
        result.primary_vertex_transfer.target_surface_points,
        vertices @ expected_rotation.T,
        atol=1e-8,
    )
    assert result.source_raw_corner_sphere.shape == (len(faces), 3, 3)
    assert len(result.raw_corner_transfer.target_surface_points) == 3 * len(faces)


def test_registration_preserves_and_transfers_every_split_raw_corner_sheet() -> None:
    raw_vertices, raw_faces = _pinched_sphere()
    rng = np.random.default_rng(419)
    radius = rng.uniform(0.82, 1.21, size=len(raw_vertices))
    raw_vertices = raw_vertices * radius[:, None] * np.array([1.3, 0.8, 1.1])
    repair = normalize_vertex_links(raw_vertices, raw_faces)
    surface = sheeted_surface_from_repair(
        raw_vertices,
        raw_faces,
        repair.vertices,
        repair.faces,
        repaired_to_raw_vertex=repair.repaired_to_original,
    )

    result = register_continuous_bulk(surface, surface)
    split = repair.splits[0]
    corner_rows = []
    corner_sheets = []
    for face_index, face in enumerate(raw_faces):
        for corner, raw_vertex in enumerate(face):
            if raw_vertex == split.original_vertex:
                corner_rows.append(3 * face_index + corner)
                corner_sheets.append(
                    surface.raw_corner_to_sheet_vertex[face_index, corner]
                )

    assert set(corner_sheets) == {split.original_vertex, split.repaired_vertex}
    flattened_sphere = result.source_raw_corner_sphere.reshape(-1, 3)
    first_sheet = flattened_sphere[
        next(row for row, sheet in zip(corner_rows, corner_sheets) if sheet == split.original_vertex)
    ]
    second_sheet = flattened_sphere[
        next(row for row, sheet in zip(corner_rows, corner_sheets) if sheet == split.repaired_vertex)
    ]
    assert not np.allclose(first_sheet, second_sheet, atol=1e-8)
    assert len(result.raw_corner_transfer.target_surface_points) == 3 * len(raw_faces)
    expected_corner_points = raw_vertices[raw_faces].reshape(-1, 3)
    assert np.allclose(
        result.raw_corner_transfer.target_surface_points,
        expected_corner_points,
        atol=1e-8,
    )
