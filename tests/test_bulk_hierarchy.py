from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import reya
import reya.bulk_hierarchy as hierarchy
from reya import cap_boundary_loops, normalize_vertex_links
from reya._validation import triangle_areas
from reya.bulk import (
    BULK_CHARGE_SIZE,
    CarrierLocation,
    identity_bulk_proxy,
    sheeted_surface_from_repair,
    validate_carrier,
)
from reya.bulk_hierarchy import (
    PhysicalQuadrature,
    ProxyMesh,
    build_bulk_hierarchy,
    uniformize_bulk_hierarchy,
    validate_bulk_hierarchy,
)

from ._meshes import asymmetric_surface, octasphere, rotation


def _surface(level: int = 2):
    vertices, faces = asymmetric_surface(level)
    return sheeted_surface_from_repair(vertices, faces, vertices, faces)


def test_physical_quadrature_is_equal_mass_strict_and_keeps_caps_separate() -> None:
    vertices, faces = asymmetric_surface(1)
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

    receipt = build_bulk_hierarchy(surface)
    quadrature = receipt.quadrature

    assert len(quadrature.weights) == BULK_CHARGE_SIZE
    assert np.ptp(quadrature.weights) == 0.0
    assert quadrature.weights.sum() == pytest.approx(
        surface.sheet_face_raw_area.sum()
    )
    assert np.all(quadrature.original_sheet_barycentric > 0.0)
    assert np.all(surface.sheet_face_raw_area[quadrature.original_sheet_face_indices] > 0.0)
    assert np.array_equal(
        receipt.zero_mass_sheet_face_indices,
        np.flatnonzero(surface.sheet_face_raw_area == 0.0),
    )
    assert not np.intersect1d(
        quadrature.original_sheet_face_indices,
        receipt.zero_mass_sheet_face_indices,
    ).size
    for old_name in (
        "BulkMap",
        "BulkProxy",
        "BulkRegistration",
        "CarrierCells",
        "CarrierCertificate",
        "CarrierLocation",
        "align_bulk",
        "fixed_bulk_charge",
        "identity_bulk_proxy",
        "map_proxy_points_to_sheet",
        "map_sheet_points_to_proxy",
        "raw_corner_proxy_locations",
        "reduce_bulk_one_round",
        "uniformize_bulk",
        "validate_carrier",
    ):
        assert not hasattr(reya, old_name)


def test_two_round_hierarchy_is_ordered_cached_and_round_trips(
    monkeypatch,
) -> None:
    monkeypatch.setattr(hierarchy, "_HIERARCHY_FACE_BUDGET", 112)
    surface = _surface(2)

    receipt = build_bulk_hierarchy(surface)

    assert len(receipt.transitions) >= 2
    assert len(receipt.transitions) == len(receipt.rounds)
    assert len(receipt.levels) == len(receipt.transitions) + 1
    assert len(receipt._forward_traversals) == len(receipt.transitions)
    assert len(receipt._reverse_traversals) == len(receipt.transitions)
    assert len(receipt.final_mesh.faces) <= 112
    for level, transition, round_receipt in zip(
        receipt.levels[:-1], receipt.transitions, receipt.rounds, strict=True
    ):
        assert round_receipt.input_faces == len(level.faces)
        assert round_receipt.output_faces < round_receipt.input_faces
        assert round_receipt.output_vertices < round_receipt.input_vertices
        assert round_receipt.carrier_storage == "numerically-certified-float64-pl"
        assert np.allclose(
            transition.sheeted_surface.sheet_face_raw_area,
            triangle_areas(level.vertices, level.faces),
            rtol=2e-14,
            atol=0.0,
        )
        validate_carrier(transition)
    assert np.ptp(receipt.quadrature.weights) == 0.0
    assert receipt.quadrature.weights.sum() == pytest.approx(
        surface.sheet_face_raw_area.sum()
    )
    sequential_quadrature = hierarchy._seed_physical_quadrature(surface)
    for transition, traversal in zip(
        receipt.transitions, receipt._forward_traversals, strict=True
    ):
        sequential_quadrature = hierarchy._push_density_transition(
            sequential_quadrature, transition, traversal
        )
    assert np.array_equal(
        sequential_quadrature.face_indices, receipt.quadrature.face_indices
    )
    assert np.allclose(
        sequential_quadrature.barycentric,
        receipt.quadrature.barycentric,
        atol=2e-14,
    )
    assert np.allclose(
        sequential_quadrature.log_density,
        receipt.quadrature.log_density,
        atol=2e-14,
    )

    original = CarrierLocation(
        np.array([0, 1, 2]),
        np.array([[0.2, 0.3, 0.5], [1.0, 0.0, 0.0], [0.5, 0.5, 0.0]]),
        np.full(3, -1, dtype=np.int64),
    )
    sequential = original
    for transition, traversal in zip(
        receipt.transitions, receipt._forward_traversals, strict=True
    ):
        sequential = hierarchy._map_locations_transition(
            transition,
            sequential,
            from_sheet=True,
            traversal=traversal,
        )
    pushed = hierarchy._push_locations(receipt, original)
    assert np.array_equal(pushed.face_indices, sequential.face_indices)
    assert np.allclose(pushed.barycentric, sequential.barycentric, atol=2e-14)
    pulled = hierarchy._pull_locations(receipt, pushed)
    hierarchy._assert_location_roundtrip(receipt, pushed, pulled)
    source_mesh = receipt.levels[0]
    tolerance = hierarchy._mesh_point_tolerance(source_mesh)
    for index in range(len(original.face_indices)):
        assert hierarchy._topology_key(
            source_mesh,
            int(original.face_indices[index]),
            original.barycentric[index],
        ) == hierarchy._topology_key(
            source_mesh,
            int(pulled.face_indices[index]),
            pulled.barycentric[index],
        )
        assert np.allclose(
            hierarchy._location_point(
                source_mesh,
                int(original.face_indices[index]),
                original.barycentric[index],
            ),
            hierarchy._location_point(
                source_mesh,
                int(pulled.face_indices[index]),
                pulled.barycentric[index],
            ),
            rtol=0.0,
            atol=tolerance,
        )

    boundary = PhysicalQuadrature(
        np.ones(1),
        np.array([0]),
        np.array([[0.5, 0.5, 0.0]]),
        np.array([0]),
        np.array([[0.5, 0.5, 0.0]]),
        np.zeros(1),
    )
    with pytest.raises(RuntimeError, match="unique open carrier cell"):
        hierarchy._push_density_transition(
            boundary, receipt.transitions[0], receipt._forward_traversals[0]
        )

    solve_rhs_shapes: list[tuple[int, ...]] = []
    original_solve = hierarchy.spsolve

    def counted_solve(operator, rhs):
        solve_rhs_shapes.append(rhs.shape)
        return original_solve(operator, rhs)

    monkeypatch.setattr(hierarchy, "spsolve", counted_solve)
    mapping = uniformize_bulk_hierarchy(receipt)
    assert len(solve_rhs_shapes) == mapping.flow.iterations
    assert solve_rhs_shapes == [
        (len(receipt.final_mesh.vertices), 3)
    ] * len(solve_rhs_shapes)
    assert (
        mapping.flow.algorithm
        == "anchor-free-symmetric-prewhitened-mean-value-flow-v2"
    )
    assert (
        mapping.flow.stopping_metric
        == "weighted-proper-SO(3)-Procrustes-shape-residual"
    )
    assert (
        mapping.flow.covariance_measure
        == "per-step-frozen-pretransform-lumped-geometric-area"
    )
    assert (
        mapping.flow.proper_so3_shape_residual
        <= mapping.flow.proper_so3_shape_tolerance
    )
    assert (
        mapping.flow.maximum_relative_linear_residual
        <= mapping.flow.linear_residual_tolerance
    )
    assert (
        mapping.flow.minimum_prewhitening_relative_covariance_eigenvalue
        > mapping.flow.prewhitening_covariance_eigenvalue_tolerance
    )
    assert mapping.minimum_spherical_face_area > 0.0
    assert (
        mapping.minimum_spherical_face_orientation_margin
        > mapping.spherical_face_orientation_margin_tolerance
    )
    assert (
        mapping.minimum_spherical_triangle_quality
        > mapping.spherical_triangle_quality_tolerance
    )
    assert mapping.sphere_area_relative_error <= mapping.sphere_area_relative_tolerance
    assert mapping.minimum_sample_ray_norm > mapping.sample_ray_norm_tolerance
    assert mapping.minimum_sample_jacobian > 0.0
    assert mapping.maximum_sample_jacobian >= mapping.minimum_sample_jacobian
    assert (
        mapping.minimum_scale_free_sample_jacobian
        > mapping.scale_free_sample_jacobian_tolerance
    )
    assert mapping.sphere_area == pytest.approx(4.0 * np.pi, rel=2e-3)
    assert not hasattr(mapping, "anchor_vertex")
    assert np.array_equal(
        mapping.charge.weights, receipt.quadrature.weights
    )
    assert np.array_equal(
        mapping.charge.cell_indices,
        receipt.quadrature.original_sheet_face_indices,
    )
    assert np.array_equal(
        mapping.charge.cell_barycentric,
        receipt.quadrature.original_sheet_barycentric,
    )
    assert np.all(np.isfinite(mapping.charge.features))


def test_terminal_mean_value_flow_handles_both_failed_proxies_covariantly(
    monkeypatch,
) -> None:
    vertices, faces = asymmetric_surface(2)
    monkeypatch.setattr(hierarchy, "_HIERARCHY_FACE_BUDGET", 112)
    reduced = build_bulk_hierarchy(
        sheeted_surface_from_repair(vertices, faces, vertices, faces)
    ).final_mesh

    pinched_vertices, pinched_faces = octasphere(2)
    neighbors = [set() for _ in pinched_vertices]
    for face in pinched_faces:
        for vertex in face:
            neighbors[int(vertex)].update(
                int(other) for other in face if other != vertex
            )
    keep, remove = next(
        (first, second)
        for first in range(len(pinched_vertices))
        for second in range(first + 1, len(pinched_vertices))
        if second not in neighbors[first]
        and neighbors[first].isdisjoint(neighbors[second])
    )
    pinched_faces = pinched_faces.copy()
    pinched_faces[pinched_faces == remove] = keep
    pinched_faces[pinched_faces > remove] -= 1
    pinched_vertices = np.delete(pinched_vertices, remove, axis=0)
    deformation = np.random.default_rng(419).uniform(
        0.82, 1.21, size=len(pinched_vertices)
    )
    pinched_vertices *= deformation[:, None] * np.array([1.3, 0.8, 1.1])
    repair = normalize_vertex_links(pinched_vertices, pinched_faces)
    coincident = ProxyMesh(repair.vertices, repair.faces)

    transform = rotation()
    scale = 1e-6
    translation = np.array([2.1e-6, -0.7e-6, 1.3e-6])
    rng = np.random.default_rng(517)
    for mesh in (reduced, coincident):
        vertex_permutation = rng.permutation(len(mesh.vertices))
        inverse = np.argsort(vertex_permutation)
        transformed_vertices = scale * (mesh.vertices @ transform.T) + translation
        target_vertices = transformed_vertices[vertex_permutation]
        target_faces = inverse[mesh.faces]
        shifts = rng.integers(0, 3, size=len(target_faces))
        target_faces = np.asarray(
            [
                np.roll(face, int(shift))
                for face, shift in zip(target_faces, shifts, strict=True)
            ]
        )
        target_faces = target_faces[rng.permutation(len(target_faces))]

        source_sphere, source_flow = hierarchy._terminal_mean_value_sphere(mesh)
        target_sphere, target_flow = hierarchy._terminal_mean_value_sphere(
            ProxyMesh(target_vertices, target_faces)
        )
        source_signed = hierarchy._signed_spherical_areas(
            source_sphere, mesh.faces
        )
        target_signed = hierarchy._signed_spherical_areas(
            target_sphere, target_faces
        )
        if np.median(source_signed) < 0.0:
            source_sphere, source_signed = -source_sphere, -source_signed
        if np.median(target_signed) < 0.0:
            target_sphere, target_signed = -target_sphere, -target_signed

        assert source_flow.iterations == target_flow.iterations
        assert source_flow.iterations <= source_flow.maximum_iterations
        assert (
            source_flow.proper_so3_shape_residual
            <= source_flow.proper_so3_shape_tolerance
        )
        assert (
            source_flow.minimum_prewhitening_relative_covariance_eigenvalue
            > source_flow.prewhitening_covariance_eigenvalue_tolerance
        )
        assert np.all(source_signed > 0.0)
        assert np.all(target_signed > 0.0)
        assert source_signed.sum() == pytest.approx(4.0 * np.pi, rel=2e-12)
        assert target_signed.sum() == pytest.approx(4.0 * np.pi, rel=2e-12)
        assert np.allclose(
            target_sphere[inverse],
            source_sphere @ transform.T,
            rtol=2e-8,
            atol=2e-10,
        )


def test_terminal_mean_value_flow_rejects_an_uncertified_linear_solve(monkeypatch) -> None:
    vertices, faces = octasphere(0)
    original_solve = hierarchy.spsolve

    def perturbed_solve(operator, rhs):
        result = np.asarray(original_solve(operator, rhs)).copy()
        result[0, 0] += 1e-5
        return result

    monkeypatch.setattr(hierarchy, "spsolve", perturbed_solve)
    with pytest.raises(RuntimeError, match="linear certificate failed"):
        hierarchy._terminal_mean_value_sphere(ProxyMesh(vertices, faces))


def test_flow_shape_residual_quotients_proper_rotations_only() -> None:
    vertices, _ = asymmetric_surface(1)
    weights = np.linspace(0.4, 1.7, len(vertices))
    proper = rotation()

    assert hierarchy._proper_so3_shape_residual(
        vertices, vertices @ proper.T, weights
    ) == pytest.approx(0.0, abs=2e-15)
    reflected = vertices.copy()
    reflected[:, 0] *= -1.0
    assert hierarchy._proper_so3_shape_residual(
        vertices, reflected, weights
    ) > 0.1


def test_spherical_conditioning_margins_reject_adversarial_faces_and_samples() -> None:
    orientation = np.asarray(
        [[1.0, 0.0, 1e-13], [-1.0, 0.0, 1e-13], [0.0, 1.0, 1e-13]]
    )
    orientation /= np.linalg.norm(orientation, axis=1)[:, None]
    with pytest.raises(RuntimeError, match="face-orientation margin"):
        hierarchy._spherical_face_conditioning(
            orientation, np.array([[0, 1, 2]], dtype=np.int64)
        )

    radius = 0.5
    plane = np.sqrt(1.0 - radius**2)
    angles = np.array([0.0, 1.0, 1.0 + 1e-12])
    thin = np.column_stack(
        (
            np.full(3, plane),
            radius * np.cos(angles),
            radius * np.sin(angles),
        )
    )
    with pytest.raises(RuntimeError, match="triangle-quality"):
        hierarchy._spherical_face_conditioning(
            thin, np.array([[0, 1, 2]], dtype=np.int64)
        )

    with pytest.raises(RuntimeError, match="sample-ray conditioning"):
        hierarchy._radial_projection_jacobian(
            np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            np.array([0.5, 0.5, 0.0]),
            1.0,
            1.0,
        )

    almost_flat = np.asarray(
        [[1.0, 0.0, 0.0], [1.0, 1e-4, 0.0], [1.0, 0.0, 1e-12]]
    )
    almost_flat /= np.linalg.norm(almost_flat, axis=1)[:, None]
    with pytest.raises(RuntimeError, match="scale-free sample-Jacobian"):
        hierarchy._radial_projection_jacobian(
            almost_flat,
            np.array([1.0, 0.0, 0.0]),
            1.0,
            1.0,
        )


def test_seed_is_rigid_scale_permutation_and_cyclic_row_equivariant() -> None:
    vertices, faces = asymmetric_surface(1)
    transform = rotation()
    scale = 1e-6
    translation = np.array([2.1e-6, -0.7e-6, 1.3e-6])
    rng = np.random.default_rng(918)
    vertex_permutation = rng.permutation(len(vertices))
    inverse = np.argsort(vertex_permutation)
    target_vertices = (scale * (vertices @ transform.T) + translation)[
        vertex_permutation
    ]
    target_faces = inverse[faces]
    shifts = rng.integers(0, 3, size=len(faces))
    target_faces = np.asarray(
        [np.roll(face, int(shift)) for face, shift in zip(target_faces, shifts)]
    )
    face_permutation = rng.permutation(len(faces))
    target_faces = target_faces[face_permutation]
    source = sheeted_surface_from_repair(vertices, faces, vertices, faces)
    target = sheeted_surface_from_repair(
        target_vertices, target_faces, target_vertices, target_faces
    )

    first = build_bulk_hierarchy(source).quadrature
    second = build_bulk_hierarchy(target).quadrature
    first_points = np.einsum(
        "ni,nij->nj",
        first.original_sheet_barycentric,
        source.vertices[source.faces[first.original_sheet_face_indices]],
    )
    second_points = np.einsum(
        "ni,nij->nj",
        second.original_sheet_barycentric,
        target.vertices[target.faces[second.original_sheet_face_indices]],
    )

    assert np.allclose(
        second_points,
        scale * (first_points @ transform.T) + translation,
        rtol=2e-12,
        atol=2e-18,
    )
    assert np.allclose(second.weights, scale**2 * first.weights, rtol=2e-12)


def test_radial_projection_jacobian_matches_finite_difference_and_is_signed() -> None:
    triangle = np.eye(3)
    barycentric = np.array([0.2, 0.3, 0.5])
    source_area2 = 6.0
    expected = hierarchy._radial_projection_jacobian(
        triangle, barycentric, source_area2, source_area2
    )

    def project(second: float, third: float) -> np.ndarray:
        point = np.array([1.0 - second - third, second, third]) @ triangle
        return point / np.linalg.norm(point)

    step = 1e-6
    second, third = barycentric[1:]
    derivative_second = (
        project(second + step, third) - project(second - step, third)
    ) / (2.0 * step)
    derivative_third = (
        project(second, third + step) - project(second, third - step)
    ) / (2.0 * step)
    observed = np.linalg.norm(np.cross(derivative_second, derivative_third)) / source_area2

    assert observed == pytest.approx(expected, rel=2e-10)
    with pytest.raises(RuntimeError, match="nonpositive Jacobian"):
        hierarchy._radial_projection_jacobian(
            triangle[[0, 2, 1]], barycentric, source_area2, source_area2
        )


def test_reducer_stall_fails_closed(monkeypatch) -> None:
    monkeypatch.setattr(hierarchy, "_HIERARCHY_FACE_BUDGET", 120)
    monkeypatch.setattr(
        hierarchy, "reduce_bulk_one_round", lambda current: identity_bulk_proxy(current)
    )
    with pytest.raises(RuntimeError, match="made no progress"):
        build_bulk_hierarchy(_surface(2))
    monkeypatch.setattr(hierarchy, "_HIERARCHY_FACE_BUDGET", 3)
    with pytest.raises(RuntimeError, match="at least four"):
        build_bulk_hierarchy(_surface(1))


def test_hierarchy_is_geometry_only_and_rejects_tampered_receipts(monkeypatch) -> None:
    monkeypatch.setattr(hierarchy, "_HIERARCHY_FACE_BUDGET", 120)
    surface = _surface(2)
    face_factor = np.linspace(0.4, 1.7, len(surface.faces))
    changed_mass = replace(
        surface,
        sheet_face_raw_area=surface.sheet_face_raw_area * face_factor,
    )

    first = build_bulk_hierarchy(surface)
    second = build_bulk_hierarchy(changed_mass)

    assert len(first.transitions) == len(second.transitions) == 1
    assert np.array_equal(first.final_mesh.vertices, second.final_mesh.vertices)
    assert np.array_equal(first.final_mesh.faces, second.final_mesh.faces)
    assert np.ptp(second.quadrature.weights) == 0.0
    tampered_weights = first.quadrature.weights.copy()
    tampered_weights[0] *= 1.01
    tampered = replace(
        first,
        quadrature=replace(first.quadrature, weights=tampered_weights),
    )
    with pytest.raises(ValueError, match="equal-mass|certificate"):
        validate_bulk_hierarchy(tampered)

    with pytest.raises(ValueError, match="fixed face budget"):
        validate_bulk_hierarchy(replace(first, face_budget=121))

    certificate = first.sample_certificate
    assert certificate is not None
    nonsensical_certificate = replace(
        certificate,
        maximum_original_roundtrip_error=-1.0,
        minimum_accumulated_log_jacobian=2.0,
        maximum_accumulated_log_jacobian=-2.0,
    )
    with pytest.raises(ValueError, match="recomputed exactly"):
        validate_bulk_hierarchy(
            replace(first, sample_certificate=nonsensical_certificate)
        )

    forged_quadrature = replace(
        first.quadrature,
        log_density=first.quadrature.log_density + 0.125,
    )
    forged_without_certificate = replace(
        first,
        quadrature=forged_quadrature,
        sample_certificate=None,
    )
    forged_log_density = replace(
        forged_without_certificate,
        sample_certificate=hierarchy._certify_hierarchy_samples(
            forged_without_certificate
        ),
    )
    assert (
        forged_log_density.sample_certificate.quadrature_digest
        == hierarchy._quadrature_digest(forged_quadrature)
    )
    with pytest.raises(ValueError, match="sequential propagation"):
        validate_bulk_hierarchy(forged_log_density)

    forged_transition = replace(
        first.transitions[0], construction="forged-reducer"
    )
    with pytest.raises(ValueError, match="sole certified reducer"):
        validate_bulk_hierarchy(
            replace(first, transitions=(forged_transition,))
        )

    added = len(first.levels[0].vertices) - len(first.levels[1].vertices)
    padded_vertices = np.vstack(
        (first.levels[1].vertices, first.levels[0].vertices[:added])
    )
    stalled_transition = replace(
        first.transitions[0], vertices=padded_vertices
    )
    stalled_level = ProxyMesh(padded_vertices, first.levels[1].faces)
    stalled_round = replace(
        first.rounds[0], output_vertices=len(padded_vertices)
    )
    with pytest.raises(ValueError, match="strictly reduce V and F"):
        validate_bulk_hierarchy(
            replace(
                first,
                levels=(first.levels[0], stalled_level),
                transitions=(stalled_transition,),
                rounds=(stalled_round,),
            )
        )


def test_raw_sheet_locations_are_deduplicated_before_hierarchy_traversal() -> None:
    surface = _surface(2)
    location, primary_gather, corner_gather = (
        hierarchy._deduplicated_raw_sheet_locations(surface)
    )
    combined = np.concatenate(
        (surface.primary_sheet_vertex, surface.raw_corner_to_sheet_vertex.ravel())
    )
    unique = np.unique(combined)
    located = surface.faces[location.face_indices][
        np.arange(len(location.face_indices)), np.argmax(location.barycentric, axis=1)
    ]

    assert len(location.face_indices) == len(unique)
    assert len(location.face_indices) < 3 * len(surface.raw_faces)
    assert np.array_equal(located, unique)
    assert np.array_equal(unique[primary_gather], surface.primary_sheet_vertex)
    assert np.array_equal(
        unique[corner_gather], surface.raw_corner_to_sheet_vertex.ravel()
    )
