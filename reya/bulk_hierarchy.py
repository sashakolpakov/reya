"""Ordered, numerically certified PL hierarchy for continuous bulk matching.

Every reduction level remains a separate carrier transition. Physical
quadrature is seeded once and pushed through those transitions without
changing its weights; carriers are never flattened or rationally recovered.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from hashlib import sha256
from math import fsum

import numpy as np

from . import _rivin as _native_rivin
from ._validation import triangle_areas, validate_closed_genus_zero
from .bulk import (
    BULK_CHARGE_SIZE,
    BulkAlignment,
    BulkCharge,
    BulkProxy,
    BulkTransfer,
    CarrierLocation,
    SheetedSurface,
    _CARRIER_TOLERANCE,
    _cell_orientation,
    _keys_tied,
    _rigid_invariant_cell_order,
    _stratified_barycentric,
    align_bulk,
    identity_bulk_proxy,
    sheeted_surface_from_repair,
    validate_carrier,
)
from .bulk_reduction import reduce_bulk_one_round
from .mobius import CenteringResult, apply_mobius_sequence, mobius_center


_HIERARCHY_FACE_BUDGET = 8192
_TOPOLOGY_TOLERANCE = 1e-9
_CONDITION_GUARD_FACTOR = 256.0
_POINT_GUARD_FACTOR = 32768.0
_NATIVE_EVALUATOR_LIFECYCLE = (
    "move-owned-eager-single-preparation-per-factorized-map-v1"
)


@dataclass(frozen=True)
class ProxyMesh:
    vertices: np.ndarray
    faces: np.ndarray


@dataclass(frozen=True)
class _MeshIncidence:
    vertex_faces: tuple[np.ndarray, ...]
    edge_faces: dict[tuple[int, int], np.ndarray]


@dataclass(frozen=True)
class _TransitionTraversal:
    source_mesh: ProxyMesh
    target_mesh: ProxyMesh
    source_faces: np.ndarray
    source_barycentric: np.ndarray
    target_faces: np.ndarray
    target_barycentric: np.ndarray
    carrier_order: np.ndarray
    carrier_offsets: np.ndarray
    source_condition: np.ndarray
    target_condition: np.ndarray
    incidence: _MeshIncidence


@dataclass(frozen=True)
class HierarchyRound:
    level: int
    input_vertices: int
    input_faces: int
    output_vertices: int
    output_faces: int
    carrier_cells: int
    carrier_storage: str = "numerically-certified-float64-pl"


@dataclass(frozen=True)
class PhysicalQuadrature:
    weights: np.ndarray
    original_sheet_face_indices: np.ndarray
    original_sheet_barycentric: np.ndarray
    face_indices: np.ndarray
    barycentric: np.ndarray
    log_density: np.ndarray


@dataclass(frozen=True)
class HierarchySampleCertificate:
    sample_count: int
    maximum_original_roundtrip_error: float
    maximum_final_roundtrip_error: float
    minimum_accumulated_log_jacobian: float
    maximum_accumulated_log_jacobian: float
    quadrature_digest: str


@dataclass(frozen=True)
class NativeEvaluationReceipt:
    certified: bool
    candidate_cells: int
    agreeing_boundary_cells: int
    source_determinant_margin: float
    target_determinant_margin: float
    minimum_cell_margin: float
    target_ray_margin: float
    target_inverse_residual: float
    carrier_error_bound: float
    roundtrip_error_bound: float
    log_area_jacobian_error_bound: float


@dataclass(frozen=True)
class IntrinsicUniformizationReceipt:
    algorithm: str
    pole_rule: str
    pole: int
    pole_normalized_lumped_mass: float
    runner_up_normalized_lumped_mass: float
    normalized_lumped_mass_gap: float
    map_format_version: int
    native_wall_seconds: float
    native_evaluator_prepare_count: int
    native_evaluator_prepare_wall_seconds: float
    native_evaluator_lifecycle: str
    native_newton_steps: int
    native_common_refinement_triangles: int
    native_signed_spherical_area: float
    native_absolute_sphere_area_error: float
    native_minimum_signed_spherical_area: float
    native_projective_scale_certified: bool
    native_projective_radialization_certified: bool
    native_common_refinement_available: bool
    native_common_refinement_target_carrier_certified: bool
    native_universal_projective_carrier_certified: bool
    native_universal_carrier_blob_certified: bool
    native_universal_carrier_blob_encoding_version: int
    native_universal_carrier_blob_precision_bits: int
    native_universal_carrier_blob_value_count: int
    native_universal_carrier_blob_byte_count: int
    native_universal_carrier_blob_hash: str
    native_maximum_universal_carrier_blob_remainder: float
    native_maximum_universal_carrier_blob_roundtrip_error: float
    native_wide_common_refinement_roundtrip_certified: bool
    native_intrinsic_map_injective: bool
    native_spherical_coordinates_usable: bool
    construction_certificate_sha256: str
    forward_evaluation: NativeEvaluationReceipt
    minimum_log_area_jacobian: float
    maximum_log_area_jacobian: float


@dataclass(frozen=True)
class BulkHierarchy:
    original_surface: SheetedSurface
    levels: tuple[ProxyMesh, ...]
    transitions: tuple[BulkProxy, ...]
    rounds: tuple[HierarchyRound, ...]
    quadrature: PhysicalQuadrature
    zero_mass_sheet_face_indices: np.ndarray
    face_budget: int
    _forward_traversals: tuple[_TransitionTraversal, ...] = ()
    _reverse_traversals: tuple[_TransitionTraversal, ...] = ()
    sample_certificate: HierarchySampleCertificate | None = None

    @property
    def final_mesh(self) -> ProxyMesh:
        return self.levels[-1]


@dataclass(frozen=True)
class HierarchicalBulkMap:
    hierarchy: BulkHierarchy
    precenter_sphere_vertices: np.ndarray
    sphere_vertices: np.ndarray
    charge: BulkCharge
    centering: CenteringResult
    uniformization: IntrinsicUniformizationReceipt
    _native_map: object = field(repr=False, compare=False)
    algorithm: str = "ordered-carrier-hierarchy-certified-rivin-v8"


@dataclass(frozen=True)
class HierarchicalBulkRegistration:
    source_map: HierarchicalBulkMap
    target_map: HierarchicalBulkMap
    alignment: BulkAlignment
    source_raw_sphere: np.ndarray
    target_raw_sphere: np.ndarray
    source_raw_corner_sphere: np.ndarray
    target_raw_corner_sphere: np.ndarray
    primary_vertex_transfer: BulkTransfer
    raw_corner_transfer: BulkTransfer
    source_raw_corner_forward_evaluation: NativeEvaluationReceipt
    target_raw_corner_forward_evaluation: NativeEvaluationReceipt
    target_transfer_inverse_evaluation: NativeEvaluationReceipt
    algorithm: str = "ordered-carrier-hierarchy-registration-v1"


def _canonical_face_barycentric(
    surface: SheetedSurface,
    selected_faces: np.ndarray,
    barycentric: np.ndarray,
) -> np.ndarray:
    """Express samples from each face's unique oriented rigid cyclic start."""

    starts: dict[int, int] = {}
    for face_index in np.unique(selected_faces):
        triangle = surface.vertices[surface.faces[face_index]]
        edge2 = np.asarray(
            [
                float(np.dot(triangle[(i + 1) % 3] - triangle[i], triangle[(i + 1) % 3] - triangle[i]))
                for i in range(3)
            ]
        )
        scale = float(edge2.sum())
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("physical quadrature face has no geometric scale")
        normalized = edge2 / scale
        signatures = np.asarray([np.roll(normalized, -start) for start in range(3)])
        order = sorted(range(3), key=lambda start: tuple(signatures[start]))
        if _keys_tied(signatures[order[0]], signatures[order[1]]):
            raise ValueError("physical quadrature face has an unresolved cyclic start")
        starts[int(face_index)] = int(order[0])
    result = barycentric.copy()
    for row, face_index in enumerate(selected_faces):
        result[row] = np.roll(barycentric[row], starts[int(face_index)])
    return result


def _seed_physical_quadrature(surface: SheetedSurface) -> PhysicalQuadrature:
    identity = identity_bulk_proxy(surface)
    cell_mass = surface.sheet_face_raw_area.copy()
    order = _rigid_invariant_cell_order(identity, cell_mass)
    ordered_mass = cell_mass[order]
    total_mass = fsum(float(value) for value in ordered_mass)
    if not np.isfinite(total_mass) or total_mass <= 0.0:
        raise ValueError("hierarchical quadrature requires positive physical mass")
    cumulative = np.cumsum(ordered_mass / total_mass)
    quantiles = (np.arange(BULK_CHARGE_SIZE) + 0.5) / BULK_CHARGE_SIZE
    selected = order[np.searchsorted(cumulative, quantiles, side="left")]
    barycentric = _canonical_face_barycentric(
        surface, selected, _stratified_barycentric(BULK_CHARGE_SIZE)
    )
    if np.any(barycentric <= 0.0):
        raise RuntimeError("physical quadrature is not strictly interior")
    geometric_area = triangle_areas(surface.vertices, surface.faces)
    density = surface.sheet_face_raw_area[selected] / geometric_area[selected]
    if np.any(density <= 0.0) or not np.all(np.isfinite(density)):
        raise RuntimeError("quadrature selected a zero-mass closure face")
    weights = np.full(BULK_CHARGE_SIZE, total_mass / BULK_CHARGE_SIZE)
    return PhysicalQuadrature(
        weights,
        selected.copy(),
        barycentric.copy(),
        selected.copy(),
        barycentric.copy(),
        np.log(density),
    )


def _transition_index(
    face_indices: np.ndarray, face_count: int
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(face_indices, kind="stable")
    counts = np.bincount(face_indices, minlength=face_count)
    return order, np.concatenate(([0], np.cumsum(counts)))


def _coordinate_conditions(barycentric: np.ndarray) -> np.ndarray:
    conditions = np.asarray(
        [float(np.linalg.cond(matrix.T)) for matrix in barycentric], dtype=float
    )
    if not np.all(np.isfinite(conditions)):
        raise RuntimeError("carrier coordinate matrix is singular")
    return conditions


def _strict_coordinate_guard(condition: float, coordinates: np.ndarray) -> float:
    return (
        _CONDITION_GUARD_FACTOR
        * np.finfo(float).eps
        * condition
        * max(1.0, float(np.linalg.norm(coordinates, ord=np.inf)))
    )


def _solve_carrier_coordinates(matrix: np.ndarray, right_hand_side: np.ndarray) -> np.ndarray:
    coordinates = np.linalg.solve(matrix, right_hand_side)
    residual = float(np.linalg.norm(matrix @ coordinates - right_hand_side, ord=np.inf))
    scale = (
        float(np.linalg.norm(matrix, ord=np.inf))
        * float(np.linalg.norm(coordinates, ord=np.inf))
        + float(np.linalg.norm(right_hand_side, ord=np.inf))
    )
    bound = _CONDITION_GUARD_FACTOR * np.finfo(float).eps * max(scale, np.finfo(float).tiny)
    if not np.isfinite(residual) or residual > bound:
        raise RuntimeError("carrier coordinate solve failed its backward residual")
    return coordinates


def _push_density_transition(
    quadrature: PhysicalQuadrature,
    transition: BulkProxy,
    traversal: _TransitionTraversal | None = None,
) -> PhysicalQuadrature:
    validate_carrier(transition)
    if traversal is None:
        traversal = _transition_traversal(transition, from_sheet=True)
    count = len(quadrature.weights)
    if (
        quadrature.original_sheet_face_indices.shape != (count,)
        or quadrature.original_sheet_barycentric.shape != (count, 3)
        or quadrature.face_indices.shape != (count,)
        or quadrature.barycentric.shape != (count, 3)
        or quadrature.log_density.shape != (count,)
    ):
        raise ValueError("physical quadrature arrays have inconsistent shapes")
    carrier = transition.carrier
    source_area2 = 2.0 * triangle_areas(
        transition.sheeted_surface.vertices, transition.sheeted_surface.faces
    )
    target_area2 = 2.0 * triangle_areas(transition.vertices, transition.faces)
    source_orientation = _cell_orientation(carrier.sheet_barycentric)
    target_orientation = _cell_orientation(carrier.proxy_barycentric)
    output_faces = np.empty(count, dtype=np.int64)
    output_barycentric = np.empty((count, 3))
    output_log_density = quadrature.log_density.copy()
    for query, (face, barycentric) in enumerate(
        zip(quadrature.face_indices, quadrature.barycentric, strict=True)
    ):
        open_cells: list[tuple[int, np.ndarray]] = []
        begin = traversal.carrier_offsets[face]
        end = traversal.carrier_offsets[face + 1]
        for cell in traversal.carrier_order[begin:end]:
            source_matrix = carrier.sheet_barycentric[cell].T
            alpha = _solve_carrier_coordinates(source_matrix, barycentric)
            if np.all(
                alpha
                > _strict_coordinate_guard(traversal.source_condition[cell], alpha)
            ):
                open_cells.append((int(cell), alpha))
        if len(open_cells) != 1:
            raise RuntimeError(
                "physical density sample is not in one unique open carrier cell"
            )
        cell, alpha = open_cells[0]
        mapped = alpha @ carrier.proxy_barycentric[cell]
        if (
            not np.all(np.isfinite(mapped))
            or np.any(
                mapped
                <= _strict_coordinate_guard(
                    traversal.target_condition[cell], mapped
                )
            )
        ):
            raise RuntimeError("physical density sample mapped to a proxy boundary")
        mapped /= mapped.sum()
        jacobian = (
            target_area2[carrier.proxy_face_indices[cell]]
            * target_orientation[cell]
            / (
                source_area2[carrier.sheet_face_indices[cell]]
                * source_orientation[cell]
            )
        )
        if not np.isfinite(jacobian) or jacobian <= 0.0:
            raise RuntimeError("carrier transition has a nonpositive area Jacobian")
        output_faces[query] = carrier.proxy_face_indices[cell]
        output_barycentric[query] = mapped
        output_log_density[query] -= np.log(jacobian)
    return PhysicalQuadrature(
        quadrature.weights.copy(),
        quadrature.original_sheet_face_indices.copy(),
        quadrature.original_sheet_barycentric.copy(),
        output_faces,
        output_barycentric,
        output_log_density,
    )


def build_bulk_hierarchy(surface: SheetedSurface) -> BulkHierarchy:
    """Build the sole ordered geometry hierarchy and propagate its quadrature."""

    if _HIERARCHY_FACE_BUDGET < 4:
        raise RuntimeError("private hierarchy face budget must be at least four")
    validate_closed_genus_zero(surface.vertices, surface.faces)
    quadrature = _seed_physical_quadrature(surface)
    current = ProxyMesh(surface.vertices.copy(), surface.faces.copy())
    levels = [current]
    transitions: list[BulkProxy] = []
    rounds: list[HierarchyRound] = []
    forward_traversals: list[_TransitionTraversal] = []
    reverse_traversals: list[_TransitionTraversal] = []
    while len(current.faces) > _HIERARCHY_FACE_BUDGET:
        geometric_surface = sheeted_surface_from_repair(
            current.vertices, current.faces, current.vertices, current.faces
        )
        transition = reduce_bulk_one_round(geometric_surface)
        if (
            len(transition.faces) >= len(current.faces)
            or len(transition.vertices) >= len(current.vertices)
        ):
            raise RuntimeError("ordered bulk hierarchy reduction made no progress")
        forward = _transition_traversal(transition, from_sheet=True)
        reverse = _transition_traversal(transition, from_sheet=False)
        quadrature = _push_density_transition(quadrature, transition, forward)
        next_mesh = ProxyMesh(transition.vertices.copy(), transition.faces.copy())
        rounds.append(
            HierarchyRound(
                len(rounds),
                len(current.vertices),
                len(current.faces),
                len(next_mesh.vertices),
                len(next_mesh.faces),
                len(transition.carrier.cell_vertex_indices),
            )
        )
        transitions.append(transition)
        forward_traversals.append(forward)
        reverse_traversals.append(reverse)
        levels.append(next_mesh)
        current = next_mesh
        if len(rounds) > len(surface.vertices):
            raise RuntimeError("ordered hierarchy exceeded its finite progress bound")
    provisional = BulkHierarchy(
        surface,
        tuple(levels),
        tuple(transitions),
        tuple(rounds),
        quadrature,
        np.flatnonzero(surface.sheet_face_raw_area <= 0.0),
        _HIERARCHY_FACE_BUDGET,
        tuple(forward_traversals),
        tuple(reverse_traversals),
    )
    receipt = replace(
        provisional,
        sample_certificate=_certify_hierarchy_samples(provisional),
    )
    validate_bulk_hierarchy(receipt)
    return receipt


def _location_point(mesh: ProxyMesh, face: int, barycentric: np.ndarray) -> np.ndarray:
    return barycentric @ mesh.vertices[mesh.faces[face]]


def _mesh_incidence(mesh: ProxyMesh) -> _MeshIncidence:
    vertex_faces: list[list[int]] = [[] for _ in mesh.vertices]
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for face_index, face in enumerate(mesh.faces):
        for vertex in face:
            vertex_faces[int(vertex)].append(face_index)
        for first, second in (
            (int(face[0]), int(face[1])),
            (int(face[1]), int(face[2])),
            (int(face[2]), int(face[0])),
        ):
            edge = (first, second) if first < second else (second, first)
            edge_faces.setdefault(edge, []).append(face_index)
    return _MeshIncidence(
        tuple(np.asarray(faces, dtype=np.int64) for faces in vertex_faces),
        {edge: np.asarray(faces, dtype=np.int64) for edge, faces in edge_faces.items()},
    )


def _mesh_point_tolerance(mesh: ProxyMesh) -> float:
    scale = float(np.linalg.norm(np.ptp(mesh.vertices, axis=0)))
    if not np.isfinite(scale) or scale <= 0.0:
        raise RuntimeError("carrier mesh has no finite geometric scale")
    return _POINT_GUARD_FACTOR * np.finfo(float).eps * scale


def _transition_traversal(
    transition: BulkProxy, *, from_sheet: bool
) -> _TransitionTraversal:
    source_mesh = (
        ProxyMesh(transition.sheeted_surface.vertices, transition.sheeted_surface.faces)
        if from_sheet
        else ProxyMesh(transition.vertices, transition.faces)
    )
    target_mesh = (
        ProxyMesh(transition.vertices, transition.faces)
        if from_sheet
        else ProxyMesh(transition.sheeted_surface.vertices, transition.sheeted_surface.faces)
    )
    carrier = transition.carrier
    source_faces = (
        carrier.sheet_face_indices if from_sheet else carrier.proxy_face_indices
    )
    source_barycentric = (
        carrier.sheet_barycentric if from_sheet else carrier.proxy_barycentric
    )
    target_faces = (
        carrier.proxy_face_indices if from_sheet else carrier.sheet_face_indices
    )
    target_barycentric = (
        carrier.proxy_barycentric if from_sheet else carrier.sheet_barycentric
    )
    order, offsets = _transition_index(source_faces, len(source_mesh.faces))
    source_condition = _coordinate_conditions(source_barycentric)
    target_condition = _coordinate_conditions(target_barycentric)
    return _TransitionTraversal(
        source_mesh,
        target_mesh,
        source_faces,
        source_barycentric,
        target_faces,
        target_barycentric,
        order,
        offsets,
        source_condition,
        target_condition,
        _mesh_incidence(source_mesh),
    )


def _equivalent_mesh_locations(
    mesh: ProxyMesh,
    face_index: int,
    barycentric: np.ndarray,
    incidence: _MeshIncidence,
) -> list[tuple[int, np.ndarray]]:
    face = mesh.faces[face_index]
    zero = np.abs(barycentric) <= _TOPOLOGY_TOLERANCE
    if int(np.sum(zero)) == 0:
        return [(face_index, barycentric)]
    result: list[tuple[int, np.ndarray]] = []
    if int(np.sum(zero)) >= 2:
        vertex = int(face[int(np.argmax(barycentric))])
        for candidate in incidence.vertex_faces[vertex]:
            candidate_face = mesh.faces[candidate]
            positions = np.flatnonzero(candidate_face == vertex)
            if len(positions) == 1:
                values = np.zeros(3)
                values[int(positions[0])] = 1.0
                result.append((int(candidate), values))
        return result
    edge_vertices = tuple(int(value) for value in face[~zero])
    weights = {
        int(vertex): float(barycentric[index]) for index, vertex in enumerate(face)
    }
    edge = tuple(sorted(edge_vertices))
    for candidate in incidence.edge_faces.get(edge, np.empty(0, dtype=np.int64)):
        candidate_face = mesh.faces[candidate]
        values = np.asarray(
            [weights.get(int(vertex), 0.0) for vertex in candidate_face]
        )
        values /= values.sum()
        result.append((int(candidate), values))
    return result


def _topology_key(
    mesh: ProxyMesh, face_index: int, barycentric: np.ndarray
) -> tuple[object, ...]:
    face = mesh.faces[face_index]
    zero = np.abs(barycentric) <= _TOPOLOGY_TOLERANCE
    if int(np.sum(zero)) >= 2:
        return ("vertex", int(face[int(np.argmax(barycentric))]))
    if int(np.sum(zero)) == 1:
        return ("edge", *sorted(int(value) for value in face[~zero]))
    return ("face", int(face_index))


def _map_boundary_location(
    transition: BulkProxy,
    face_index: int,
    barycentric: np.ndarray,
    *,
    from_sheet: bool,
    traversal: _TransitionTraversal | None = None,
) -> tuple[int, np.ndarray, int]:
    if traversal is None:
        traversal = _transition_traversal(transition, from_sheet=from_sheet)
    source_mesh = traversal.source_mesh
    target_mesh = traversal.target_mesh
    images: list[tuple[int, np.ndarray, int, tuple[object, ...], np.ndarray]] = []
    for equivalent_face, equivalent_bary in _equivalent_mesh_locations(
        source_mesh, face_index, barycentric, traversal.incidence
    ):
        begin = traversal.carrier_offsets[equivalent_face]
        end = traversal.carrier_offsets[equivalent_face + 1]
        for cell in traversal.carrier_order[begin:end]:
            source_matrix = traversal.source_barycentric[cell].T
            alpha = _solve_carrier_coordinates(source_matrix, equivalent_bary)
            source_guard = max(
                32.0 * _CARRIER_TOLERANCE,
                _strict_coordinate_guard(traversal.source_condition[cell], alpha),
            )
            if np.all(alpha >= -source_guard):
                mapped = alpha @ traversal.target_barycentric[cell]
                target_guard = max(
                    32.0 * _CARRIER_TOLERANCE,
                    _strict_coordinate_guard(
                        traversal.target_condition[cell], mapped
                    ),
                )
                if np.any(mapped < -target_guard):
                    raise RuntimeError("carrier boundary image left its target face")
                mapped = np.maximum(mapped, 0.0)
                mapped /= mapped.sum()
                target_face = int(traversal.target_faces[cell])
                images.append(
                    (
                        target_face,
                        mapped,
                        int(cell),
                        _topology_key(target_mesh, target_face, mapped),
                        _location_point(target_mesh, target_face, mapped),
                    )
                )
    if not images:
        raise RuntimeError("carrier boundary location has no incident image")
    key, point = images[0][3], images[0][4]
    tolerance = _mesh_point_tolerance(target_mesh)
    for image in images[1:]:
        if image[3] != key or not np.allclose(
            image[4], point, rtol=0.0, atol=tolerance
        ):
            raise RuntimeError("incident carrier cells disagree on a boundary image")
    selected = min(images, key=lambda value: (value[0], *value[1]))
    return selected[0], selected[1], selected[2]


def _map_locations_transition(
    transition: BulkProxy,
    location: CarrierLocation,
    *,
    from_sheet: bool,
    traversal: _TransitionTraversal | None = None,
) -> CarrierLocation:
    if traversal is None:
        traversal = _transition_traversal(transition, from_sheet=from_sheet)
    faces = np.empty(len(location.face_indices), dtype=np.int64)
    barycentric = np.empty((len(faces), 3))
    cells = np.empty(len(faces), dtype=np.int64)
    for index, (face, bary) in enumerate(
        zip(location.face_indices, location.barycentric, strict=True)
    ):
        faces[index], barycentric[index], cells[index] = _map_boundary_location(
            transition,
            int(face),
            bary,
            from_sheet=from_sheet,
            traversal=traversal,
        )
    return CarrierLocation(faces, barycentric, cells)


def _push_locations(hierarchy: BulkHierarchy, location: CarrierLocation) -> CarrierLocation:
    if len(hierarchy._forward_traversals) != len(hierarchy.transitions):
        raise RuntimeError("bulk hierarchy omitted its forward traversal index")
    result = location
    for transition, traversal in zip(
        hierarchy.transitions, hierarchy._forward_traversals, strict=True
    ):
        result = _map_locations_transition(
            transition, result, from_sheet=True, traversal=traversal
        )
    return result


def _pull_locations(hierarchy: BulkHierarchy, location: CarrierLocation) -> CarrierLocation:
    if len(hierarchy._reverse_traversals) != len(hierarchy.transitions):
        raise RuntimeError("bulk hierarchy omitted its reverse traversal index")
    result = location
    for transition, traversal in zip(
        reversed(hierarchy.transitions),
        reversed(hierarchy._reverse_traversals),
        strict=True,
    ):
        result = _map_locations_transition(
            transition, result, from_sheet=False, traversal=traversal
        )
    return result


def _assert_location_roundtrip(
    hierarchy: BulkHierarchy, expected: CarrierLocation, original: CarrierLocation
) -> None:
    observed = _push_locations(hierarchy, original)
    _location_agreement(hierarchy.final_mesh, expected, observed)


def _location_points(mesh: ProxyMesh, location: CarrierLocation) -> np.ndarray:
    return np.einsum(
        "ni,nij->nj",
        location.barycentric,
        mesh.vertices[mesh.faces[location.face_indices]],
    )


def _location_agreement(
    mesh: ProxyMesh, expected: CarrierLocation, observed: CarrierLocation
) -> float:
    if (
        expected.face_indices.shape != observed.face_indices.shape
        or expected.barycentric.shape != observed.barycentric.shape
    ):
        raise RuntimeError("ordered carrier locations have inconsistent shapes")
    expected_interior = np.all(
        np.abs(expected.barycentric) > _TOPOLOGY_TOLERANCE, axis=1
    )
    observed_interior = np.all(
        np.abs(observed.barycentric) > _TOPOLOGY_TOLERANCE, axis=1
    )
    if np.all(expected_interior & observed_interior):
        if not np.array_equal(expected.face_indices, observed.face_indices):
            raise RuntimeError("ordered carrier locations disagree topologically")
    else:
        for index in range(len(expected.face_indices)):
            if _topology_key(
                mesh, int(expected.face_indices[index]), expected.barycentric[index]
            ) != _topology_key(
                mesh, int(observed.face_indices[index]), observed.barycentric[index]
            ):
                raise RuntimeError("ordered carrier locations disagree topologically")
    error = np.linalg.norm(
        _location_points(mesh, expected) - _location_points(mesh, observed), axis=1
    )
    maximum = float(np.max(error, initial=0.0))
    if maximum > _mesh_point_tolerance(mesh):
        raise RuntimeError("ordered carrier locations disagree geometrically")
    return maximum


def _quadrature_digest(quadrature: PhysicalQuadrature) -> str:
    digest = sha256()
    for values in (
        quadrature.weights,
        quadrature.original_sheet_face_indices,
        quadrature.original_sheet_barycentric,
        quadrature.face_indices,
        quadrature.barycentric,
        quadrature.log_density,
    ):
        contiguous = np.ascontiguousarray(values)
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _certify_hierarchy_samples(
    hierarchy: BulkHierarchy,
) -> HierarchySampleCertificate:
    quadrature = hierarchy.quadrature
    original = CarrierLocation(
        quadrature.original_sheet_face_indices,
        quadrature.original_sheet_barycentric,
        np.full(len(quadrature.weights), -1, dtype=np.int64),
    )
    final = CarrierLocation(
        quadrature.face_indices,
        quadrature.barycentric,
        np.full(len(quadrature.weights), -1, dtype=np.int64),
    )
    pulled = _pull_locations(hierarchy, final)
    original_error = _location_agreement(hierarchy.levels[0], original, pulled)
    pushed = _push_locations(hierarchy, pulled)
    final_error = _location_agreement(hierarchy.final_mesh, final, pushed)
    original_area = triangle_areas(
        hierarchy.original_surface.vertices, hierarchy.original_surface.faces
    )
    original_density = (
        hierarchy.original_surface.sheet_face_raw_area[
            quadrature.original_sheet_face_indices
        ]
        / original_area[quadrature.original_sheet_face_indices]
    )
    accumulated = np.log(original_density) - quadrature.log_density
    limit = float(np.log(np.finfo(float).max))
    if (
        not np.all(np.isfinite(accumulated))
        or np.any(np.abs(accumulated) >= limit)
    ):
        raise RuntimeError("hierarchy has an unbounded accumulated area Jacobian")
    return HierarchySampleCertificate(
        len(quadrature.weights),
        original_error,
        final_error,
        float(np.min(accumulated)),
        float(np.max(accumulated)),
        _quadrature_digest(quadrature),
    )


def _traversals_equal(
    observed: _TransitionTraversal, expected: _TransitionTraversal
) -> bool:
    arrays = (
        "source_faces",
        "source_barycentric",
        "target_faces",
        "target_barycentric",
        "carrier_order",
        "carrier_offsets",
        "source_condition",
        "target_condition",
    )
    if not all(
        np.array_equal(getattr(observed, name), getattr(expected, name))
        for name in arrays
    ):
        return False
    for first, second in (
        (observed.source_mesh, expected.source_mesh),
        (observed.target_mesh, expected.target_mesh),
    ):
        if not np.array_equal(first.vertices, second.vertices) or not np.array_equal(
            first.faces, second.faces
        ):
            return False
    if len(observed.incidence.vertex_faces) != len(expected.incidence.vertex_faces):
        return False
    if not all(
        np.array_equal(first, second)
        for first, second in zip(
            observed.incidence.vertex_faces,
            expected.incidence.vertex_faces,
            strict=True,
        )
    ):
        return False
    if observed.incidence.edge_faces.keys() != expected.incidence.edge_faces.keys():
        return False
    return all(
        np.array_equal(observed.incidence.edge_faces[edge], expected.incidence.edge_faces[edge])
        for edge in expected.incidence.edge_faces
    )


def validate_bulk_hierarchy(hierarchy: BulkHierarchy) -> None:
    """Validate the sole hierarchy receipt, including its sample certificate."""

    if (
        hierarchy.face_budget != _HIERARCHY_FACE_BUDGET
        or len(hierarchy.final_mesh.faces) > hierarchy.face_budget
    ):
        raise ValueError("bulk hierarchy does not meet its fixed face budget")
    if len(hierarchy.levels) != len(hierarchy.transitions) + 1 or len(
        hierarchy.rounds
    ) != len(hierarchy.transitions):
        raise ValueError("bulk hierarchy level and transition counts disagree")
    if len(hierarchy._forward_traversals) != len(hierarchy.transitions) or len(
        hierarchy._reverse_traversals
    ) != len(hierarchy.transitions):
        raise ValueError("bulk hierarchy traversal indices are incomplete")
    if not np.array_equal(
        hierarchy.levels[0].vertices, hierarchy.original_surface.vertices
    ) or not np.array_equal(hierarchy.levels[0].faces, hierarchy.original_surface.faces):
        raise ValueError("bulk hierarchy does not preserve its original mesh")
    expected_quadrature = _seed_physical_quadrature(hierarchy.original_surface)
    for index, (transition, round_receipt) in enumerate(
        zip(hierarchy.transitions, hierarchy.rounds, strict=True)
    ):
        first, second = hierarchy.levels[index : index + 2]
        if (
            len(second.vertices) >= len(first.vertices)
            or len(second.faces) >= len(first.faces)
        ):
            raise ValueError("bulk hierarchy transition does not strictly reduce V and F")
        if transition.construction != "independent-balanced-star-overlay-v1":
            raise ValueError("bulk hierarchy transition is not the sole certified reducer")
        if not np.array_equal(
            transition.sheeted_surface.vertices, first.vertices
        ) or not np.array_equal(transition.sheeted_surface.faces, first.faces):
            raise ValueError("bulk hierarchy transition source mesh disagrees with its level")
        if not np.array_equal(transition.vertices, second.vertices) or not np.array_equal(
            transition.faces, second.faces
        ):
            raise ValueError("bulk hierarchy transition target mesh disagrees with its level")
        if (
            round_receipt.level != index
            or round_receipt.input_vertices != len(first.vertices)
            or round_receipt.input_faces != len(first.faces)
            or round_receipt.output_vertices != len(second.vertices)
            or round_receipt.output_faces != len(second.faces)
            or round_receipt.carrier_cells
            != len(transition.carrier.cell_vertex_indices)
            or round_receipt.carrier_storage
            != "numerically-certified-float64-pl"
        ):
            raise ValueError("bulk hierarchy round receipt disagrees with its transition")
        validate_carrier(transition)
        geometric_mass = triangle_areas(first.vertices, first.faces)
        if not np.allclose(
            transition.sheeted_surface.sheet_face_raw_area,
            geometric_mass,
            rtol=4096.0 * np.finfo(float).eps,
            atol=0.0,
        ):
            raise ValueError("bulk hierarchy topology depends on non-geometric mass")
        expected_forward = _transition_traversal(transition, from_sheet=True)
        expected_reverse = _transition_traversal(transition, from_sheet=False)
        if not _traversals_equal(
            hierarchy._forward_traversals[index], expected_forward
        ) or not _traversals_equal(
            hierarchy._reverse_traversals[index], expected_reverse
        ):
            raise ValueError("bulk hierarchy traversal index is invalid")
        expected_quadrature = _push_density_transition(
            expected_quadrature,
            transition,
            hierarchy._forward_traversals[index],
        )
    quadrature = hierarchy.quadrature
    count = len(quadrature.weights)
    if count != BULK_CHARGE_SIZE or any(
        shape != expected
        for shape, expected in (
            (quadrature.weights.shape, (count,)),
            (quadrature.original_sheet_face_indices.shape, (count,)),
            (quadrature.original_sheet_barycentric.shape, (count, 3)),
            (quadrature.face_indices.shape, (count,)),
            (quadrature.barycentric.shape, (count, 3)),
            (quadrature.log_density.shape, (count,)),
        )
    ):
        raise ValueError("bulk hierarchy quadrature has invalid fixed-size arrays")
    if (
        not np.all(np.isfinite(quadrature.weights))
        or not np.all(np.isfinite(quadrature.original_sheet_barycentric))
        or not np.all(np.isfinite(quadrature.barycentric))
        or not np.all(np.isfinite(quadrature.log_density))
        or np.any(quadrature.weights <= 0.0)
        or not np.all(quadrature.weights == quadrature.weights[0])
        or np.any(quadrature.original_sheet_barycentric <= 0.0)
        or np.any(quadrature.barycentric <= 0.0)
        or not np.allclose(
            quadrature.original_sheet_barycentric.sum(axis=1), 1.0, atol=2e-14
        )
        or not np.allclose(quadrature.barycentric.sum(axis=1), 1.0, atol=2e-14)
    ):
        raise ValueError("bulk hierarchy quadrature is not finite equal-mass interior data")
    if (
        np.any(quadrature.original_sheet_face_indices < 0)
        or np.any(
            quadrature.original_sheet_face_indices
            >= len(hierarchy.original_surface.faces)
        )
        or np.any(quadrature.face_indices < 0)
        or np.any(quadrature.face_indices >= len(hierarchy.final_mesh.faces))
    ):
        raise ValueError("bulk hierarchy quadrature face provenance is invalid")
    original_mass = hierarchy.original_surface.sheet_face_raw_area
    expected_zero = np.flatnonzero(original_mass <= 0.0)
    if not np.array_equal(hierarchy.zero_mass_sheet_face_indices, expected_zero) or np.any(
        original_mass[quadrature.original_sheet_face_indices] <= 0.0
    ):
        raise ValueError("bulk hierarchy quadrature includes zero-mass ancestry")
    total_mass = fsum(float(value) for value in original_mass if value > 0.0)
    observed_mass = fsum(float(value) for value in quadrature.weights)
    if abs(observed_mass - total_mass) > (
        4096.0 * np.finfo(float).eps * max(total_mass, np.finfo(float).tiny)
    ):
        raise ValueError("bulk hierarchy quadrature does not preserve physical mass")
    if not all(
        np.array_equal(getattr(quadrature, name), getattr(expected_quadrature, name))
        for name in (
            "weights",
            "original_sheet_face_indices",
            "original_sheet_barycentric",
            "face_indices",
            "barycentric",
            "log_density",
        )
    ):
        raise ValueError("bulk hierarchy quadrature is not its sequential propagation")
    certificate = hierarchy.sample_certificate
    if (
        certificate is None
        or certificate.sample_count != count
        or certificate.quadrature_digest != _quadrature_digest(quadrature)
        or not np.all(
            np.isfinite(
                [
                    certificate.maximum_original_roundtrip_error,
                    certificate.maximum_final_roundtrip_error,
                    certificate.minimum_accumulated_log_jacobian,
                    certificate.maximum_accumulated_log_jacobian,
                ]
            )
        )
        or certificate.maximum_original_roundtrip_error
        > _mesh_point_tolerance(hierarchy.levels[0])
        or certificate.maximum_final_roundtrip_error
        > _mesh_point_tolerance(hierarchy.final_mesh)
    ):
        raise ValueError("bulk hierarchy sample certificate is invalid")
    if certificate != _certify_hierarchy_samples(hierarchy):
        raise ValueError("bulk hierarchy sample certificate was not recomputed exactly")


def _deduplicated_raw_sheet_locations(
    surface: SheetedSurface,
) -> tuple[CarrierLocation, np.ndarray, np.ndarray]:
    corner_sheet = surface.raw_corner_to_sheet_vertex.ravel()
    combined = np.concatenate((surface.primary_sheet_vertex, corner_sheet))
    sheet_vertices, gather = np.unique(combined, return_inverse=True)
    primary_gather = gather[: len(surface.primary_sheet_vertex)]
    corner_gather = gather[len(surface.primary_sheet_vertex) :]
    incident: list[list[tuple[int, int]]] = [[] for _ in surface.vertices]
    for face_index, face in enumerate(surface.faces):
        for corner, vertex in enumerate(face):
            incident[int(vertex)].append((face_index, corner))
    faces = np.empty(len(sheet_vertices), dtype=np.int64)
    barycentric = np.zeros((len(faces), 3))
    for index, sheet_vertex in enumerate(sheet_vertices):
        if not incident[int(sheet_vertex)]:
            raise RuntimeError("raw sheet vertex has no incident face")
        face, corner = min(incident[int(sheet_vertex)])
        faces[index] = face
        barycentric[index, corner] = 1.0
    location = CarrierLocation(
        faces, barycentric, np.full(len(faces), -1, dtype=np.int64)
    )
    return location, primary_gather, corner_gather


def _gather_transfer(transfer: BulkTransfer, gather: np.ndarray) -> BulkTransfer:
    return BulkTransfer(
        transfer.target_sheet_face_indices[gather].copy(),
        transfer.target_sheet_barycentric[gather].copy(),
        transfer.target_surface_points[gather].copy(),
    )


def _physical_quadrature_pole(
    hierarchy: BulkHierarchy,
) -> tuple[int, float, float]:
    """Choose the unique maximum vertex-lumped physical quadrature mass."""

    mesh = hierarchy.final_mesh
    quadrature = hierarchy.quadrature
    count = len(quadrature.weights)
    if count < 1 or not np.all(quadrature.weights == quadrature.weights[0]):
        raise ValueError("intrinsic pole requires nonempty equal-mass quadrature")
    buckets: list[list[float]] = [[] for _ in mesh.vertices]
    normalization = 1.0 / count
    for face_index, barycentric in zip(
        quadrature.face_indices, quadrature.barycentric, strict=True
    ):
        face = mesh.faces[int(face_index)]
        for corner, vertex in enumerate(face):
            buckets[int(vertex)].append(
                normalization * float(barycentric[corner])
            )
    lumped = np.asarray(
        [fsum(sorted(bucket)) for bucket in buckets], dtype=float
    )
    if (
        not np.all(np.isfinite(lumped))
        or np.any(lumped < 0.0)
        or abs(fsum(float(value) for value in lumped) - 1.0)
        > 4096.0 * np.finfo(float).eps
    ):
        raise RuntimeError("intrinsic pole lumping did not preserve physical mass")
    order = np.argsort(-lumped, kind="stable")
    if len(order) < 2 or lumped[order[0]] <= 0.0:
        raise RuntimeError("intrinsic pole has no positive physical mass")
    first, second = int(order[0]), int(order[1])
    if _keys_tied(lumped[[first]], lumped[[second]]):
        raise ValueError(
            "physical quadrature has no unique maximum-mass intrinsic pole"
        )
    return first, float(lumped[first]), float(lumped[second])


def _proxy_vertex_locations(mesh: ProxyMesh) -> CarrierLocation:
    faces = np.full(len(mesh.vertices), -1, dtype=np.int64)
    barycentric = np.zeros((len(mesh.vertices), 3), dtype=float)
    for face_index, face in enumerate(mesh.faces):
        for corner, vertex in enumerate(face):
            if faces[int(vertex)] < 0:
                faces[int(vertex)] = face_index
                barycentric[int(vertex), corner] = 1.0
    if np.any(faces < 0):
        raise RuntimeError("final proxy contains an isolated vertex")
    return CarrierLocation(
        faces, barycentric, np.full(len(faces), -1, dtype=np.int64)
    )


def _evaluation_receipt(values: dict[str, object]) -> NativeEvaluationReceipt:
    return NativeEvaluationReceipt(
        certified=bool(values["certified"]),
        candidate_cells=int(values["candidate_cells"]),
        agreeing_boundary_cells=int(values["agreeing_boundary_cells"]),
        source_determinant_margin=float(values["source_determinant_margin"]),
        target_determinant_margin=float(values["target_determinant_margin"]),
        minimum_cell_margin=float(values["minimum_cell_margin"]),
        target_ray_margin=float(values["target_ray_margin"]),
        target_inverse_residual=float(values["target_inverse_residual"]),
        carrier_error_bound=float(values["carrier_error_bound"]),
        roundtrip_error_bound=float(values["roundtrip_error_bound"]),
        log_area_jacobian_error_bound=float(
            values["log_area_jacobian_error_bound"]
        ),
    )


def _native_forward(
    native_map: object, location: CarrierLocation
) -> tuple[np.ndarray, np.ndarray, NativeEvaluationReceipt]:
    points, log_jacobian, receipt = native_map.forward(
        np.ascontiguousarray(location.face_indices, dtype=np.int64),
        np.ascontiguousarray(location.barycentric, dtype=np.float64),
    )
    result = np.asarray(points, dtype=float)
    log_j = np.asarray(log_jacobian, dtype=float)
    if (
        result.shape != (len(location.face_indices), 3)
        or log_j.shape != (len(location.face_indices),)
        or not np.all(np.isfinite(result))
        or not np.all(np.isfinite(log_j))
    ):
        raise RuntimeError("native forward batch returned invalid arrays")
    return result, log_j, _evaluation_receipt(dict(receipt))


def uniformize_bulk_hierarchy(hierarchy: BulkHierarchy) -> HierarchicalBulkMap:
    """Run the sole physical-mass, certified intrinsic uniformizer."""

    validate_bulk_hierarchy(hierarchy)
    mesh = hierarchy.final_mesh
    pole, pole_mass, runner_up_mass = _physical_quadrature_pole(hierarchy)
    native_map = _native_rivin._uniformize_intrinsic(
        np.ascontiguousarray(mesh.vertices, dtype=np.float64),
        np.ascontiguousarray(mesh.faces, dtype=np.int64),
        pole,
    )
    if native_map.pole != pole or native_map.format_version != 8:
        raise RuntimeError("native intrinsic map changed its fixed pole contract")
    evaluator_preparation = dict(native_map.evaluator_preparation_receipt)
    evaluator_prepare_count = int(evaluator_preparation["prepare_count"])
    evaluator_prepare_wall_seconds = float(
        evaluator_preparation["prepare_wall_seconds"]
    )
    evaluator_lifecycle = str(evaluator_preparation["lifecycle"])
    if (
        evaluator_prepare_count != 1
        or not np.isfinite(evaluator_prepare_wall_seconds)
        or evaluator_prepare_wall_seconds < 0.0
        or evaluator_lifecycle != _NATIVE_EVALUATOR_LIFECYCLE
    ):
        raise RuntimeError("native evaluator violated its eager lifecycle contract")

    quadrature = hierarchy.quadrature
    quadrature_location = CarrierLocation(
        quadrature.face_indices,
        quadrature.barycentric,
        np.full(len(quadrature.weights), -1, dtype=np.int64),
    )
    points, log_jacobian, forward_receipt = _native_forward(
        native_map, quadrature_location
    )
    if not forward_receipt.certified:
        raise RuntimeError("native physical quadrature was not certified")
    precenter, _, vertex_receipt = _native_forward(
        native_map, _proxy_vertex_locations(mesh)
    )
    if not vertex_receipt.certified:
        raise RuntimeError("native proxy vertices were not certified")
    if dict(native_map.evaluator_preparation_receipt) != evaluator_preparation:
        raise RuntimeError("native evaluator preparation receipt changed after use")

    features = quadrature.log_density - log_jacobian
    centering = mobius_center(
        points, quadrature.weights, transport_points=precenter, tolerance=1e-10
    )
    if not centering.converged or centering.transported_points is None:
        raise RuntimeError("hierarchical physical mass did not conformally center")
    if centering.log_area_scale is None:
        raise RuntimeError("hierarchical centering omitted pointwise area scale")
    features -= centering.log_area_scale
    features -= np.dot(quadrature.weights, features) / quadrature.weights.sum()
    charge = BulkCharge(
        centering.points,
        quadrature.weights.copy(),
        features,
        quadrature.original_sheet_face_indices.copy(),
        quadrature.face_indices.copy(),
        quadrature.original_sheet_barycentric.copy(),
        quadrature.barycentric.copy(),
    )

    certificate_text = str(native_map.certificate_json)
    certificate = json.loads(certificate_text)
    uniformization = IntrinsicUniformizationReceipt(
        algorithm="certified-rivin-factorized-map-v8",
        pole_rule="unique-maximum-vertex-lumped-physical-quadrature-v1",
        pole=pole,
        pole_normalized_lumped_mass=pole_mass,
        runner_up_normalized_lumped_mass=runner_up_mass,
        normalized_lumped_mass_gap=pole_mass - runner_up_mass,
        map_format_version=int(native_map.format_version),
        native_wall_seconds=float(certificate["wall_seconds"]),
        native_evaluator_prepare_count=evaluator_prepare_count,
        native_evaluator_prepare_wall_seconds=evaluator_prepare_wall_seconds,
        native_evaluator_lifecycle=evaluator_lifecycle,
        native_newton_steps=int(certificate["newton_steps"]),
        native_common_refinement_triangles=int(
            certificate["common_refinement_triangles"]
        ),
        native_signed_spherical_area=float(certificate["signed_spherical_area"]),
        native_absolute_sphere_area_error=float(
            certificate["absolute_sphere_area_error"]
        ),
        native_minimum_signed_spherical_area=float(
            certificate["minimum_signed_spherical_area"]
        ),
        native_projective_scale_certified=bool(
            certificate["projective_scale_certified"]
        ),
        native_projective_radialization_certified=bool(
            certificate["projective_radialization_certified"]
        ),
        native_common_refinement_available=bool(
            certificate["common_refinement_available"]
        ),
        native_common_refinement_target_carrier_certified=bool(
            certificate["common_refinement_target_carrier_certified"]
        ),
        native_universal_projective_carrier_certified=bool(
            certificate["universal_projective_carrier_certified"]
        ),
        native_universal_carrier_blob_certified=bool(
            certificate["universal_carrier_blob_certified"]
        ),
        native_universal_carrier_blob_encoding_version=int(
            certificate["universal_carrier_blob_encoding_version"]
        ),
        native_universal_carrier_blob_precision_bits=int(
            certificate["universal_carrier_blob_precision_bits"]
        ),
        native_universal_carrier_blob_value_count=int(
            certificate["universal_carrier_blob_value_count"]
        ),
        native_universal_carrier_blob_byte_count=int(
            certificate["universal_carrier_blob_byte_count"]
        ),
        native_universal_carrier_blob_hash=str(
            certificate["universal_carrier_blob_hash"]
        ),
        native_maximum_universal_carrier_blob_remainder=float(
            certificate["maximum_universal_carrier_blob_remainder"]
        ),
        native_maximum_universal_carrier_blob_roundtrip_error=float(
            certificate["maximum_universal_carrier_blob_roundtrip_error"]
        ),
        native_wide_common_refinement_roundtrip_certified=bool(
            certificate["wide_common_refinement_roundtrip_certified"]
        ),
        native_intrinsic_map_injective=bool(
            certificate["intrinsic_map_injective"]
        ),
        native_spherical_coordinates_usable=bool(
            certificate["spherical_coordinates_usable"]
        ),
        construction_certificate_sha256=sha256(
            certificate_text.encode("utf-8")
        ).hexdigest(),
        forward_evaluation=forward_receipt,
        minimum_log_area_jacobian=float(np.min(log_jacobian)),
        maximum_log_area_jacobian=float(np.max(log_jacobian)),
    )
    return HierarchicalBulkMap(
        hierarchy=hierarchy,
        precenter_sphere_vertices=precenter,
        sphere_vertices=centering.transported_points,
        charge=charge,
        centering=centering,
        uniformization=uniformization,
        _native_map=native_map,
    )


def _sphere_points_from_original_locations(
    mapping: HierarchicalBulkMap, original: CarrierLocation
) -> tuple[np.ndarray, NativeEvaluationReceipt]:
    final = _push_locations(mapping.hierarchy, original)
    points, _, receipt = _native_forward(mapping._native_map, final)
    if not receipt.certified:
        raise RuntimeError("native original-location forward map was not certified")
    centered, _ = apply_mobius_sequence(points, mapping.centering.transform_centers)
    return centered, receipt


def _transfer_hierarchical_points(
    target_map: HierarchicalBulkMap, centered_queries: np.ndarray
) -> tuple[BulkTransfer, NativeEvaluationReceipt]:
    precenter, _ = apply_mobius_sequence(
        centered_queries, target_map.centering.transform_centers, inverse=True
    )
    faces, barycentric, receipt = target_map._native_map.inverse(
        np.ascontiguousarray(precenter, dtype=np.float64)
    )
    inverse_receipt = _evaluation_receipt(dict(receipt))
    if not inverse_receipt.certified:
        raise RuntimeError("native inverse map was not certified")
    final = CarrierLocation(faces, barycentric, np.full(len(faces), -1, dtype=np.int64))
    original = _pull_locations(target_map.hierarchy, final)
    _assert_location_roundtrip(target_map.hierarchy, final, original)
    surface = target_map.hierarchy.original_surface
    if np.any(surface.sheet_face_raw_area[original.face_indices] <= 0.0):
        raise RuntimeError("hierarchical transfer landed in a zero-mass closure face")
    triangles = surface.vertices[surface.faces[original.face_indices]]
    points = np.einsum("ni,nij->nj", original.barycentric, triangles)
    return (
        BulkTransfer(original.face_indices, original.barycentric, points),
        inverse_receipt,
    )


def register_hierarchical_bulk(
    source: SheetedSurface, target: SheetedSurface
) -> HierarchicalBulkRegistration:
    """Run the one public ordered-hierarchy bulk registration pipeline."""

    source_map = uniformize_bulk_hierarchy(build_bulk_hierarchy(source))
    target_map = uniformize_bulk_hierarchy(build_bulk_hierarchy(target))
    alignment = align_bulk(source_map, target_map)  # type: ignore[arg-type]
    source_location, source_primary_gather, source_corner_gather = (
        _deduplicated_raw_sheet_locations(source)
    )
    target_location, target_primary_gather, target_corner_gather = (
        _deduplicated_raw_sheet_locations(target)
    )
    source_sheet_sphere, source_forward_receipt = _sphere_points_from_original_locations(
        source_map, source_location
    )
    target_sheet_sphere, target_forward_receipt = _sphere_points_from_original_locations(
        target_map, target_location
    )
    source_raw_sphere = source_sheet_sphere[source_primary_gather]
    target_raw_sphere = target_sheet_sphere[target_primary_gather]
    source_raw_corner_sphere = source_sheet_sphere[source_corner_gather].reshape(
        len(source.raw_faces), 3, 3
    )
    target_raw_corner_sphere = target_sheet_sphere[target_corner_gather].reshape(
        len(target.raw_faces), 3, 3
    )
    sheet_transfer, inverse_receipt = _transfer_hierarchical_points(
        target_map, source_sheet_sphere @ alignment.rotation.T
    )
    primary_transfer = _gather_transfer(sheet_transfer, source_primary_gather)
    corner_transfer = _gather_transfer(sheet_transfer, source_corner_gather)
    return HierarchicalBulkRegistration(
        source_map=source_map,
        target_map=target_map,
        alignment=alignment,
        source_raw_sphere=source_raw_sphere,
        target_raw_sphere=target_raw_sphere,
        source_raw_corner_sphere=source_raw_corner_sphere,
        target_raw_corner_sphere=target_raw_corner_sphere,
        primary_vertex_transfer=primary_transfer,
        raw_corner_transfer=corner_transfer,
        source_raw_corner_forward_evaluation=source_forward_receipt,
        target_raw_corner_forward_evaluation=target_forward_receipt,
        target_transfer_inverse_evaluation=inverse_receipt,
    )
