"""Experimental non-branching continuous-bulk correspondence pipeline.

This module deliberately does not add modes to the production pipeline.  Its
first construction is an honestly named identity proxy whose purpose is to
establish the sheet-aware, common-refinement carrier contract required by a
later certified simplifier.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import product
from math import fsum

import numpy as np
from scipy.spatial import cKDTree

from ._validation import (
    as_faces,
    as_points,
    orient_outward,
    triangle_areas,
    validate_closed_genus_zero,
)
from .conformal import (
    _inverse_stereographic,
    _signed_spherical_areas,
    _solve_fixed,
)
from .mobius import CenteringResult, apply_mobius_sequence, mobius_center
from .parameterization import _mean_value_laplacian
from .transfer import _face_adjacency


BULK_CHARGE_SIZE = 8192
_BULK_EIGENGAP_TOLERANCE = 1e-6
_BULK_CANDIDATE_RELATIVE_MARGIN = 1e-6
_CARRIER_TOLERANCE = 1e-10


@dataclass(frozen=True)
class SheetedSurface:
    """A repaired manifold with an explicit sheet for every raw face corner."""

    raw_vertices: np.ndarray
    raw_faces: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    raw_face_to_sheet_face: np.ndarray
    raw_corner_to_sheet_vertex: np.ndarray
    sheet_vertex_to_raw_vertex: np.ndarray
    raw_vertex_sheet_offsets: np.ndarray
    raw_vertex_sheet_ids: np.ndarray
    primary_sheet_vertex: np.ndarray
    sheet_face_raw_area: np.ndarray


@dataclass(frozen=True)
class CarrierCells:
    """A triangulated common refinement between a sheeted and proxy surface.

    Every row is one oriented carrier triangle.  Its three abstract vertices
    are represented barycentrically in one sheet face and one proxy face.
    """

    carrier_vertex_count: int
    cell_vertex_indices: np.ndarray
    sheet_face_indices: np.ndarray
    proxy_face_indices: np.ndarray
    sheet_barycentric: np.ndarray
    proxy_barycentric: np.ndarray


@dataclass(frozen=True)
class BulkProxy:
    """A genus-zero proxy and its certified map from the repaired surface."""

    sheeted_surface: SheetedSurface
    vertices: np.ndarray
    faces: np.ndarray
    carrier: CarrierCells
    face_raw_area: np.ndarray
    construction: str


@dataclass(frozen=True)
class CarrierCertificate:
    carrier_vertices: int
    carrier_edges: int
    carrier_cells: int
    sheet_faces: int
    proxy_faces: int
    minimum_sheet_cell_orientation: float
    minimum_proxy_cell_orientation: float
    maximum_face_area_error: float


@dataclass(frozen=True)
class CarrierLocation:
    face_indices: np.ndarray
    barycentric: np.ndarray
    cell_indices: np.ndarray


@dataclass(frozen=True)
class BulkCharge:
    points: np.ndarray
    weights: np.ndarray
    features: np.ndarray
    cell_indices: np.ndarray
    proxy_face_indices: np.ndarray
    cell_barycentric: np.ndarray
    proxy_barycentric: np.ndarray


@dataclass(frozen=True)
class BulkMap:
    proxy: BulkProxy
    precenter_sphere_vertices: np.ndarray
    sphere_vertices: np.ndarray
    charge: BulkCharge
    centering: CenteringResult
    anchor_vertex: int
    sphere_area: float
    minimum_spherical_face_area: float
    algorithm: str = "single-positive-mean-value-tutte-v1"


@dataclass(frozen=True)
class BulkAlignment:
    rotation: np.ndarray
    selected_candidate_index: int
    candidate_scores: np.ndarray
    source_eigenvalues: np.ndarray
    target_eigenvalues: np.ndarray
    source_eigengap: float
    target_eigengap: float
    candidate_margin: float
    relative_candidate_margin: float
    charge_size: int = BULK_CHARGE_SIZE
    algorithm: str = "fixed-nearest-charge-v1"


@dataclass(frozen=True)
class BulkTransfer:
    target_sheet_face_indices: np.ndarray
    target_sheet_barycentric: np.ndarray
    target_surface_points: np.ndarray


@dataclass(frozen=True)
class BulkRegistration:
    source_map: BulkMap
    target_map: BulkMap
    alignment: BulkAlignment
    source_raw_sphere: np.ndarray
    target_raw_sphere: np.ndarray
    source_raw_corner_sphere: np.ndarray
    target_raw_corner_sphere: np.ndarray
    primary_vertex_transfer: BulkTransfer
    raw_corner_transfer: BulkTransfer


def _raw_corner_sheets(
    raw_faces: np.ndarray,
    sheet_faces: np.ndarray,
    sheet_to_raw: np.ndarray,
) -> np.ndarray:
    result = np.empty_like(raw_faces)
    for face_index, raw_face in enumerate(raw_faces):
        sheet_face = sheet_faces[face_index]
        mapped = sheet_to_raw[sheet_face]
        for corner, raw_vertex in enumerate(raw_face):
            matches = np.flatnonzero(mapped == raw_vertex)
            if len(matches) != 1:
                raise ValueError(
                    "repaired physical face does not preserve each raw corner exactly"
                )
            result[face_index, corner] = sheet_face[int(matches[0])]
    return result


def sheeted_surface_from_repair(
    raw_vertices: np.ndarray,
    raw_faces: np.ndarray,
    repaired_vertices: np.ndarray,
    repaired_faces: np.ndarray,
    *,
    repaired_to_raw_vertex: np.ndarray | None = None,
) -> SheetedSurface:
    """Adapt the existing prefix-preserving repairs to an explicit sheet map.

    Existing repairs retain raw faces, in order, as the repaired face prefix.
    Their corner vertex IDs may change at a cut or disconnected vertex link.
    This adapter records that change rather than choosing one sheet globally.
    Appended cap faces receive exactly zero physical raw-area mass.
    """

    raw_v = as_points(raw_vertices, name="raw_vertices")
    raw_f = as_faces(raw_faces, len(raw_v))
    sheet_v = as_points(repaired_vertices, name="repaired_vertices")
    sheet_f = as_faces(repaired_faces, len(sheet_v))
    if len(sheet_v) < len(raw_v) or len(sheet_f) < len(raw_f):
        raise ValueError("the repaired mesh must preserve raw vertices and faces")
    if not np.array_equal(sheet_v[: len(raw_v)], raw_v):
        raise ValueError("the repaired mesh must preserve raw vertices as an exact prefix")
    validate_closed_genus_zero(sheet_v, sheet_f)

    if repaired_to_raw_vertex is None:
        sheet_to_raw = np.full(len(sheet_v), -1, dtype=np.int64)
        sheet_to_raw[: len(raw_v)] = np.arange(len(raw_v), dtype=np.int64)
    else:
        sheet_to_raw = np.asarray(repaired_to_raw_vertex, dtype=np.int64)
        if sheet_to_raw.shape != (len(sheet_v),):
            raise ValueError("repaired_to_raw_vertex has the wrong shape")
        if np.any(sheet_to_raw < -1) or np.any(sheet_to_raw >= len(raw_v)):
            raise ValueError("repaired_to_raw_vertex contains an invalid raw ID")
        if not np.array_equal(
            sheet_to_raw[: len(raw_v)], np.arange(len(raw_v), dtype=np.int64)
        ):
            raise ValueError("the raw vertex prefix must map identically")
    bound = sheet_to_raw >= 0
    if not np.array_equal(sheet_v[bound], raw_v[sheet_to_raw[bound]]):
        raise ValueError(
            "every repaired sheet vertex with a raw ID must retain its raw geometry"
        )

    corner_sheets = _raw_corner_sheets(raw_f, sheet_f, sheet_to_raw)
    raw_areas = triangle_areas(raw_v, raw_f)
    if np.any(raw_areas <= 0.0):
        raise ValueError("raw faces must have positive area")
    face_raw_area = np.zeros(len(sheet_f), dtype=float)
    face_raw_area[: len(raw_f)] = raw_areas

    incident_area: list[dict[int, float]] = [defaultdict(float) for _ in raw_v]
    for face_index, raw_face in enumerate(raw_f):
        for corner, raw_vertex in enumerate(raw_face):
            sheet_vertex = int(corner_sheets[face_index, corner])
            incident_area[int(raw_vertex)][sheet_vertex] += float(raw_areas[face_index])

    offsets = [0]
    sheet_ids: list[int] = []
    primary = np.empty(len(raw_v), dtype=np.int64)
    for raw_vertex, scores in enumerate(incident_area):
        if not scores:
            raise ValueError(f"raw vertex {raw_vertex} has no physical incident face")
        ids = sorted(scores)
        sheet_ids.extend(ids)
        offsets.append(len(sheet_ids))
        primary[raw_vertex] = min(ids, key=lambda value: (-scores[value], value))

    return SheetedSurface(
        raw_vertices=raw_v.copy(),
        raw_faces=raw_f.copy(),
        vertices=sheet_v.copy(),
        faces=sheet_f.copy(),
        raw_face_to_sheet_face=np.arange(len(raw_f), dtype=np.int64),
        raw_corner_to_sheet_vertex=corner_sheets,
        sheet_vertex_to_raw_vertex=sheet_to_raw.copy(),
        raw_vertex_sheet_offsets=np.asarray(offsets, dtype=np.int64),
        raw_vertex_sheet_ids=np.asarray(sheet_ids, dtype=np.int64),
        primary_sheet_vertex=primary,
        sheet_face_raw_area=face_raw_area,
    )


def identity_bulk_proxy(surface: SheetedSurface) -> BulkProxy:
    """Return the iteration-one identity proxy with an exact carrier."""

    cell_count = len(surface.faces)
    identity = np.broadcast_to(np.eye(3), (cell_count, 3, 3)).copy()
    carrier = CarrierCells(
        carrier_vertex_count=len(surface.vertices),
        cell_vertex_indices=surface.faces.copy(),
        sheet_face_indices=np.arange(cell_count, dtype=np.int64),
        proxy_face_indices=np.arange(cell_count, dtype=np.int64),
        sheet_barycentric=identity.copy(),
        proxy_barycentric=identity,
    )
    proxy = BulkProxy(
        sheeted_surface=surface,
        vertices=surface.vertices.copy(),
        faces=surface.faces.copy(),
        carrier=carrier,
        face_raw_area=surface.sheet_face_raw_area.copy(),
        construction="identity-common-refinement-v1",
    )
    validate_carrier(proxy)
    return proxy


def _cell_orientation(barycentric: np.ndarray) -> np.ndarray:
    xy = barycentric[:, :, 1:]
    first = xy[:, 1] - xy[:, 0]
    second = xy[:, 2] - xy[:, 0]
    return first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]


def _carrier_cell_raw_mass(proxy: BulkProxy) -> np.ndarray:
    carrier = proxy.carrier
    orientation = _cell_orientation(np.asarray(carrier.sheet_barycentric, dtype=float))
    return (
        proxy.sheeted_surface.sheet_face_raw_area[carrier.sheet_face_indices]
        * orientation
    )


def _coordinate_key(point: np.ndarray, tolerance: float) -> tuple[int, int]:
    return tuple(np.rint(point / tolerance).astype(np.int64))  # type: ignore[return-value]


def _face_partition_error(
    face_count: int,
    face_indices: np.ndarray,
    barycentric: np.ndarray,
    *,
    tolerance: float,
) -> float:
    maximum_error = 0.0
    xy = barycentric[:, :, 1:]
    orientations = _cell_orientation(barycentric)
    order = np.argsort(face_indices, kind="stable")
    counts = np.bincount(face_indices, minlength=face_count)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    for face_index in range(face_count):
        cells = order[offsets[face_index] : offsets[face_index + 1]]
        if len(cells) == 0:
            raise ValueError(f"carrier does not cover face {face_index}")
        area = 0.5 * float(np.sum(orientations[cells]))
        area_error = abs(area - 0.5)
        maximum_error = max(maximum_error, area_error)
        if area_error > 64.0 * tolerance:
            raise ValueError(f"carrier cells do not tile face {face_index} by area")

        local_edges: dict[
            tuple[tuple[int, int], tuple[int, int]],
            list[tuple[tuple[int, int], tuple[int, int], np.ndarray, np.ndarray]],
        ] = defaultdict(list)
        for cell in cells:
            points = xy[cell]
            for start_index, end_index in ((0, 1), (1, 2), (2, 0)):
                start = points[start_index]
                end = points[end_index]
                start_key = _coordinate_key(start, tolerance)
                end_key = _coordinate_key(end, tolerance)
                key = tuple(sorted((start_key, end_key)))
                local_edges[key].append((start_key, end_key, start, end))

        boundary: list[tuple[int, float, float]] = []
        for incidences in local_edges.values():
            if len(incidences) == 2:
                if incidences[0][0] != incidences[1][1] or incidences[0][1] != incidences[1][0]:
                    raise ValueError("carrier has inconsistent interior-edge orientation")
                continue
            if len(incidences) != 1:
                raise ValueError("carrier has a nonmanifold local edge")
            _, _, start, end = incidences[0]
            if abs(start[1]) <= tolerance and abs(end[1]) <= tolerance:
                boundary.append((0, min(start[0], end[0]), max(start[0], end[0])))
            elif abs(start[0] + start[1] - 1.0) <= tolerance and abs(
                end[0] + end[1] - 1.0
            ) <= tolerance:
                boundary.append((1, min(start[1], end[1]), max(start[1], end[1])))
            elif abs(start[0]) <= tolerance and abs(end[0]) <= tolerance:
                boundary.append((2, min(start[1], end[1]), max(start[1], end[1])))
            else:
                raise ValueError("carrier exposes an edge in the interior of a face")

        for side in range(3):
            intervals = sorted((a, b) for current, a, b in boundary if current == side)
            if not intervals:
                raise ValueError("carrier omits a reference-face boundary")
            cursor = 0.0
            for start, end in intervals:
                if abs(start - cursor) > 64.0 * tolerance or end <= start + tolerance:
                    raise ValueError("carrier face boundary has a gap or overlap")
                cursor = end
            if abs(cursor - 1.0) > 64.0 * tolerance:
                raise ValueError("carrier face boundary is incomplete")
    return maximum_error


def _consistent_carrier_vertex_positions(
    carrier_vertex_count: int,
    cell_vertices: np.ndarray,
    face_indices: np.ndarray,
    barycentric: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    tolerance: float,
) -> None:
    positions = np.einsum("cij,cjk->cik", barycentric, vertices[faces[face_indices]])
    first: list[np.ndarray | None] = [None] * carrier_vertex_count
    scale = max(float(np.ptp(vertices, axis=0).max()), 1.0)
    for cell in range(len(cell_vertices)):
        for corner in range(3):
            vertex = int(cell_vertices[cell, corner])
            point = positions[cell, corner]
            if first[vertex] is None:
                first[vertex] = point
            elif not np.allclose(first[vertex], point, rtol=0.0, atol=tolerance * scale):
                raise ValueError("carrier vertex has inconsistent face coordinates")
    if any(point is None for point in first):
        raise ValueError("carrier declares an unused vertex")


def validate_carrier(
    proxy: BulkProxy, *, tolerance: float = _CARRIER_TOLERANCE
) -> CarrierCertificate:
    """Strictly validate common-refinement topology, geometry, and tiling."""

    if tolerance <= 0.0:
        raise ValueError("carrier tolerance must be positive")
    if proxy.construction == "identity-common-refinement-v1":
        surface = proxy.sheeted_surface
        validate_closed_genus_zero(surface.vertices, surface.faces)
        face_count = len(surface.faces)
        carrier = proxy.carrier
        expected_faces = np.arange(face_count, dtype=np.int64)
        expected_barycentric = np.broadcast_to(np.eye(3), (face_count, 3, 3))
        if (
            not np.array_equal(proxy.vertices, surface.vertices)
            or not np.array_equal(proxy.faces, surface.faces)
            or not np.array_equal(proxy.face_raw_area, surface.sheet_face_raw_area)
            or carrier.carrier_vertex_count != len(surface.vertices)
            or not np.array_equal(carrier.cell_vertex_indices, surface.faces)
            or not np.array_equal(carrier.sheet_face_indices, expected_faces)
            or not np.array_equal(carrier.proxy_face_indices, expected_faces)
            or not np.array_equal(carrier.sheet_barycentric, expected_barycentric)
            or not np.array_equal(carrier.proxy_barycentric, expected_barycentric)
        ):
            raise ValueError("identity proxy does not have its exact identity carrier")
        if np.any(proxy.face_raw_area < 0.0) or proxy.face_raw_area.sum() <= 0.0:
            raise ValueError("identity proxy has invalid physical raw-area mass")
        edge_count = 3 * face_count // 2
        return CarrierCertificate(
            carrier_vertices=len(surface.vertices),
            carrier_edges=edge_count,
            carrier_cells=face_count,
            sheet_faces=face_count,
            proxy_faces=face_count,
            minimum_sheet_cell_orientation=1.0,
            minimum_proxy_cell_orientation=1.0,
            maximum_face_area_error=0.0,
        )
    surface = proxy.sheeted_surface
    sheet_v = as_points(surface.vertices, name="sheet_vertices")
    sheet_f = as_faces(surface.faces, len(sheet_v))
    proxy_v = as_points(proxy.vertices, name="proxy_vertices")
    proxy_f = as_faces(proxy.faces, len(proxy_v))
    validate_closed_genus_zero(sheet_v, sheet_f)
    validate_closed_genus_zero(proxy_v, proxy_f)
    carrier = proxy.carrier
    cells = np.asarray(carrier.cell_vertex_indices, dtype=np.int64)
    sheet_faces = np.asarray(carrier.sheet_face_indices, dtype=np.int64)
    proxy_faces = np.asarray(carrier.proxy_face_indices, dtype=np.int64)
    sheet_bary = np.asarray(carrier.sheet_barycentric, dtype=float)
    proxy_bary = np.asarray(carrier.proxy_barycentric, dtype=float)
    count = len(cells)
    if carrier.carrier_vertex_count < 4 or cells.shape != (count, 3) or count < 4:
        raise ValueError("carrier cell topology has an invalid shape")
    if (
        sheet_faces.shape != (count,)
        or proxy_faces.shape != (count,)
        or sheet_bary.shape != (count, 3, 3)
        or proxy_bary.shape != (count, 3, 3)
    ):
        raise ValueError("carrier arrays have inconsistent shapes")
    if (
        np.any(cells < 0)
        or np.any(cells >= carrier.carrier_vertex_count)
        or np.any(sheet_faces < 0)
        or np.any(sheet_faces >= len(sheet_f))
        or np.any(proxy_faces < 0)
        or np.any(proxy_faces >= len(proxy_f))
    ):
        raise ValueError("carrier contains an out-of-range index")
    if not np.all(np.isfinite(sheet_bary)) or not np.all(np.isfinite(proxy_bary)):
        raise ValueError("carrier barycentric coordinates must be finite")
    for name, bary in (("sheet", sheet_bary), ("proxy", proxy_bary)):
        if np.any(bary < -tolerance) or np.any(bary > 1.0 + tolerance):
            raise ValueError(f"{name} carrier barycentric coordinate is outside its face")
        if not np.allclose(bary.sum(axis=2), 1.0, rtol=0.0, atol=tolerance):
            raise ValueError(f"{name} carrier barycentric coordinates do not sum to one")
    sheet_orientation = _cell_orientation(sheet_bary)
    proxy_orientation = _cell_orientation(proxy_bary)
    if np.any(sheet_orientation <= tolerance) or np.any(proxy_orientation <= tolerance):
        raise ValueError("carrier contains a collapsed or reversed cell")

    edge_incidence: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for cell in cells:
        if len(set(int(value) for value in cell)) != 3:
            raise ValueError("carrier contains a topologically collapsed cell")
        for start, end in ((cell[0], cell[1]), (cell[1], cell[2]), (cell[2], cell[0])):
            edge_incidence[(min(int(start), int(end)), max(int(start), int(end)))].append(
                (int(start), int(end))
            )
    for incidences in edge_incidence.values():
        if len(incidences) != 2 or incidences[0] != incidences[1][::-1]:
            raise ValueError("carrier cells are not a closed oriented edge manifold")
    edge_count = len(edge_incidence)
    if carrier.carrier_vertex_count - edge_count + count != 2:
        raise ValueError("carrier does not have spherical Euler characteristic")
    adjacency: list[set[int]] = [set() for _ in range(carrier.carrier_vertex_count)]
    for first, second in edge_incidence:
        adjacency[first].add(second)
        adjacency[second].add(first)
    seen = {0}
    queue = deque([0])
    while queue:
        current = queue.popleft()
        for neighbor in adjacency[current]:
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)
    if len(seen) != carrier.carrier_vertex_count:
        raise ValueError("carrier is disconnected")

    _consistent_carrier_vertex_positions(
        carrier.carrier_vertex_count,
        cells,
        sheet_faces,
        sheet_bary,
        sheet_v,
        sheet_f,
        tolerance=tolerance,
    )
    _consistent_carrier_vertex_positions(
        carrier.carrier_vertex_count,
        cells,
        proxy_faces,
        proxy_bary,
        proxy_v,
        proxy_f,
        tolerance=tolerance,
    )
    sheet_error = _face_partition_error(
        len(sheet_f), sheet_faces, sheet_bary, tolerance=tolerance
    )
    proxy_error = _face_partition_error(
        len(proxy_f), proxy_faces, proxy_bary, tolerance=tolerance
    )

    face_mass = np.asarray(proxy.face_raw_area, dtype=float)
    if face_mass.shape != (len(proxy_f),) or not np.all(np.isfinite(face_mass)):
        raise ValueError("proxy face raw-area mass has an invalid shape")
    if np.any(face_mass < 0.0):
        raise ValueError("proxy face raw-area mass cannot be negative")
    cell_mass = surface.sheet_face_raw_area[sheet_faces] * sheet_orientation
    expected_face_mass = np.zeros(len(proxy_f), dtype=float)
    np.add.at(expected_face_mass, proxy_faces, cell_mass)
    mass_tolerance = 256.0 * np.finfo(float).eps * max(
        float(expected_face_mass.sum()), 1.0
    )
    if not np.allclose(
        face_mass,
        expected_face_mass,
        rtol=1e-12,
        atol=mass_tolerance,
    ):
        raise ValueError("proxy face mass does not equal its carrier-cell raw mass")

    return CarrierCertificate(
        carrier_vertices=carrier.carrier_vertex_count,
        carrier_edges=edge_count,
        carrier_cells=count,
        sheet_faces=len(sheet_f),
        proxy_faces=len(proxy_f),
        minimum_sheet_cell_orientation=float(sheet_orientation.min()),
        minimum_proxy_cell_orientation=float(proxy_orientation.min()),
        maximum_face_area_error=max(sheet_error, proxy_error),
    )


def _map_carrier_points(
    proxy: BulkProxy,
    face_indices: np.ndarray,
    barycentric: np.ndarray,
    *,
    from_sheet: bool,
    tolerance: float,
) -> CarrierLocation:
    validate_carrier(proxy, tolerance=tolerance)
    carrier = proxy.carrier
    source_faces = carrier.sheet_face_indices if from_sheet else carrier.proxy_face_indices
    source_bary = carrier.sheet_barycentric if from_sheet else carrier.proxy_barycentric
    target_faces = carrier.proxy_face_indices if from_sheet else carrier.sheet_face_indices
    target_bary = carrier.proxy_barycentric if from_sheet else carrier.sheet_barycentric
    maximum_face = len(proxy.sheeted_surface.faces) if from_sheet else len(proxy.faces)
    query_faces = np.asarray(face_indices, dtype=np.int64)
    query_bary = np.asarray(barycentric, dtype=float)
    if query_faces.ndim != 1 or query_bary.shape != (len(query_faces), 3):
        raise ValueError("carrier queries have inconsistent shapes")
    if np.any(query_faces < 0) or np.any(query_faces >= maximum_face):
        raise ValueError("carrier query contains an invalid face")
    if (
        not np.all(np.isfinite(query_bary))
        or np.any(query_bary < -tolerance)
        or not np.allclose(query_bary.sum(axis=1), 1.0, rtol=0.0, atol=tolerance)
    ):
        raise ValueError("carrier query has invalid barycentric coordinates")

    output_faces = np.empty(len(query_faces), dtype=np.int64)
    output_bary = np.empty((len(query_faces), 3), dtype=float)
    output_cells = np.empty(len(query_faces), dtype=np.int64)
    cell_order = np.argsort(source_faces, kind="stable")
    cell_counts = np.bincount(source_faces, minlength=maximum_face)
    cell_offsets = np.concatenate(([0], np.cumsum(cell_counts)))
    for query_index, (face_index, point) in enumerate(zip(query_faces, query_bary, strict=True)):
        selected = None
        selected_alpha = None
        candidates = cell_order[cell_offsets[face_index] : cell_offsets[face_index + 1]]
        for cell in candidates:
            alpha = np.linalg.solve(source_bary[cell].T, point)
            if np.all(alpha >= -32.0 * tolerance):
                selected = int(cell)
                selected_alpha = alpha
                break
        if selected is None or selected_alpha is None:
            raise RuntimeError("carrier query could not be located in its source face")
        mapped = selected_alpha @ target_bary[selected]
        if np.any(mapped < -32.0 * tolerance):
            raise RuntimeError("carrier map produced an exterior target point")
        mapped = np.maximum(mapped, 0.0)
        mapped /= mapped.sum()
        output_cells[query_index] = selected
        output_faces[query_index] = target_faces[selected]
        output_bary[query_index] = mapped
    return CarrierLocation(output_faces, output_bary, output_cells)


def map_sheet_points_to_proxy(
    proxy: BulkProxy,
    sheet_face_indices: np.ndarray,
    barycentric: np.ndarray,
    *,
    tolerance: float = _CARRIER_TOLERANCE,
) -> CarrierLocation:
    return _map_carrier_points(
        proxy,
        sheet_face_indices,
        barycentric,
        from_sheet=True,
        tolerance=tolerance,
    )


def map_proxy_points_to_sheet(
    proxy: BulkProxy,
    proxy_face_indices: np.ndarray,
    barycentric: np.ndarray,
    *,
    tolerance: float = _CARRIER_TOLERANCE,
) -> CarrierLocation:
    return _map_carrier_points(
        proxy,
        proxy_face_indices,
        barycentric,
        from_sheet=False,
        tolerance=tolerance,
    )


def _primary_raw_vertex_locations(proxy: BulkProxy) -> CarrierLocation:
    surface = proxy.sheeted_surface
    sheet_face_indices = np.empty(len(surface.raw_vertices), dtype=np.int64)
    barycentric = np.zeros((len(surface.raw_vertices), 3), dtype=float)
    incident: list[list[tuple[int, int]]] = [[] for _ in surface.vertices]
    for face_index, face in enumerate(surface.faces):
        for corner, vertex in enumerate(face):
            incident[int(vertex)].append((face_index, corner))
    for raw_vertex, sheet_vertex in enumerate(surface.primary_sheet_vertex):
        if not incident[int(sheet_vertex)]:
            raise RuntimeError("primary sheet vertex has no incident face")
        face_index, corner = min(incident[int(sheet_vertex)])
        sheet_face_indices[raw_vertex] = face_index
        barycentric[raw_vertex, corner] = 1.0
    return map_sheet_points_to_proxy(proxy, sheet_face_indices, barycentric)


def raw_corner_proxy_locations(proxy: BulkProxy) -> CarrierLocation:
    """Map every raw face corner through its explicit repaired sheet."""

    surface = proxy.sheeted_surface
    count = 3 * len(surface.raw_faces)
    sheet_face_indices = np.repeat(surface.raw_face_to_sheet_face, 3)
    barycentric = np.zeros((count, 3), dtype=float)
    for face_index in range(len(surface.raw_faces)):
        sheet_face = surface.faces[surface.raw_face_to_sheet_face[face_index]]
        for raw_corner in range(3):
            sheet_vertex = surface.raw_corner_to_sheet_vertex[face_index, raw_corner]
            matches = np.flatnonzero(sheet_face == sheet_vertex)
            if len(matches) != 1:
                raise RuntimeError("raw corner sheet is absent from its repaired face")
            barycentric[3 * face_index + raw_corner, int(matches[0])] = 1.0
    return map_sheet_points_to_proxy(proxy, sheet_face_indices, barycentric)


def _stratified_barycentric(count: int) -> np.ndarray:
    index = np.arange(count, dtype=float) + 0.5
    first = np.mod(index * 0.7548776662466927, 1.0)
    second = np.mod(index * 0.5698402909980532, 1.0)
    root = np.sqrt(first)
    return np.column_stack((1.0 - root, root * (1.0 - second), root * second))


def _keys_tied(first: np.ndarray, second: np.ndarray) -> bool:
    scale = max(float(np.max(np.abs(first))), float(np.max(np.abs(second))), 1.0)
    return bool(
        np.allclose(
            first,
            second,
            rtol=4096.0 * np.finfo(float).eps,
            atol=4096.0 * np.finfo(float).eps * scale,
        )
    )


def _rigid_invariant_cell_order(
    proxy: BulkProxy, cell_mass: np.ndarray
) -> np.ndarray:
    """Order physical carrier cells without using face or cell row IDs.

    A generic surface supplies unique rigid-invariant landmarks.  Exact or
    numerical symmetry is deliberately rejected instead of resolved by an
    index-dependent tie break.
    """

    physical = np.flatnonzero(cell_mass > 0.0)
    if len(physical) < 4:
        raise ValueError("fixed bulk charge requires at least four physical cells")
    carrier = proxy.carrier
    sheet_triangles = proxy.sheeted_surface.vertices[
        proxy.sheeted_surface.faces[carrier.sheet_face_indices]
    ]
    cell_points = np.einsum(
        "cij,cjk->cik", carrier.sheet_barycentric, sheet_triangles
    )
    centroids = cell_points.mean(axis=1)
    total_mass = fsum(float(cell_mass[index]) for index in physical)
    center = np.asarray(
        [
            fsum(
                float(cell_mass[index] * centroids[index, axis])
                for index in physical
            )
            / total_mass
            for axis in range(3)
        ]
    )
    centered = centroids - center
    radius2 = np.einsum("ij,ij->i", centered, centered)
    edges = np.stack(
        (
            cell_points[:, 1] - cell_points[:, 0],
            cell_points[:, 2] - cell_points[:, 1],
            cell_points[:, 0] - cell_points[:, 2],
        ),
        axis=1,
    )
    edge2 = np.sort(np.einsum("cij,cij->ci", edges, edges), axis=1)
    length_scale2 = max(float(np.max(radius2[physical])), float(np.max(edge2[physical])), 1.0)
    local = np.column_stack(
        (
            radius2 / length_scale2,
            cell_mass / total_mass,
            edge2 / length_scale2,
        )
    )

    landmarks: list[int] = []
    available = set(int(value) for value in physical)
    for _ in range(4):
        candidates = np.asarray(sorted(available), dtype=np.int64)
        if landmarks:
            landmark_distances = np.column_stack(
                [
                    np.einsum(
                        "ij,ij->i",
                        centroids[candidates] - centroids[landmark],
                        centroids[candidates] - centroids[landmark],
                    )
                    / length_scale2
                    for landmark in landmarks
                ]
            )
            keys = np.column_stack((landmark_distances, local[candidates]))
        else:
            keys = local[candidates]
        order = sorted(
            range(len(candidates)),
            key=lambda position: tuple(float(value) for value in keys[position]),
            reverse=True,
        )
        if len(order) > 1 and _keys_tied(keys[order[0]], keys[order[1]]):
            raise ValueError("rigid-invariant carrier landmark has an unresolved tie")
        selected = int(candidates[order[0]])
        landmarks.append(selected)
        available.remove(selected)

    distances = np.column_stack(
        [
            np.einsum(
                "ij,ij->i",
                centroids[physical] - centroids[landmark],
                centroids[physical] - centroids[landmark],
            )
            / length_scale2
            for landmark in landmarks
        ]
    )
    keys = np.column_stack((distances, local[physical]))
    positions = sorted(
        range(len(physical)),
        key=lambda position: tuple(float(value) for value in keys[position]),
    )
    for first, second in zip(positions, positions[1:]):
        if _keys_tied(keys[first], keys[second]):
            raise ValueError("rigid-invariant carrier cell order has an unresolved tie")
    return physical[np.asarray(positions, dtype=np.int64)]


def _fixed_bulk_charge_impl(
    proxy: BulkProxy,
    sphere_vertices: np.ndarray,
) -> BulkCharge:
    sphere = as_points(sphere_vertices, name="sphere_vertices").copy()
    if len(sphere) != len(proxy.vertices):
        raise ValueError("sphere and proxy vertex counts differ")
    sphere /= np.linalg.norm(sphere, axis=1)[:, None]
    carrier = proxy.carrier
    cell_mass = _carrier_cell_raw_mass(proxy)
    if not np.any(cell_mass > 0.0):
        raise ValueError("bulk proxy carries no physical raw-area mass")
    proxy_triangles = sphere[proxy.faces[carrier.proxy_face_indices]]
    cell_chords = np.einsum(
        "cij,cjk->cik", carrier.proxy_barycentric, proxy_triangles
    )
    cell_sphere = cell_chords / np.linalg.norm(cell_chords, axis=2)[:, :, None]
    cell_faces = np.arange(3 * len(cell_sphere), dtype=np.int64).reshape(-1, 3)
    cell_spherical_area = _signed_spherical_areas(
        cell_sphere.reshape(-1, 3), cell_faces
    )
    if np.any(cell_spherical_area <= 0.0):
        raise RuntimeError("spherical carrier contains a collapsed or reversed cell")

    ordered_cells = _rigid_invariant_cell_order(proxy, cell_mass)
    ordered_mass = cell_mass[ordered_cells]
    probabilities = ordered_mass / fsum(float(value) for value in ordered_mass)
    cumulative = np.cumsum(probabilities)
    quantiles = (np.arange(BULK_CHARGE_SIZE, dtype=float) + 0.5) / BULK_CHARGE_SIZE
    selected_local = np.searchsorted(cumulative, quantiles, side="left")
    selected_cells = ordered_cells[selected_local]
    cell_barycentric = _stratified_barycentric(BULK_CHARGE_SIZE)
    proxy_barycentric = np.einsum(
        "ni,nij->nj",
        cell_barycentric,
        carrier.proxy_barycentric[selected_cells],
    )
    selected_faces = carrier.proxy_face_indices[selected_cells]
    affine = np.einsum(
        "ni,nij->nj", proxy_barycentric, sphere[proxy.faces[selected_faces]]
    )
    points = affine / np.linalg.norm(affine, axis=1)[:, None]
    total_mass = fsum(float(value) for value in cell_mass)
    weights = np.full(BULK_CHARGE_SIZE, total_mass / BULK_CHARGE_SIZE)
    cell_feature = np.zeros(len(cell_mass), dtype=float)
    physical = cell_mass > 0.0
    cell_feature[physical] = np.log(cell_mass[physical]) - np.log(
        cell_spherical_area[physical]
    )
    features = cell_feature[selected_cells]
    features -= np.dot(weights, features) / weights.sum()
    return BulkCharge(
        points=points,
        weights=weights,
        features=features,
        cell_indices=selected_cells,
        proxy_face_indices=selected_faces,
        cell_barycentric=cell_barycentric,
        proxy_barycentric=proxy_barycentric,
    )


def fixed_bulk_charge(
    proxy: BulkProxy,
    sphere_vertices: np.ndarray,
) -> BulkCharge:
    """Return the one fixed-size physical-area charge used by the experiment."""

    validate_carrier(proxy)
    return _fixed_bulk_charge_impl(proxy, sphere_vertices)


def _oriented_vertex_link(faces: np.ndarray, anchor: int) -> np.ndarray:
    """Return the anchor link in face orientation, starting at its lowest ID."""

    outgoing: dict[int, int] = {}
    incoming: dict[int, int] = {}
    incident = 0
    for face in faces:
        positions = np.flatnonzero(face == anchor)
        if len(positions) == 0:
            continue
        if len(positions) != 1:
            raise ValueError("bulk anchor occurs repeatedly in a face")
        corner = int(positions[0])
        first = int(face[(corner + 1) % 3])
        second = int(face[(corner + 2) % 3])
        if first in outgoing or second in incoming:
            raise ValueError("bulk anchor link is not one oriented cycle")
        outgoing[first] = second
        incoming[second] = first
        incident += 1
    if incident < 3 or outgoing.keys() != incoming.keys():
        raise ValueError("bulk anchor link is not one oriented cycle")
    start = min(outgoing)
    ordered: list[int] = []
    current = start
    while current not in ordered:
        ordered.append(current)
        current = outgoing[current]
    if current != start or len(ordered) != incident:
        raise ValueError("bulk anchor link is disconnected")
    return np.asarray(ordered, dtype=np.int64)


def _single_mean_value_sphere(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_raw_area: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Map a genus-zero mesh by one positive mean-value Tutte disk solve."""

    vertex_mass = np.zeros(len(vertices), dtype=float)
    np.add.at(
        vertex_mass,
        faces.ravel(),
        np.repeat(face_raw_area / 3.0, 3),
    )
    if not np.any(vertex_mass > 0.0):
        raise ValueError("bulk proxy has no physical vertex mass")
    anchor = int(np.argmax(vertex_mass))
    link = _oriented_vertex_link(faces, anchor)
    link_points = vertices[link]
    edge_lengths = np.linalg.norm(
        link_points - np.roll(link_points, -1, axis=0), axis=1
    )
    if np.any(edge_lengths <= 0.0) or not np.all(np.isfinite(edge_lengths)):
        raise ValueError("bulk anchor link contains an invalid physical edge")
    total_length = float(edge_lengths.sum())
    angles = 2.0 * np.pi * np.concatenate(
        ([0.0], np.cumsum(edge_lengths[:-1]))
    ) / total_length
    boundary_values = np.column_stack((np.cos(angles), np.sin(angles)))

    disk_faces = faces[np.all(faces != anchor, axis=1)]
    if len(disk_faces) == 0:
        raise ValueError("removing the bulk anchor left an empty disk")
    laplacian = _mean_value_laplacian(vertices, disk_faces)
    fixed = np.concatenate(([anchor], link))
    fixed_values = np.vstack((np.zeros((1, 2)), boundary_values))
    planar = _solve_fixed(laplacian, fixed, fixed_values)
    sphere = _inverse_stereographic(planar)
    sphere[anchor] = np.array([0.0, 0.0, 1.0])
    return sphere, anchor


def uniformize_bulk(proxy: BulkProxy) -> BulkMap:
    """Uniformize one proxy with the experiment's sole mean-value path."""

    validate_carrier(proxy)
    vertices = proxy.vertices
    faces = proxy.faces
    oriented = orient_outward(vertices, faces)
    if not np.array_equal(oriented, faces):
        raise ValueError("bulk proxy faces must already have outward orientation")
    sphere, anchor_vertex = _single_mean_value_sphere(
        vertices,
        faces,
        proxy.face_raw_area,
    )
    signed = _signed_spherical_areas(sphere, faces)
    if np.median(signed) < 0.0:
        sphere = -sphere
        signed = -signed
    if np.any(signed <= 0.0):
        raise RuntimeError("single mean-value bulk uniformizer produced a flipped face")
    sphere_area = float(signed.sum())
    if abs(sphere_area - 4.0 * np.pi) > 2e-3 * 4.0 * np.pi:
        raise RuntimeError("single mean-value bulk uniformizer did not cover one sphere")
    precenter = sphere.copy()
    charge = _fixed_bulk_charge_impl(proxy, precenter)
    centering = mobius_center(
        charge.points,
        charge.weights,
        transport_points=precenter,
        tolerance=1e-10,
    )
    if not centering.converged or centering.transported_points is None:
        raise RuntimeError("fixed bulk charge did not conformally center")
    if centering.log_area_scale is None:
        raise RuntimeError("bulk centering omitted its area scale")
    centered_features = charge.features - centering.log_area_scale
    centered_features -= np.dot(charge.weights, centered_features) / charge.weights.sum()
    centered_charge = BulkCharge(
        points=centering.points,
        weights=charge.weights,
        features=centered_features,
        cell_indices=charge.cell_indices,
        proxy_face_indices=charge.proxy_face_indices,
        cell_barycentric=charge.cell_barycentric,
        proxy_barycentric=charge.proxy_barycentric,
    )
    return BulkMap(
        proxy=proxy,
        precenter_sphere_vertices=precenter,
        sphere_vertices=centering.transported_points,
        charge=centered_charge,
        centering=centering,
        anchor_vertex=anchor_vertex,
        sphere_area=sphere_area,
        minimum_spherical_face_area=float(signed.min()),
    )


def _relative_eigengap(eigenvalues: np.ndarray) -> float:
    return float(
        np.min(np.diff(eigenvalues))
        / max(float(eigenvalues[-1]), np.finfo(float).tiny)
    )


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.dot(values, weights) / weights.sum())


def _select_candidate(scores: np.ndarray) -> tuple[int, float, float]:
    values = np.asarray(scores, dtype=float)
    if values.shape != (4,) or not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("bulk candidate scores must be four finite nonnegative values")
    order = np.argsort(values, kind="stable")
    best = int(order[0])
    margin = float(values[order[1]] - values[order[0]])
    score_scale = max(
        float(abs(values[order[0]])),
        float(abs(values[order[1]])),
        np.finfo(float).tiny,
    )
    relative_margin = margin / score_scale
    if relative_margin <= _BULK_CANDIDATE_RELATIVE_MARGIN:
        raise ValueError(
            "fixed nearest-charge candidates are ambiguous at relative scale "
            f"({relative_margin:.6g} <= {_BULK_CANDIDATE_RELATIVE_MARGIN:.6g})"
        )
    return best, margin, relative_margin


def align_bulk(source: BulkMap, target: BulkMap) -> BulkAlignment:
    """Resolve the four proper inertia signs with one fixed nearest score."""

    first = source.charge
    second = target.charge
    if len(first.points) != BULK_CHARGE_SIZE or len(second.points) != BULK_CHARGE_SIZE:
        raise ValueError("bulk alignment requires the fixed charge size")
    source_weights = first.weights / first.weights.sum()
    target_weights = second.weights / second.weights.sum()
    feature_scale = float(np.std(np.concatenate((first.features, second.features))))
    if feature_scale < 1e-12:
        feature_scale = 1.0
    source_feature = 0.25 * first.features[:, None] / feature_scale
    target_feature = 0.25 * second.features[:, None] / feature_scale
    source_inertia = np.einsum(
        "i,ij,ik->jk", source_weights, first.points, first.points
    )
    target_inertia = np.einsum(
        "i,ij,ik->jk", target_weights, second.points, second.points
    )
    source_values, source_axes = np.linalg.eigh(source_inertia)
    target_values, target_axes = np.linalg.eigh(target_inertia)
    source_gap = _relative_eigengap(source_values)
    target_gap = _relative_eigengap(target_values)
    if min(source_gap, target_gap) <= _BULK_EIGENGAP_TOLERANCE:
        raise ValueError("fixed bulk charge does not have a simple inertia spectrum")

    source_canonical = first.points @ source_axes
    target_canonical = second.points @ target_axes
    target_tree = cKDTree(np.hstack((second.points, target_feature)))
    source_tree = cKDTree(np.hstack((source_canonical, source_feature)))
    rotations: list[np.ndarray] = []
    scores: list[float] = []
    for signs_tuple in product((-1.0, 1.0), repeat=3):
        signs = np.asarray(signs_tuple)
        rotation = target_axes @ np.diag(signs) @ source_axes.T
        if np.linalg.det(rotation) <= 0.0:
            continue
        aligned = first.points @ rotation.T
        forward = target_tree.query(np.hstack((aligned, source_feature)))[0] ** 2
        reverse_query = np.hstack((target_canonical * signs, target_feature))
        reverse = source_tree.query(reverse_query)[0] ** 2
        rotations.append(rotation)
        scores.append(
            _weighted_mean(forward, source_weights)
            + _weighted_mean(reverse, target_weights)
        )
    if len(rotations) != 4:
        raise RuntimeError("bulk E-Init did not produce four proper signs")
    score_array = np.asarray(scores)
    best, margin, relative_margin = _select_candidate(score_array)
    return BulkAlignment(
        rotation=rotations[best],
        selected_candidate_index=best,
        candidate_scores=score_array,
        source_eigenvalues=source_values,
        target_eigenvalues=target_values,
        source_eigengap=source_gap,
        target_eigengap=target_gap,
        candidate_margin=margin,
        relative_candidate_margin=relative_margin,
    )


def _sphere_points_from_location(
    mapping: BulkMap, location: CarrierLocation
) -> np.ndarray:
    tri = mapping.precenter_sphere_vertices[
        mapping.proxy.faces[location.face_indices]
    ]
    points = np.einsum("ni,nij->nj", location.barycentric, tri)
    points /= np.linalg.norm(points, axis=1)[:, None]
    centered, _ = apply_mobius_sequence(points, mapping.centering.transform_centers)
    return centered


def _raw_sphere_points(mapping: BulkMap) -> np.ndarray:
    return _sphere_points_from_location(
        mapping, _primary_raw_vertex_locations(mapping.proxy)
    )


def _raw_corner_sphere_points(mapping: BulkMap) -> np.ndarray:
    points = _sphere_points_from_location(
        mapping, raw_corner_proxy_locations(mapping.proxy)
    )
    return points.reshape(len(mapping.proxy.sheeted_surface.raw_faces), 3, 3)


def _stable_edge_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Oriented great-circle edge normals using cancellation-resistant chords."""

    tri = vertices[faces]
    starts = np.stack((tri[:, 0], tri[:, 1], tri[:, 2]), axis=1)
    ends = np.stack((tri[:, 1], tri[:, 2], tri[:, 0]), axis=1)
    chords = ends - starts
    normals = np.cross(starts, chords)
    lengths = np.linalg.norm(normals, axis=2)
    chord_lengths = np.linalg.norm(chords, axis=2)
    relative = lengths / np.maximum(chord_lengths, np.finfo(float).tiny)
    if np.any(relative <= 256.0 * np.finfo(float).eps):
        raise ValueError("bulk spherical proxy contains a degenerate edge")
    return normals / lengths[:, :, None]


def _stable_ray_barycentric(
    vertices: np.ndarray,
    faces: np.ndarray,
    queries: np.ndarray,
    face_indices: np.ndarray,
    *,
    tolerance: float,
) -> np.ndarray:
    """Ray barycentrics with scale-free conditioning for tiny valid faces."""

    tri = vertices[faces[face_indices]]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab = b - a
    ac = c - a
    bc = c - b
    chord_scale = np.maximum.reduce(
        (np.linalg.norm(ab, axis=1), np.linalg.norm(ac, axis=1), np.linalg.norm(bc, axis=1))
    )
    if np.any(chord_scale <= np.finfo(float).tiny):
        raise RuntimeError("bulk target face has zero chord scale")
    plane_normal = np.cross(ab, ac)
    normal_length = np.linalg.norm(plane_normal, axis=1)
    normalized_area = normal_length / (chord_scale * chord_scale)
    if np.any(normalized_area <= 512.0 * np.finfo(float).eps):
        raise RuntimeError("bulk target face is scale-free degenerate")
    unit_normal = plane_normal / normal_length[:, None]
    ray_cosine = np.einsum("ij,ij->i", unit_normal, queries)
    if np.any(np.abs(ray_cosine) <= 512.0 * np.finfo(float).eps):
        raise RuntimeError("bulk query ray is nearly parallel to its target face")
    plane_offset = np.einsum("ij,ij->i", unit_normal, a)
    intersections = queries * (plane_offset / ray_cosine)[:, None]

    first = ab / chord_scale[:, None]
    second = ac / chord_scale[:, None]
    point = (intersections - a) / chord_scale[:, None]
    d00 = np.einsum("ij,ij->i", first, first)
    d01 = np.einsum("ij,ij->i", first, second)
    d11 = np.einsum("ij,ij->i", second, second)
    d20 = np.einsum("ij,ij->i", point, first)
    d21 = np.einsum("ij,ij->i", point, second)
    determinant = d00 * d11 - d01 * d01
    trace = d00 + d11
    relative_determinant = determinant / np.maximum(trace * trace, np.finfo(float).tiny)
    if np.any(relative_determinant <= 512.0 * np.finfo(float).eps):
        raise RuntimeError("bulk target face has an ill-conditioned scale-free Gram matrix")
    discriminant = np.sqrt(np.maximum((d00 - d11) ** 2 + 4.0 * d01**2, 0.0))
    largest = 0.5 * (trace + discriminant)
    smallest = determinant / largest
    condition = largest / smallest
    if np.any(condition >= 1.0 / (512.0 * np.finfo(float).eps)):
        raise RuntimeError("bulk target face exceeds the scale-free condition limit")
    beta = (d11 * d20 - d01 * d21) / determinant
    gamma = (d00 * d21 - d01 * d20) / determinant
    barycentric = np.column_stack((1.0 - beta - gamma, beta, gamma))
    if np.any(barycentric < -32.0 * tolerance):
        raise RuntimeError("strict bulk face walk produced an exterior barycentric point")
    barycentric = np.maximum(barycentric, 0.0)
    barycentric /= barycentric.sum(axis=1, keepdims=True)
    return barycentric


def _strict_proxy_location(
    sphere_vertices: np.ndarray,
    faces: np.ndarray,
    queries: np.ndarray,
    *,
    tolerance: float = _CARRIER_TOLERANCE,
) -> tuple[np.ndarray, np.ndarray]:
    """Locate spherical queries by one adjacency walk, with no global fallback."""

    adjacency = _face_adjacency(faces)
    edge_normals = _stable_edge_normals(sphere_vertices, faces)
    centers = sphere_vertices[faces].sum(axis=1)
    center_norms = np.linalg.norm(centers, axis=1)
    if np.any(center_norms <= 1e-15):
        raise ValueError("bulk spherical proxy contains a non-minor face")
    centers /= center_norms[:, None]
    seeds = cKDTree(centers).query(queries)[1].astype(np.int64)
    located = np.empty(len(queries), dtype=np.int64)
    for query_index, point in enumerate(queries):
        face_index = int(seeds[query_index])
        visited: set[int] = set()
        for _ in range(len(faces)):
            signed = edge_normals[face_index] @ point
            edge_index = int(np.argmin(signed))
            if signed[edge_index] >= -tolerance:
                located[query_index] = face_index
                break
            if face_index in visited:
                raise RuntimeError("strict bulk face walk entered a cycle")
            visited.add(face_index)
            face_index = int(adjacency[face_index, edge_index])
        else:
            raise RuntimeError("strict bulk face walk did not locate a query")
    barycentric = _stable_ray_barycentric(
        sphere_vertices,
        faces,
        queries,
        located,
        tolerance=tolerance,
    )
    return located, barycentric


def _require_physical_sheet_faces(
    proxy: BulkProxy, sheet_face_indices: np.ndarray
) -> None:
    if np.any(
        proxy.sheeted_surface.sheet_face_raw_area[
            np.asarray(sheet_face_indices, dtype=np.int64)
        ]
        <= 0.0
    ):
        raise RuntimeError("bulk transfer landed in a zero-mass closure face")


def _transfer_bulk_points(target_map: BulkMap, centered_queries: np.ndarray) -> BulkTransfer:
    precenter_queries, _ = apply_mobius_sequence(
        centered_queries,
        target_map.centering.transform_centers,
        inverse=True,
    )
    proxy_face_indices, proxy_barycentric = _strict_proxy_location(
        target_map.precenter_sphere_vertices,
        target_map.proxy.faces,
        precenter_queries,
    )
    sheet_location = map_proxy_points_to_sheet(
        target_map.proxy,
        proxy_face_indices,
        proxy_barycentric,
    )
    _require_physical_sheet_faces(target_map.proxy, sheet_location.face_indices)
    surface = target_map.proxy.sheeted_surface
    target_triangles = surface.vertices[surface.faces[sheet_location.face_indices]]
    target_points = np.einsum(
        "ni,nij->nj", sheet_location.barycentric, target_triangles
    )
    return BulkTransfer(
        target_sheet_face_indices=sheet_location.face_indices,
        target_sheet_barycentric=sheet_location.barycentric,
        target_surface_points=target_points,
    )


def register_continuous_bulk(
    source: SheetedSurface, target: SheetedSurface
) -> BulkRegistration:
    """Run the sole experimental bulk path and lift it back to raw vertices."""

    source_map = uniformize_bulk(identity_bulk_proxy(source))
    target_map = uniformize_bulk(identity_bulk_proxy(target))
    alignment = align_bulk(source_map, target_map)
    source_raw_sphere = _raw_sphere_points(source_map)
    target_raw_sphere = _raw_sphere_points(target_map)
    source_raw_corner_sphere = _raw_corner_sphere_points(source_map)
    target_raw_corner_sphere = _raw_corner_sphere_points(target_map)

    centered_queries = source_raw_sphere @ alignment.rotation.T
    primary_vertex_transfer = _transfer_bulk_points(target_map, centered_queries)
    raw_corner_transfer = _transfer_bulk_points(
        target_map,
        source_raw_corner_sphere.reshape(-1, 3) @ alignment.rotation.T,
    )
    return BulkRegistration(
        source_map=source_map,
        target_map=target_map,
        alignment=alignment,
        source_raw_sphere=source_raw_sphere,
        target_raw_sphere=target_raw_sphere,
        source_raw_corner_sphere=source_raw_corner_sphere,
        target_raw_corner_sphere=target_raw_corner_sphere,
        primary_vertex_transfer=primary_vertex_transfer,
        raw_corner_transfer=raw_corner_transfer,
    )
