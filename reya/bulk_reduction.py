"""One certified topology-reducing construction for the bulk pipeline.

The reducer removes one deterministic independent set of vertex stars.  Every
removed star is related to its balanced link triangulation by an exact rational
planar overlay, so the result carries a piecewise-linear bijection back to the
complete repaired surface.  There are deliberately no strategy switches and
no identity fallback in this module.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import sqrt

import numpy as np

from ._validation import orient_outward, triangle_areas, validate_closed_genus_zero
from .bulk import (
    BulkProxy,
    CarrierCells,
    SheetedSurface,
    _cell_orientation,
    validate_carrier,
)


_SIGNATURE_SCALE = 1 << 40
_GEOMETRIC_TOLERANCE = 1024.0 * np.finfo(float).eps
_Point = tuple[Fraction, Fraction]


@dataclass(frozen=True)
class _StarProposal:
    center: int
    signature: tuple[object, ...]
    link: tuple[int, ...]
    removed_faces: tuple[int, ...]
    triangles: tuple[tuple[int, int, int], ...]
    diagonals: frozenset[tuple[int, int]]


def _edge(first: int, second: int) -> tuple[int, int]:
    return (first, second) if first < second else (second, first)


def _face_key(face: tuple[int, int, int] | np.ndarray) -> tuple[int, int, int]:
    return tuple(sorted(int(value) for value in face))  # type: ignore[return-value]


def _oriented_links(
    faces: np.ndarray, vertex_count: int
) -> tuple[list[tuple[int, ...]], list[dict[int, int]]]:
    outgoing: list[dict[int, tuple[int, int]]] = [dict() for _ in range(vertex_count)]
    for face_index, face in enumerate(faces):
        for corner, value in enumerate(face):
            center = int(value)
            first = int(face[(corner + 1) % 3])
            second = int(face[(corner + 2) % 3])
            if first in outgoing[center]:
                raise ValueError("reducer requires one simple oriented vertex link")
            outgoing[center][first] = (second, face_index)

    links: list[tuple[int, ...]] = []
    face_after: list[dict[int, int]] = []
    for center, transitions in enumerate(outgoing):
        if len(transitions) < 3:
            raise ValueError(f"reducer vertex {center} has a short link")
        incoming = [value[0] for value in transitions.values()]
        if len(set(incoming)) != len(transitions) or set(incoming) != set(transitions):
            raise ValueError("reducer requires one simple oriented vertex link")
        # This seed is deliberately disposable: _canonical_link replaces it by
        # the unique rigid-invariant cyclic rotation before any decision uses
        # the link.  It therefore cannot leak a vertex ID into the reduction.
        start = next(iter(transitions))
        current = start
        ordered: list[int] = []
        incident: dict[int, int] = {}
        while current not in ordered:
            ordered.append(current)
            following, face_index = transitions[current]
            incident[current] = face_index
            current = following
        if current != start or len(ordered) != len(transitions):
            raise ValueError("reducer requires one connected oriented vertex link")
        links.append(tuple(ordered))
        face_after.append(incident)
    return links, face_after


def _vertex_signatures(
    surface: SheetedSurface, links: list[tuple[int, ...]]
) -> list[tuple[object, ...]]:
    total_mass = float(np.sum(surface.sheet_face_raw_area))
    if not np.isfinite(total_mass) or total_mass <= 0.0:
        raise ValueError("reducer requires positive physical raw-area mass")
    vertex_mass = np.zeros(len(surface.vertices), dtype=float)
    np.add.at(
        vertex_mass,
        surface.faces.ravel(),
        np.repeat(surface.sheet_face_raw_area / 3.0, 3),
    )
    length_scale = sqrt(total_mass)
    signatures: list[tuple[object, ...]] = []
    for vertex, link in enumerate(links):
        lengths = sorted(
            int(
                round(
                    float(np.linalg.norm(surface.vertices[neighbor] - surface.vertices[vertex]))
                    / length_scale
                    * _SIGNATURE_SCALE
                )
            )
            for neighbor in link
        )
        mass = int(round(vertex_mass[vertex] / total_mass * _SIGNATURE_SCALE))
        signatures.append((mass, len(link), tuple(lengths)))
    return signatures


def _balanced_triangulation(link: tuple[int, ...]) -> tuple[tuple[int, int, int], ...]:
    output: list[tuple[int, int, int]] = []

    def visit(polygon: tuple[int, ...]) -> None:
        if len(polygon) < 3:
            return
        if len(polygon) == 3:
            output.append((polygon[0], polygon[1], polygon[2]))
            return
        middle = len(polygon) // 2
        output.append((polygon[0], polygon[middle], polygon[-1]))
        visit(polygon[: middle + 1])
        visit(polygon[middle:])

    visit(link)
    if len(output) != len(link) - 2:
        raise RuntimeError("balanced star triangulation has the wrong face count")
    return tuple(output)


def _canonical_link(
    link: tuple[int, ...], signatures: list[tuple[object, ...]]
) -> tuple[int, ...] | None:
    """Choose the unique oriented cyclic rotation by invariant descriptors."""

    rotations = [link[index:] + link[:index] for index in range(len(link))]
    cyclic_signatures = [
        tuple(signatures[vertex] for vertex in rotation) for rotation in rotations
    ]
    least = min(cyclic_signatures)
    choices = [
        index for index, signature in enumerate(cyclic_signatures) if signature == least
    ]
    if len(choices) != 1:
        return None
    return rotations[choices[0]]


def _proposals(
    surface: SheetedSurface,
    links: list[tuple[int, ...]],
    face_after: list[dict[int, int]],
    signatures: list[tuple[object, ...]],
) -> dict[int, _StarProposal]:
    result: dict[int, _StarProposal] = {}
    for center, unrotated in enumerate(links):
        link = _canonical_link(unrotated, signatures)
        if link is None:
            continue
        triangles = _balanced_triangulation(link)
        boundary = {
            _edge(link[index], link[(index + 1) % len(link)])
            for index in range(len(link))
        }
        proposed_edges = {
            _edge(first, second)
            for triangle in triangles
            for first, second in (
                (triangle[0], triangle[1]),
                (triangle[1], triangle[2]),
                (triangle[2], triangle[0]),
            )
        }
        diagonals = frozenset(proposed_edges - boundary)
        removed_faces = tuple(face_after[center][vertex] for vertex in link)
        if len(set(removed_faces)) != len(link):
            raise RuntimeError("vertex star does not have one face per link edge")
        result[center] = _StarProposal(
            center=center,
            signature=signatures[center],
            link=link,
            removed_faces=removed_faces,
            triangles=triangles,
            diagonals=diagonals,
        )
    return result


def _admissible_proposals(
    surface: SheetedSurface, proposals: dict[int, _StarProposal]
) -> dict[int, _StarProposal]:
    """Keep exactly the stars whose fixed replacement is locally valid.

    This is part of the single construction, not a retry after batch
    selection.  Because the selector subsequently requires disjoint closed
    stars, every replacement simplex is supported on vertices disjoint from
    every other selected replacement.  These local predicates are therefore
    stable under the complete selected batch.
    """

    existing_edges = {
        _edge(int(first), int(second))
        for face in surface.faces
        for first, second in (
            (face[0], face[1]),
            (face[1], face[2]),
            (face[2], face[0]),
        )
    }
    existing_faces = {_face_key(face) for face in surface.faces}
    admitted: dict[int, _StarProposal] = {}
    for center, proposal in proposals.items():
        if not proposal.diagonals.isdisjoint(existing_edges):
            continue
        replacement_faces = tuple(_face_key(face) for face in proposal.triangles)
        if (
            len(set(replacement_faces)) != len(replacement_faces)
            or not set(replacement_faces).isdisjoint(existing_faces)
        ):
            continue
        geometrically_valid = True
        for triangle in proposal.triangles:
            points = surface.vertices[np.asarray(triangle, dtype=np.int64)]
            edges = (
                points[1] - points[0],
                points[2] - points[1],
                points[0] - points[2],
            )
            scale2 = max(float(np.dot(value, value)) for value in edges)
            doubled_area = float(np.linalg.norm(np.cross(edges[0], -edges[2])))
            if scale2 <= 0.0 or doubled_area <= _GEOMETRIC_TOLERANCE * scale2:
                geometrically_valid = False
                break
        if geometrically_valid:
            admitted[center] = proposal
    return admitted


def _independent_set(
    proposals: dict[int, _StarProposal], links: list[tuple[int, ...]]
) -> tuple[_StarProposal, ...]:
    conflicts: dict[int, set[int]] = {center: set() for center in proposals}
    closed_star_owners: dict[int, list[int]] = defaultdict(list)
    for center, proposal in proposals.items():
        for vertex in (center, *proposal.link):
            closed_star_owners[vertex].append(center)
    for owners in closed_star_owners.values():
        for first in owners:
            conflicts[first].update(second for second in owners if second != first)

    groups: dict[tuple[object, ...], list[int]] = defaultdict(list)
    for center, proposal in proposals.items():
        groups[proposal.signature].append(center)
    selected: set[int] = set()
    ordered: list[_StarProposal] = []
    for signature in sorted(groups):
        available = [
            center
            for center in groups[signature]
            if conflicts[center].isdisjoint(selected)
        ]
        current = set(available)
        unambiguous = [
            center
            for center in available
            if conflicts[center].isdisjoint(current - {center})
        ]
        for center in unambiguous:
            selected.add(center)
            ordered.append(proposals[center])
    if not ordered:
        raise ValueError("one-round bulk reduction has no unambiguous removable star")
    return tuple(ordered)


def _validate_selected(
    surface: SheetedSurface, selected: tuple[_StarProposal, ...]
) -> None:
    """Validate the selected batch globally; never select around a bad result."""

    if len(surface.vertices) - len(selected) < 4:
        raise ValueError("one-round bulk reduction would leave fewer than four vertices")
    removed_faces = [
        face_index for proposal in selected for face_index in proposal.removed_faces
    ]
    if len(set(removed_faces)) != len(removed_faces):
        raise ValueError("selected closed vertex stars are not face-disjoint")
    removed = set(removed_faces)
    existing_edges = {
        _edge(int(first), int(second))
        for face in surface.faces
        for first, second in (
            (face[0], face[1]),
            (face[1], face[2]),
            (face[2], face[0]),
        )
    }
    proposed_diagonals = [
        diagonal for proposal in selected for diagonal in proposal.diagonals
    ]
    if any(diagonal in existing_edges for diagonal in proposed_diagonals):
        raise ValueError("selected replacement contains a pre-existing diagonal")
    if len(set(proposed_diagonals)) != len(proposed_diagonals):
        raise ValueError("selected replacements duplicate a proposed diagonal")

    retained_faces = {
        _face_key(face)
        for face_index, face in enumerate(surface.faces)
        if face_index not in removed
    }
    proposed_faces: set[tuple[int, int, int]] = set()
    for proposal in selected:
        for triangle in proposal.triangles:
            key = _face_key(triangle)
            if key in retained_faces or key in proposed_faces:
                raise ValueError("selected replacements contain a duplicate face")
            proposed_faces.add(key)
            points = surface.vertices[np.asarray(triangle, dtype=np.int64)]
            edges = (
                points[1] - points[0],
                points[2] - points[1],
                points[0] - points[2],
            )
            scale2 = max(float(np.dot(value, value)) for value in edges)
            doubled_area = float(np.linalg.norm(np.cross(edges[0], -edges[2])))
            if scale2 <= 0.0 or doubled_area <= _GEOMETRIC_TOLERANCE * scale2:
                raise ValueError("selected replacement contains a degenerate triangle")


def _cross(first: _Point, second: _Point, third: _Point) -> Fraction:
    return (second[0] - first[0]) * (third[1] - first[1]) - (
        second[1] - first[1]
    ) * (third[0] - first[0])


def _clean_polygon(points: list[_Point]) -> list[_Point]:
    output: list[_Point] = []
    for point in points:
        if not output or point != output[-1]:
            output.append(point)
    if len(output) > 1 and output[0] == output[-1]:
        output.pop()
    changed = True
    while changed and len(output) >= 3:
        changed = False
        cleaned: list[_Point] = []
        for index, point in enumerate(output):
            if _cross(output[index - 1], point, output[(index + 1) % len(output)]) == 0:
                changed = True
            else:
                cleaned.append(point)
        output = cleaned
    return output


def _line_intersection(
    start: _Point, end: _Point, clip_start: _Point, clip_end: _Point
) -> _Point:
    clip_direction = (
        clip_end[0] - clip_start[0],
        clip_end[1] - clip_start[1],
    )
    segment_direction = (end[0] - start[0], end[1] - start[1])
    denominator = (
        clip_direction[0] * segment_direction[1]
        - clip_direction[1] * segment_direction[0]
    )
    if denominator == 0:
        raise RuntimeError("exact star overlay encountered an unresolved parallel crossing")
    numerator = clip_direction[0] * (clip_start[1] - start[1]) - clip_direction[
        1
    ] * (clip_start[0] - start[0])
    parameter = numerator / denominator
    return (
        start[0] + parameter * segment_direction[0],
        start[1] + parameter * segment_direction[1],
    )


def _triangle_intersection(subject: tuple[_Point, ...], clip: tuple[_Point, ...]) -> list[_Point]:
    polygon = list(subject)
    for index, clip_start in enumerate(clip):
        clip_end = clip[(index + 1) % 3]
        if not polygon:
            break
        result: list[_Point] = []
        start = polygon[-1]
        start_inside = _cross(clip_start, clip_end, start) >= 0
        for end in polygon:
            end_inside = _cross(clip_start, clip_end, end) >= 0
            if end_inside != start_inside:
                result.append(_line_intersection(start, end, clip_start, clip_end))
            if end_inside:
                result.append(end)
            start = end
            start_inside = end_inside
        polygon = _clean_polygon(result)
    polygon = _clean_polygon(polygon)
    if len(polygon) >= 3:
        area2 = sum(
            point[0] * polygon[(index + 1) % len(polygon)][1]
            - point[1] * polygon[(index + 1) % len(polygon)][0]
            for index, point in enumerate(polygon)
        )
        if area2 < 0:
            polygon.reverse()
        elif area2 == 0:
            return []
    return polygon


def _barycentric(point: _Point, triangle: tuple[_Point, ...]) -> tuple[Fraction, ...]:
    denominator = _cross(triangle[0], triangle[1], triangle[2])
    if denominator <= 0:
        raise RuntimeError("exact star overlay has a nonpositive reference triangle")
    values = (
        _cross(point, triangle[1], triangle[2]) / denominator,
        _cross(point, triangle[2], triangle[0]) / denominator,
        _cross(point, triangle[0], triangle[1]) / denominator,
    )
    if any(value < 0 for value in values) or sum(values) != 1:
        raise RuntimeError("exact star overlay produced exterior barycentric coordinates")
    return values


def _canonical_star(link_size: int) -> tuple[tuple[_Point, ...], _Point]:
    polygon = tuple((Fraction(index), Fraction(index * index)) for index in range(link_size))
    center = (
        sum((point[0] for point in polygon), Fraction()) / link_size,
        sum((point[1] for point in polygon), Fraction()) / link_size,
    )
    return polygon, center


def _assemble_proxy(
    surface: SheetedSurface, selected: tuple[_StarProposal, ...]
) -> BulkProxy:
    selected_ids = {proposal.center for proposal in selected}
    removed_faces = {
        face_index for proposal in selected for face_index in proposal.removed_faces
    }
    keep = np.asarray(
        [vertex for vertex in range(len(surface.vertices)) if vertex not in selected_ids],
        dtype=np.int64,
    )
    if len(keep) < 4:
        raise ValueError("one-round bulk reduction would leave fewer than four vertices")
    old_to_new = np.full(len(surface.vertices), -1, dtype=np.int64)
    old_to_new[keep] = np.arange(len(keep), dtype=np.int64)

    output_faces: list[tuple[int, int, int]] = []
    untouched_proxy_face: dict[int, int] = {}
    for face_index, face in enumerate(surface.faces):
        if face_index in removed_faces:
            continue
        untouched_proxy_face[face_index] = len(output_faces)
        output_faces.append(tuple(int(old_to_new[int(value)]) for value in face))
    star_proxy_faces: dict[tuple[int, int], int] = {}
    for proposal in selected:
        for triangle_index, triangle in enumerate(proposal.triangles):
            star_proxy_faces[(proposal.center, triangle_index)] = len(output_faces)
            output_faces.append(tuple(int(old_to_new[value]) for value in triangle))

    proxy_vertices = surface.vertices[keep].copy()
    proxy_faces = np.asarray(output_faces, dtype=np.int64)
    if np.any(triangle_areas(proxy_vertices, proxy_faces) <= 0.0):
        raise ValueError("one-round bulk reduction produced a degenerate proxy face")
    validate_closed_genus_zero(proxy_vertices, proxy_faces)
    if not np.array_equal(orient_outward(proxy_vertices, proxy_faces), proxy_faces):
        raise ValueError("one-round bulk reduction reversed the proxy orientation")

    cell_vertices: list[tuple[int, int, int]] = []
    sheet_faces: list[int] = []
    proxy_face_indices: list[int] = []
    sheet_barycentric: list[np.ndarray] = []
    proxy_barycentric: list[np.ndarray] = []
    next_carrier_vertex = len(surface.vertices)

    for sheet_face_index, face in enumerate(surface.faces):
        if sheet_face_index in removed_faces:
            continue
        cell_vertices.append(tuple(int(value) for value in face))
        sheet_faces.append(sheet_face_index)
        proxy_face_indices.append(untouched_proxy_face[sheet_face_index])
        sheet_barycentric.append(np.eye(3))
        proxy_barycentric.append(np.eye(3))

    for proposal in selected:
        polygon, center_point = _canonical_star(len(proposal.link))
        point_ids: dict[_Point, int] = {center_point: proposal.center}
        point_ids.update({point: vertex for point, vertex in zip(polygon, proposal.link, strict=True)})
        old_triangles: list[tuple[tuple[_Point, ...], int, tuple[int, int, int]]] = []
        for index, first in enumerate(proposal.link):
            second = proposal.link[(index + 1) % len(proposal.link)]
            face_index = proposal.removed_faces[index]
            old_triangles.append(
                ((center_point, polygon[index], polygon[(index + 1) % len(polygon)]), face_index, (proposal.center, first, second))
            )
        position = {vertex: index for index, vertex in enumerate(proposal.link)}
        new_triangles: list[tuple[tuple[_Point, ...], int, tuple[int, int, int]]] = []
        for triangle_index, triangle in enumerate(proposal.triangles):
            reference = tuple(polygon[position[vertex]] for vertex in triangle)
            if _cross(reference[0], reference[1], reference[2]) <= 0:
                raise RuntimeError("balanced star triangulation reversed its reference face")
            new_triangles.append(
                (reference, star_proxy_faces[(proposal.center, triangle_index)], triangle)
            )

        for old_reference, sheet_face_index, old_vertices in old_triangles:
            for new_reference, proxy_face_index, new_vertices in new_triangles:
                intersection = _triangle_intersection(old_reference, new_reference)
                if len(intersection) < 3:
                    continue
                for index in range(1, len(intersection) - 1):
                    points = (intersection[0], intersection[index], intersection[index + 1])
                    if _cross(points[0], points[1], points[2]) <= 0:
                        raise RuntimeError("exact star overlay emitted a collapsed cell")
                    ids: list[int] = []
                    for point in points:
                        if point not in point_ids:
                            point_ids[point] = next_carrier_vertex
                            next_carrier_vertex += 1
                        ids.append(point_ids[point])
                    old_weights = [_barycentric(point, old_reference) for point in points]
                    new_weights = [_barycentric(point, new_reference) for point in points]
                    old_weight_by_vertex = [
                        {vertex: weights[corner] for corner, vertex in enumerate(old_vertices)}
                        for weights in old_weights
                    ]
                    stored_sheet_face = surface.faces[sheet_face_index]
                    sheet_matrix = np.asarray(
                        [
                            [float(weights[int(vertex)]) for vertex in stored_sheet_face]
                            for weights in old_weight_by_vertex
                        ]
                    )
                    proxy_matrix = np.asarray(
                        [[float(value) for value in weights] for weights in new_weights]
                    )
                    cell_vertices.append(tuple(ids))
                    sheet_faces.append(sheet_face_index)
                    proxy_face_indices.append(proxy_face_index)
                    sheet_barycentric.append(sheet_matrix)
                    proxy_barycentric.append(proxy_matrix)

    carrier = CarrierCells(
        carrier_vertex_count=next_carrier_vertex,
        cell_vertex_indices=np.asarray(cell_vertices, dtype=np.int64),
        sheet_face_indices=np.asarray(sheet_faces, dtype=np.int64),
        proxy_face_indices=np.asarray(proxy_face_indices, dtype=np.int64),
        sheet_barycentric=np.asarray(sheet_barycentric, dtype=float),
        proxy_barycentric=np.asarray(proxy_barycentric, dtype=float),
    )
    cell_mass = (
        surface.sheet_face_raw_area[carrier.sheet_face_indices]
        * _cell_orientation(carrier.sheet_barycentric)
    )
    face_raw_area = np.zeros(len(proxy_faces), dtype=float)
    np.add.at(face_raw_area, carrier.proxy_face_indices, cell_mass)
    proxy = BulkProxy(
        sheeted_surface=surface,
        vertices=proxy_vertices,
        faces=proxy_faces,
        carrier=carrier,
        face_raw_area=face_raw_area,
        construction="independent-balanced-star-overlay-v1",
    )
    certificate = validate_carrier(proxy)
    removed_count = len(selected)
    if (
        len(proxy.vertices) != len(surface.vertices) - removed_count
        or len(proxy.faces) != len(surface.faces) - 2 * removed_count
        or certificate.proxy_faces != len(proxy.faces)
    ):
        raise RuntimeError("one-round bulk reduction violated its count certificate")
    return proxy


def reduce_bulk_one_round(surface: SheetedSurface) -> BulkProxy:
    """Reduce one independent star set and return its certified exact carrier.

    The construction is intentionally total only on inputs with an unambiguous,
    admissible reduction.  A tie, invalid replacement, or empty selected set is
    rejected rather than routed through another simplifier or the identity map.
    """

    validate_closed_genus_zero(surface.vertices, surface.faces)
    if not np.array_equal(orient_outward(surface.vertices, surface.faces), surface.faces):
        raise ValueError("one-round bulk reduction requires outward-oriented faces")
    links, face_after = _oriented_links(surface.faces, len(surface.vertices))
    signatures = _vertex_signatures(surface, links)
    proposals = _proposals(surface, links, face_after, signatures)
    admitted = _admissible_proposals(surface, proposals)
    selected = _independent_set(admitted, links)
    _validate_selected(surface, selected)
    return _assemble_proxy(surface, selected)
