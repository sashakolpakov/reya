"""Deterministic, prefix-preserving topology repairs for benchmark adapters."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from ._validation import (
    as_faces,
    as_points,
    orient_outward,
    triangle_areas,
    validate_closed_genus_zero,
)
from .completion import cap_boundary_loops


@dataclass(frozen=True)
class VertexLinkSplit:
    original_vertex: int
    repaired_vertex: int
    incident_faces: tuple[int, ...]
    link_neighbors: tuple[int, ...]


@dataclass(frozen=True)
class VertexLinkNormalization:
    vertices: np.ndarray
    faces: np.ndarray
    original_vertex_count: int
    splits: tuple[VertexLinkSplit, ...]
    repaired_to_original: np.ndarray


@dataclass(frozen=True)
class GeneratorCycle:
    generator_edge: tuple[int, int]
    vertices: tuple[int, ...]
    length: float


@dataclass(frozen=True)
class HandleCompression:
    vertices: np.ndarray
    faces: np.ndarray
    original_vertex_count: int
    generator_candidates: tuple[GeneratorCycle, ...]
    selected_cycle: GeneratorCycle
    duplicated_cycle_vertices: tuple[int, ...]
    cut_boundary_edges: int
    cut_boundary_loops: int
    cut_boundary_length_fraction: float
    added_vertices: int
    added_faces: int
    repaired_to_original: np.ndarray


def _closed_edge_inventory(
    faces: np.ndarray, n_vertices: int
) -> tuple[dict[tuple[int, int], tuple[int, int]], list[list[int]]]:
    edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    adjacency: list[set[int]] = [set() for _ in range(n_vertices)]
    used = np.zeros(n_vertices, dtype=bool)
    for face_index, face in enumerate(faces):
        a, b, c = (int(value) for value in face)
        used[[a, b, c]] = True
        for u, v in ((a, b), (b, c), (c, a)):
            edge = (min(u, v), max(u, v))
            edge_faces[edge].append(face_index)
            adjacency[u].add(v)
            adjacency[v].add(u)
    irregular = [edge for edge, incidences in edge_faces.items() if len(incidences) != 2]
    if irregular:
        boundary = sum(len(edge_faces[edge]) == 1 for edge in irregular)
        nonmanifold = sum(len(edge_faces[edge]) > 2 for edge in irregular)
        raise ValueError(
            "topology repair requires a closed edge-manifold input "
            f"(boundary edges={boundary}, non-manifold edges={nonmanifold})"
        )
    if not np.all(used):
        raise ValueError("topology repair refuses unused input vertices")
    seen = {0}
    queue = deque([0])
    while queue:
        vertex = queue.popleft()
        for neighbor in adjacency[vertex]:
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)
    if len(seen) != n_vertices:
        raise ValueError("topology repair requires one connected component")
    return (
        {edge: (incidences[0], incidences[1]) for edge, incidences in edge_faces.items()},
        [sorted(neighbors) for neighbors in adjacency],
    )


def _incident_face_lists(faces: np.ndarray, n_vertices: int) -> list[list[int]]:
    incident: list[list[int]] = [[] for _ in range(n_vertices)]
    for face_index, face in enumerate(faces):
        for vertex in face:
            incident[int(vertex)].append(face_index)
    return incident


def _link_components(
    faces: np.ndarray, vertex: int, incident_faces: list[int]
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    link_adjacency: dict[int, set[int]] = defaultdict(set)
    link_edges: set[tuple[int, int]] = set()
    face_others: dict[int, tuple[int, int]] = {}
    for face_index in incident_faces:
        others = tuple(int(value) for value in faces[face_index] if int(value) != vertex)
        if len(others) != 2:
            raise ValueError(f"vertex {vertex} has an invalid incident triangle")
        edge = (min(others), max(others))
        if edge in link_edges:
            raise ValueError(f"vertex {vertex} has a repeated edge in its link")
        link_edges.add(edge)
        face_others[face_index] = others
        link_adjacency[others[0]].add(others[1])
        link_adjacency[others[1]].add(others[0])
    if any(len(neighbors) != 2 for neighbors in link_adjacency.values()):
        raise ValueError(f"vertex {vertex} link is not a disjoint union of cycles")

    unseen = set(link_adjacency)
    components: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    while unseen:
        start = min(unseen)
        stack = [start]
        unseen.remove(start)
        neighbors: set[int] = set()
        while stack:
            current = stack.pop()
            neighbors.add(current)
            for adjacent in link_adjacency[current]:
                if adjacent in unseen:
                    unseen.remove(adjacent)
                    stack.append(adjacent)
        component_faces = tuple(
            sorted(
                face_index
                for face_index, others in face_others.items()
                if others[0] in neighbors and others[1] in neighbors
            )
        )
        if len(component_faces) != len(neighbors):
            raise ValueError(f"vertex {vertex} link component is not a simple cycle")
        components.append((tuple(sorted(neighbors)), component_faces))
    return components


def _require_single_cycle_links(
    faces: np.ndarray, n_vertices: int, *, stage: str
) -> None:
    incident = _incident_face_lists(faces, n_vertices)
    for vertex, face_indices in enumerate(incident):
        try:
            components = _link_components(faces, vertex, face_indices)
        except ValueError as error:
            raise ValueError(
                f"{stage} requires every vertex to have one simple cyclic link; {error}"
            ) from error
        if len(components) != 1:
            raise ValueError(
                f"{stage} requires every vertex to have one simple cyclic link; "
                f"vertex {vertex} has {len(components)} components"
            )


def normalize_vertex_links(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    max_split_vertices: int = 8,
    max_link_components: int = 4,
) -> VertexLinkNormalization:
    """Split disconnected cyclic links while keeping raw IDs as an exact prefix."""

    if max_split_vertices < 1 or max_link_components < 2:
        raise ValueError("vertex-link repair limits must be positive")
    v = as_points(vertices, name="vertices")
    f = as_faces(faces, len(v))
    original_areas = triangle_areas(v, f)
    if np.any(original_areas <= 0.0):
        raise ValueError("vertex-link repair requires positive-area triangles")
    _closed_edge_inventory(f, len(v))
    orient_outward(v, f)
    incident = _incident_face_lists(f, len(v))

    planned: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = []
    affected_vertices = 0
    for vertex, face_indices in enumerate(incident):
        components = _link_components(f, vertex, face_indices)
        if len(components) == 1:
            continue
        affected_vertices += 1
        if affected_vertices > max_split_vertices:
            raise ValueError("vertex-link repair exceeds its affected-vertex limit")
        if len(components) > max_link_components:
            raise ValueError(
                f"vertex {vertex} has {len(components)} link components; "
                f"registered limit is {max_link_components}"
            )
        ordered = sorted(
            components,
            key=lambda component: (-len(component[1]), component[0], component[1]),
        )
        for link_neighbors, component_faces in ordered[1:]:
            planned.append((vertex, link_neighbors, component_faces))
    if not planned:
        raise ValueError("vertex-link repair found no disconnected vertex link")

    repaired_vertices = [point.copy() for point in v]
    repaired_faces = f.copy()
    repaired_to_original = list(range(len(v)))
    splits: list[VertexLinkSplit] = []
    for original_vertex, link_neighbors, component_faces in planned:
        repaired_vertex = len(repaired_vertices)
        repaired_vertices.append(v[original_vertex].copy())
        repaired_to_original.append(original_vertex)
        rows = np.asarray(component_faces, dtype=np.int64)
        repaired_faces[rows] = np.where(
            repaired_faces[rows] == original_vertex,
            repaired_vertex,
            repaired_faces[rows],
        )
        splits.append(
            VertexLinkSplit(
                original_vertex=original_vertex,
                repaired_vertex=repaired_vertex,
                incident_faces=component_faces,
                link_neighbors=link_neighbors,
            )
        )

    repaired_v = np.asarray(repaired_vertices, dtype=float)
    if not np.array_equal(repaired_v[: len(v)], v):
        raise RuntimeError("vertex-link repair changed an original vertex index")
    if not np.array_equal(triangle_areas(repaired_v, repaired_faces), original_areas):
        raise RuntimeError("vertex-link repair changed triangle geometry")
    validate_closed_genus_zero(repaired_v, repaired_faces)
    orient_outward(repaired_v, repaired_faces)
    repaired_incident = _incident_face_lists(repaired_faces, len(repaired_v))
    if any(
        len(_link_components(repaired_faces, vertex, face_indices)) != 1
        for vertex, face_indices in enumerate(repaired_incident)
    ):
        raise RuntimeError("vertex-link repair left a disconnected vertex link")
    return VertexLinkNormalization(
        vertices=repaired_v,
        faces=repaired_faces,
        original_vertex_count=len(v),
        splits=tuple(splits),
        repaired_to_original=np.asarray(repaired_to_original, dtype=np.int64),
    )


def _tree_path(
    first: int, second: int, parent: np.ndarray, depth: np.ndarray
) -> tuple[int, ...]:
    left: list[int] = []
    right: list[int] = []
    a, b = first, second
    while depth[a] > depth[b]:
        left.append(a)
        a = int(parent[a])
    while depth[b] > depth[a]:
        right.append(b)
        b = int(parent[b])
    while a != b:
        left.append(a)
        right.append(b)
        a = int(parent[a])
        b = int(parent[b])
    left.append(a)
    return tuple(left + right[::-1])


def _tree_cotree_generators(
    vertices: np.ndarray,
    faces: np.ndarray,
    edge_faces: dict[tuple[int, int], tuple[int, int]],
    adjacency: list[list[int]],
) -> tuple[GeneratorCycle, ...]:
    parent = np.full(len(vertices), -1, dtype=np.int64)
    depth = np.zeros(len(vertices), dtype=np.int64)
    parent[0] = 0
    queue = deque([0])
    primal_tree: set[tuple[int, int]] = set()
    while queue:
        current = queue.popleft()
        for neighbor in adjacency[current]:
            if parent[neighbor] >= 0:
                continue
            parent[neighbor] = current
            depth[neighbor] = depth[current] + 1
            primal_tree.add((min(current, neighbor), max(current, neighbor)))
            queue.append(neighbor)

    dual_adjacency: list[list[tuple[int, tuple[int, int]]]] = [
        [] for _ in range(len(faces))
    ]
    for edge, (first_face, second_face) in edge_faces.items():
        if edge in primal_tree:
            continue
        dual_adjacency[first_face].append((second_face, edge))
        dual_adjacency[second_face].append((first_face, edge))
    for neighbors in dual_adjacency:
        neighbors.sort()
    seen_faces = {0}
    queue = deque([0])
    dual_tree: set[tuple[int, int]] = set()
    while queue:
        current = queue.popleft()
        for neighbor, edge in dual_adjacency[current]:
            if neighbor in seen_faces:
                continue
            seen_faces.add(neighbor)
            dual_tree.add(edge)
            queue.append(neighbor)
    if len(seen_faces) != len(faces):
        raise RuntimeError("tree-cotree construction did not span the dual mesh")

    generators: list[GeneratorCycle] = []
    for edge in sorted(set(edge_faces) - primal_tree - dual_tree):
        cycle = _tree_path(edge[0], edge[1], parent, depth)
        if len(cycle) < 3 or len(set(cycle)) != len(cycle):
            raise RuntimeError("tree-cotree construction produced a non-simple cycle")
        points = vertices[np.asarray(cycle, dtype=np.int64)]
        length = float(
            np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1).sum()
        )
        generators.append(GeneratorCycle(edge, cycle, length))
    return tuple(
        sorted(
            generators,
            key=lambda candidate: (
                len(candidate.vertices),
                candidate.length,
                candidate.vertices,
            ),
        )
    )


def _cut_along_cycle(
    vertices: np.ndarray, faces: np.ndarray, cycle: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    cycle_edges = {
        (
            min(cycle[index], cycle[(index + 1) % len(cycle)]),
            max(cycle[index], cycle[(index + 1) % len(cycle)]),
        )
        for index in range(len(cycle))
    }
    incident = _incident_face_lists(faces, len(vertices))
    repaired_vertices = [point.copy() for point in vertices]
    repaired_faces = faces.copy()
    duplicates: list[int] = []
    for index, vertex in enumerate(cycle):
        next_vertex = cycle[(index + 1) % len(cycle)]
        face_adjacency = {face_index: set() for face_index in incident[vertex]}
        by_neighbor: dict[int, list[int]] = defaultdict(list)
        for face_index in incident[vertex]:
            for neighbor_value in faces[face_index]:
                neighbor = int(neighbor_value)
                edge = (min(vertex, neighbor), max(vertex, neighbor))
                if neighbor != vertex and edge not in cycle_edges:
                    by_neighbor[neighbor].append(face_index)
        for face_indices in by_neighbor.values():
            for face_index in face_indices:
                face_adjacency[face_index].update(
                    other for other in face_indices if other != face_index
                )
        components: list[tuple[int, ...]] = []
        unseen = set(incident[vertex])
        while unseen:
            start = min(unseen)
            stack = [start]
            unseen.remove(start)
            component: list[int] = []
            while stack:
                current = stack.pop()
                component.append(current)
                for neighbor in face_adjacency[current]:
                    if neighbor in unseen:
                        unseen.remove(neighbor)
                        stack.append(neighbor)
            components.append(tuple(sorted(component)))
        if len(components) != 2:
            raise RuntimeError(
                f"generator cycle does not divide vertex {vertex}'s face fan in two"
            )
        left_faces = []
        for face_index in incident[vertex]:
            face = [int(value) for value in faces[face_index]]
            if any(
                face[corner] == vertex and face[(corner + 1) % 3] == next_vertex
                for corner in range(3)
            ):
                left_faces.append(face_index)
        if len(left_faces) != 1:
            raise RuntimeError("generator cycle has inconsistent oriented incidence")
        selected = next(component for component in components if left_faces[0] in component)
        duplicate = len(repaired_vertices)
        repaired_vertices.append(vertices[vertex].copy())
        rows = np.asarray(selected, dtype=np.int64)
        repaired_faces[rows] = np.where(
            repaired_faces[rows] == vertex, duplicate, repaired_faces[rows]
        )
        duplicates.append(duplicate)
    return np.asarray(repaired_vertices), repaired_faces, tuple(duplicates)


def compress_handles(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    max_handles: int = 1,
    max_generator_cycle_edges: int = 64,
    max_cut_boundary_length_fraction: float = 0.1,
) -> HandleCompression:
    """Compress one genus-one handle by cutting a tree-cotree generator and capping."""

    if max_handles != 1:
        raise ValueError("this repair version supports exactly one registered handle")
    if max_generator_cycle_edges < 3 or max_cut_boundary_length_fraction <= 0.0:
        raise ValueError("handle-compression limits must be positive")
    v = as_points(vertices, name="vertices")
    f = as_faces(faces, len(v))
    if np.any(triangle_areas(v, f) <= 0.0):
        raise ValueError("handle compression requires positive-area triangles")
    edge_faces, adjacency = _closed_edge_inventory(f, len(v))
    _require_single_cycle_links(f, len(v), stage="handle compression input")
    chi = len(v) - len(edge_faces) + len(f)
    if chi != 0:
        raise ValueError(
            "this repair version requires one closed orientable genus-one handle "
            f"(Euler characteristic is {chi})"
        )
    oriented = orient_outward(v, f)
    edge_faces, adjacency = _closed_edge_inventory(oriented, len(v))
    candidates = _tree_cotree_generators(v, oriented, edge_faces, adjacency)
    if len(candidates) != 2:
        raise RuntimeError(
            f"genus-one tree-cotree decomposition produced {len(candidates)} generators"
        )

    errors: list[str] = []
    for candidate in candidates:
        if len(candidate.vertices) > max_generator_cycle_edges:
            errors.append(
                f"cycle has {len(candidate.vertices)} edges; limit is "
                f"{max_generator_cycle_edges}"
            )
            continue
        try:
            cut_v, cut_f, duplicates = _cut_along_cycle(v, oriented, candidate.vertices)
            completion = cap_boundary_loops(
                cut_v,
                cut_f,
                max_boundary_length_fraction=max_cut_boundary_length_fraction,
                max_boundary_edges=2 * max_generator_cycle_edges,
            )
        except (RuntimeError, ValueError) as error:
            errors.append(str(error))
            continue
        if completion.boundary_loops != 2:
            errors.append(
                f"compression cut produced {completion.boundary_loops} boundary loops"
            )
            continue
        if not np.array_equal(completion.vertices[: len(v)], v):
            raise RuntimeError("handle compression changed an original vertex index")
        validate_closed_genus_zero(completion.vertices, completion.faces)
        try:
            _require_single_cycle_links(
                completion.faces,
                len(completion.vertices),
                stage="handle compression output",
            )
        except ValueError as error:
            errors.append(str(error))
            continue
        repaired_to_original = np.full(len(completion.vertices), -1, dtype=np.int64)
        repaired_to_original[: len(v)] = np.arange(len(v))
        for original, duplicate in zip(candidate.vertices, duplicates, strict=True):
            repaired_to_original[duplicate] = original
        return HandleCompression(
            vertices=completion.vertices,
            faces=completion.faces,
            original_vertex_count=len(v),
            generator_candidates=candidates,
            selected_cycle=candidate,
            duplicated_cycle_vertices=duplicates,
            cut_boundary_edges=completion.boundary_edges,
            cut_boundary_loops=completion.boundary_loops,
            cut_boundary_length_fraction=completion.boundary_length_fraction,
            added_vertices=len(completion.vertices) - len(v),
            added_faces=len(completion.faces) - len(f),
            repaired_to_original=repaired_to_original,
        )
    detail = errors[-1] if errors else "no generator cycle was eligible"
    raise RuntimeError(f"handle compression rejected every generator cycle: {detail}")
