from __future__ import annotations

import numpy as np


def octasphere(level: int = 2) -> tuple[np.ndarray, np.ndarray]:
    vertices = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
            [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
        ],
        dtype=np.int64,
    )
    for _ in range(level):
        output_vertices = vertices.tolist()
        midpoint_cache: dict[tuple[int, int], int] = {}
        output_faces: list[list[int]] = []

        def midpoint(a: int, b: int) -> int:
            key = tuple(sorted((int(a), int(b))))
            if key not in midpoint_cache:
                point = vertices[a] + vertices[b]
                point /= np.linalg.norm(point)
                midpoint_cache[key] = len(output_vertices)
                output_vertices.append(point.tolist())
            return midpoint_cache[key]

        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            output_faces.extend(
                ([a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca])
            )
        vertices = np.asarray(output_vertices)
        faces = np.asarray(output_faces, dtype=np.int64)
    return vertices, faces


def rotation(angle: float = 0.73) -> np.ndarray:
    axis = np.array([0.2, 0.4, 0.8])
    axis /= np.linalg.norm(axis)
    cross = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def asymmetric_surface(level: int = 2) -> tuple[np.ndarray, np.ndarray]:
    vertices, faces = octasphere(level)
    radius = (
        1.0
        + 0.22 * vertices[:, 0]
        + 0.13 * vertices[:, 1] * vertices[:, 2]
        + 0.09 * vertices[:, 0] ** 2 * vertices[:, 2]
    )
    vertices = vertices * radius[:, None] * np.array([1.4, 0.9, 1.1])
    return vertices, faces

