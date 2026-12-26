"""Transfer a scalar field between independently sampled, bent surfaces."""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from reya.correspondence import register_soft


def surface(count: int, phase: float) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate a Fibonacci sphere, then add an asymmetric bump."""
    i = np.arange(count)
    z = 1 - (2 * i + 1) / count
    angle = phase + np.pi * (3 - np.sqrt(5)) * i
    radius = np.sqrt(1 - z**2)
    unit = np.column_stack((radius * np.cos(angle), radius * np.sin(angle), z))
    faces = ConvexHull(unit).simplices
    bump = 1 + 0.18 * np.exp(6 * (unit @ [0.8, 0.6, 0.0] - 1))
    return unit * bump[:, None] * [1.5, 0.8, 1.1], faces


def main() -> None:
    source, source_faces = surface(384, 0)
    target, target_faces = surface(640, 0.4)
    # This field is attached to the material before bending and rotating it.
    target_values = target[:, 0].copy()
    target[:, 1] += 0.08 * target[:, 0] ** 2
    target = Rotation.from_rotvec([0.3, -0.6, 1.1]).apply(target) + [1, 2, -1]

    result = register_soft(source, source_faces, target, target_faces)
    matches = result.correspondence
    source_values = matches.forward @ target_values
    error = np.mean(np.abs(source_values - source[:, 0]))

    print(f"Initial registration: {result.initial.method}")
    print(f"Source to target weights: {matches.forward.shape}")
    print(f"Mean absolute field error: {error:.5f}")
    # Compare against the known material coordinate only after registration.
    np.testing.assert_allclose(matches.forward @ np.ones(len(target)), 1.0)
    assert error < 0.1, "unexpected error on the example surface"


if __name__ == "__main__":
    main()
