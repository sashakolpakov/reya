import numpy as np
import pytest

from reya import cap_boundary_loops
from reya._validation import validate_closed_genus_zero

from ._meshes import octasphere


def test_small_boundary_loop_is_capped_and_certified():
    vertices, faces = octasphere(2)
    punctured = faces[1:]

    result = cap_boundary_loops(
        vertices, punctured, max_boundary_length_fraction=0.5
    )

    assert result.boundary_edges == 3
    assert result.boundary_loops == 1
    assert result.added_vertices == 1
    assert result.added_faces == 3
    validate_closed_genus_zero(result.vertices, result.faces)


def test_large_boundary_requires_an_explicit_larger_limit():
    vertices, faces = octasphere(1)
    with pytest.raises(ValueError, match="boundary is too large"):
        cap_boundary_loops(
            vertices,
            faces[1:],
            max_boundary_length_fraction=1e-6,
        )


def test_nonmanifold_edge_is_not_repaired():
    vertices, faces = octasphere(1)
    nonmanifold = np.vstack((faces, faces[0]))
    with pytest.raises(ValueError, match="non-manifold"):
        cap_boundary_loops(vertices, nonmanifold)
