import numpy as np
import pytest

from reya import locate_spherical_points, register_nonrigid, spherical_parameterize
from reya.parameterization import _mean_value_laplacian

from ._meshes import asymmetric_surface, octasphere, rotation


def test_parameterization_certifies_sphere_and_balance():
    vertices, faces = asymmetric_surface()
    result = spherical_parameterize(vertices, faces, flow_iterations=40)

    assert np.allclose(np.linalg.norm(result.sphere_vertices, axis=1), 1.0)
    assert abs(result.sphere_area - 4 * np.pi) < 1e-9
    assert result.min_spherical_face_area > 0
    assert result.centering.residual < 1e-9
    assert result.radial_deviation < 0.08
    assert result.flow_iterations < 40
    assert result.method == "flash"
    assert result.anchor_attempts >= 1
    assert result.flash_initializer in {"cotangent", "mean-value fallback"}


def test_parameterization_uses_the_best_flow_iterate():
    vertices, faces = asymmetric_surface()
    short = spherical_parameterize(vertices, faces, flow_iterations=20, method="cmcf")
    long = spherical_parameterize(vertices, faces, flow_iterations=100, method="cmcf")

    assert long.radial_deviation <= short.radial_deviation + 1e-14
    assert long.flow_iterations < 100
    assert np.allclose(short.sphere_vertices, long.sphere_vertices, atol=1e-12)


def test_end_to_end_registration_is_rotation_and_permutation_equivariant():
    vertices, faces = asymmetric_surface()
    expected_rotation = rotation()
    rng = np.random.default_rng(3)
    permutation = rng.permutation(len(vertices))
    inverse = np.argsort(permutation)
    target_vertices = (vertices @ expected_rotation.T)[permutation]
    target_faces = inverse[faces]

    result = register_nonrigid(
        vertices, faces, target_vertices, target_faces, flow_iterations=40
    )

    assert np.array_equal(result.src_to_dst, inverse)
    assert np.array_equal(result.geometric_src_to_dst, inverse)
    aligned = result.source_sphere @ result.rotation.T
    assert np.allclose(aligned, result.target_sphere[inverse], atol=1e-10)
    assert result.mean_angular_error < 1e-10
    assert result.surface_transfer is not None
    assert np.allclose(
        result.surface_transfer.surface_points,
        vertices @ expected_rotation.T,
        atol=1e-10,
    )


def test_surface_transfer_does_not_require_matching_tessellations():
    fine_vertices, fine_faces = octasphere(3)
    target_surface = fine_vertices * (
        1.0 + 0.2 * fine_vertices[:, 0] + 0.1 * fine_vertices[:, 1] ** 2
    )[:, None]
    rng = np.random.default_rng(19)
    queries = rng.normal(size=(500, 3))
    queries /= np.linalg.norm(queries, axis=1)[:, None]

    result = locate_spherical_points(
        fine_vertices,
        fine_faces,
        queries,
        surface_vertices=target_surface,
    )

    assert result.face_indices.shape == (len(queries),)
    assert result.barycentric.shape == (len(queries), 3)
    assert np.all(result.barycentric >= 0)
    assert np.allclose(result.barycentric.sum(axis=1), 1.0)
    assert np.allclose(
        result.sphere_points / np.linalg.norm(result.sphere_points, axis=1)[:, None],
        queries,
        atol=1e-11,
    )


def test_open_mesh_is_rejected_instead_of_returning_a_collapsed_map():
    vertices, faces = octasphere(1)
    with pytest.raises(ValueError, match="closed"):
        spherical_parameterize(vertices, faces[:-1], flow_iterations=5)


def test_mean_value_initializer_has_a_discrete_maximum_principle():
    vertices, faces = asymmetric_surface()
    operator = _mean_value_laplacian(vertices, faces)
    off_diagonal = operator.copy()
    off_diagonal.setdiag(0.0)
    off_diagonal.eliminate_zeros()

    assert np.all(off_diagonal.data <= 0.0)
    assert np.all(operator.diagonal() > 0.0)
    assert np.allclose(np.asarray(operator.sum(axis=1)).ravel(), 0.0, atol=1e-12)
