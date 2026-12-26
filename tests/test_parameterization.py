import numpy as np
import pytest
from scipy import sparse

import reya.conformal as conformal
import reya.parameterization as parameterization

from reya import (
    apply_mobius_sequence,
    locate_spherical_points,
    mobius_transform,
    register_nonrigid,
    spherical_parameterize,
)
from reya.parameterization import _mean_value_laplacian, _signed_spherical_areas
from reya.conformal import (
    _FLASH_FALLBACK_FIXED_FRACTIONS,
    _FLASH_FIXED_FRACTIONS,
)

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
    assert result.flash_fixed_fraction in _FLASH_FIXED_FRACTIONS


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

    soft = result.soft_correspondence()
    assert sparse.isspmatrix_csr(soft)
    assert np.allclose(soft @ target_vertices, target_vertices[inverse], atol=1e-10)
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
    assert not np.any(result.locator_used_global_fallback)
    assert np.all(result.preclip_min_barycentric >= -1e-10)
    assert np.all(result.selected_face_chord_cross_norm > 0.0)
    assert np.all(np.isfinite(result.selected_face_gram_condition_number))
    assert np.all(result.ray_plane_abs_cosine > 0.0)
    assert np.all(result.minimum_oriented_edge_margin >= -1e-10)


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


def test_spherical_area_sign_is_stable_for_nearly_coincident_vertices():
    base = np.ones(3)
    base /= np.linalg.norm(base)
    first_tangent = np.array([1.0, -1.0, 0.0])
    first_tangent /= np.linalg.norm(first_tangent)
    second_tangent = np.cross(base, first_tangent)
    epsilon = 3e-9
    points = np.array(
        [
            base,
            (base + epsilon * first_tangent)
            / np.linalg.norm(base + epsilon * first_tangent),
            (base + epsilon * second_tangent)
            / np.linalg.norm(base + epsilon * second_tangent),
        ]
    )

    area = _signed_spherical_areas(points, np.array([[0, 1, 2]]))[0]

    assert area > 0.0
    assert area == pytest.approx(0.5 * epsilon**2, rel=1e-6)


def test_flash_continuation_includes_the_registered_cat_fraction():
    assert _FLASH_FIXED_FRACTIONS == (0.1, 0.2, 0.5, 0.6)
    assert _FLASH_FALLBACK_FIXED_FRACTIONS == (0.7, 0.8)


@pytest.mark.parametrize("accepted_fraction", [0.5, 0.8])
def test_flash_fallback_is_staged_and_reports_the_selected_fraction(
    monkeypatch, accepted_fraction
):
    vertices = np.zeros((4, 3))
    faces = np.array([[0, 1, 2], [0, 1, 3]])
    calls = []

    monkeypatch.setattr(
        conformal, "_triangle_quality", lambda _v, _f: np.array([2.0, 1.0])
    )

    def fake_flash(_v, _f, _laplacian, _anchor, fixed_fraction):
        calls.append(fixed_fraction)
        return np.full((4, 3), fixed_fraction)

    def fake_areas(sphere, _faces):
        if sphere[0, 0] == accepted_fraction:
            return np.full(2, 2.0 * np.pi)
        return np.array([-1.0, 1.0])

    monkeypatch.setattr(conformal, "_flash_with_anchor", fake_flash)
    monkeypatch.setattr(conformal, "_signed_spherical_areas", fake_areas)

    sphere, attempt, fixed_fraction = conformal.flash_spherical_map(
        vertices, faces, sparse.eye(4), anchor_trials=2
    )

    assert attempt == 1
    assert fixed_fraction == accepted_fraction
    assert np.all(sphere == accepted_fraction)
    if accepted_fraction == 0.5:
        assert not set(calls).intersection(_FLASH_FALLBACK_FIXED_FRACTIONS)
    else:
        first_fallback = next(
            index
            for index, value in enumerate(calls)
            if value in _FLASH_FALLBACK_FIXED_FRACTIONS
        )
        assert all(
            value in _FLASH_FIXED_FRACTIONS for value in calls[:first_fallback]
        )


def test_flash_retains_certified_harmonic_map_after_corrections_fail(monkeypatch):
    vertices = np.zeros((4, 3))
    faces = np.array([[0, 1, 2], [0, 1, 3]])
    calls = []
    harmonic = np.full((4, 3), 7.0)

    monkeypatch.setattr(
        conformal, "_triangle_quality", lambda _v, _f: np.array([2.0, 1.0])
    )

    def failed_correction(_v, _f, _laplacian, _anchor, fixed_fraction):
        calls.append(("corrected", fixed_fraction))
        raise RuntimeError("correction failed")

    def valid_harmonic(_v, _f, _laplacian, anchor):
        calls.append(("harmonic", anchor))
        return harmonic

    monkeypatch.setattr(conformal, "_flash_with_anchor", failed_correction)
    monkeypatch.setattr(
        conformal, "_harmonic_sphere_with_anchor", valid_harmonic
    )
    monkeypatch.setattr(
        conformal,
        "_signed_spherical_areas",
        lambda sphere, _faces: (
            np.full(2, 2.0 * np.pi)
            if sphere is harmonic
            else np.array([-1.0, 1.0])
        ),
    )

    sphere, attempt, fixed_fraction = conformal.flash_spherical_map(
        vertices, faces, sparse.eye(4), anchor_trials=2
    )

    first_harmonic = next(i for i, call in enumerate(calls) if call[0] == "harmonic")
    assert all(call[0] == "corrected" for call in calls[:first_harmonic])
    assert sphere is harmonic
    assert attempt == 1
    assert fixed_fraction is None


def test_flash_can_defer_harmonic_fallback_to_the_positive_initializer(monkeypatch):
    vertices = np.zeros((4, 3))
    faces = np.array([[0, 1, 2], [0, 1, 3]])
    monkeypatch.setattr(
        conformal, "_triangle_quality", lambda _v, _f: np.array([2.0, 1.0])
    )
    def failed_correction(*_args, **_kwargs):
        raise RuntimeError("failed")

    monkeypatch.setattr(conformal, "_flash_with_anchor", failed_correction)
    harmonic_called = False

    def forbidden_harmonic(*_args, **_kwargs):
        nonlocal harmonic_called
        harmonic_called = True
        return np.zeros((4, 3))

    monkeypatch.setattr(conformal, "_harmonic_sphere_with_anchor", forbidden_harmonic)

    with pytest.raises(RuntimeError, match="FLASH failed"):
        conformal.flash_spherical_map(
            vertices,
            faces,
            sparse.eye(4),
            anchor_trials=2,
            allow_harmonic_fallback=False,
        )

    assert harmonic_called is False


def test_parameterization_expands_anchor_search_only_for_harmonic_fallback(
    monkeypatch,
):
    vertices, faces = octasphere(1)
    calls = []

    def staged_flash(
        input_vertices,
        _faces,
        _laplacian,
        *,
        anchor_trials,
        allow_harmonic_fallback=True,
    ):
        calls.append((anchor_trials, allow_harmonic_fallback))
        if not allow_harmonic_fallback:
            raise RuntimeError("cotangent correction failed")
        if anchor_trials == 8:
            return input_vertices.copy(), 3, None
        assert anchor_trials == 32
        return input_vertices.copy(), 19, 0.5

    monkeypatch.setattr(parameterization, "flash_spherical_map", staged_flash)

    result = spherical_parameterize(
        vertices, faces, flash_fallback_anchor_trials=32
    )

    assert calls == [(8, False), (8, True), (32, True)]
    assert result.flash_initializer == "mean-value fallback"
    assert result.flash_fixed_fraction == 0.5
    assert result.anchor_attempts == 19


def test_parameterization_default_retains_eight_anchor_harmonic_result(monkeypatch):
    vertices, faces = octasphere(1)
    calls = []

    def harmonic_flash(
        input_vertices,
        _faces,
        _laplacian,
        *,
        anchor_trials,
        allow_harmonic_fallback=True,
    ):
        calls.append((anchor_trials, allow_harmonic_fallback))
        if not allow_harmonic_fallback:
            raise RuntimeError("cotangent correction failed")
        return input_vertices.copy(), 3, None

    monkeypatch.setattr(parameterization, "flash_spherical_map", harmonic_flash)

    result = spherical_parameterize(vertices, faces)

    assert calls == [(8, False), (8, True)]
    assert result.flash_initializer == "mean-value fallback harmonic fallback"
    assert result.flash_fixed_fraction is None
    assert result.anchor_attempts == 3


def test_parameterization_rejects_nonpositive_fallback_anchor_budget():
    vertices, faces = octasphere(1)

    with pytest.raises(ValueError, match="flash_fallback_anchor_trials"):
        spherical_parameterize(vertices, faces, flash_fallback_anchor_trials=0)


@pytest.mark.parametrize("rule,samples_per_face", [("triangle-3", 3), ("triangle-7", 7)])
def test_continuous_area_charge_centers_one_map_then_transports_vertices(
    rule, samples_per_face
):
    vertices, faces = asymmetric_surface()

    result = spherical_parameterize(vertices, faces, centering_measure=rule)

    assert result.centering_measure == rule
    assert result.centering_samples == samples_per_face * len(faces)
    assert result.centering.transported_points is not None
    assert np.allclose(result.sphere_vertices, result.centering.transported_points)
    assert result.charge_points.shape == (samples_per_face * len(faces), 3)
    assert result.charge_weights.shape == (samples_per_face * len(faces),)
    assert result.charge_features.shape == (samples_per_face * len(faces),)
    assert result.centering.residual < 1e-9
    assert result.min_spherical_face_area > 0.0
    assert abs(result.sphere_area - 4.0 * np.pi) < 1e-9


def test_analytic_centering_does_not_retriangulate_curved_mobius_edges():
    vertices, faces = octasphere(3)
    concentrated = mobius_transform(vertices, np.array([0.0, 0.0, 0.95]))

    result = spherical_parameterize(concentrated, faces, centering_measure="triangle-3")
    restored, _ = apply_mobius_sequence(
        result.sphere_vertices,
        result.centering.transform_centers,
        inverse=True,
    )

    assert np.all(_signed_spherical_areas(result.precenter_sphere_vertices, result.faces) > 0)
    # The transformed endpoint triangulation is not the analytic image: this
    # exact stress case would have been spuriously rejected before that split.
    assert np.any(_signed_spherical_areas(result.sphere_vertices, result.faces) <= 0)
    assert np.allclose(restored, result.precenter_sphere_vertices, atol=1e-11)
