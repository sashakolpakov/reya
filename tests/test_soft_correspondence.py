import numpy as np
import pytest
from scipy import sparse

from reya import RegistrationResult, refine_soft_correspondence, register_nonrigid
from ._meshes import asymmetric_surface, octasphere, rotation


def test_soft_refinement_preserves_permuted_rigid_matches():
    vertices, faces = asymmetric_surface()
    permutation = np.random.default_rng(7).permutation(len(vertices))
    inverse = np.argsort(permutation)
    target = (vertices @ rotation().T)[permutation] + [3, -2, 1]
    registration = register_nonrigid(
        vertices, faces, target, inverse[faces], compute_surface_transfer=False
    )
    for k in (1, 8):
        refined = refine_soft_correspondence(registration, vertices, target, k=k)
        np.testing.assert_array_equal(refined.src_to_dst, inverse)
        np.testing.assert_array_equal(refined.dst_to_src, permutation)
        np.testing.assert_allclose(refined.forward @ target, target[inverse], atol=1e-10)
        np.testing.assert_allclose(
            refined.backward @ vertices, vertices[permutation], atol=1e-10
        )
    with pytest.raises(ValueError, match="original mesh"):
        refine_soft_correspondence(registration, vertices, target[::-1])
    with pytest.raises(ValueError, match="positive integer"):
        refine_soft_correspondence(registration, vertices, target, k=0)


@pytest.mark.parametrize("level", [2, 3])
def test_bidirectional_refinement_on_independently_sampled_warp(level):
    def surface(directions):
        x, y, z = directions.T
        radius = 1 + 0.24 * x**2 * y + 0.21 * z * y**2 + 0.17 * z**2 * x
        return directions * radius[:, None] * [1.45, 0.8, 1.1]

    def deform(points):
        warped = points.copy()
        warped[:, 1] += 0.07 * points[:, 0] ** 2
        return 2.5 * warped @ rotation().T + [3, 1, -3]

    # Rotate the sampling grid before evaluating the target surface so even
    # the coarse vertices lack shared indices and exact matches.
    coarse, faces = octasphere(level)
    fine, target_faces = octasphere(level + 1)
    source = surface(coarse)
    permutation = np.random.default_rng(123).permutation(len(fine))
    target = deform(surface(fine @ rotation(0.41)))[permutation]
    result = register_nonrigid(
        source, faces, target, np.argsort(permutation)[target_faces],
        compute_surface_transfer=False,
    )
    original = result.src_to_dst.copy()
    refined = refine_soft_correspondence(result, source, target)
    np.testing.assert_array_equal(result.src_to_dst, original)
    assert refined.forward.shape == (len(source), len(target))
    assert refined.backward.shape == (len(target), len(source))
    for weights in (refined.forward, refined.backward):
        assert sparse.isspmatrix_csr(weights)
        assert np.all(weights.data > 0)
        assert np.max(np.diff(weights.indptr)) <= 8
        np.testing.assert_allclose(np.asarray(weights.sum(axis=1)).ravel(), 1.0)
    scores = refined.candidate_scores
    assert refined.selected_candidate == min(scores, key=scores.get)
    assert sum(key.startswith("surface") for key in scores) == 4
    assert sum(key.startswith("sphere") for key in scores) == 4

    truth = deform(source)
    hard_error = np.linalg.norm(target[refined.src_to_dst] - truth, axis=1).mean()
    soft_error = np.linalg.norm(refined.forward @ target - truth, axis=1).mean()
    assert soft_error < hard_error < 0.35
    assert soft_error < 0.2


def test_refinement_requires_original_surface_geometry():
    points, _ = asymmetric_surface()
    registration = RegistrationResult(
        np.eye(3), np.arange(len(points)), np.zeros(len(points)), points, points,
    )
    with pytest.raises(ValueError, match="mesh parameterizations"):
        refine_soft_correspondence(registration, points, points)


def test_soft_correspondence_interpolates_and_respects_features():
    target = np.array([[0.8, -0.6, 0], [0.8, 0.6, 0], [0, 0, 1]])
    source = np.array([[1.0, 0, 0], [0, 0, 1]])
    result = RegistrationResult(
        np.eye(3), np.array([0, 2]), np.arccos([0.8, 1]), source, target,
    )
    weights = result.soft_correspondence(k=2)
    np.testing.assert_allclose(weights.toarray(), [[0.5, 0.5, 0], [0, 0, 1]])
    # The y-coordinate is zero at the midpoint and at the exact match.
    np.testing.assert_allclose(weights @ target[:, 1], source[:, 1])
    assert target[result.src_to_dst[0], 1] != source[0, 1]
    featured = RegistrationResult(
        np.eye(3), np.array([1, 2]), result.angular_distances, source, target,
        source_features=np.array([1, 1]), target_features=np.array([0, 1, 1]),
    )
    soft = featured.soft_correspondence(k=10)
    np.testing.assert_allclose(soft.sum(axis=1), np.ones((2, 1)))
    assert soft[0, 1] > soft[0, 0]
    np.testing.assert_array_equal(featured.soft_correspondence(1) @ target, target[[1, 2]])
    with pytest.raises(ValueError):
        featured.soft_correspondence(0)


@pytest.mark.parametrize(
    "source_level,target_level,source_angle,target_angle,bend",
    [(3, 4, 0, 0.41, 0.07), (4, 3, 0.53, 0.78, -0.07)],
)
def test_asymmetry_resolves_independent_resampling(
    source_level, target_level, source_angle, target_angle, bend
):
    def surface(directions):
        x, y, z = directions.T
        radius = 1 + 0.22 * x + 0.13 * y * z + 0.09 * x**2 * z
        return directions * radius[:, None] * [1.4, 0.9, 1.1]

    def deform(points):
        warped = points.copy()
        warped[:, 1] += bend * points[:, 0] ** 2
        return 2.5 * warped @ rotation().T + [3, 1, -3]

    a, f = octasphere(source_level)
    b, g = octasphere(target_level)
    permutation = np.random.default_rng(123).permutation(len(b))
    x = surface(a @ rotation(source_angle))
    y = deform(surface(b @ rotation(target_angle)))[permutation]
    result = register_nonrigid(
        x, f, y, np.argsort(permutation)[g], compute_surface_transfer=False
    )
    refined = refine_soft_correspondence(result, x, y)
    # On these examples the purely geometric fit favored a half-turn.
    for name, total in refined.candidate_scores.items():
        assert refined.landmark_penalties[name] == 0
        assert total == pytest.approx(
            refined.geometric_scores[name] + refined.symmetry_penalties[name]
        )
    assert max(refined.symmetry_penalties.values()) > 0
    truth = deform(x)
    for predicted in (refined.forward @ y, y[refined.src_to_dst]):
        error = np.linalg.norm(predicted - truth, axis=1) / 2.5
        assert error.mean() < 0.16


def test_single_landmark_selects_each_exact_ellipsoid_symmetry():
    directions, faces = octasphere(3)
    source = directions * [1.4, 0.9, 1.1]
    permutation = np.random.default_rng(123).permutation(len(source))

    def transform(points):
        return 2.5 * points @ rotation().T + [3, 1, -3]

    target = transform(source)[permutation]
    result = register_nonrigid(
        source, faces, target, np.argsort(permutation)[faces],
        compute_surface_transfer=False,
    )
    # Choose one point far from every symmetry axis. Verify all the other
    # vertices too, so overwriting just the landmark row cannot pass.
    i = np.argmax(np.min(np.abs(source), axis=1))
    for signs in ([1, 1, 1], [-1, -1, 1], [1, -1, -1], [-1, 1, -1]):
        truth = transform(source * signs)
        j = np.argmin(np.linalg.norm(target - truth[i], axis=1))
        refined = refine_soft_correspondence(result, source, target, landmarks=[(i, j)])
        assert max(refined.symmetry_penalties.values()) < 1e-10
        assert max(refined.landmark_penalties.values()) > 0
        np.testing.assert_allclose(refined.forward @ target, truth, atol=1e-10)
        np.testing.assert_allclose(target[refined.src_to_dst], truth, atol=1e-10)

    for pairs in ([], [1, 2], [[0.5, 2]], [[-1, 0]], [[0, len(target)]],
                  [[0, 1], [0, 2]], [[0, 1], [2, 1]]):
        with pytest.raises(ValueError, match="landmarks"):
            refine_soft_correspondence(result, source, target, landmarks=pairs)


def test_axis_evidence_is_invariant_to_planar_face_subdivision():
    from reya import spherical_parameterize
    from reya.soft import _axis_moments

    vertices, faces = asymmetric_surface()
    split = faces[::3]
    centers = vertices[split].mean(axis=1)
    ids = len(vertices) + np.arange(len(split))
    refined_vertices = np.vstack((vertices, centers))
    refined_faces = np.vstack([
        faces[np.arange(len(faces)) % 3 != 0],
        *(np.column_stack((split[:, i - 1], split[:, i], ids)) for i in range(3)),
    ])
    a, u, moments = _axis_moments(vertices, spherical_parameterize(vertices, faces))
    b, v, subdivided = _axis_moments(
        refined_vertices, spherical_parameterize(refined_vertices, refined_faces)
    )
    np.testing.assert_allclose(a, b, atol=1e-12)
    signs = np.sign(np.diag(u.T @ v))
    np.testing.assert_allclose(moments, subdivided * signs, atol=1e-12)
