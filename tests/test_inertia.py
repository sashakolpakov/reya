import numpy as np
import pytest

from reya import mobius_transform, register_spherical_maps, register_weighted_sphere

from ._meshes import rotation


def test_weighted_spherical_einit_recovers_mobius_gauge_and_permutation():
    rng = np.random.default_rng(10)
    points = rng.normal(size=(300, 3))
    points /= np.linalg.norm(points, axis=1)[:, None]
    weights = np.exp(1.2 * points[:, 0] + 0.7 * points[:, 1] * points[:, 2])
    weights /= weights.sum()
    expected_rotation = rotation(0.9)
    source = mobius_transform(points, np.array([0.3, -0.2, 0.1]))
    target = mobius_transform(
        points @ expected_rotation.T, np.array([-0.2, 0.25, 0.3])
    )
    permutation = rng.permutation(len(points))

    result = register_spherical_maps(
        source,
        target[permutation],
        src_weights=weights,
        dst_weights=weights[permutation],
    )

    assert np.array_equal(result.src_to_dst, np.argsort(permutation))
    assert result.mean_angular_error < 1e-8
    assert result.alignment.source_eigengap > 1e-3
    assert result.alignment.candidate_margin > 1e-3


def test_splitting_quadrature_atoms_does_not_change_weighted_inertia_alignment():
    rng = np.random.default_rng(2)
    source = rng.normal(size=(100, 3))
    source /= np.linalg.norm(source, axis=1)[:, None]
    weights = rng.random(100)
    weights /= weights.sum()
    expected = rotation()
    target = source @ expected.T

    duplicated_source = np.repeat(source, 2, axis=0)
    split_weights = np.repeat(weights / 2, 2)
    result = register_weighted_sphere(
        duplicated_source, target, split_weights, weights
    )

    assert np.linalg.norm(result.rotation - expected) < 1e-10


def test_isotropic_measure_reports_nonidentifiability():
    points = np.vstack((np.eye(3), -np.eye(3)))
    weights = np.full(6, 1 / 6)
    with pytest.raises(ValueError, match="simple spectrum"):
        register_weighted_sphere(points, points, weights, weights)


def test_density_coordinate_resolves_an_ambiguous_spherical_neighbour():
    rng = np.random.default_rng(31)
    points = rng.normal(size=(120, 3))
    points /= np.linalg.norm(points, axis=1)[:, None]
    chord = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    np.fill_diagonal(chord, np.inf)
    i, j = np.unravel_index(np.argmin(chord), chord.shape)
    source_feature = np.zeros(len(points))
    target_feature = np.zeros(len(points))
    source_feature[[i, j]] = [-1.0, 1.0]
    target_feature[[i, j]] = [1.0, -1.0]

    result = register_spherical_maps(
        points,
        points,
        src_features=source_feature,
        dst_features=target_feature,
        feature_weight=0.0,
        correspondence_feature_weight=4.0,
    )

    assert np.array_equal(result.geometric_src_to_dst, np.arange(len(points)))
    assert result.src_to_dst[i] == j
    assert result.src_to_dst[j] == i


def test_negative_correspondence_feature_weight_is_rejected():
    rng = np.random.default_rng(17)
    points = rng.normal(size=(40, 3))
    points /= np.linalg.norm(points, axis=1)[:, None]
    feature = points[:, 0]
    with pytest.raises(ValueError, match="must be non-negative"):
        register_spherical_maps(
            points,
            points,
            src_features=feature,
            dst_features=feature,
            correspondence_feature_weight=-1.0,
        )
