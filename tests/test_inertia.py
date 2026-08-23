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


def test_experimental_axis_permutations_are_24_unique_proper_rotations():
    rng = np.random.default_rng(43)
    source = rng.normal(size=(240, 3))
    source /= np.linalg.norm(source, axis=1)[:, None]
    weights = np.exp(source[:, 0] - 0.4 * source[:, 1] + 0.2 * source[:, 2])

    default = register_weighted_sphere(source, source, weights, weights)
    explicit_default = register_weighted_sphere(
        source,
        source,
        weights,
        weights,
        experimental_axis_permutation_candidates=False,
    )
    expanded = register_weighted_sphere(
        source,
        source,
        weights,
        weights,
        experimental_axis_permutation_candidates=True,
    )

    assert default.candidate_rotations.shape == (4, 3, 3)
    assert np.array_equal(
        default.candidate_rotations, explicit_default.candidate_rotations
    )
    assert np.array_equal(default.candidate_scores, explicit_default.candidate_scores)
    assert expanded.candidate_rotations.shape == (24, 3, 3)
    assert np.allclose(np.linalg.det(expanded.candidate_rotations), 1.0)
    rounded = np.round(expanded.candidate_rotations.reshape(24, -1), decimals=12)
    assert len(np.unique(rounded, axis=0)) == 24
    for rotation_candidate in default.candidate_rotations:
        assert np.any(
            np.linalg.norm(
                expanded.candidate_rotations - rotation_candidate, axis=(1, 2)
            )
            < 1e-12
        )


def test_adaptive_scoring_uses_deterministic_nearest_fallback():
    rng = np.random.default_rng(23)
    source = rng.normal(size=(200, 3))
    source /= np.linalg.norm(source, axis=1)[:, None]
    weights = rng.random(200)
    expected = rotation(0.6)
    target = source @ expected.T
    result = register_weighted_sphere(
        source,
        target,
        weights,
        weights,
        score_mode="adaptive",
        adaptive_margin_tolerance=float("inf"),
        nearest_score_samples=64,
    )
    assert result.score_mode_used == "nearest fallback"
    assert np.linalg.norm(result.rotation - expected) < 1e-10


def test_continuous_charge_coverage_selects_the_exact_rotation():
    rng = np.random.default_rng(29)
    source = rng.normal(size=(600, 3))
    source /= np.linalg.norm(source, axis=1)[:, None]
    weights = np.exp(1.4 * source[:, 0] - 0.8 * source[:, 1])
    expected = rotation(0.73)
    target = source @ expected.T

    result = register_weighted_sphere(
        source,
        target,
        weights,
        weights,
        score_mode="coverage",
        nearest_score_samples=256,
    )

    assert result.score_mode_used == "symmetric continuous-charge coverage"
    assert np.linalg.norm(result.rotation - expected) < 1e-10
    assert result.candidate_margin > 0.01


def test_ambiguous_coverage_uses_deterministic_moment_fallback():
    rng = np.random.default_rng(37)
    source = rng.normal(size=(400, 3))
    source /= np.linalg.norm(source, axis=1)[:, None]
    weights = np.exp(source[:, 0] + 0.4 * source[:, 1] * source[:, 2])
    expected = rotation(0.41)
    result = register_weighted_sphere(
        source,
        source @ expected.T,
        weights,
        weights,
        score_mode="coverage",
        coverage_margin_tolerance=float("inf"),
        moment_fallback_margin_tolerance=0.0,
    )
    assert result.score_mode_used == (
        "confident moments fallback after ambiguous continuous-charge coverage"
    )
    assert np.linalg.norm(result.rotation - expected) < 1e-10


def test_ambiguous_moment_fallback_retains_charge_coverage():
    rng = np.random.default_rng(41)
    source = rng.normal(size=(400, 3))
    source /= np.linalg.norm(source, axis=1)[:, None]
    weights = np.exp(0.9 * source[:, 0] - 0.3 * source[:, 2])
    expected = rotation(0.52)
    result = register_weighted_sphere(
        source,
        source @ expected.T,
        weights,
        weights,
        score_mode="coverage",
        coverage_margin_tolerance=float("inf"),
        moment_fallback_margin_tolerance=float("inf"),
    )
    assert result.score_mode_used == (
        "continuous-charge coverage retained because both selectors are ambiguous"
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
