from itertools import product

import numpy as np
import pytest
from scipy.spatial import cKDTree

from reya import mobius_transform, register_spherical_maps, register_weighted_sphere
from reya import inertia as inertia_module

from ._meshes import rotation


def _legacy_nearest_candidate_scores(
    source_points,
    target_points,
    source_weights,
    target_weights,
    source_features,
    target_features,
):
    source, source_weights = inertia_module._measure(
        source_points, source_weights, "source"
    )
    target, target_weights = inertia_module._measure(
        target_points, target_weights, "target"
    )
    source_features, target_features = inertia_module._prepare_features(
        source_features,
        target_features,
        len(source),
        len(target),
    )
    _, source_axes = np.linalg.eigh(
        np.einsum("i,ij,ik->jk", source_weights, source, source)
    )
    _, target_axes = np.linalg.eigh(
        np.einsum("i,ij,ik->jk", target_weights, target, target)
    )
    scores = []
    for signs in product((-1.0, 1.0), repeat=3):
        candidate = target_axes @ np.diag(signs) @ source_axes.T
        if np.linalg.det(candidate) <= 0:
            continue
        aligned = source @ candidate.T
        source_query = inertia_module._augmented_coordinates(
            aligned, source_features, 0.7
        )
        target_query = inertia_module._augmented_coordinates(
            target, target_features, 0.7
        )
        forward = cKDTree(target_query).query(source_query)[0] ** 2
        reverse = cKDTree(source_query).query(target_query)[0] ** 2
        scores.append(
            inertia_module._weighted_trimmed_mean(forward, source_weights, 1.0)
            + inertia_module._weighted_trimmed_mean(reverse, target_weights, 1.0)
        )
    return np.asarray(scores)


def test_reused_nearest_trees_match_per_candidate_tree_scores():
    rng = np.random.default_rng(46)
    source = rng.normal(size=(91, 3))
    target = rng.normal(size=(83, 3))
    source_weights = rng.uniform(0.1, 2.0, size=len(source))
    target_weights = rng.uniform(0.1, 2.0, size=len(target))
    source_features = rng.normal(size=(len(source), 2))
    target_features = rng.normal(size=(len(target), 2))

    legacy_scores = _legacy_nearest_candidate_scores(
        source,
        target,
        source_weights,
        target_weights,
        source_features,
        target_features,
    )
    result = register_weighted_sphere(
        source,
        target,
        source_weights,
        target_weights,
        source_features=source_features,
        target_features=target_features,
        feature_weight=0.7,
        trim_fraction=1.0,
        score_mode="nearest",
    )

    assert result.nearest_candidate_scores is not None
    assert np.allclose(
        result.nearest_candidate_scores,
        legacy_scores,
        rtol=1e-13,
        atol=1e-15,
    )
    assert result.selected_candidate_index == int(np.argmin(legacy_scores))


def test_nearest_candidate_scoring_builds_only_two_trees(monkeypatch):
    rng = np.random.default_rng(47)
    source = rng.normal(size=(200, 3))
    target = rng.normal(size=(180, 3))
    source_weights = rng.uniform(0.1, 2.0, size=len(source))
    target_weights = rng.uniform(0.1, 2.0, size=len(target))
    source_features = rng.normal(size=len(source))
    target_features = rng.normal(size=len(target))
    tree_builds = 0
    original_tree = inertia_module.cKDTree

    def counted_tree(*args, **kwargs):
        nonlocal tree_builds
        tree_builds += 1
        return original_tree(*args, **kwargs)

    monkeypatch.setattr(inertia_module, "cKDTree", counted_tree)
    register_weighted_sphere(
        source,
        target,
        source_weights,
        target_weights,
        source_features=source_features,
        target_features=target_features,
        score_mode="nearest",
    )

    assert tree_builds == 2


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
    assert result.alignment.score_mode == "nearest"
    assert result.alignment.nearest_candidate_scores is not None
    assert result.alignment.selected_candidate_index == int(
        np.argmin(result.alignment.candidate_scores)
    )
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


def test_nearest_charge_score_can_reject_a_wrong_moment_sign_candidate():
    rng = np.random.default_rng(1)
    positive = rng.normal(size=(16, 3))
    positive /= np.linalg.norm(positive, axis=1)[:, None]
    points = np.vstack((positive, -positive))
    pair_mass = rng.uniform(0.5, 1.5, size=len(positive))
    pair_mass /= pair_mass.sum()
    source_imbalance = rng.uniform(-0.85, 0.85, size=len(positive))
    target_imbalance = rng.uniform(-0.85, 0.85, size=len(positive))
    source_weights = np.concatenate(
        (
            pair_mass * (1.0 + source_imbalance) / 2.0,
            pair_mass * (1.0 - source_imbalance) / 2.0,
        )
    )
    target_weights = np.concatenate(
        (
            pair_mass * (1.0 + target_imbalance) / 2.0,
            pair_mass * (1.0 - target_imbalance) / 2.0,
        )
    )

    moment = register_weighted_sphere(
        points, points, source_weights, target_weights, score_mode="moments"
    )
    nearest = register_weighted_sphere(
        points, points, source_weights, target_weights, score_mode="nearest"
    )

    assert not np.allclose(moment.rotation, np.eye(3), atol=1e-10)
    assert np.allclose(nearest.rotation, np.eye(3), atol=1e-10)
    assert moment.selected_candidate_index != nearest.selected_candidate_index
    assert nearest.score_mode == "nearest"
    assert np.array_equal(nearest.candidate_scores, nearest.nearest_candidate_scores)
    assert np.allclose(nearest.moment_candidate_scores, moment.candidate_scores)
    assert moment.nearest_candidate_scores is None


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
