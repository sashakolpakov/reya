from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.spatial import cKDTree

from reya import mobius_transform, register_spherical_maps, register_weighted_sphere
from reya import inertia as inertia_module
from reya import registration as registration_module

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


def test_cycle_coverage_rewards_inverse_bijections_and_penalizes_collapse():
    bijection = registration_module._cycle_coverage(
        np.asarray([2, 0, 1]), np.asarray([1, 2, 0])
    )
    collapsed = registration_module._cycle_coverage(
        np.asarray([0, 0, 0]), np.asarray([0, 0, 0])
    )

    assert bijection == pytest.approx((1.0, 1.0, 1.0, 1.0))
    assert collapsed == pytest.approx((1.0 / 3.0,) * 4)


def test_shared_sampling_connectivity_ignores_face_order_and_winding():
    source = np.asarray([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
    reordered = np.asarray([[2, 3, 1], [3, 2, 0], [1, 0, 3], [2, 1, 0]])
    changed = reordered.copy()
    changed[0] = [0, 1, 3]

    assert registration_module._same_sampling_connectivity(source, reordered, 4, 4)
    assert not registration_module._same_sampling_connectivity(source, changed, 4, 4)
    assert not registration_module._same_sampling_connectivity(source, reordered, 4, 5)


def test_symmetric_cycle_retry_requires_shared_sampling_and_uses_cycle_score(
    monkeypatch,
):
    rng = np.random.default_rng(716)
    points = rng.normal(size=(24, 3))
    points /= np.linalg.norm(points, axis=1)[:, None]
    candidates = np.asarray([rotation(value) for value in (0.0, 0.2, 0.4, 0.6)])
    alignment = inertia_module.InertiaAlignment(
        rotation=candidates[0],
        candidate_rotations=candidates,
        score_mode="nearest",
        selected_candidate_index=0,
        candidate_scores=np.arange(4.0),
        moment_candidate_scores=np.arange(4.0),
        nearest_candidate_scores=np.arange(4.0),
        source_eigenvalues=np.arange(3.0),
        target_eigenvalues=np.arange(3.0),
        source_eigengap=0.1,
        target_eigengap=0.1,
        candidate_margin=0.1,
    )
    current = registration_module.RotationRefinement(
        fraction=0.7,
        correspondence_count=len(points),
        retained_count=17,
        descriptor_residual_threshold=0.1,
        angular_update=0.0,
        initial_candidate_index=0,
        selected_candidate_index=0,
    )
    collapsed = np.zeros(len(points), dtype=np.int64)

    unrefined, missing_diagnostic = registration_module._symmetric_cycle_retry(
        alignment,
        points,
        points,
        None,
        None,
        0.0,
        0.0,
        candidates[0],
        None,
        collapsed,
        1.0 / 3.0,
        shared_sampling_eligible=False,
    )
    assert np.array_equal(unrefined, candidates[0])
    assert missing_diagnostic is None
    with pytest.raises(ValueError, match="activated symmetric cycle retry"):
        registration_module._symmetric_cycle_retry(
            alignment,
            points,
            points,
            None,
            None,
            0.0,
            0.0,
            candidates[0],
            None,
            collapsed,
            1.0 / 3.0,
            shared_sampling_eligible=True,
        )

    unchanged, ineligible = registration_module._symmetric_cycle_retry(
        alignment,
        points,
        points,
        points[:, 0],
        points[:, 0],
        1.0,
        0.7,
        candidates[0],
        current,
        collapsed,
        1.0 / 3.0,
        shared_sampling_eligible=False,
    )
    assert np.array_equal(unchanged, candidates[0])
    assert ineligible is not None
    assert ineligible.observed_unique_target_fraction == pytest.approx(1 / 24)
    assert ineligible.symmetric_cycle_retry_shared_sampling_eligible is False
    assert ineligible.symmetric_cycle_retry_activated is False

    cycle_scores = np.asarray([0.1, 0.2, 0.9, 0.4])

    def candidate_index(candidate):
        return int(np.argmin(np.linalg.norm(candidates - candidate, axis=(1, 2))))

    def fake_refinement(source, target, candidate, *args):
        return candidate, replace(current, angular_update=0.01 * candidate_index(candidate))

    def fake_correspondences(source, target, candidate, *args):
        index = candidate_index(candidate)
        return collapsed, np.full(len(source), 0.1 + index), collapsed

    def fake_cycle(source, target, candidate, **kwargs):
        score = cycle_scores[candidate_index(candidate)]
        return collapsed, collapsed, (0.5, 0.5, 0.5, score)

    monkeypatch.setattr(
        registration_module, "_symmetric_descriptor_rotation", fake_refinement
    )
    monkeypatch.setattr(
        registration_module, "_feature_correspondences", fake_correspondences
    )
    monkeypatch.setattr(
        registration_module, "_bidirectional_correspondence_diagnostics", fake_cycle
    )
    selected, diagnostic = registration_module._symmetric_cycle_retry(
        alignment,
        points,
        points,
        points[:, 0],
        points[:, 0],
        1.0,
        0.7,
        candidates[0],
        current,
        collapsed,
        1.0 / 3.0,
        shared_sampling_eligible=True,
    )

    assert np.array_equal(selected, candidates[2])
    assert diagnostic is not None
    assert diagnostic.pre_retry_selected_candidate_index == 0
    assert diagnostic.selected_candidate_index == 2
    assert diagnostic.symmetric_cycle_retry_shared_sampling_eligible is True
    assert diagnostic.symmetric_cycle_retry_activated is True
    assert diagnostic.candidate_cycle_scores is not None
    assert np.array_equal(diagnostic.candidate_cycle_scores, cycle_scores)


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
    assert result.candidate_rotations.shape == (4, 3, 3)
    assert np.all(np.linalg.det(result.candidate_rotations) > 0.0)
    assert np.array_equal(
        result.rotation, result.candidate_rotations[result.selected_candidate_index]
    )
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


def test_descriptor_consistent_rotation_refinement_is_permutation_invariant():
    rng = np.random.default_rng(58)
    source = rng.normal(size=(160, 3))
    source /= np.linalg.norm(source, axis=1)[:, None]
    expected = rotation()
    target_order = rng.permutation(len(source))
    inverse = np.argsort(target_order)
    target = (source @ expected.T)[target_order]
    feature = np.linspace(-20.0, 20.0, len(source))
    target_feature = feature[target_order]
    initial = rotation(0.17) @ expected

    refined, diagnostic = registration_module._descriptor_consistent_rotation(
        source,
        target,
        initial,
        feature,
        target_feature,
        100.0,
        1.0,
    )
    source_order = rng.permutation(len(source))
    reordered, _ = registration_module._descriptor_consistent_rotation(
        source[source_order],
        target,
        initial,
        feature[source_order],
        target_feature,
        100.0,
        1.0,
    )

    assert diagnostic is not None
    assert diagnostic.retained_count == len(source)
    assert np.allclose(refined, expected, atol=1e-12)
    assert np.allclose(reordered, expected, atol=1e-12)
    selected = cKDTree(target).query(source @ refined.T)[1]
    assert np.array_equal(selected, inverse)


def test_refined_charge_score_can_rescue_the_wrong_initial_sign_candidate():
    rng = np.random.default_rng(612)
    source = rng.normal(size=(500, 3))
    source /= np.linalg.norm(source, axis=1)[:, None]
    expected = rotation(0.61)
    target_order = rng.permutation(len(source))
    target = (source @ expected.T)[target_order]
    source_feature = (
        1.4 * source[:, 0]
        + 0.8 * source[:, 1] * source[:, 2]
        + 0.2 * source[:, 2] ** 3
    )
    target_feature = source_feature[target_order]
    source_weights = np.exp(0.5 * source_feature)
    target_weights = source_weights[target_order]
    flips = [
        np.diag(signs)
        for signs in ((-1, -1, 1), (-1, 1, -1), (1, -1, -1), (1, 1, 1))
    ]
    candidates = np.asarray([flip @ expected for flip in flips])
    alignment = inertia_module.InertiaAlignment(
        rotation=candidates[0],
        candidate_rotations=candidates,
        score_mode="nearest",
        selected_candidate_index=0,
        candidate_scores=np.arange(4.0),
        moment_candidate_scores=np.arange(4.0),
        nearest_candidate_scores=np.arange(4.0),
        source_eigenvalues=np.arange(3.0),
        target_eigenvalues=np.arange(3.0),
        source_eigengap=0.1,
        target_eigengap=0.1,
        candidate_margin=0.1,
    )

    refined, diagnostic = registration_module._refine_rotation_candidates(
        alignment,
        source,
        target,
        source_feature,
        target_feature,
        1.0,
        0.7,
        1.0,
        score_source=source,
        score_target=target,
        score_source_weights=source_weights,
        score_target_weights=target_weights,
        score_source_features=source_feature,
        score_target_features=target_feature,
        score_feature_weight=0.25,
        trim_fraction=1.0,
        score_measure="synthetic point charge",
    )

    assert diagnostic is not None
    assert diagnostic.initial_candidate_index == 0
    assert diagnostic.selected_candidate_index == 3
    assert diagnostic.candidate_scores is not None
    assert diagnostic.candidate_scores[3] < 1e-20
    assert np.allclose(refined, expected, atol=1e-12)

    _, clear_margin_diagnostic = registration_module._refine_rotation_candidates(
        alignment,
        source,
        target,
        source_feature,
        target_feature,
        1.0,
        0.7,
        1e-3,
        score_source=source,
        score_target=target,
        score_source_weights=source_weights,
        score_target_weights=target_weights,
        score_source_features=source_feature,
        score_target_features=target_feature,
        score_feature_weight=0.25,
        trim_fraction=1.0,
        score_measure="synthetic point charge",
    )
    assert clear_margin_diagnostic is not None
    assert clear_margin_diagnostic.selected_candidate_index == 0
    assert clear_margin_diagnostic.candidate_scores is None

    recovery_alignment = replace(alignment, candidate_margin=3e-3)
    recovered, recovery_diagnostic = registration_module._refine_rotation_candidates(
        recovery_alignment,
        source,
        target,
        source_feature,
        target_feature,
        1.0,
        0.7,
        1e-3,
        candidate_recovery_margin=5e-3,
        candidate_recovery_ratio=0.75,
        score_source=source,
        score_target=target,
        score_source_weights=source_weights,
        score_target_weights=target_weights,
        score_source_features=source_feature,
        score_target_features=target_feature,
        score_feature_weight=0.25,
        trim_fraction=1.0,
        score_measure="synthetic point charge",
    )
    assert recovery_diagnostic is not None
    assert recovery_diagnostic.initial_candidate_index == 0
    assert recovery_diagnostic.selected_candidate_index == 3
    assert recovery_diagnostic.candidate_angular_medians is not None
    assert recovery_diagnostic.candidate_recovery_ratio == pytest.approx(0.0)
    assert recovery_diagnostic.selection_policy == (
        "robust angular-gated recovery by maximum bidirectional cycle "
        "coverage with angular tie-break"
    )
    assert np.allclose(recovered, expected, atol=1e-12)


def test_tight_margin_uses_charge_when_cycle_coverage_disagrees(monkeypatch):
    rng = np.random.default_rng(615)
    points = rng.normal(size=(40, 3))
    points /= np.linalg.norm(points, axis=1)[:, None]
    candidates = np.asarray([rotation(value) for value in (0.0, 0.2, 0.4, 0.6)])
    alignment = inertia_module.InertiaAlignment(
        rotation=candidates[0],
        candidate_rotations=candidates,
        score_mode="nearest",
        selected_candidate_index=0,
        candidate_scores=np.arange(4.0),
        moment_candidate_scores=np.arange(4.0),
        nearest_candidate_scores=np.arange(4.0),
        source_eigenvalues=np.arange(3.0),
        target_eigenvalues=np.arange(3.0),
        source_eigengap=0.1,
        target_eigengap=0.1,
        candidate_margin=5e-4,
    )
    charge_scores = np.asarray([0.2, 0.1, 0.3, 0.4])
    cycle_scores = np.asarray([0.1, 0.2, 0.9, 0.4])

    def candidate_index(candidate):
        return int(np.argmin(np.linalg.norm(candidates - candidate, axis=(1, 2))))

    def fake_refinement(
        source,
        target,
        candidate,
        source_features,
        target_features,
        feature_weight,
        fraction,
    ):
        return candidate, registration_module.RotationRefinement(
            fraction=fraction,
            correspondence_count=len(source),
            retained_count=28,
            descriptor_residual_threshold=0.1,
            angular_update=0.0,
        )

    def fake_correspondences(
        source,
        target,
        candidate,
        source_features,
        target_features,
        feature_weight,
    ):
        return (
            np.zeros(len(source), dtype=np.int64),
            np.full(len(source), 0.5),
            np.zeros(len(source), dtype=np.int64),
        )

    def fake_cycle(source, target, candidate, **kwargs):
        score = cycle_scores[candidate_index(candidate)]
        return (
            np.zeros(len(source), dtype=np.int64),
            np.zeros(len(target), dtype=np.int64),
            (0.5, 0.5, 0.5, score),
        )

    monkeypatch.setattr(
        registration_module, "_descriptor_consistent_rotation", fake_refinement
    )
    monkeypatch.setattr(
        registration_module, "_feature_correspondences", fake_correspondences
    )
    monkeypatch.setattr(
        registration_module, "_bidirectional_correspondence_diagnostics", fake_cycle
    )
    monkeypatch.setattr(
        registration_module,
        "_symmetric_rotation_score",
        lambda source, target, candidate, *args: charge_scores[
            candidate_index(candidate)
        ],
    )

    selected, diagnostic = registration_module._refine_rotation_candidates(
        alignment,
        points,
        points,
        points[:, 0],
        points[:, 0],
        1.0,
        0.7,
        1e-3,
        candidate_recovery_margin=5e-3,
        candidate_recovery_ratio=0.75,
        score_source=points,
        score_target=points,
        score_source_weights=np.full(len(points), 1.0 / len(points)),
        score_target_weights=np.full(len(points), 1.0 / len(points)),
        score_source_features=points[:, 0],
        score_target_features=points[:, 0],
        score_feature_weight=0.25,
        trim_fraction=1.0,
        score_measure="synthetic point charge",
    )

    assert diagnostic is not None
    assert diagnostic.selected_candidate_index == 1
    assert diagnostic.selection_policy == "minimum continuous symmetric charge score"
    assert diagnostic.candidate_cycle_scores is not None
    assert diagnostic.candidate_cycle_scores[2] > diagnostic.candidate_cycle_scores[1]
    assert np.array_equal(selected, candidates[1])

    cycle_selected, cycle_diagnostic = (
        registration_module._refine_rotation_candidates(
            alignment,
            points,
            points,
            points[:, 0],
            points[:, 0],
            1.0,
            0.7,
            1e-3,
            candidate_recovery_margin=5e-3,
            candidate_recovery_ratio=0.75,
            candidate_rescore_policy="shared-sampling-cycle",
            score_source=points,
            score_target=points,
            score_source_weights=np.full(len(points), 1.0 / len(points)),
            score_target_weights=np.full(len(points), 1.0 / len(points)),
            score_source_features=points[:, 0],
            score_target_features=points[:, 0],
            score_feature_weight=0.25,
            trim_fraction=1.0,
            score_measure="synthetic point charge",
        )
    )
    assert cycle_diagnostic is not None
    assert cycle_diagnostic.selected_candidate_index == 2
    assert cycle_diagnostic.selection_policy == (
        "maximum bidirectional cycle coverage with continuous symmetric "
        "charge score tie-break"
    )
    assert np.array_equal(cycle_selected, candidates[2])


def test_invalid_rotation_refinement_fraction_is_rejected():
    rng = np.random.default_rng(59)
    points = rng.normal(size=(20, 3))
    points /= np.linalg.norm(points, axis=1)[:, None]
    with pytest.raises(ValueError, match="rotation_refinement_fraction"):
        registration_module._descriptor_consistent_rotation(
            points,
            points,
            np.eye(3),
            points[:, 0],
            points[:, 0],
            1.0,
            1.01,
        )


def test_angular_recovery_requires_the_registered_improvement_ratio(monkeypatch):
    rng = np.random.default_rng(614)
    points = rng.normal(size=(40, 3))
    points /= np.linalg.norm(points, axis=1)[:, None]
    candidates = np.asarray([rotation(value) for value in (0.0, 0.2, 0.4, 0.6)])
    alignment = inertia_module.InertiaAlignment(
        rotation=candidates[0],
        candidate_rotations=candidates,
        score_mode="nearest",
        selected_candidate_index=0,
        candidate_scores=np.arange(4.0),
        moment_candidate_scores=np.arange(4.0),
        nearest_candidate_scores=np.arange(4.0),
        source_eigenvalues=np.arange(3.0),
        target_eigenvalues=np.arange(3.0),
        source_eigengap=0.1,
        target_eigengap=0.1,
        candidate_margin=3e-3,
    )
    angular_medians = np.asarray([0.8, 0.7, 1.0, 1.1])

    def candidate_index(candidate):
        return int(np.argmin(np.linalg.norm(candidates - candidate, axis=(1, 2))))

    def fake_refinement(
        source,
        target,
        candidate,
        source_features,
        target_features,
        feature_weight,
        fraction,
    ):
        return candidate, registration_module.RotationRefinement(
            fraction=fraction,
            correspondence_count=len(source),
            retained_count=28,
            descriptor_residual_threshold=0.1,
            angular_update=0.0,
        )

    def fake_correspondences(
        source,
        target,
        candidate,
        source_features,
        target_features,
        feature_weight,
    ):
        index = candidate_index(candidate)
        median = angular_medians[index]
        return (
            np.zeros(len(source), dtype=np.int64),
            np.full(len(source), median),
            np.zeros(len(source), dtype=np.int64),
        )

    cycle_scores = np.asarray([0.2, 0.9, 0.5, 0.4])

    def fake_cycle(source, target, candidate, **kwargs):
        score = cycle_scores[candidate_index(candidate)]
        return (
            np.zeros(len(source), dtype=np.int64),
            np.zeros(len(target), dtype=np.int64),
            (0.5, 0.5, 0.5, score),
        )

    monkeypatch.setattr(
        registration_module, "_descriptor_consistent_rotation", fake_refinement
    )
    monkeypatch.setattr(
        registration_module,
        "_feature_correspondences",
        fake_correspondences,
    )
    monkeypatch.setattr(
        registration_module, "_bidirectional_correspondence_diagnostics", fake_cycle
    )
    monkeypatch.setattr(
        registration_module, "_symmetric_rotation_score", lambda *args: 1.0
    )

    def refine(ratio):
        return registration_module._refine_rotation_candidates(
            alignment,
            points,
            points,
            points[:, 0],
            points[:, 0],
            1.0,
            0.7,
            1e-3,
            candidate_recovery_margin=5e-3,
            candidate_recovery_ratio=ratio,
            score_source=points,
            score_target=points,
            score_source_weights=np.full(len(points), 1.0 / len(points)),
            score_target_weights=np.full(len(points), 1.0 / len(points)),
            score_source_features=points[:, 0],
            score_target_features=points[:, 0],
            score_feature_weight=0.25,
            trim_fraction=1.0,
            score_measure="synthetic point charge",
        )

    retained, retained_diagnostic = refine(0.75)
    recovered, recovered_diagnostic = refine(0.9)

    assert retained_diagnostic is not None
    assert retained_diagnostic.selected_candidate_index == 0
    assert retained_diagnostic.candidate_recovery_ratio == pytest.approx(0.875)
    assert np.array_equal(retained, candidates[0])
    assert recovered_diagnostic is not None
    assert recovered_diagnostic.selected_candidate_index == 1
    assert np.array_equal(recovered, candidates[1])


def test_negative_candidate_rescore_margin_is_rejected():
    rng = np.random.default_rng(613)
    points = rng.normal(size=(30, 3))
    points /= np.linalg.norm(points, axis=1)[:, None]
    with pytest.raises(ValueError, match="rotation_candidate_rescore_margin"):
        register_spherical_maps(
            points,
            points,
            src_features=points[:, 0],
            dst_features=points[:, 0],
            rotation_candidate_rescore_margin=-1.0,
        )

    with pytest.raises(ValueError, match="rotation_candidate_recovery_margin"):
        register_spherical_maps(
            points,
            points,
            src_features=points[:, 0],
            dst_features=points[:, 0],
            rotation_candidate_recovery_margin=-1.0,
        )

    with pytest.raises(ValueError, match="rotation_candidate_recovery_ratio"):
        register_spherical_maps(
            points,
            points,
            src_features=points[:, 0],
            dst_features=points[:, 0],
            rotation_candidate_recovery_ratio=1.01,
        )

    with pytest.raises(ValueError, match="rotation_candidate_rescore_policy"):
        register_spherical_maps(
            points,
            points,
            src_features=points[:, 0],
            dst_features=points[:, 0],
            rotation_candidate_rescore_policy="unknown",
        )

    with pytest.raises(ValueError, match="equal source and target sample counts"):
        register_spherical_maps(
            points,
            points[:-1],
            src_features=points[:, 0],
            dst_features=points[:-1, 0],
            rotation_candidate_rescore_policy="shared-sampling-cycle",
        )
