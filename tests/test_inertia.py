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


def test_severe_collapse_paired_sign_requires_sparse_and_dense_consensus():
    edge = np.asarray([1.09, 2.0, 2.0, 1.0])
    sparse = np.asarray([0.80, 2.0, 2.0, 1.0])
    dense = np.asarray([0.64, 2.0, 2.0, 1.0])
    area = np.asarray([1.11, 2.0, 2.0, 1.0])
    cycle = np.asarray([0.86, 0.1, 0.1, 1.0])

    selected = registration_module._surface_collapse_paired_candidate(
        3, edge, sparse, dense, area, cycle
    )
    assert selected == 0

    sparse[0] = 0.82
    vetoed = registration_module._surface_collapse_paired_candidate(
        3, edge, sparse, dense, area, cycle
    )
    assert vetoed is None


def test_severe_collapse_charge_area_restores_only_strong_charge_consensus():
    charge = np.asarray([1.0, 2.0, 2.0, 0.89])
    edge = np.asarray([1.0, 2.0, 2.0, 1.09])
    area = np.asarray([1.0, 2.0, 2.0, 0.97])
    cycle = np.asarray([1.0, 0.1, 0.1, 0.86])

    selected = registration_module._surface_collapse_charge_area_candidate(
        0, charge, edge, area, cycle
    )
    assert selected == 3

    charge[3] = 0.91
    vetoed = registration_module._surface_collapse_charge_area_candidate(
        0, charge, edge, area, cycle
    )
    assert vetoed is None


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

    audited = replace(current, surface_conflict_rescue_evaluated=True)

    def fail_if_retried(*args, **kwargs):
        raise AssertionError("a moderate-band surface audit must end dispatch")

    monkeypatch.setattr(
        registration_module, "_symmetric_descriptor_rotation", fail_if_retried
    )
    unchanged, dispatch_ended = registration_module._symmetric_cycle_retry(
        alignment,
        points,
        points,
        points[:, 0],
        points[:, 0],
        1.0,
        0.7,
        candidates[0],
        audited,
        collapsed,
        1.0 / 3.0,
        shared_sampling_eligible=True,
    )
    assert np.array_equal(unchanged, candidates[0])
    assert dispatch_ended is not None
    assert dispatch_ended.observed_unique_target_fraction == pytest.approx(1 / 24)
    assert dispatch_ended.symmetric_cycle_retry_shared_sampling_eligible is True
    assert dispatch_ended.symmetric_cycle_retry_activated is False

    cycle_scores = np.asarray([0.1, 0.85, 0.9, 0.4])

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

    edge_scores = np.asarray([1.1, 0.98, 0.99, 1.2])
    procrustes_scores = np.asarray([1.0, 0.7, 1.0, 0.9])
    sparse_procrustes_scores = np.asarray([1.0, 0.4, 1.0, 1.0])
    area_scores = np.asarray([1.0, 0.5, 1.0, 1.0])

    def fake_surface_scores(*args):
        return edge_scores, procrustes_scores

    def fake_sampling_scores(*args):
        return sparse_procrustes_scores, area_scores

    monkeypatch.setattr(
        registration_module, "_surface_geometry_sign_scores", fake_surface_scores
    )
    monkeypatch.setattr(
        registration_module, "_surface_sampling_sign_scores", fake_sampling_scores
    )
    faces = np.asarray([[0, 1, 2]])
    geometry_selected, geometry_diagnostic = (
        registration_module._symmetric_cycle_retry(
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
            source_surface_vertices=points,
            target_surface_vertices=points,
            source_faces=faces,
            target_faces=faces,
        )
    )

    assert np.array_equal(geometry_selected, candidates[1])
    assert geometry_diagnostic is not None
    assert geometry_diagnostic.pre_geometry_guard_selected_candidate_index == 2
    assert geometry_diagnostic.surface_geometry_guard_proposed_candidate_index == 1
    assert geometry_diagnostic.surface_geometry_guard_evaluated is True
    assert geometry_diagnostic.surface_geometry_guard_switched is True
    assert geometry_diagnostic.surface_geometry_guard_area_ratio == 0.95
    assert np.array_equal(
        geometry_diagnostic.candidate_surface_edge_scores, edge_scores
    )
    assert np.array_equal(
        geometry_diagnostic.candidate_surface_procrustes_scores,
        procrustes_scores,
    )
    assert np.array_equal(
        geometry_diagnostic.candidate_surface_sparse_procrustes_scores,
        sparse_procrustes_scores,
    )
    assert np.array_equal(
        geometry_diagnostic.candidate_surface_area_scores, area_scores
    )
    assert (
        geometry_diagnostic.pre_surface_sampling_guard_selected_candidate_index
        == 1
    )
    assert geometry_diagnostic.surface_sampling_guard_proposed_candidate_index == 1
    assert geometry_diagnostic.surface_sampling_guard_evaluated is True
    assert geometry_diagnostic.surface_sampling_guard_switched is False
    assert geometry_diagnostic.surface_sampling_area_ratio == 0.95

    area_scores = np.asarray([1.0, 0.96, 1.0, 1.0])
    area_vetoed, area_veto_diagnostic = (
        registration_module._symmetric_cycle_retry(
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
            source_surface_vertices=points,
            target_surface_vertices=points,
            source_faces=faces,
            target_faces=faces,
        )
    )
    assert np.array_equal(area_vetoed, candidates[2])
    assert area_veto_diagnostic is not None
    assert area_veto_diagnostic.surface_geometry_guard_proposed_candidate_index == 1
    assert area_veto_diagnostic.surface_geometry_guard_switched is False
    assert area_veto_diagnostic.surface_sampling_guard_proposed_candidate_index == 1
    assert area_veto_diagnostic.surface_sampling_guard_switched is False

    cycle_scores = np.asarray([0.86, 0.80, 1.0, 0.95])
    edge_scores = np.asarray([1.0, 0.98, 1.1, 0.99])
    procrustes_scores = np.asarray([0.45, 1.0, 1.0, 0.5])
    sparse_procrustes_scores = np.asarray([0.4, 1.0, 1.0, 0.5])
    area_scores = np.asarray([0.5, 1.0, 1.0, 0.6])
    sampling_selected, sampling_diagnostic = (
        registration_module._symmetric_cycle_retry(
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
            source_surface_vertices=points,
            target_surface_vertices=points,
            source_faces=faces,
            target_faces=faces,
        )
    )

    assert np.array_equal(sampling_selected, candidates[0])
    assert sampling_diagnostic is not None
    assert sampling_diagnostic.pre_geometry_guard_selected_candidate_index == 2
    assert sampling_diagnostic.surface_geometry_guard_proposed_candidate_index == 3
    assert sampling_diagnostic.surface_geometry_guard_switched is True
    assert (
        sampling_diagnostic.pre_surface_sampling_guard_selected_candidate_index
        == 3
    )
    assert sampling_diagnostic.surface_sampling_guard_proposed_candidate_index == 0
    assert sampling_diagnostic.surface_sampling_guard_switched is True

    area_scores = np.asarray([0.58, 1.0, 1.0, 0.6])
    sampling_vetoed, sampling_veto_diagnostic = (
        registration_module._symmetric_cycle_retry(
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
            source_surface_vertices=points,
            target_surface_vertices=points,
            source_faces=faces,
            target_faces=faces,
        )
    )
    assert np.array_equal(sampling_vetoed, candidates[3])
    assert sampling_veto_diagnostic is not None
    assert sampling_veto_diagnostic.surface_geometry_guard_switched is True
    assert sampling_veto_diagnostic.surface_sampling_guard_proposed_candidate_index == 0
    assert sampling_veto_diagnostic.surface_sampling_guard_switched is False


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


def test_moderate_surface_conflict_rescue_reuses_directional_candidates(monkeypatch):
    rng = np.random.default_rng(617)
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
    charge_scores = np.asarray([0.3, 0.1, 0.4, 0.2])
    angular_medians = np.asarray([0.5, 0.5, 0.4, 0.6])
    moderate_map = np.arange(len(points), dtype=np.int64) % 16

    def candidate_index(candidate):
        return int(np.argmin(np.linalg.norm(candidates - candidate, axis=(1, 2))))

    def fake_refinement(source, target, candidate, *args):
        return candidate, registration_module.RotationRefinement(
            fraction=0.7,
            correspondence_count=len(source),
            retained_count=28,
            descriptor_residual_threshold=0.1,
            angular_update=0.0,
        )

    def fake_correspondences(source, target, candidate, *args):
        index = candidate_index(candidate)
        return (
            moderate_map.copy(),
            np.full(len(source), angular_medians[index]),
            moderate_map.copy(),
        )

    def fake_cycle(source, target, candidate, **kwargs):
        return moderate_map, moderate_map, (0.4, 0.4, 0.4, 0.4)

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
    intrinsic = np.asarray([1.0, 1.0, 0.95, 0.8])
    one_ring = np.asarray([1.0, 1.0, 0.95, 0.9])
    descriptor = np.asarray([1.0, 1.0, 0.9, 1.3])
    surface_edge = np.asarray([1.0, 1.0, 0.9, 1.02])
    surface_procrustes = np.asarray([1.0, 1.0, 0.9, 0.9])
    sparse_surface_procrustes = np.asarray([1.0, 1.0, 0.9, 0.9])
    surface_area = np.asarray([1.0, 1.0, 0.9, 0.9])
    monkeypatch.setattr(
        registration_module,
        "_surface_conflict_sign_scores",
        lambda *args: (
            intrinsic,
            one_ring,
            descriptor,
            surface_edge,
            surface_procrustes,
            sparse_surface_procrustes,
            surface_area,
        ),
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
        score_source=points,
        score_target=points,
        score_source_weights=np.full(len(points), 1.0 / len(points)),
        score_target_weights=np.full(len(points), 1.0 / len(points)),
        score_source_features=points[:, 0],
        score_target_features=points[:, 0],
        score_feature_weight=0.25,
        trim_fraction=1.0,
        score_measure="synthetic point charge",
        shared_sampling_eligible=True,
        source_surface_vertices=points,
        target_surface_vertices=points,
        source_faces=np.asarray([[0, 1, 2]]),
        target_faces=np.asarray([[0, 1, 2]]),
        surface_conflict_rescue_minimum_unique_fraction=1.0 / 3.0,
        surface_conflict_rescue_unique_fraction=0.45,
    )

    assert np.array_equal(selected, candidates[3])
    assert diagnostic is not None
    assert diagnostic.pre_surface_conflict_rescue_selected_candidate_index == 1
    assert diagnostic.surface_conflict_rescue_proposed_candidate_index == 3
    assert diagnostic.surface_conflict_rescue_observed_unique_target_fraction == 0.4
    assert diagnostic.surface_conflict_rescue_evaluated is True
    assert diagnostic.surface_conflict_rescue_switched is True
    assert diagnostic.surface_conflict_rescue_path == "balanced_surface_evidence"
    assert diagnostic.surface_conflict_selector_version == "v5-near-collapse-sparse"
    assert diagnostic.surface_conflict_v1_path == "legacy_dense_guard"
    assert diagnostic.surface_conflict_v2_path == "balanced_surface_evidence"
    assert diagnostic.surface_conflict_observed_unique_target_ratio == 1.0
    assert np.array_equal(diagnostic.candidate_surface_intrinsic_edge_scores, intrinsic)
    assert np.array_equal(
        diagnostic.candidate_symmetric_descriptor_residual_scores, descriptor
    )
    assert np.array_equal(diagnostic.candidate_surface_area_scores, surface_area)

    clear_alignment = replace(alignment, candidate_margin=6e-3)
    clear_selected, clear_diagnostic = (
        registration_module._refine_rotation_candidates(
            clear_alignment,
            points,
            points,
            points[:, 0],
            points[:, 0],
            1.0,
            0.7,
            1e-3,
            score_source=points,
            score_target=points,
            score_source_weights=np.full(len(points), 1.0 / len(points)),
            score_target_weights=np.full(len(points), 1.0 / len(points)),
            score_source_features=points[:, 0],
            score_target_features=points[:, 0],
            score_feature_weight=0.25,
            trim_fraction=1.0,
            score_measure="synthetic point charge",
            shared_sampling_eligible=True,
            source_surface_vertices=points,
            target_surface_vertices=points,
            source_faces=np.asarray([[0, 1, 2]]),
            target_faces=np.asarray([[0, 1, 2]]),
            surface_conflict_rescue_minimum_unique_fraction=1.0 / 3.0,
            surface_conflict_rescue_unique_fraction=0.45,
        )
    )

    assert np.array_equal(clear_selected, candidates[3])
    assert clear_diagnostic is not None
    assert clear_diagnostic.initial_candidate_index == 0
    assert clear_diagnostic.pre_surface_conflict_rescue_selected_candidate_index == 0
    assert clear_diagnostic.surface_conflict_rescue_evaluated is True
    assert clear_diagnostic.surface_conflict_rescue_switched is True

    descriptor = np.asarray([1.0, 1.0, 0.9, 1.1])
    angular_medians = np.asarray([0.5, 0.5, 0.4, 0.46])
    surface_edge = np.asarray([1.0, 1.0, 0.9, 0.99])
    surface_procrustes = np.asarray([1.0, 1.0, 0.9, 0.95])
    sparse_surface_procrustes = np.asarray([1.0, 1.0, 0.9, 0.95])
    consensus_selected, consensus_diagnostic = (
        registration_module._refine_rotation_candidates(
            alignment,
            points,
            points,
            points[:, 0],
            points[:, 0],
            1.0,
            0.7,
            1e-3,
            score_source=points,
            score_target=points,
            score_source_weights=np.full(len(points), 1.0 / len(points)),
            score_target_weights=np.full(len(points), 1.0 / len(points)),
            score_source_features=points[:, 0],
            score_target_features=points[:, 0],
            score_feature_weight=0.25,
            trim_fraction=1.0,
            score_measure="synthetic point charge",
            shared_sampling_eligible=True,
            source_surface_vertices=points,
            target_surface_vertices=points,
            source_faces=np.asarray([[0, 1, 2]]),
            target_faces=np.asarray([[0, 1, 2]]),
            surface_conflict_rescue_minimum_unique_fraction=1.0 / 3.0,
            surface_conflict_rescue_unique_fraction=0.45,
        )
    )

    assert np.array_equal(consensus_selected, candidates[3])
    assert consensus_diagnostic is not None
    assert consensus_diagnostic.surface_conflict_rescue_switched is True
    assert (
        consensus_diagnostic.surface_conflict_rescue_path
        == "balanced_surface_evidence"
    )
    assert consensus_diagnostic.surface_conflict_v1_path == "legacy_dense_guard"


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


def test_surface_conflict_v3_requires_the_frozen_coverage_budget() -> None:
    scores = {
        "intrinsic": np.asarray([1.0, 0.9, 1.4, 1.5]),
        "one_ring": np.asarray([1.0, 0.9, 1.4, 1.5]),
        "descriptor": np.asarray([1.0, 1.2, 1.4, 1.5]),
        "angular": np.asarray([1.0, 1.0, 1.4, 1.5]),
        "surface_edge": np.asarray([1.0, 1.0, 1.4, 1.5]),
        "sparse_procrustes": np.asarray([1.0, 1.1, 1.4, 1.5]),
        "dense_procrustes": np.asarray([1.0, 0.8, 1.4, 1.5]),
    }

    rejected = registration_module._surface_conflict_rule_v3_decision(
        0,
        **scores,
        unique_target_fractions=np.asarray([1.0, 0.979, 0.8, 0.7]),
    )
    accepted = registration_module._surface_conflict_rule_v3_decision(
        0,
        **scores,
        unique_target_fractions=np.asarray([1.0, 0.98, 0.8, 0.7]),
    )

    assert rejected.v2_path == "strong_dense_conflict"
    assert rejected.selected_path is None
    assert accepted.v2_path == "strong_dense_conflict"
    assert accepted.selected_path == "strong_dense_conflict"


def test_surface_conflict_v4_accepts_sparse_paired_area_without_labels() -> None:
    decision = registration_module._surface_conflict_rule_v4_decision(
        0,
        intrinsic=np.asarray([1.0, 2.0, 2.0, 0.97]),
        one_ring=np.asarray([1.2, 2.0, 2.0, 1.16]),
        descriptor=np.asarray([1.0, 2.0, 2.0, 1.0]),
        angular=np.asarray([1.0, 2.0, 2.0, 0.9]),
        surface_edge=np.asarray([1.0, 2.0, 2.0, 1.0]),
        sparse_procrustes=np.asarray([1.0, 2.0, 2.0, 1.1]),
        dense_procrustes=np.asarray([1.0, 2.0, 2.0, 1.1]),
        area=np.asarray([1.0, 2.0, 2.0, 0.99]),
        unique_target_fractions=np.asarray([1.0, 0.8, 0.8, 0.96]),
        observed_unique_target_fraction=0.40,
    )

    assert decision.proposal == 3
    assert decision.selected_path == "paired_sparse_area_consensus"
    assert decision.unique_target_ratio == pytest.approx(0.96)


def test_surface_conflict_v5_accepts_near_collapse_sparse_core() -> None:
    decision = registration_module._surface_conflict_rule_v5_decision(
        0,
        intrinsic=np.asarray([1.0, 2.0, 2.0, 0.94]),
        one_ring=np.asarray([1.0, 2.0, 2.0, 0.94]),
        descriptor=np.asarray([1.0, 2.0, 2.0, 1.0]),
        angular=np.asarray([1.0, 2.0, 2.0, 0.9]),
        surface_edge=np.asarray([1.0, 2.0, 2.0, 1.01]),
        sparse_procrustes=np.asarray([1.0, 2.0, 2.0, 0.70]),
        dense_procrustes=np.asarray([1.0, 2.0, 2.0, 0.70]),
        area=np.asarray([1.0, 2.0, 2.0, 0.99]),
        unique_target_fractions=np.asarray([1.0, 0.7, 0.7, 0.82]),
        observed_unique_target_fraction=0.34,
    )

    assert decision.proposal == 3
    assert decision.selected_path == "paired_near_collapse_sparse_core"


def test_surface_conflict_v4_rejects_area_worse_paired_control() -> None:
    decision = registration_module._surface_conflict_rule_v4_decision(
        0,
        intrinsic=np.asarray([1.0, 2.0, 2.0, 0.97]),
        one_ring=np.asarray([1.2, 2.0, 2.0, 1.16]),
        descriptor=np.asarray([1.0, 2.0, 2.0, 1.0]),
        angular=np.asarray([1.0, 2.0, 2.0, 0.9]),
        surface_edge=np.asarray([1.0, 2.0, 2.0, 1.0]),
        sparse_procrustes=np.asarray([1.0, 2.0, 2.0, 1.1]),
        dense_procrustes=np.asarray([1.0, 2.0, 2.0, 1.1]),
        area=np.asarray([1.0, 2.0, 2.0, 1.001]),
        unique_target_fractions=np.asarray([1.0, 0.8, 0.8, 0.96]),
        observed_unique_target_fraction=0.40,
    )

    assert decision.selected_path is None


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
