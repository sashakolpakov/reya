import numpy as np
import pytest
from scipy import sparse
from scipy.spatial.transform import Rotation

from reya.pointcloud import register_point_clouds


@pytest.mark.parametrize("warp,orientation", [
    ("similarity", "proper"), ("inversion", "proper"), ("inversion", "reflected"),
])
def test_shuffled_cloud_recovers_map_at_unseen_points(warp, orientation):
    rng = np.random.default_rng(172)
    x = rng.normal(size=(121, 3)) * [1.3, 0.7, 1.9]
    order = rng.permutation(len(x))
    rotation = Rotation.from_rotvec([1.5, -0.7, 0.4]).as_matrix()
    pole = [2.2, 1.1, -1.2]

    def transform(points):
        if warp == "inversion":
            q = points - pole
            points = q / np.sum(q**2, axis=1, keepdims=True)
            # A sphere inversion reverses orientation. Reflect to cancel it.
            if orientation == "proper":
                points = points * [-1, 1, 1]
        return 3.4 * points @ rotation + [-3, 5, 1]

    y = transform(x[order])
    result = register_point_clouds(x, y, orientation=orientation)
    np.testing.assert_allclose(result.rotation.T @ result.rotation, np.eye(4), atol=1e-10)
    assert np.linalg.det(result.rotation) == pytest.approx(1 if orientation == "proper" else -1)
    matches = result.correspondence
    np.testing.assert_array_equal(matches.src_to_dst, np.argsort(order))
    np.testing.assert_array_equal(matches.dst_to_src, order)
    np.testing.assert_allclose(matches.forward @ y, transform(x), atol=1e-9)
    query = rng.normal(size=(2, 3))
    np.testing.assert_allclose(result.transform(query), transform(query), atol=1e-8)
    np.testing.assert_allclose(result.transform(transform(query), inverse=True), query, atol=1e-8)
    if warp == "inversion":
        with pytest.raises(ValueError, match="pole"):
            result.transform([pole])


def test_subsampled_search_recovers_unknown_handedness_reproducibly():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(2053, 3)) * [0.6, 1, 1.4]
    order = rng.permutation(len(x))
    y = 2 * x[order] * [-1, 1, 1] + [1, 2, 3]
    first = register_point_clouds(x, y, orientation="either", seed=18)
    second = register_point_clouds(x, y, orientation="either", seed=18)
    assert np.linalg.det(first.rotation) == pytest.approx(-1)
    np.testing.assert_array_equal(first.correspondence.dst_to_src, order)
    assert first.correspondence.candidate_scores == pytest.approx(second.correspondence.candidate_scores)


def test_split_mass_preserves_map_despite_uneven_sampling():
    rng = np.random.default_rng(642)
    x = rng.normal(size=(48, 3))
    weights = rng.uniform(0.4, 1.7, len(x))
    counts = rng.integers(1, 5, len(x))
    ids = rng.permutation(np.repeat(np.arange(len(x)), counts))
    y = 6 * x[ids] + [1, -5, 7]
    result = register_point_clouds(
        x, y, source_weights=weights, target_weights=10 * (weights / counts)[ids]
    )
    np.testing.assert_allclose(result.transform(x[ids]), y, atol=1e-8)
    np.testing.assert_array_equal(result.correspondence.dst_to_src, ids)


def test_one_landmark_can_select_either_half_turn_for_entire_cloud():
    points = np.random.default_rng(3).normal(size=(40, 3))
    x = np.vstack([points, points * [-1, -1, 1]])
    for shift in (0, len(points)):
        result = register_point_clouds(x, x, landmarks=[(0, shift)])
        truth = np.roll(np.arange(len(x)), shift)
        np.testing.assert_array_equal(result.correspondence.src_to_dst, truth)


@pytest.mark.parametrize("k", [1, 5, 50])
def test_unequal_clouds_return_sparse_interpolation(k):
    rng = np.random.default_rng(783)
    x, y = rng.normal(size=(27, 3)), rng.normal(size=(17, 3))
    matches = register_point_clouds(x, y, k=k).correspondence
    assert matches.forward.shape == (len(x), len(y))
    assert matches.backward.shape == (len(y), len(x))
    for matrix in (matches.forward, matches.backward):
        assert sparse.isspmatrix_csr(matrix)
        assert np.all(matrix.data > 0)
        assert np.all(np.diff(matrix.indptr) <= min(k, matrix.shape[1]))
        np.testing.assert_allclose(matrix @ np.ones(matrix.shape[1]), 1.0)


def test_invalid_clouds_weights_and_options_are_rejected():
    x = np.random.default_rng(1).normal(size=(8, 3))
    # Four copies at one location carry half the mass despite equal row weights.
    unstable = x[[0, 0, 0, 0, 1, 2, 3, 4]]
    for invalid in (x[:3], x[:, :2], x * np.nan, np.zeros_like(x), unstable):
        with pytest.raises(ValueError):
            register_point_clouds(x, invalid)
    for options in (
        {"source_weights": np.ones(7)}, {"target_weights": [0] + [1] * 7},
        {"source_weights": [7] + [1] * 7}, {"k": 0}, {"k": True},
        {"orientation": "unknown"}, {"landmarks": [(0, 8)]},
        {"landmarks": [(0, 3), (1, 3)]},
    ):
        with pytest.raises(ValueError):
            register_point_clouds(x, x, **options)


def test_one_distant_sample_does_not_spoil_balancing():
    x = np.random.default_rng(48).normal(size=(257, 3))
    x[-1] *= 1e6
    y = x * [2, -2, -2] + [1, 2, 3]
    fit = register_point_clouds(x, y)
    np.testing.assert_array_equal(fit.correspondence.src_to_dst, np.arange(len(x)))
    np.testing.assert_allclose(fit.transform(x), y, rtol=1e-7, atol=1e-8)


def test_local_deformation_preserves_global_fit_and_input_order():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1200, 3)) * [1.4, 0.7, 0.45]
    x[:, 1] += 0.25 * x[:, 0] ** 2
    order = rng.permutation(len(x))
    y = x[order].copy()
    y[:, 2] += 0.09 * np.sin(2 * y[:, 0])
    fit = register_point_clouds(x, y, landmarks=[(order[0], 0)])
    global_positions = fit.transform(x)
    local = fit.refine()
    np.testing.assert_array_equal(fit.transform(x), global_positions)
    before = np.linalg.norm(global_positions[order] - y, axis=1)
    after = np.linalg.norm(local.aligned_source[order] - y, axis=1)
    assert np.median(after) < 0.5 * np.median(before)
    assert np.mean(local.correspondence.dst_to_src == order) > 0.98
    np.testing.assert_allclose(local.correspondence.backward @ np.ones(len(x)), 1.0)
    np.testing.assert_allclose(local.correspondence.forward @ np.ones(len(y)), 1.0)
    np.testing.assert_allclose(fit.refine().aligned_target, local.aligned_target)
