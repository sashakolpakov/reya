import numpy as np
import pytest
from scipy.sparse import csr_matrix

from reya.pointcloud import rank_point_pairs


def _inputs(forward, backward):
    p, q = csr_matrix(forward), csr_matrix(backward)
    n, m = p.shape
    return p, q, csr_matrix((n, n)), csr_matrix((m, m))


def test_coordinates_change_collision_winner_before_selection():
    inputs = _inputs([[.8, .2, 0], [.6, .3, .1]], [[.7, .3], [.3, .7], [1, 0]])
    baseline, _ = rank_point_pairs(*inputs)
    np.testing.assert_array_equal(baseline, [[0, 0], [1, 1]])

    # Source 1 takes target 0, forcing source 0 to accept its weaker alternative.
    # Target 2 is equally close to source 1 but has no reciprocal support.
    pairs, scores = rank_point_pairs(
        *inputs, source_features=[[0, 0], [10, 0]], target_features=[[10, 0], [3, 4], [10, 0]],
    )
    np.testing.assert_array_equal(pairs, [[1, 0], [0, 1]])
    odds = np.log(np.array([.6, .2]) / [.41, .81]) + np.log(.3 / .71)
    np.testing.assert_allclose(scores, odds - 2 * np.log1p([0, 3**2 + 4**2]))


def test_penalty_adds_to_graph_scores_and_preserves_inputs():
    p, q, _, _ = _inputs([[.9, .1], [0, 1]], np.eye(2))
    a = csr_matrix([[3., 5.], [0., 0.]])
    b = csr_matrix([[0., 8.], [0., 2.]])
    source = np.array([[1., 2.], [2., 3.]])
    target = np.array([[1.5, 1.], [2., 3.]])
    matrices = (p, q, a, b)
    originals = [matrix.copy() for matrix in matrices]
    old_source, old_target = source.copy(), target.copy()
    initial, scores = rank_point_pairs(p, q, a, b)
    pairs, adjusted = rank_point_pairs(p, q, a, b, source_features=source, target_features=target)
    np.testing.assert_array_equal(pairs, initial)
    penalty = 2 * np.log1p([1.25, 0])
    np.testing.assert_allclose(adjusted, scores - penalty[pairs[:, 0]])
    for matrix, before in zip(matrices, originals):
        for field in ("data", "indices", "indptr"):
            np.testing.assert_array_equal(getattr(matrix, field), getattr(before, field))
    np.testing.assert_array_equal(source, old_source)
    np.testing.assert_array_equal(target, old_target)


@pytest.mark.parametrize("target, expected", [
    ([[0], [2]], {(0, 1), (1, 0)}),
    ([[1], [5]], set()),  # Both contest target 0. A weaker edge cannot resolve the tie.
])
def test_disjoint_and_contested_ties_after_coordinate_penalty(target, expected):
    p = np.full((2, 2), .5)
    pairs, scores = rank_point_pairs(
        *_inputs(p, p), source_features=[[2], [0]], target_features=target,
    )
    assert set(map(tuple, pairs)) == expected
    assert scores.shape == (len(expected),)


def test_identical_coordinates_cannot_add_reciprocal_support():
    inputs = _inputs(np.eye(2), [[0, 1], [1, 0]])
    features = np.array([[1.], [2.]])
    pairs, scores = rank_point_pairs(*inputs, source_features=features, target_features=features)
    assert pairs.shape == (0, 2) and scores.shape == (0,)
    assert np.issubdtype(pairs.dtype, np.integer)


@pytest.mark.parametrize("source, target", [
    (None, [[1], [2]]),
    ([[1], [2]], None),
    ([[1]], [[1], [2]]),
    ([[1], [2]], [[1]]),
    ([1, 2], [[1], [2]]),
    ([[], []], [[], []]),
    ([[1], [2]], np.eye(2)),
    ([[np.inf], [2]], [[1], [2]]),
    ([[1], [2]], [[1], [np.nan]]),
])
def test_features_validated_even_without_reciprocal_candidates(source, target):
    inputs = _inputs(np.eye(2), [[0, 1], [1, 0]])
    with pytest.raises(ValueError, match="features"):
        rank_point_pairs(*inputs, source_features=source, target_features=target)


def test_features_are_keyword_only():
    with pytest.raises(TypeError):
        rank_point_pairs(*_inputs(np.eye(2), np.eye(2)), np.eye(2), np.eye(2))
