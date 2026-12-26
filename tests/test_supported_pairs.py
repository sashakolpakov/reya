import numpy as np
import pytest
from scipy import sparse

from reya.pointcloud import supported_point_pairs


def test_directed_cycle_with_distractors_and_self_loops_preserves_inputs():
    forward = sparse.csr_matrix([
        [0, 0, 0.9, 0, 0.1], [1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1], [0, 1, 0, 0, 0],
    ])
    a = sparse.csr_matrix(([2, 8, 4, 7], ([0, 1, 2, 3], [1, 2, 0, 3])), shape=(4, 4))
    b = sparse.csr_matrix(([9, 4, 2, 6], ([2, 0, 4, 1], [0, 4, 2, 1])), shape=(5, 5))
    original = [matrix.copy() for matrix in (forward, a, b)]
    result = supported_point_pairs(forward, a, b)
    assert np.issubdtype(result.dtype, np.integer)
    np.testing.assert_array_equal(result, [[0, 2], [1, 0], [2, 4]])
    # The first row still votes for its neighbors below the weight threshold.
    strict = supported_point_pairs(forward, a, b, min_weight=1, min_overlap=2 / 3)
    np.testing.assert_array_equal(strict, [[1, 0], [2, 4]])
    reversed_edges = supported_point_pairs(forward, a, b.T, min_weight=0, min_overlap=0)
    assert reversed_edges.shape == (0, 2)
    for actual, before in zip((forward, a, b), original):
        np.testing.assert_array_equal(actual.data, before.data)
        np.testing.assert_array_equal(actual.indices, before.indices)
        np.testing.assert_array_equal(actual.indptr, before.indptr)


def test_repeated_votes_count_once_per_direction_and_keep_original_degrees():
    forward = np.array([[1, 0], [0.4, 0.6], [0.1, 0.9]])
    a = np.array([[0, 1, 1], [1, 0, 0], [0, 0, 0]])
    b = np.array([[0, 1], [1, 0]])
    # Source 0 has three incident edges but only two distinct directed matches.
    pairs = supported_point_pairs(forward, a, b, min_weight=1, min_overlap=4 / 7)
    np.testing.assert_array_equal(pairs, [[0, 0]])
    assert supported_point_pairs(forward, a, b, min_weight=1, min_overlap=0.6).shape == (0, 2)


def test_tied_first_choices_neither_match_nor_vote():
    forward = [[1, 0, 0], [0, 0.5, 0.5]]
    a = [[0, 1], [0, 0]]
    b = [[0, 1, 1], [0, 0, 0], [0, 0, 0]]
    result = supported_point_pairs(forward, a, b, min_weight=0, min_overlap=0)
    assert result.shape == (0, 2)


@pytest.mark.parametrize("weight,minimum,winner", [(0.65, 0.5, 1), (0.55, 0.5, 0), (0.65, 0.8, 0)])
def test_competition_uses_weight_times_overlap_among_eligible_rows(weight, minimum, winner):
    forward = [[1, 0, 0], [weight, 1 - weight, 0], [0.3, 0.4, 0.3], [0.3, 0.3, 0.4]]
    # Overlap with target 0 is 2/5 for source 0 and 4/6 for source 1.
    a = [[0, 0, 1, 0], [0, 0, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]]
    b = [[0, 1, 1], [0, 0, 0], [0, 0, 0]]
    result = supported_point_pairs(forward, a, b, min_weight=minimum, min_overlap=0.4)
    np.testing.assert_array_equal(result, [[winner, 0]])


def test_exact_competition_ties_leave_the_target_unassigned():
    forward = [[1, 0], [1, 0], [0, 1]]
    a = [[0, 0, 1], [0, 0, 1], [0, 0, 0]]
    b = [[0, 1], [0, 0]]
    pairs = supported_point_pairs(forward, a, b, min_overlap=0)
    np.testing.assert_array_equal(pairs, [[2, 1]])
    assert supported_point_pairs(forward, a, np.zeros((2, 2)), min_overlap=0).shape == (0, 2)


def test_invalid_mapping_graphs_and_thresholds():
    eye = sparse.eye(2, format="csr")
    for invalid in (
        [[1.1, -0.1], [0, 1]], eye * np.nan, eye * np.inf, eye * 0.9,
        [[0, 0], [0, 1]], sparse.csr_matrix((0, 2)),
    ):
        with pytest.raises(ValueError):
            supported_point_pairs(invalid, eye, eye)
    for invalid in (eye[:1], sparse.eye(3), -eye, eye * np.inf, eye * np.nan):
        with pytest.raises(ValueError):
            supported_point_pairs(eye, invalid, eye)
        with pytest.raises(ValueError):
            supported_point_pairs(eye, eye, invalid)
    for key in ("min_weight", "min_overlap"):
        for value in (-0.1, 1.1, np.inf, np.nan):
            with pytest.raises(ValueError):
                supported_point_pairs(eye, eye, eye, **{key: value})
