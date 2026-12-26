import numpy as np
import pytest
from scipy.sparse import csr_matrix, isspmatrix_csr

from reya.pointcloud import point_site_weights, rank_point_sites, rank_site_weights


@pytest.mark.parametrize("mode", ["mass", "occupancy"])
def test_site_weights_keep_all_reciprocal_edges_and_reproduce_direct_ranking(mode):
    p = csr_matrix([[.25, .5, .25], [0, .25, .75]])
    q = csr_matrix([[1., 0], [.75, .25], [0, 1.]])
    forward, backward = p.toarray(), q.toarray()
    x = np.array([[0., 0, 0], [.75, 0, 0]])
    y = np.array([[0., 0, 0], [.4, 0, 0], [1., 0, 0]])
    args = p, q, [(np.arange(2), x)], [(np.arange(3), y)]
    options = dict(
        spacing=1, align=False, aligned_source=x, target=y, mode=mode, prior_power=.5,
    )
    weights = point_site_weights(*args, **options)
    assert isspmatrix_csr(weights)
    np.testing.assert_array_equal(weights.toarray() > 0, forward * backward.T > 0)
    np.testing.assert_array_equal(p.toarray(), forward)
    np.testing.assert_array_equal(q.toarray(), backward)

    pairs, scores = rank_site_weights(weights, mode=mode)
    expected, values = rank_point_sites(*args, **options)
    np.testing.assert_array_equal(pairs, [[0, 0], [1, 2]] if mode == "mass" else [[1, 2], [0, 0]])
    np.testing.assert_array_equal(pairs, expected)
    np.testing.assert_allclose(scores, values)


def test_default_site_weights_include_unmatched_slack_before_assignment():
    p = np.array([[.25, .75]])
    q = np.ones((2, 1))
    empty = [(np.empty(0, dtype=int), np.empty((0, 3)))]
    weights = point_site_weights(p, q, empty, empty, spacing=1, align=False).toarray()
    # With zero overlap the mass affinity is the reciprocal prior times exp(-4).
    # Balancing scales each edge by the remaining slack at both endpoints.
    affinity = np.sqrt(p * q.T) * np.exp(-4)
    expected = affinity * (1 - weights.sum(axis=1, keepdims=True)) * (1 - weights.sum(axis=0))
    np.testing.assert_allclose(weights, expected)


@pytest.mark.parametrize("other", [0., .02])
def test_averaging_before_assignment_can_select_an_edge_that_lost_twice(other):
    # At zero the two inputs have different supports. Otherwise both are full.
    short = csr_matrix([[.32, .48, other], [.12, other, .20]])
    wide = csr_matrix([[.32, other, .50], [.12, .22, other]])
    for weights in (short, wide):
        pairs, _ = rank_site_weights(weights, mode="occupancy")
        assert (0, 0) not in set(map(tuple, pairs))

    consensus = .5 * (short + wide)
    pairs, scores = rank_site_weights(consensus, mode="occupancy")
    np.testing.assert_array_equal(pairs, [[0, 0], [1, 1]])
    selected = np.array([.32, (.22 + other) / 2])
    rivals = np.sqrt(.12 * (np.array([.50, .48]) + other) / 2)
    np.testing.assert_allclose(scores, 2 * selected / (1 + selected + rivals))


def test_confidence_can_reorder_selected_pairs_without_changing_assignment():
    weights = csr_matrix([[.5, .3, 0], [.2, .4, 0], [0, 0, .45]])
    pairs, scores = rank_site_weights(weights)
    np.testing.assert_array_equal(pairs, [[0, 0], [2, 2], [1, 1]])
    np.testing.assert_allclose(scores, [.5, .45, .4])
    pairs, scores = rank_site_weights(weights, mode="occupancy")
    np.testing.assert_array_equal(pairs, [[2, 2], [0, 0], [1, 1]])
    rival = np.sqrt(.3 * .2)
    np.testing.assert_allclose(scores, [.9 / 1.45, 1 / (1.5 + rival), .8 / (1.4 + rival)])


@pytest.mark.parametrize("mode", ["mass", "occupancy"])
def test_contested_tie_blocks_weaker_alternatives_but_allows_disjoint_ties(mode):
    weights = csr_matrix([[.4, .4, 0, 0], [.2, 0, 0, 0], [0, 0, .3, 0], [0, 0, 0, .3]])
    pairs, scores = rank_site_weights(weights, mode=mode)
    assert set(map(tuple, pairs)) == {(2, 2), (3, 3)}
    assert scores[0] == scores[1]


@pytest.mark.parametrize("mode", ["mass", "occupancy"])
def test_no_reciprocal_support_preserves_shape(mode):
    sites = [(np.arange(2), np.zeros((2, 3)))]
    weights = point_site_weights(np.eye(2), np.eye(2)[::-1], sites, sites, spacing=1, mode=mode)
    assert isspmatrix_csr(weights) and weights.shape == (2, 2) and weights.nnz == 0
    pairs, scores = rank_site_weights(weights, mode=mode)
    assert pairs.shape == (0, 2) and np.issubdtype(pairs.dtype, np.integer)
    assert scores.shape == (0,)


def test_ranking_combines_duplicates_and_skips_stored_zeros_without_mutating_input():
    weights = csr_matrix(([.1, .25, .25, .3, 0], [1, 0, 0, 1, 2], [0, 3, 4, 5]), shape=(3, 3))
    original = weights.copy()
    pairs, scores = rank_site_weights(weights)
    np.testing.assert_array_equal(pairs, [[0, 0], [1, 1]])
    np.testing.assert_allclose(scores, [.5, .3])
    for key in ("indices", "indptr", "data"):
        np.testing.assert_array_equal(getattr(weights, key), getattr(original, key))


def test_invalid_site_weight_mode():
    empty = [(np.empty(0, dtype=int), np.empty((0, 3)))]
    with pytest.raises(ValueError, match="mode"):
        point_site_weights(np.eye(1), np.eye(1), empty, empty, spacing=1, align=False,
                           mode="unknown")
    with pytest.raises(ValueError, match="mode"):
        rank_site_weights(csr_matrix((2, 3)), mode="unknown")


@pytest.mark.parametrize("bad", [-.1, np.inf, -np.inf, np.nan, .5 + .25j])
def test_invalid_site_weights(bad):
    with pytest.raises(ValueError):
        rank_site_weights(csr_matrix([[.4, bad]]))
