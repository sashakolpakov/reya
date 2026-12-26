import numpy as np
import pytest
from scipy.sparse import csr_matrix, isspmatrix_csr

from reya.pointcloud import SiteEvidence, point_site_weights, rank_site_consensus, rank_site_weights


@pytest.mark.parametrize("mode,log_affinity", [("mass", 12), ("occupancy", 18)])
def test_return_slack_preserves_weights_and_reports_finite_iteration_factors(mode, log_affinity):
    p = np.array([[.2, .8, 0], [0, .2, .8]])
    q = np.array([[1., 0], [.2, .8], [.4, .6]])
    left = [(np.arange(2), np.zeros((2, 3)))]
    right = [(np.arange(3), np.zeros((3, 3)))]
    opts = dict(spacing=1, align=False, mode=mode)
    ordinary = point_site_weights(p, q, left, right, **opts)
    result = point_site_weights(p, q, left, right, return_slack=True, **opts)
    assert isinstance(result, SiteEvidence) and isspmatrix_csr(result.weights)
    np.testing.assert_array_equal(result.weights.toarray(), ordinary.toarray())

    # All sites coincide. A rectangular, saturated search makes the actual
    # scaling factors distinguishable from one minus the final marginal.
    affinity = np.exp(log_affinity) * np.sqrt(p * q.T)
    a, b = np.ones(2), np.ones(3)
    for _ in range(24):
        a, b = np.sqrt(a / (1 + affinity @ b)), np.sqrt(b / (1 + affinity.T @ a))
    np.testing.assert_allclose(result.source_slack, a)
    np.testing.assert_allclose(result.target_slack, b)
    np.testing.assert_allclose(result.weights.toarray(), affinity * a[:, None] * b)


def test_strong_exclusive_match_can_pass_the_cutoff_with_a_partially_empty_search():
    sites = [(np.arange(3), 5 * np.eye(3))]
    eye = np.eye(3)
    opts = dict(spacing=1, align=False, mode="occupancy", return_slack=True)
    short = point_site_weights(eye, eye[[0, 2, 1]], sites, sites, **opts)
    wide = point_site_weights(eye, eye, sites, sites, **opts)
    assert short.weights.nnz == 1 and wide.weights.nnz == 3
    mean = .5 * (short.weights + wide.weights)
    pairs, scores = rank_site_weights(mean, mode="occupancy")
    np.testing.assert_array_equal(pairs[scores >= .775], [[0, 0]])
    pairs, scores = rank_site_consensus(short, wide)
    assert set(map(tuple, pairs[scores >= .775])) == {(0, 0), (1, 1), (2, 2)}
    assert np.all(np.diff(scores) <= 0)


@pytest.mark.parametrize("weight,guarded", [(.60, False), (.70, True)])
def test_shared_confidence_uses_mean_rivals_and_exclusive_guard_uses_assignment(weight, guarded):
    first = SiteEvidence(
        csr_matrix([[.60, .24, 0], [0, .60, 0]]), np.array([.16, .40]), np.array([.40, .16, 1.]),
    )
    second = SiteEvidence(
        csr_matrix([[.62, 0, 0], [.16, .12, weight]]),
        np.array([.38, .72 - weight]), np.array([.22, .88, 1 - weight]),
    )
    # At (1, 2) the ordinary mean would lose to .36 at (1, 1).
    chosen = weight * (1 + np.sqrt(.40)) / 2
    odds = weight * np.sqrt(.40) / np.sqrt((.72 - weight) * (1 - weight))
    limit = chosen**2 / (chosen**2 + .36**2)
    exclusive = odds / (1 + odds)
    assert (exclusive > limit) == guarded
    shared = 2 * .61 / (1 + .61 + np.sqrt(.12 * .08))
    expected = [limit, shared] if guarded else [shared, exclusive]
    winners = np.array([[1, 2], [0, 0]] if guarded else [[0, 0], [1, 2]])
    for a, b in ((first, second), (second, first)):
        pairs, scores = rank_site_consensus(a, b)
        np.testing.assert_array_equal(pairs, winners)
        np.testing.assert_allclose(scores, expected)

    def reverse(search):
        return SiteEvidence(search.weights.T.tocsr(), search.target_slack, search.source_slack)

    pairs, scores = rank_site_consensus(reverse(first), reverse(second))
    np.testing.assert_array_equal(pairs, winners[:, ::-1])
    np.testing.assert_allclose(scores, expected)


def test_nearly_tied_exclusive_targets_have_confidence_near_half_despite_tiny_slack():
    left = [(np.arange(2), np.zeros((2, 3)))]
    right = [(np.arange(8), np.zeros((8, 3)))]
    opts = dict(spacing=1, align=False, mode="occupancy", return_slack=True)
    forward = np.full((2, 8), 1 / 8)
    forward[0, :2] += [1e-6, -1e-6]
    backward = np.tile([1., 0.], (8, 1))
    wide = point_site_weights(forward, backward, left, right, **opts)
    backward[0] = [0., 1.]
    empty = point_site_weights(np.eye(2, 8), backward, left, right, **opts)
    assert empty.weights.nnz == 0
    chosen = wide.weights[0, 0]
    slack = np.sqrt(wide.source_slack[0] * wide.target_slack[0])
    assert chosen / (chosen + slack) > .999
    pairs, scores = rank_site_consensus(wide, empty)
    np.testing.assert_array_equal(pairs, [[0, 0]])
    assert .5 < scores[0] < .50001


def test_identical_support_reproduces_occupancy_ranking_of_mean():
    a = SiteEvidence(csr_matrix([[.4, .3], [.2, .5]]), np.array([.3, .3]), np.array([.4, .2]))
    b = SiteEvidence(csr_matrix([[.3, .2], [.1, .6]]), np.array([.5, .3]), np.array([.6, .2]))
    pairs, scores = rank_site_consensus(a, b)
    expected, values = rank_site_weights(.5 * (a.weights + b.weights), mode="occupancy")
    np.testing.assert_array_equal(pairs, expected)
    np.testing.assert_allclose(scores, values)


def test_two_equal_exclusive_choices_abstain_even_when_their_own_slacks_differ():
    a = SiteEvidence(csr_matrix([[.4, 0]]), np.array([.6]), np.array([.6, 1.]))
    b = SiteEvidence(csr_matrix([[0, .4]]), np.array([.6]), np.array([1., .5]))
    pairs, scores = rank_site_consensus(a, b)
    assert pairs.shape == (0, 2) and scores.shape == (0,)


def test_ranking_combines_duplicates_and_skips_stored_zeros_without_mutating_inputs():
    # The two copies of (0, 1) combine to give .6. The other search
    # explicitly stores a zero at that location.
    a = SiteEvidence(
        csr_matrix(([.2, .4], [1, 1], [0, 2]), shape=(1, 2)), np.array([.4]), np.array([1., .4]),
    )
    b = SiteEvidence(csr_matrix(([0.], [1], [0, 1]), shape=(1, 2)), np.ones(1), np.ones(2))
    pairs, scores = rank_site_consensus(a, b)
    np.testing.assert_array_equal(pairs, [[0, 1]])
    np.testing.assert_allclose(scores, [.6])
    np.testing.assert_array_equal(a.weights.data, [.2, .4])
    np.testing.assert_array_equal(b.weights.data, [0.])
    np.testing.assert_array_equal(a.target_slack, [1., .4])


def test_no_reciprocal_edges_leave_both_endpoints_free():
    sites = [(np.arange(2), np.zeros((2, 3)))]
    empty = point_site_weights(
        np.eye(2), np.eye(2)[::-1], sites, sites, spacing=1, return_slack=True,
    )
    assert empty.weights.shape == (2, 2) and empty.weights.nnz == 0
    np.testing.assert_array_equal(empty.source_slack, np.ones(2))
    np.testing.assert_array_equal(empty.target_slack, np.ones(2))
    pairs, scores = rank_site_consensus(empty, empty)
    assert pairs.shape == (0, 2) and np.issubdtype(pairs.dtype, np.integer)
    assert scores.shape == (0,)


@pytest.mark.parametrize("bad", [[0], [-.1], [1.1], [np.nan], [np.inf], [1j], [[1]], [1, 1]])
def test_invalid_slack_at_either_endpoint(bad):
    matrix = csr_matrix([[.5]])
    valid = SiteEvidence(matrix, np.ones(1), np.ones(1))
    for left, right in ((bad, np.ones(1)), (np.ones(1), bad)):
        with pytest.raises(ValueError, match="slack"):
            rank_site_consensus(valid, SiteEvidence(matrix, np.asarray(left), np.asarray(right)))


def test_invalid_evidence_and_flag():
    sites = [(np.arange(2), np.zeros((2, 3)))]
    with pytest.raises(ValueError, match="return_slack"):
        point_site_weights(np.eye(2), np.eye(2), sites, sites, spacing=1, return_slack="yes")
    valid = SiteEvidence(csr_matrix([[.5]]), np.ones(1), np.ones(1))
    with pytest.raises(TypeError):
        rank_site_consensus(valid.weights, valid)
    with pytest.raises(ValueError, match="shape"):
        rank_site_consensus(valid, SiteEvidence(csr_matrix((1, 2)), np.ones(1), np.ones(2)))
    for bad in (-.1, np.nan, np.inf, 1j):
        with pytest.raises(ValueError):
            rank_site_consensus(SiteEvidence(csr_matrix([[bad]]), np.ones(1), np.ones(1)), valid)
