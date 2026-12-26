import numpy as np
import pytest
from scipy.sparse import csr_matrix

from reya._point_sites import _SiteEvidence, _rank
from reya.pointcloud import rank_point_sites


EMPTY = [(np.empty(0, dtype=int), np.empty((0, 3)))]


@pytest.mark.parametrize("combined", [False, True])
def test_underflowed_reciprocal_weights_cannot_win(combined):
    # Only (0, 0) is reciprocal. Even after softening, its weight rounds
    # to zero when penalized for a large displacement.
    p = np.array([[1e-300, 1, 0], [0, 0, 1], [1, 0, 0]])
    pairs, scores = rank_point_sites(
        p, p, EMPTY, EMPTY, spacing=1, align=False, wide=(p, p) if combined else None,
        aligned_source=np.zeros((3, 3)), target=np.full((3, 3), 1e150),
    )
    assert pairs.shape == (0, 2) and scores.shape == (0,)


def test_nonfinite_position_penalty_cannot_produce_nan_scores():
    x = np.zeros((1, 3))
    with pytest.raises(ValueError, match="finite"):
        rank_point_sites(
            [[1]], [[1]], EMPTY, EMPTY, spacing=1, align=False,
            source=x, target=x, aligned_source=x, aligned_target=x,
            position_scales=([1e-200], [1.]),
        )


def test_only_the_short_search_is_softened_and_one_sided_choices_count():
    p = np.array([[.1, .9, 0], [0, .5, .5]])
    q = np.array([[.4, .6], [1., 0], [.25, .75]])

    def soften(a):
        weights = np.sqrt(a)
        return weights / weights.sum(axis=1, keepdims=True)

    # The wide maps already equal the softened short maps. With no
    # site overlap, both searches should therefore cast identical votes.
    wide = soften(p), soften(q)
    expected, values = rank_point_sites(*wide, EMPTY, EMPTY, spacing=1, align=False)
    forward, backward = csr_matrix(p), csr_matrix(q)
    pairs, scores = rank_point_sites(
        forward, backward, EMPTY, EMPTY, spacing=1, align=False, wide=wide,
    )
    np.testing.assert_array_equal(pairs, expected)
    np.testing.assert_allclose(scores, values)
    np.testing.assert_array_equal(forward.toarray(), p)
    np.testing.assert_array_equal(backward.toarray(), q)


def test_alignment_uses_original_anchors_before_softening():
    # After square-root normalization, all four diagonal weights fall below .5.
    p = np.full((4, 4), 1 / 6)
    np.fill_diagonal(p, .5)
    centers = np.vstack([np.zeros(3), 10 * np.eye(3)])
    owners = np.repeat(np.arange(4), 8)
    left = [(owners, centers[owners])]
    right = [(owners, centers[owners] + [12, -7, 19])]
    pairs, _ = rank_point_sites(p, p, left, right, spacing=2, wide=(p, p))
    assert set(map(tuple, pairs)) == {(i, i) for i in range(4)}


def test_searches_can_agree_on_a_pair_that_lost_to_different_rivals():
    p, q = np.array([[.4, .5, .1]]), np.ones((3, 1))
    wide = p[:, [0, 2, 1]], q
    for forward, winner in ((p, 1), (wide[0], 2)):
        pairs, _ = rank_point_sites(forward, q, EMPTY, EMPTY, spacing=1, align=False)
        np.testing.assert_array_equal(pairs, [[0, winner]])
    pairs, _ = rank_point_sites(p, q, EMPTY, EMPTY, spacing=1, align=False, wide=wide)
    np.testing.assert_array_equal(pairs, [[0, 0]])


def test_strong_exclusive_matches_can_pass_the_cutoff():
    sites = [(np.arange(3), 5 * np.eye(3))]
    eye = np.eye(3)
    pairs, scores = rank_point_sites(
        eye, eye[[0, 2, 1]], sites, sites, spacing=1, align=False, wide=(eye, eye),
    )
    assert set(map(tuple, pairs[scores >= .775])) == {(0, 0), (1, 1), (2, 2)}
    assert np.all(np.diff(scores) <= 0)


def test_exclusive_ties_abstain_and_near_ties_get_half_confidence_despite_tiny_slack():
    left = [(np.arange(2), np.zeros((2, 3)))]
    right = [(np.arange(8), np.zeros((8, 3)))]
    forward = np.full((2, 8), 1 / 8)
    backward = np.tile([1., 0.], (8, 1))
    # The short maps have no reciprocal candidates.
    reverse = backward.copy()
    reverse[0] = [0., 1.]
    args = np.eye(2, 8), reverse, left, right
    pairs, scores = rank_point_sites(*args, spacing=1, align=False, wide=(forward, backward))
    assert pairs.shape == (0, 2) and scores.shape == (0,)
    forward[0, :2] += [1e-6, -1e-6]
    pairs, scores = rank_point_sites(*args, spacing=1, align=False, wide=(forward, backward))
    np.testing.assert_array_equal(pairs, [[0, 0]])
    assert .5 < scores[0] < .50001


@pytest.mark.parametrize("weight,guarded", [(.60, False), (.70, True)])
def test_shared_scores_use_mean_rivals_and_exclusive_guard_uses_assignment(weight, guarded):
    # Specify balanced evidence directly to distinguish the two rival weights.
    first = _SiteEvidence(
        csr_matrix([[.60, .24, 0], [0, .60, 0]]), np.array([.16, .40]), np.array([.40, .16, 1.]),
    )
    second = _SiteEvidence(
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
        pairs, scores = _rank(a, b)
        np.testing.assert_array_equal(pairs, winners)
        np.testing.assert_allclose(scores, expected)

    def reverse(search):
        return _SiteEvidence(search.weights.T.tocsr(), search.target_slack, search.source_slack)

    pairs, scores = _rank(reverse(first), reverse(second))
    np.testing.assert_array_equal(pairs, winners[:, ::-1])
    np.testing.assert_allclose(scores, expected)
