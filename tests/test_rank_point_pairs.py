import numpy as np
import pytest
from scipy import sparse

from reya.pointcloud import rank_point_pairs


@pytest.fixture
def example():
    forward = sparse.csr_matrix([
        [.5, .1, .4, 0, 0], [.7, .1, 0, .2, 0],
        [0, .3, .2, .1, .4], [.1, .1, 0, 0, .8],
    ])
    backward = sparse.csr_matrix([
        [.2, .4, 0, .4], [.6, 0, .1, .3], [.4, .1, .5, 0],
        [0, .7, .2, .1], [.1, .2, .3, .4],
    ])
    source = sparse.csr_matrix([
        [4, 3, 0, 0], [6, 0, 8, 0], [1, 5, 0, 0], [0, 0, 0, 5],
    ])
    target = sparse.csr_matrix([
        [4, 0, 3, 7, 0], [0, 0, 0, 2, 3], [2, 0, 0, 0, 4],
        [0, 1, 3, 9, 0], [0, 0, 0, 8, 0],
    ])
    return forward, backward, source, target


def _dense_scores(p, q, a, b):
    """Sum over all possible neighbor pairs directly, before greedy selection."""
    def partners(graph):
        edges = graph > 0
        np.fill_diagonal(edges, False)
        return edges * (1 + edges.sum(axis=0)) ** -0.15

    mutual = np.sqrt(p * q.T)
    directions = [(partners(a), partners(b)), (partners(a.T), partners(b.T))]
    scores = np.full(p.shape, -np.inf)
    for i, j in zip(*np.nonzero(mutual)):
        shared, total = 0.0, 0.0
        for left, right in directions:
            x, y = left[i, :, None], right[j, None, :]
            shared += np.sum(mutual * x * y)
            total += np.sum(mutual * (x**2 + y**2))
        u, v = p[i, j], q[j, i]
        odds = np.log(u / (1.01 - u)) + np.log(v / (1.01 - v))
        scores[i, j] = odds + 24 * (2 * shared / (1 + total))
    return scores


def test_directed_scores_equal_dense_reference_and_preserve_inputs(example):
    originals = [matrix.copy() for matrix in example]
    reference = _dense_scores(*(matrix.toarray() for matrix in example))
    pairs, scores = rank_point_pairs(*example)
    assert np.issubdtype(pairs.dtype, np.integer)
    assert scores.shape == (len(pairs),)
    assert np.all(np.diff(scores) < 0)
    # Both (1, 0) and (0, 2) lose an endpoint to a higher scoring pair.
    np.testing.assert_array_equal(pairs, [[1, 3], [2, 2], [0, 1], [3, 4]])
    np.testing.assert_allclose(scores, reference[tuple(pairs.T)], atol=1e-12, rtol=1e-12)
    for actual, expected in zip(example, originals):
        for field in ("data", "indices", "indptr"):
            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))


def test_ranking_is_equivariant_under_exchange_and_independent_permutations(example):
    p, q, a, b = example
    pairs, scores = rank_point_pairs(*example)
    reverse, reverse_scores = rank_point_pairs(q, p, b, a)
    np.testing.assert_array_equal(reverse, pairs[:, ::-1])
    np.testing.assert_allclose(reverse_scores, scores)

    # Remove loops and replace all positive edge weights with ones.
    for graph in (a, b):
        graph.setdiag(0)
        graph.eliminate_zeros()
        graph.data.fill(1)
    left, right = np.array([2, 0, 3, 1]), np.array([4, 2, 0, 3, 1])
    shuffled, shuffled_scores = rank_point_pairs(
        p[left][:, right], q[right][:, left], a[left][:, left], b[right][:, right],
    )
    i, j = shuffled.T
    np.testing.assert_array_equal(np.column_stack([left[i], right[j]]), pairs)
    np.testing.assert_allclose(shuffled_scores, scores)


def _without_edges(p, q):
    forward, backward = sparse.csr_matrix(p), sparse.csr_matrix(q)
    n, m = forward.shape
    return rank_point_pairs(forward, backward, sparse.csr_matrix((n, n)), sparse.csr_matrix((m, m)))


def test_lower_ranked_alternative_can_match_after_first_choice_is_taken():
    pairs, scores = _without_edges([[.82, .18], [.76, .24]], [[.9, .1], [.65, .35]])
    np.testing.assert_array_equal(pairs, [[0, 0], [1, 1]])
    assert scores[0] > 0 > scores[1]


@pytest.mark.parametrize("exchange", [False, True])
def test_shared_endpoint_ties_abstain_but_disjoint_ties_survive(exchange):
    p = [[.5, .5, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    q = [[1, 0, 0], [1, 0, 0], [.5, .5, 0], [.5, 0, .5]]
    pairs, scores = _without_edges(q, p) if exchange else _without_edges(p, q)
    assert set(map(tuple, pairs[:, ::-1] if exchange else pairs)) == {(1, 2), (2, 3)}
    np.testing.assert_allclose(scores, [np.log(100) + np.log(.5 / .51)] * 2)


def test_near_ties_are_resolved_by_score():
    pairs, _ = _without_edges([[.5 - 1e-10, .5 + 1e-10]], [[1], [1]])
    np.testing.assert_array_equal(pairs, [[0, 1]])


def test_ties_exclude_endpoints_taken_at_a_higher_score():
    p = [[1, 0, 0], [0, 1, 0], [0, .5, .5]]
    q = [[1, 0, 0], [0, .5, .5], [0, .5, .5]]
    pairs, _ = _without_edges(p, q)
    # (1, 1) wins first, leaving only (2, 2) available out of row 2's tie.
    np.testing.assert_array_equal(pairs, [[0, 0], [1, 1], [2, 2]])


@pytest.mark.parametrize("p,q", [
    (np.eye(2), [[0, 1], [1, 0]]),
    (np.full((2, 2), .5), np.full((2, 2), .5)),
    # The tie on (0, 0) and (0, 1) blocks weaker claims (0, 2) and (1, 0).
    ([[.495, .495, .01], [.1, 0, .9]], [[.95, .05], [.95, .05], [1, 0]]),
])
def test_empty_rankings_have_consistent_shapes(p, q):
    pairs, scores = _without_edges(p, q)
    assert pairs.shape == (0, 2) and scores.shape == (0,)
    assert np.issubdtype(pairs.dtype, np.integer)


def test_tiny_mutual_weights_remain_candidates_even_if_their_product_underflows():
    tiny = 1e-250
    pairs, scores = _without_edges(
        [[1, tiny, 0], [0, 1, 0], [0, 0, 1]], [[0, 1, 0], [tiny, 0, 1], [1, 0, 0]],
    )
    np.testing.assert_array_equal(pairs, [[0, 1]])
    np.testing.assert_allclose(scores, [2 * np.log(tiny / 1.01)])


def test_invalid_maps_and_graphs_are_rejected():
    eye = sparse.eye(2, format="csr")
    for invalid in (eye[:1], eye * .9, eye * np.inf, eye * np.nan,
                    sparse.csr_matrix([[1.1, -.1], [0, 1]]), sparse.csr_matrix((2, 2)),
                    sparse.csr_matrix((0, 2))):
        with pytest.raises(ValueError):
            rank_point_pairs(invalid, eye, eye, eye)
        with pytest.raises(ValueError):
            rank_point_pairs(eye, invalid, eye, eye)
    for invalid in (eye[:1], sparse.eye(3), -eye, eye * np.inf, eye * np.nan):
        with pytest.raises(ValueError):
            rank_point_pairs(eye, eye, invalid, eye)
        with pytest.raises(ValueError):
            rank_point_pairs(eye, eye, eye, invalid)
