from collections import Counter
from itertools import groupby

import numpy as np
import pytest

from reya._point_features import _greedy_pairs


def _reference(i, j, scores):
    """Resolve a complete score level at a time, independent of batching."""
    used, claimed = set(), set()
    winners = []
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    for _, edges in groupby(order, key=scores.__getitem__):
        free = [k for k in edges if i[k] not in used and j[k] not in claimed]
        rows = Counter(i[k] for k in free)
        cols = Counter(j[k] for k in free)
        winners.extend(k for k in free if rows[i[k]] == cols[j[k]] == 1)
        used.update(rows)
        claimed.update(cols)
    return winners


@pytest.mark.parametrize("size", [0, 1, 457, 50_000])
def test_greedy_pairs_matches_reference(size):
    rng = np.random.default_rng(7)
    shape = (7403, 5339)
    i = rng.integers(shape[0], size=size, dtype=np.int32)
    j = rng.integers(shape[1], size=size, dtype=np.int32)
    scores = rng.normal(size=size)
    scores[::2] = scores[::2].round(2)
    result = _greedy_pairs(i, j, scores, shape)
    assert result.dtype == np.intp
    np.testing.assert_array_equal(result, _reference(i, j, scores))


def test_tie_across_batch_boundary_vetoes_weaker_edges():
    # A stronger match removes one edge of the tie. The remaining conflict
    # straddles the batch boundary and rules out both weaker alternatives.
    n = 16_384
    i = np.r_[np.zeros(n - 2, dtype=int), 0, 1, 1, 2, 3, 1, 4]
    j = np.r_[np.zeros(n - 2, dtype=int), 3, 1, 2, 3, 1, 4, 4]
    scores = np.r_[np.arange(n, 2, -1), 2, 2, 2, 2, 1, 1, 0]
    np.testing.assert_array_equal(_greedy_pairs(i, j, scores, (5, 5)), [0, n + 1, n + 4])


def test_giant_tie_preserves_stable_order_and_claims_both_endpoints():
    n = 65_539
    i = np.r_[np.arange(n - 1), 0, 0, n, n + 1, n + 2]
    j = np.r_[np.arange(n), n, 0, n - 1, n + 2]
    scores = np.r_[np.ones(n), 0, 0, 0, 0]
    result = _greedy_pairs(i, j, scores, (n + 3, n + 3))
    np.testing.assert_array_equal(result, np.r_[1:n - 1, n + 3])
