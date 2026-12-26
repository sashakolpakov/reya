import numpy as np
import pytest
from scipy import sparse

from reya.pointcloud import expand_point_candidates, rank_point_sites


def _sites(*x):
    return [(np.arange(len(x)), np.outer(x, [1., 0., 0.]))]


def test_new_reciprocal_pairs_can_win_without_losing_existing_candidates():
    p = sparse.eye(3, 4, format="csr")
    q = sparse.csr_matrix(np.vstack((np.eye(3), [.25, 0, .75])))
    left, right = _sites(0, 5, 10), _sites(5, 0, 10, 25)
    before = [m.toarray() for m in (p, q)]
    f, g = expand_point_candidates(p, q, left, right, k=1, spacing=1, align=False)
    for original, expanded, expected in zip((p, q), (f, g), before):
        np.testing.assert_array_equal(original.toarray(), expected)
        assert sparse.isspmatrix_csr(expanded) and expanded.shape == original.shape
        assert np.isfinite(expanded.data).all() and np.all(expanded.data > 0)
        np.testing.assert_allclose(expanded.sum(axis=1).A1, 1)
        assert np.all(expanded.toarray()[expected > 0] > 0)
    np.testing.assert_array_equal(f.toarray() > 0, g.toarray().T > 0)
    assert f[0, 1] and f[1, 0]
    assert not f[0, 2] and not f[1, 3]
    pairs, _ = rank_point_sites(f, g, left, right, spacing=1, align=False)
    assert set(map(tuple, pairs)) == {(0, 1), (1, 0), (2, 2)}

    rev, back = expand_point_candidates(q, p, right, left, k=1, spacing=1, align=False)
    np.testing.assert_allclose(rev.toarray(), g.toarray())
    np.testing.assert_allclose(back.toarray(), f.toarray())


def test_reverse_site_search_can_add_an_edge_outside_forward_top_k():
    # Target 1 prefers source 0, while source 0 prefers target 0.
    p = np.eye(3)
    f, g = expand_point_candidates(
        p, p, _sites(0, 4, 8), _sites(0, .25, 8), k=1, spacing=1, align=False,
    )
    assert f[0, 1] > 0 and g[1, 0] > 0


def test_missing_sites_can_use_aligned_primary_positions():
    p = np.eye(3)
    x, y = _sites(0, 10, 20)[0][1], _sites(10, 0, 20)[0][1]
    # Source 0 and target 1 have no sites on either side of their true pair.
    left, right = [(np.array([1, 2]), x[1:])], [(np.array([0, 2]), y[[0, 2]])]
    opts = dict(k=1, spacing=1, align=False)
    plain, _ = expand_point_candidates(p, p, left, right, **opts)
    assert plain[0, 1] == 0
    f, g = expand_point_candidates(p, p, left, right, aligned_source=x, target=y, **opts)
    assert f[0, 1] > 0 and g[1, 0] > 0
    assert f[0, 2] == 0 and g[1, 2] == 0


def test_top_k_tie_does_not_select_by_index():
    p = np.eye(4)
    sites = _sites(0, 0, 0, 0)
    f, g = expand_point_candidates(p, p, sites, sites, k=2, spacing=1, align=False)
    np.testing.assert_array_equal(f.toarray(), p)
    np.testing.assert_array_equal(g.toarray(), p)


@pytest.mark.parametrize("invalid", [
    {"k": 0}, {"k": True}, {"k": 1.5}, {"spacing": 0}, {"spacing": np.nan},
    {"aligned_source": np.zeros((2, 3))}, {"target": np.zeros((2, 3))},
])
def test_invalid_expansion_options(invalid):
    options = dict(k=1, spacing=1, align=False)
    options.update(invalid)
    p, sites = np.eye(2), _sites(0, 1)
    with pytest.raises(ValueError):
        expand_point_candidates(p, p, sites, sites, **options)


def test_automatic_fit_can_use_a_different_frame_and_add_both_missing_directions():
    # Four unambiguous anchors. The old maps swap the final two observations.
    x = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 4], [8, 0, 0], [12, 0, 0]])
    owners = np.repeat(np.arange(6), 8)
    y = x[:, [1, 0, 2]] + [12, 8, -6]
    p = np.eye(6)[[0, 1, 2, 3, 5, 4]]
    # Give the last two cells weak, nonreciprocal alternatives to prevent
    # them from defining anchors, while keeping each row stochastic.
    p[4:, 0] = .51
    p[4:, 4:] *= .49
    f, g = expand_point_candidates(
        p, p, [(owners, x[owners])], [(owners, y[owners])], spacing=1, k=1,
    )
    assert (f.diagonal() > .5).all() and (g.diagonal() > .5).all()
    assert f[4, 5] > 0 and g[5, 4] > 0


def test_empty_channels_preserve_union_and_allow_k_larger_than_population():
    empty = [(np.empty(0, dtype=int), np.empty((0, 3)))]
    p = np.eye(3)
    q = p[[1, 2, 0]]
    f, g = expand_point_candidates(p, q, empty, empty, spacing=1, k=12, align=False)
    np.testing.assert_array_equal(f.toarray() > 0, (p + q.T) > 0)
    np.testing.assert_array_equal(f.toarray() > 0, g.toarray().T > 0)
    np.testing.assert_allclose(f.sum(axis=1).A1, 1)
    np.testing.assert_allclose(g.sum(axis=1).A1, 1)
    with pytest.raises(ValueError, match="anchors"):
        expand_point_candidates(p, q, empty, empty, spacing=1, k=1)


def test_supplement_preserves_old_odds_and_requires_two_extra_directions():
    from reya.pointcloud import supplement_point_candidates

    p = np.array([[.25, .75, 0], [0, 1, 0]])
    q = np.array([[1., 0], [.6, .4], [0, 1.]])
    # (0, 2) has geometric mean .5 and is missing from both original maps.
    # (1, 0) is one-sided. Existing (0, 0) must keep its relative weight.
    a = np.array([[.5, 0, .5], [.75, 0, .25]])
    b = np.array([[1, 0], [0, 1], [.5, .5]])
    f, g = supplement_point_candidates(p, q, a, b)
    np.testing.assert_allclose(f.toarray()[0], [.25 / 1.5, .75 / 1.5, .5 / 1.5])
    np.testing.assert_allclose(g.toarray()[2], [.5 / 1.5, 1 / 1.5])
    assert f[1, 0] == 0
    assert f[1, 2] > 0
    np.testing.assert_allclose(f.sum(axis=1).A1, 1)
    np.testing.assert_allclose(g.sum(axis=1).A1, 1)
    f2, g2 = supplement_point_candidates(f, g, a, b)
    np.testing.assert_allclose(f2.toarray(), f.toarray())
    np.testing.assert_allclose(g2.toarray(), g.toarray())
    with pytest.raises(ValueError, match="shape"):
        supplement_point_candidates(p, q, np.eye(2), b)
    with pytest.raises(ValueError, match="extra_forward"):
        supplement_point_candidates(p, q, a * 0.9, b)
