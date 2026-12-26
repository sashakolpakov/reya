import numpy as np
import pytest
from scipy.sparse import csr_matrix

from reya.pointcloud import rank_point_sites


@pytest.mark.parametrize("mode,wrong", [("mass", .95), ("occupancy", .8)])
def test_site_evidence_can_reverse_an_overconfident_swap(mode, wrong):
    sites = [(np.arange(2), np.array([[0., 0., 0.], [.25, 0., 0.]]))]
    p = np.array([[1 - wrong, wrong], [wrong, 1 - wrong]])
    options = dict(spacing=1, align=False, mode=mode)
    initial, _ = rank_point_sites(p, p, sites, sites, **options)
    revised, _ = rank_point_sites(p, p, sites, sites, prior_power=.5, **options)
    assert set(map(tuple, initial)) == {(0, 1), (1, 0)}
    assert set(map(tuple, revised)) == {(0, 0), (1, 1)}


@pytest.mark.parametrize("mode", ["mass", "occupancy"])
@pytest.mark.parametrize("power", [0., .5, 1.])
def test_prior_matches_independent_row_normalization(mode, power):
    # One-sided choices count in their own row's normalization even though
    # they cannot win an assignment.
    p = np.array([[.1, .9, 0], [0, .5, .5]])
    q = np.array([[.4, .6], [1., 0], [.25, .75]])
    empty = [(np.empty(0, dtype=int), np.empty((0, 3)))]

    def normalize(a):
        weights = np.where(a > 0, a ** power, 0.)
        return weights / weights.sum(axis=1, keepdims=True)

    options = dict(spacing=1, mode=mode, align=False)
    expected, values = rank_point_sites(normalize(p), normalize(q), empty, empty, **options)
    forward, backward = csr_matrix(p), csr_matrix(q)
    pairs, scores = rank_point_sites(
        forward, backward, empty, empty, prior_power=power, **options,
    )
    np.testing.assert_array_equal(pairs, expected)
    np.testing.assert_allclose(scores, values, rtol=1e-12)
    np.testing.assert_array_equal(forward.toarray(), p)
    np.testing.assert_array_equal(backward.toarray(), q)


def test_zero_power_preserves_support_and_abstains_on_equal_alternatives():
    sites = [(np.arange(3), np.zeros((3, 3)))]
    p = np.array([[.9, .1, 0], [.1, .9, 0], [0, 0, 1]])
    original, _ = rank_point_sites(p, p, sites, sites, spacing=1, align=False)
    assert set(map(tuple, original)) == {(0, 0), (1, 1), (2, 2)}
    pairs, _ = rank_point_sites(p, p, sites, sites, spacing=1, align=False, prior_power=0)
    np.testing.assert_array_equal(pairs, [[2, 2]])


@pytest.mark.parametrize("mode", ["mass", "occupancy"])
def test_softening_preserves_original_alignment_anchors(mode):
    # Uniform weights are 1/4, so fitting from the softened maps would fail.
    p = np.full((4, 4), 1 / 6)
    np.fill_diagonal(p, .5)
    centers = np.vstack([np.zeros(3), 10 * np.eye(3)])
    owners = np.repeat(np.arange(4), 8)
    left = [(owners, centers[owners])]
    right = [(owners, centers[owners] + [12, -7, 19])]
    pairs, _ = rank_point_sites(p, p, left, right, spacing=2, mode=mode, prior_power=0)
    assert set(map(tuple, pairs)) == {(i, i) for i in range(4)}


@pytest.mark.parametrize("power", [-.01, 1.01, np.nan, np.inf, -np.inf])
def test_invalid_prior_power(power):
    sites = [(np.array([0]), np.zeros((1, 3)))]
    with pytest.raises(ValueError, match="prior_power"):
        rank_point_sites(np.eye(1), np.eye(1), sites, sites, spacing=1, align=False,
                         prior_power=power)
