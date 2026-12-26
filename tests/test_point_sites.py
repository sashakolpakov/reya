from itertools import product

import numpy as np
import pytest
from scipy import sparse

from reya.pointcloud import rank_point_sites


def _sites(*groups):
    owners = np.repeat(np.arange(len(groups)), [len(group) for group in groups])
    return owners, np.vstack(groups).astype(float)


def _lines():
    offsets = np.array([-6, -5, -4, -3, 3, 4, 5, 6], dtype=float)
    return offsets[:, None] * [1, 0, 0], offsets[:, None] * [0, 1, 0]


def test_matching_uses_site_shapes_and_preserves_channel_identity():
    # Every centroid is zero. Pooling channels would also make each owner
    # indistinguishable. The soft maps slightly favor the wrong assignment.
    a, b = _lines()
    left = [_sites(a, b), _sites(b, a)]
    right = [_sites(b, a), _sites(a, b)]
    p = sparse.csr_matrix([[.51, .49], [.49, .51]])
    pairs, scores = rank_point_sites(p, p, left, right, spacing=1, align=False)
    assert set(map(tuple, pairs)) == {(0, 1), (1, 0)}
    assert np.issubdtype(pairs.dtype, np.integer)
    assert scores.shape == (2,) and np.isfinite(scores).all()
    assert np.all(np.diff(scores) <= 0)

    # Shuffle site rows and change the physical units and origin together.
    rng = np.random.default_rng(31)

    def move(channel):
        i, xyz = channel
        order = rng.permutation(len(i))
        return i[order], 10 * xyz[order] + [4, -17, 5]

    moved, values = rank_point_sites(
        p, p, list(map(move, left)), list(map(move, right)), spacing=10, align=False,
    )
    assert set(map(tuple, moved)) == set(map(tuple, pairs))
    np.testing.assert_allclose(values, scores)


def _anchors():
    corners = np.array(list(product([-1, 1], repeat=3)))
    return [corners + center for center in [[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]]]


@pytest.mark.parametrize("mode", ["mass", "occupancy"])
def test_four_centroid_anchors_align_affinely_before_ranking_alternatives(mode):
    anchors = _anchors()
    a, b = _lines()
    left = _sites(*anchors, a, b)
    owners, xyz = _sites(*anchors, b, a)
    transform = np.array([[2, 1, 0], [0, 1, -1], [0, 0, -1]])
    right = owners, xyz @ transform + [31, -28, 17]
    p = np.eye(6)
    # The fourth anchor meets both cutoffs exactly, with eight sites and
    # reciprocal weights of one half. Its other choice is not reciprocal.
    p[3, 0] = p[3, 3] = .5
    # The last two sources have no reciprocal weight above the anchor cutoff.
    p[4:, 4:] = .49
    p[4:, 0] = .02
    pairs, scores = rank_point_sites(p, p, [left], [right], spacing=1, mode=mode)
    assert set(map(tuple, pairs)) == {(0, 0), (1, 1), (2, 2), (3, 3), (4, 5), (5, 4)}
    assert np.isfinite(scores).all() and np.all(np.diff(scores) <= 0)


@pytest.mark.parametrize("mode", ["mass", "occupancy"])
def test_site_alignment_is_independent_of_owner_order_in_unequal_clouds(mode):
    rng = np.random.default_rng(19)
    centers = rng.uniform(-25, 25, size=(24, 3))
    transformed = centers[:, [1, 0, 2]] + 2 * np.sin(centers / 8) + [7, 11, -2]
    # The last two target owners have no counterpart in the source.
    a = _sites(*(x + rng.normal(size=(13, 3)) for x in centers[:-2]))
    b = _sites(*(x + rng.normal(size=(17, 3)) for x in transformed))
    p = np.eye(22, 24) * .8 + .2 / 24
    q = np.eye(24, 22) * .85 + .15 / 22
    q[-2:] = 1 / 22
    pairs, scores = rank_point_sites(p, q, [a], [b], spacing=3, mode=mode)
    assert set(map(tuple, pairs)) == {(i, i) for i in range(22)}

    src, dst = rng.permutation(22), rng.permutation(24)
    shuffled, values = rank_point_sites(
        p[src][:, dst], q[dst][:, src],
        [(np.argsort(src)[a[0]], a[1])], [(np.argsort(dst)[b[0]], b[1])], spacing=3, mode=mode,
    )
    i, j = shuffled.T
    np.testing.assert_array_equal(np.column_stack((src[i], dst[j])), pairs)
    np.testing.assert_allclose(values, scores)


@pytest.mark.parametrize("reason", ["flat", "too_few_sites", "weak_forward", "weak_backward"])
def test_alignment_requires_four_independent_supported_anchors(reason):
    groups = _anchors()
    left = _sites(*groups)
    p, q = np.eye(4), np.eye(4)
    if reason == "flat":
        groups[-1] = groups[0] + [10, 10, 0]
        left = _sites(*groups)
    elif reason == "too_few_sites":
        groups[-1] = groups[-1][:7]
    else:
        weak = p if reason == "weak_forward" else q
        weak[-1] = [.51, 0, 0, .49]
    right = _sites(*groups)
    with pytest.raises(ValueError):
        rank_point_sites(p, q, [left], [right], spacing=1)
    pairs, _ = rank_point_sites(p, q, [left], [right], spacing=1, align=False)
    assert len(pairs) == 4


def test_shared_endpoint_tie_abstains_and_nonreciprocal_choices_are_ignored():
    a, _ = _lines()
    left = [_sites(a, a, a)]
    right = [_sites(a, a, a, a)]
    p = np.array([[.5, .5, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    q = np.array([[1, 0, 0], [1, 0, 0], [.5, .5, 0], [.5, 0, .5]])
    pairs, scores = rank_point_sites(p, q, left, right, spacing=1, align=False)
    assert set(map(tuple, pairs)) == {(1, 2), (2, 3)}
    np.testing.assert_allclose(scores[0], scores[1])


def test_disjoint_map_support_returns_empty_arrays():
    sites = [_sites(*_lines())]
    pairs, scores = rank_point_sites(
        np.eye(2), np.eye(2)[::-1], sites, sites, spacing=1, align=False,
    )
    assert pairs.shape == (0, 2) and np.issubdtype(pairs.dtype, np.integer)
    assert scores.shape == (0,)


def test_primary_positions_can_break_ties_when_sites_are_missing():
    p = np.full((2, 2), .5)
    missing = [(np.empty(0, dtype=int), np.empty((0, 3)))]
    right = [_sites(*_lines())]
    x = np.array([[0, 0, 0], [10, 0, 0]], dtype=float)
    pairs, _ = rank_point_sites(p, p, missing, right, spacing=1, align=False)
    assert not len(pairs)
    pairs, scores = rank_point_sites(
        p, p, missing, right, spacing=1, align=False, aligned_source=x, target=x[::-1],
    )
    assert set(map(tuple, pairs)) == {(0, 1), (1, 0)}
    assert np.isfinite(scores).all()


def test_greedy_fallback_for_unobserved_owner_and_reverse_ranking():
    # Both sources favor target 0. Only the first pair has measured sites.
    p = np.array([[.9, .1], [.65, .35]])
    q = np.array([[.8, .2], [.1, .9]])
    left = [_sites(_lines()[0])]
    right = [_sites(*_lines())]
    pairs, scores = rank_point_sites(p, q, left, right, spacing=1, align=False)
    np.testing.assert_array_equal(pairs, [[0, 0], [1, 1]])
    assert scores[0] > scores[1] > 0
    reverse, values = rank_point_sites(q, p, right, left, spacing=1, align=False)
    np.testing.assert_array_equal(reverse, pairs[:, ::-1])
    np.testing.assert_allclose(values, scores)


def test_invalid_owners_sites_and_channels():
    p = np.eye(2)
    i, xyz = _sites(*_lines())
    good = [(i, xyz)]
    for invalid in (
        [], good * 2, [(i.astype(float), xyz)], [(i[:, None], xyz)],
        [(i - 1, xyz)], [(i + 1, xyz)], [(i[:-1], xyz)], [(i, xyz[:, :2])],
        [(i, np.full_like(xyz, np.inf))], [(i, np.full_like(xyz, np.nan))],
    ):
        for left, right in [(invalid, good), (good, invalid)]:
            with pytest.raises(ValueError):
                rank_point_sites(p, p, left, right, spacing=1, align=False)


def test_invalid_maps_spacing_and_optional_positions():
    p = np.eye(2)
    sites = [_sites(*_lines())]
    for bad in (p[:1], .8 * p, [[1.1, -.1], [0, 1]], [[np.inf, 0], [0, 1]]):
        for a, b in [(bad, p), (p, bad)]:
            with pytest.raises(ValueError):
                rank_point_sites(a, b, sites, sites, spacing=1, align=False)
    for spacing in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError):
            rank_point_sites(p, p, sites, sites, spacing=spacing, align=False)
    positions = np.zeros((2, 3))
    for bad in (None, positions[:1], positions[:, :2], np.full_like(positions, np.nan)):
        for x, y in [(bad, positions), (positions, bad)]:
            with pytest.raises(ValueError):
                rank_point_sites(
                    p, p, sites, sites, spacing=1, align=False, aligned_source=x, target=y,
                )


def test_sparse_grid_handles_large_empty_regions():
    p = np.eye(2)
    near, far = _lines()
    sites = [_sites(near, far + 100000)]
    pairs, scores = rank_point_sites(p, p, sites, sites, spacing=1, align=False)
    assert set(map(tuple, pairs)) == {(0, 0), (1, 1)}
    np.testing.assert_allclose(scores[0], scores[1])
    with pytest.raises(ValueError, match="spacing"):
        rank_point_sites(p, p, sites, sites, spacing=1e-6, align=False)
    with pytest.raises(ValueError, match="align"):
        rank_point_sites(p, p, sites, sites, spacing=1, align="False")


def test_replicating_an_entire_site_distribution_preserves_scores():
    p = np.array([[.8, .2], [.1, .9]])
    owners, xyz = _sites(*_lines())
    sites = [(owners, xyz)]
    multiplicity = 1 + owners * 3
    repeated = [(np.repeat(owners, multiplicity), np.repeat(xyz, multiplicity, axis=0))]
    pairs, scores = rank_point_sites(p, p, sites, sites, spacing=2.5, align=False)
    again, scaled = rank_point_sites(p, p, repeated, sites, spacing=2.5, align=False)
    np.testing.assert_array_equal(pairs, again)
    np.testing.assert_allclose(scores, scaled)


def test_occupancy_recovers_shape_when_density_swaps_between_shared_sites():
    # Each cloud has two shared locations and a branch unique to each owner.
    # Reverse which shared location is oversampled in the second cloud.
    shared = [[0, 0, 0], [10, 0, 0]]

    def sample(reverse):
        groups = []
        for owner, sign in enumerate((1, -1)):
            branch = [[0, sign * y, 0] for y in range(2, 13, 2)]
            groups.append(shared + [shared[owner ^ reverse]] * 200 + branch)
        return [_sites(*groups)]

    p = np.array([[.49, .51], [.51, .49]])
    args = p, p, sample(False), sample(True)
    default, _ = rank_point_sites(*args, spacing=2, align=False)
    assert set(map(tuple, default)) == {(0, 1), (1, 0)}
    pairs, scores = rank_point_sites(*args, spacing=2, align=False, mode="occupancy")
    assert set(map(tuple, pairs)) == {(0, 0), (1, 1)}
    assert np.all((0 < scores) & (scores <= 1)) and np.all(np.diff(scores) <= 0)


def test_occupancy_competition_excludes_winners_and_includes_blocked_edges():
    from reya._point_sites import _confidence

    i = np.array([0, 0, 1, 1, 2])
    j = np.array([0, 1, 0, 1, 2])
    weights = np.array([.6, .3, .2, .5, .4])
    values = _confidence(i, j, weights, np.array([0, 3, 4]), (3, 3))
    rival = np.sqrt(.3 * .2)
    np.testing.assert_allclose(values, [1.2 / (1.6 + rival), 1 / (1.5 + rival), .8 / 1.4])
    np.testing.assert_array_equal(weights, [.6, .3, .2, .5, .4])


def test_occupancy_abstains_on_ties_and_never_creates_edges():
    sites = [_sites(*_lines())]
    opts = dict(spacing=2, align=False, mode="occupancy")
    empty = [(np.empty(0, dtype=int), np.empty((0, 3)))]
    flat = np.full((2, 2), .5)
    tied, scores = rank_point_sites(flat, flat, empty, sites, **opts)
    assert tied.shape == (0, 2) and scores.shape == (0,)
    one_way, _ = rank_point_sites(np.eye(2), np.eye(2)[::-1], sites, sites, **opts)
    assert len(one_way) == 0
    with pytest.raises(ValueError, match="mode"):
        rank_point_sites(flat, flat, sites, sites, spacing=2, mode="unknown")


@pytest.mark.parametrize("mode", ["mass", "occupancy"])
def test_sparse_and_blocked_site_comparisons_agree(mode):
    # The larger problem has one candidate per row and many empty regions.
    # Padding with disjoint pairs leaves the original two assignments intact.
    def run(n):
        p = np.eye(n)
        p[:2, :2] = [[.7, .3], [.2, .8]]
        left = [_sites(*_lines())]
        right = [_sites(*_lines()[::-1])]
        pairs, values = rank_point_sites(p, p, left, right, mode=mode, spacing=2, align=False)
        return {tuple(pair): score for pair, score in zip(pairs, values) if pair[0] < 2}

    assert run(100) == pytest.approx(run(2))
