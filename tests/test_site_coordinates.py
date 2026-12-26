from itertools import product

import numpy as np
import pytest
from scipy.sparse import csr_matrix, eye
from scipy.spatial.distance import cdist

from reya.pointcloud import point_site_features


def _channel(*groups):
    owners = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
    return owners, np.vstack(groups).astype(float)


def test_coordinates_preserve_channel_order_and_missing_owners():
    # Same centroids and pooled sites. Only the channel-specific shapes differ.
    t = np.linspace(-6, 6, 17)[:, None]
    x, y = t * [1, 0, 0], t * [0, 1, 0]
    empty = np.empty((0, 3))
    left = [_channel(x, y), _channel(y, x, x)]
    right = [_channel(y, x, empty, y), _channel(x, y, x)]
    p = csr_matrix(np.full((3, 4), 1 / 4))
    q = csr_matrix(np.full((4, 3), 1 / 3))
    f, g = point_site_features(p, q, left, right, spacing=2, align=False)
    assert f.dtype == g.dtype == np.float64
    assert f.shape == (3, 208) and g.shape == (4, 208)
    np.testing.assert_allclose(np.linalg.norm(f.reshape(3, 2, 104), axis=2),
                               [[1, 1], [1, 1], [0, 1]])
    np.testing.assert_allclose(np.linalg.norm(g.reshape(4, 2, 104), axis=2),
                               [[1, 1], [1, 1], [0, 1], [1, 0]])
    np.testing.assert_array_equal(cdist(f, g).argmin(axis=1), [1, 0, 2])
    np.testing.assert_allclose(f, g[[1, 0, 2]])


def test_distances_ignore_site_order_and_joint_changes_of_origin_and_units():
    rng = np.random.default_rng(832)
    a = _channel(*(rng.normal(size=(n, 3)) for n in (1, 16, 73)))
    b = _channel(*(rng.normal(size=(n, 3)) + 2 for n in (11, 37)))
    p, q = np.full((3, 2), .5), np.full((2, 3), 1 / 3)

    def distances(left, right, spacing):
        f, g = point_site_features(p, q, [left], [right], spacing=spacing, align=False)
        return cdist(f, g)

    def move(channel):
        owners, points = channel
        order = rng.permutation(len(owners))
        return owners[order], points[order] * 10 + [17, -12, 25]

    original = distances(a, b, 1)
    np.testing.assert_allclose(distances(move(a), move(b), 10), original, atol=1e-6)
    assert not np.allclose(distances(a, b, 10), original)


def test_mid_quantiles_ignore_a_single_extreme_site():
    # At 128 sites none of the 32 midpoint ranks reaches either extreme.
    a = np.zeros((128, 3))
    a[-1] = [13, 21, -17]
    p = np.eye(1)
    f, g = point_site_features(p, p, [_channel(a)], [_channel(a[:1])], spacing=1, align=False)
    np.testing.assert_allclose(f, g, atol=1e-10)


def test_primary_position_adds_distances_to_the_nearer_projected_boundary():
    # The first projection is onto z. One observation lies inside the
    # interval and the other is outside it. The second channel is missing.
    a = _channel([[0, 0, 0], [0, 0, 8]])
    empty = (np.empty(0, dtype=int), np.empty((0, 3)))
    args = np.eye(1), np.eye(1), [a, empty], [a, empty]
    f, g = point_site_features(
        *args, spacing=2, aligned_source=[[0, 0, 6]], target=[[0, 0, 12]], align=False,
    )
    assert f.shape == g.shape == (1, 234)
    np.testing.assert_allclose(f[:, :104], g[:, :104])
    np.testing.assert_allclose([f[0, 104], g[0, 104]], np.arcsinh([1, 2]) / np.sqrt(104))
    assert not f[:, 117:].any() and not g[:, 117:].any()
    with pytest.raises(ValueError, match="both"):
        point_site_features(*args, spacing=2, aligned_source=[[0, 0, 6]], align=False)


def test_sparse_owners_across_empty_batches_keep_their_original_indices():
    p = eye(301, format="csr")
    sites = (np.array([300, 1, 300]), np.array([[1, 2, 3], [5, 0, 3], [1, 2, 3]]))
    empty = (np.empty(0, dtype=int), np.empty((0, 3)))
    f, g = point_site_features(p, p, [sites], [empty], spacing=2, align=False)
    np.testing.assert_array_equal(np.flatnonzero(f.any(axis=1)), [1, 300])
    assert not g.any()
    expected, _ = point_site_features(
        np.eye(2), np.eye(2), [_channel([[5, 0, 3]], [[1, 2, 3]])], [empty], spacing=2, align=False,
    )
    np.testing.assert_allclose(f[[1, 300]], expected)


def test_alignment_uses_anchors_across_channels():
    corners = np.array(list(product((-1, 1), repeat=3)))
    empty = np.empty((0, 3))
    # Neither channel supplies four independent anchors on its own.
    a = _channel(corners, corners + [9, 0, 0])
    b = _channel(empty, empty, corners + [0, 9, 0], corners + [0, 0, 9])
    right = [(ids, points[:, [1, 0, 2]] * [1, 2, -1] + [17, -5, 3])
             for ids, points in (a, b)]
    p = np.eye(4)
    f, g = point_site_features(p, p, [a, b], right, spacing=2)
    np.testing.assert_allclose(f, g, atol=1e-6)
    weak = p.copy()
    weak[-1] = [.51, 0, 0, .49]
    for forward, backward in ((p, weak), (weak, p)):
        with pytest.raises(ValueError, match="anchor"):
            point_site_features(forward, backward, [a, b], right, spacing=2)


def test_coordinate_input_validation():
    p = np.eye(1)
    sites = [_channel([[0, 1, 2]])]
    for bad in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="spacing"):
            point_site_features(p, p, sites, sites, spacing=bad, align=False)
    with pytest.raises(ValueError, match="align"):
        point_site_features(p, p, sites, sites, spacing=1, align=0)
    for bad in (np.eye(2), .5 * p, -p):
        with pytest.raises(ValueError):
            point_site_features(p, bad, sites, sites, spacing=1, align=False)
    for bad in ([], sites * 2, [([1], [[0, 0, 0]])], [([0], [[0, 0, np.nan]])]):
        with pytest.raises(ValueError):
            point_site_features(p, p, bad, sites, spacing=1, align=False)
