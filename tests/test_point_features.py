import numpy as np
import pytest
from scipy import sparse
from scipy.spatial.distance import cdist

from reya.pointcloud import match_point_features


@pytest.mark.parametrize("d,k", [(2, 1), (257, 5), (257, 50)])
def test_augmented_distances_agree_with_exhaustive_interpolation(d, k):
    rng = np.random.default_rng(215)
    x, y = rng.normal(size=(29, 3)), rng.normal(size=(17, 3)) + [2, 3, 1]
    f, g = rng.normal(size=(29, d)), rng.normal(size=(17, d))
    options = dict(feature_weight=0.37, spatial_weight=1.8, k=k)
    result = match_point_features(x, y, f, g, **options)

    radius2 = np.mean(np.sum((y - y.mean(axis=0)) ** 2, axis=1))
    dist2 = 1.8**2 * cdist(x, y, "sqeuclidean") / radius2 + 0.37**2 * cdist(f, g, "sqeuclidean")
    expected = np.zeros_like(dist2)
    for row, distances in zip(expected, dist2):
        neighbors = np.argsort(distances)[:k]
        row[neighbors] = 1 / distances[neighbors]
        row /= row.sum()
    assert sparse.isspmatrix_csr(result)
    np.testing.assert_allclose(result.toarray(), expected, rtol=1e-5)

    # A large shared feature offset must not change high-dimensional rankings.
    p, q = rng.permutation(len(x)), rng.permutation(len(y))
    shuffled = match_point_features(
        10 * x[p] + 3, 10 * y[q] + 3, f[p] + 1e8, g[q] + 1e8, **options,
    )
    np.testing.assert_allclose(shuffled.toarray(), expected[p][:, q], rtol=1e-5)


def test_zero_spatial_weight_uses_only_feature_distances():
    rng = np.random.default_rng(54)
    x, y = rng.normal(size=(5, 3)), rng.normal(size=(7, 3))
    f, g = rng.normal(size=(5, 4)), rng.normal(size=(7, 4))
    expected = 1 / cdist(f, g, "sqeuclidean")
    expected /= expected.sum(axis=1, keepdims=True)
    for src, dst in ((x, y), (x + 100, y[::-1])):
        matrix = match_point_features(src, dst, f, g, spatial_weight=0)
        np.testing.assert_allclose(matrix.toarray(), expected)


@pytest.mark.parametrize("d", [1, 32])
def test_features_disambiguate_coincident_targets(d):
    x = np.array([[2, 0, 1]])
    y = np.array([[2, 0, 1], [1, 0, 1], [2, 0, 1]])
    f = np.full((1, d), 4)
    g = np.repeat([[1], [4], [4]], d, axis=1)
    geometry = match_point_features(x, y, f, g, feature_weight=0)
    combined = match_point_features(x, y, f, g)
    np.testing.assert_allclose(geometry.toarray(), [[0.5, 0, 0.5]])
    np.testing.assert_allclose(combined.toarray(), [[0, 0, 1]])


def test_directed_edges_resolve_swapped_neighbors():
    # The first two vertices share the same neighbors in opposite directions.
    x = np.array([[-0.1, 0, 0], [0.1, 0, 0], [0, 2, 0], [0, 0, 3]])
    y = np.vstack([x + 0.01, [4, 0, 0]])
    f = np.array([[0], [0], [4], [-3]])
    g = np.vstack([f, [7]])
    a = sparse.csr_matrix((np.ones(4), ([0, 2, 1, 3], [2, 1, 3, 0])), shape=(4, 4))
    b = sparse.block_diag([a.T, sparse.csr_matrix((1, 1))], format="csr")
    options = dict(source_graph=a, target_graph=b, k=3)
    plain = match_point_features(x, y, f, g, k=3)
    disabled = match_point_features(x, y, f, g, graph_weight=0, **options)
    np.testing.assert_allclose(disabled.toarray(), plain.toarray())
    empty = match_point_features(x, y, f, g, k=3, source_graph=a, target_graph=0 * b)
    np.testing.assert_allclose(empty.toarray(), plain.toarray())
    np.testing.assert_array_equal(plain.toarray().argmax(axis=1), np.arange(4))

    result = match_point_features(x, y, f, g, **options)
    assert sparse.isspmatrix_csr(result)
    assert np.all(result.data >= 0)
    assert np.all(np.diff(result.indptr) <= 3)
    np.testing.assert_allclose(result @ np.ones(len(y)), 1, atol=1e-6)
    np.testing.assert_array_equal(result.toarray().argmax(axis=1), [1, 0, 2, 3])

    p, q = [2, 0, 1, 3], [3, 4, 1, 2, 0]
    shuffled = match_point_features(
        x[p], y[q], f[p], g[q], source_graph=a[p][:, p], target_graph=b[q][:, q], k=3,
    )
    np.testing.assert_allclose(shuffled.toarray(), result.toarray()[p][:, q], atol=1e-10)


def test_invalid_point_features_and_options():
    x = np.eye(3)
    f = np.ones((3, 2))
    for inputs in (
        (x[:0], x, f[:0], f), (x, x[:, :2], f, f), (x * np.nan, x, f, f),
        (x, np.ones_like(x), f, f), (x, x, f[:2], f), (x, x, f, f[:, 0]),
        (x, x, f, f[:, :1]), (x, x, f[:, :0], f[:, :0]), (x, x, f, f * np.inf),
    ):
        with pytest.raises(ValueError):
            match_point_features(*inputs)
    for options in (
        {"k": 0}, {"k": True}, {"feature_weight": -1}, {"feature_weight": np.nan},
        {"spatial_weight": -1}, {"spatial_weight": 0, "feature_weight": 0},
        {"graph_weight": -1}, {"graph_weight": np.inf},
    ):
        with pytest.raises(ValueError):
            match_point_features(x, x, f, f, **options)


def test_graphs_must_be_paired_finite_nonnegative_and_correctly_sized():
    x = np.eye(3)
    a = sparse.eye(3, format="csr")
    for left, right in (
        (a, None), (None, a), (a[:2], a), (a, sparse.eye(2)), (-a, a), (a, a * np.nan),
    ):
        with pytest.raises(ValueError):
            match_point_features(x, x, x, x, source_graph=left, target_graph=right)


def test_block_transport_equals_mean_of_two_dense_directed_cosines():
    from reya._point_features import _profiles, _transport

    rng = np.random.default_rng(72)
    a, b = rng.integers(0, 7, size=(5, 5)), rng.integers(0, 7, size=(4, 4))
    a[2, :] = a[:, 2] = 0
    s = rng.random((5, 4))
    s /= s.sum(axis=1, keepdims=True)

    def unit(rows):
        norm = np.linalg.norm(rows, axis=1, keepdims=True)
        return rows / np.where(norm > 0, norm, 1)

    def profiles(graph, transport):
        out = unit(np.sqrt(graph))
        incoming = unit(np.sqrt(graph.T))
        return unit(np.column_stack([out @ transport, incoming @ transport]))

    direct = profiles(a, s) @ profiles(b, np.eye(4)).T
    reverse = profiles(b, s.T) @ profiles(a, np.eye(5)).T
    similarity = _transport(_profiles(a, 5), _profiles(b, 4), sparse.csr_matrix(s))
    blocked = np.vstack([similarity(slice(0, 2)), similarity(slice(2, 5))])
    np.testing.assert_allclose(blocked, (direct + reverse.T) / 2, atol=1e-12)


def test_partner_profiles_downweight_popular_targets_and_ignore_magnitudes():
    from reya._point_features import _profiles

    a = sparse.csr_matrix([[0, 9, 1], [0, 0, 0], [0, 5, 0]])
    actual = _profiles(a, 3, "partners").toarray()
    expected = np.array([
        [0, 3 ** -0.15, 2 ** -0.15, 0, 0, 0],
        [0, 0, 0, 3 ** -0.15, 0, 2 ** -0.15],
        [0, 3 ** -0.15, 0, 3 ** -0.15, 0, 0],
    ])
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(actual, _profiles(a.sign(), 3, "partners").toarray())
    np.testing.assert_array_equal(a.data, [9, 1, 5])


def test_partner_matching_handles_weight_noise_and_independent_permutations():
    rng = np.random.default_rng(10)
    x = rng.normal(size=(27, 3))
    x[1] = x[0]
    f = rng.normal(size=(27, 3))
    f[1] = f[0]
    a = sparse.csr_matrix(rng.random((27, 27)) < 0.18)
    b = a.astype(float)
    b.data = rng.uniform(1, 100, size=b.nnz)
    order = rng.permutation(len(x))
    result = match_point_features(
        x, x[order], f, f[order], graph_mode="partners",
        source_graph=a, target_graph=b[order][:, order],
    )
    np.testing.assert_array_equal(order[result.toarray().argmax(1)], np.arange(len(x)))
    clean = match_point_features(
        x, x, f, f, graph_mode="partners", source_graph=a, target_graph=a,
    )
    np.testing.assert_allclose(result.toarray(), clean.toarray()[:, order], atol=1e-12)
    np.testing.assert_allclose(result @ np.ones(len(x)), 1)
    with pytest.raises(ValueError, match="graph_mode"):
        match_point_features(x, x, f, f, graph_mode="unrecognized")
