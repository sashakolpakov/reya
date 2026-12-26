import numpy as np
import pytest
from scipy import sparse

from reya.pointcloud import register_point_clouds, register_point_coupling


def _check_maps(matches, n, m, k):
    assert matches.forward.shape == (n, m)
    assert matches.backward.shape == (m, n)
    for matrix in (matches.forward, matches.backward):
        assert sparse.isspmatrix_csr(matrix)
        assert np.all(matrix.data > 0)
        assert np.all(np.diff(matrix.indptr) <= k)
        np.testing.assert_allclose(matrix.sum(axis=1).A1, 1)


@pytest.mark.parametrize("sign,orientation", [
    (1, "proper"), (-1, "reflected"), (1, "either"), (-1, "either"),
])
def test_reciprocal_support_recovers_shuffled_similarity(sign, orientation):
    rng = np.random.default_rng(73)
    x = rng.normal(size=(28, 3))
    order = rng.permutation(len(x))

    def transform(points):
        return points[:, [1, 2, 0]] * [3 * sign, 3, 3] + [1, -4, 2]

    # Each map also proposes the next index. Only the diagonal is reciprocal
    # before the target shuffle, with a different mass on each pair.
    def proposals():
        weight = rng.uniform(.2, .8, len(x))
        return np.diag(weight) + np.roll(np.diag(1 - weight), 1, axis=1)

    y = transform(x[order])
    p = sparse.csr_matrix(proposals()[:, order])
    q = sparse.csr_matrix(proposals()[order])
    fit = register_point_coupling(x, y, p, q, k=3, orientation=orientation)
    np.testing.assert_allclose(fit.rotation.T @ fit.rotation, np.eye(4), atol=1e-10)
    assert np.linalg.det(fit.rotation) == pytest.approx(sign)
    query = rng.normal(size=(5, 3))
    np.testing.assert_allclose(fit.transform(query), transform(query), atol=1e-9)
    np.testing.assert_allclose(fit.transform(transform(query), inverse=True), query, atol=1e-9)

    local = fit.refine_density()
    assert local.method == "density"
    np.testing.assert_allclose(local.aligned_source[order], y, atol=1e-9)
    np.testing.assert_allclose(local.aligned_target, x[order], atol=1e-9)
    for matches in (fit.correspondence, local.correspondence):
        _check_maps(matches, len(x), len(y), 3)
        np.testing.assert_array_equal(matches.src_to_dst, np.argsort(order))
        np.testing.assert_array_equal(matches.dst_to_src, order)


def _unequal_clouds():
    rng = np.random.default_rng(442)
    x = rng.normal(size=(30, 3))
    y = x[:-3] + .12 * np.sin(3 * x[:-3])
    p = rng.random((len(x), len(y))) + 100 * np.eye(len(x), len(y))
    q = rng.random((len(y), len(x))) + 80 * np.eye(len(y), len(x))
    q[:, -1] = 0  # This source has only background mass.
    return x, y, p / p.sum(axis=1, keepdims=True), q / q.sum(axis=1, keepdims=True)


@pytest.mark.parametrize("background", [.05, .4, 1.])
def test_coupling_marginals_use_products_and_separate_uniform_backgrounds(background):
    x, y, p, q = _unequal_clouds()
    fit = register_point_coupling(x, y, p, q, background=background)
    w = p * q.T
    for axis, mass in zip((1, 0), fit._mass):
        marginal = w.sum(axis=axis) / w.sum()
        np.testing.assert_allclose(mass, (1 - background) * marginal + background / len(mass))
    _check_maps(fit.correspondence, len(x), len(y), 8)


@pytest.mark.parametrize("query_fraction", [0., .5])
def test_density_is_reversible_and_independent_of_coordinate_units(query_fraction):
    x, y, p, q = _unequal_clouds()
    rng = np.random.default_rng(72)
    a, b = rng.random((len(x), 4)), rng.random((len(y), 4))
    original = [v.copy() for v in (x, y, p, q, a, b)]
    forward, backward = sparse.csr_matrix(p), sparse.csr_matrix(q)
    fit = register_point_coupling(x, y, forward, backward, k=4)
    before = fit.transform(x)
    local = fit.refine_density(a, b, neighbors=6, query_fraction=query_fraction)
    _check_maps(local.correspondence, len(x), len(y), 4)
    assert np.isfinite(local.aligned_source).all()
    assert not np.allclose(local.aligned_source, before)
    np.testing.assert_array_equal(fit.transform(x), before)
    for data, expected in zip((x, y, forward.toarray(), backward.toarray(), a, b), original):
        np.testing.assert_array_equal(data, expected)

    reverse = register_point_coupling(10 * y, .25 * x, q, p, k=4)
    moved = reverse.refine_density(b, a, neighbors=6, query_fraction=query_fraction)
    np.testing.assert_allclose(moved.aligned_target, 10 * local.aligned_source, atol=1e-8)
    np.testing.assert_allclose(moved.aligned_source, .25 * local.aligned_target, atol=1e-8)


def test_query_motion_is_bounded_in_each_predicted_cloud_and_skips_unsupported_rows():
    x, y, p, q = _unequal_clouds()
    p[:, -1] = 0  # Now the final target also has only background mass.
    p /= p.sum(axis=1, keepdims=True)
    x[1], y[1] = x[0], y[0]
    fit = register_point_coupling(x, y, p, q)
    # Suppress neighbor shifts to leave the first two predictions coincident.
    marks = np.zeros((len(x), 1)), np.zeros((len(y), 1))
    plain = fit.refine_density(*marks)
    zero = fit.refine_density(*marks, query_fraction=0)
    fraction = .025
    moved = fit.refine_density(*marks, query_fraction=fraction)
    for attr in ("aligned_source", "aligned_target"):
        before, after = getattr(plain, attr), getattr(moved, attr)
        np.testing.assert_array_equal(getattr(zero, attr), before)
        np.testing.assert_array_equal(after[[0, 1, -1]], before[[0, 1, -1]])
        distances = np.linalg.norm(before[:, None] - before[None, :], axis=2)
        spacing = np.sort(distances, axis=1)[:, 1]
        shift = np.linalg.norm(after - before, axis=1)
        assert np.all(shift <= fraction * spacing + 1e-12)
        assert np.any((spacing > 0) & np.isclose(shift, fraction * spacing))
        changed = np.linalg.norm(after[:, None] - after[None, :], axis=2)
        assert np.all(np.abs(changed - distances) <= 2 * fraction * distances + 1e-12)


def test_query_motion_toward_a_single_candidate_retains_the_neighbor_estimate():
    x = np.random.default_rng(27).normal(size=(19, 3))
    y = x + .01 * np.sin(3 * x)
    eye = np.eye(len(x))
    fit = register_point_coupling(x, y, eye, eye)
    plain = fit.refine_density()
    moved = fit.refine_density(query_fraction=.5)
    # With one unit-weight candidate per row both residual scales are ordinary
    # medians. The small deformation keeps the corrections below the cap.
    dx, dy = y - plain.aligned_source, x - plain.aligned_target
    u, v = np.linalg.norm(dx, axis=1), np.linalg.norm(dy, axis=1)
    cost = ((u / np.median(u))**2 + (v / np.median(v))**2) / (2 * 1.5**2)
    np.testing.assert_allclose(
        moved.aligned_source - plain.aligned_source, dx / (2 + cost[:, None]), atol=1e-12,
    )
    np.testing.assert_allclose(
        moved.aligned_target - plain.aligned_target, dy / (2 + cost[:, None]), atol=1e-12,
    )


def test_zero_median_residual_preserves_exact_matches_despite_secondary_votes():
    x = np.vstack((np.eye(3), -np.eye(3)))
    p = np.eye(len(x))
    p[0, 0] = p[3, 3] = .95
    p[0, 3] = p[3, 0] = .05
    fit = register_point_coupling(x, x, p, p)
    with np.errstate(divide="raise", invalid="raise"):
        moved = fit.refine_density(query_fraction=.5)
    np.testing.assert_allclose(moved.aligned_source, x, atol=1e-12)
    np.testing.assert_allclose(moved.aligned_target, x, atol=1e-12)


@pytest.mark.parametrize("fraction", [-.01, .51, True, False, "0", [.2], np.nan, np.inf, -np.inf])
def test_invalid_query_fraction(fraction):
    fit = register_point_coupling(*_unequal_clouds())
    with pytest.raises(ValueError, match="query_fraction"):
        fit.refine_density(query_fraction=fraction)


def test_one_neighbor_shrinks_the_other_points_displacement_and_excludes_self():
    x = np.random.default_rng(131).normal(size=(17, 3))
    y = x + .15 * np.sin(3 * x)
    eye = np.eye(len(x))
    fit = register_point_coupling(x, y, eye, eye)
    aligned = fit.transform(x)
    distances = np.linalg.norm(x[:, None] - x[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    displacement = (y - aligned)[np.argmin(distances, axis=1)]
    shift = fit.refine_density(neighbors=1).aligned_source - aligned
    shrink = np.sum(shift * displacement, axis=1) / np.sum(displacement**2, axis=1)
    assert np.all((0 < shrink) & (shrink < 1))
    np.testing.assert_allclose(shift, shrink[:, None] * displacement, atol=1e-12)


def test_coincident_points_still_use_only_one_neighbor_when_requested():
    x = np.random.default_rng(90).normal(size=(21, 3))
    x[:3] = x[0]
    y = x + .2 * np.cos(4 * x)
    eye = np.eye(len(x))
    fit = register_point_coupling(x, y, eye, eye)
    shift = fit.refine_density(neighbors=1).aligned_source - fit.transform(x)
    # The nearest two indices may omit the query itself. All three duplicates
    # still have the same displacement evidence from exactly one other point.
    assert np.linalg.norm(shift[0]) > 0
    np.testing.assert_allclose(shift[1:3], shift[[0, 0]])


def test_density_weights_neighbors_by_feature_direction_and_skips_zero_rows():
    x, y, p, q = _unequal_clouds()
    fit = register_point_coupling(x, y, p, q)
    plain = fit.refine_density(neighbors=8)
    # Parallel marks have cosine one even if their magnitudes differ.
    a = np.arange(len(x))[:, None]
    b = np.arange(1, len(y) + 1)[:, None]
    marked = fit.refine_density(a, b, neighbors=8)
    np.testing.assert_allclose(marked.aligned_source[0], fit.transform(x)[0])
    np.testing.assert_allclose(marked.aligned_target, plain.aligned_target)
    # Distinct one-hot marks suppress every neighbor, in both directions.
    isolated = fit.refine_density(np.eye(len(x)), np.eye(len(x))[:len(y)], neighbors=8)
    np.testing.assert_allclose(isolated.aligned_source, fit.transform(x))
    np.testing.assert_allclose(isolated.aligned_target, fit.transform(y, inverse=True))


def test_known_parity_resolves_rank_three_but_rank_two_is_ambiguous():
    tetra = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
    square = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], float)
    eye = np.eye(4)
    with pytest.raises(ValueError):
        register_point_coupling(tetra, tetra, eye, eye, orientation="either")
    for orientation, sign in (("proper", 1), ("reflected", -1)):
        target = tetra * [sign, 1, 1]
        fit = register_point_coupling(tetra, target, eye, eye, orientation=orientation)
        np.testing.assert_allclose(fit.transform(tetra), target, atol=1e-9)
        assert np.linalg.det(fit.rotation) == pytest.approx(sign)
        with pytest.raises(ValueError):
            register_point_coupling(square, square, eye, eye, orientation=orientation)


def test_uniform_coupling_cannot_infer_a_rotation_from_roundoff():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(21, 3)), rng.normal(size=(16, 3))
    # The cross moment is the outer product of two balanced means, both zero.
    p = np.full((len(x), len(y)), 1 / len(y))
    q = np.full((len(y), len(x)), 1 / len(x))
    with pytest.raises(ValueError, match="rank"):
        register_point_coupling(x, y, p, q, orientation="either")


def test_coupling_requires_reciprocal_support_and_compatible_stochastic_maps():
    x, y, p, q = _unequal_clouds()
    eye = np.eye(len(x))
    with pytest.raises(ValueError):
        register_point_coupling(x, x, eye, np.roll(eye, 1, axis=1))
    bad = p.copy()
    bad[0, :2] = [-.1, .1 + p[0, :2].sum()]
    for a, b in ((p[:-1], q), (p, q[:, :-1]), (p[:, :-1], q[:-1]), (bad, q),
                 (2 * p, q), (p, q * np.nan)):
        with pytest.raises(ValueError):
            register_point_coupling(x, y, a, b)


@pytest.mark.parametrize("options", [
    {"orientation": "unknown"}, {"k": 0}, {"k": True}, {"background": 0},
    {"background": -.1}, {"background": 1.1}, {"background": np.inf}, {"background": np.nan},
])
def test_invalid_coupling_options(options):
    with pytest.raises(ValueError):
        register_point_coupling(*_unequal_clouds(), **options)


def test_density_requires_a_coupling_and_valid_marks_and_neighborhoods():
    x, y, p, q = _unequal_clouds()
    with pytest.raises(ValueError):
        register_point_clouds(x, x).refine_density()
    fit = register_point_coupling(x, y, p, q)
    a, b = np.ones((len(x), 2)), np.ones((len(y), 2))
    for left, right in ((None, b), (a, None), (a[:-1], b), (a, b[:-1]), (a, b[:, :1]),
                        (a[:, 0], b), (-a, b), (a, -b), (a * np.inf, b), (a, b * np.nan)):
        with pytest.raises(ValueError):
            fit.refine_density(left, right)
    for invalid in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            fit.refine_density(neighbors=invalid)
