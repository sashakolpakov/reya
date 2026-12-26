from dataclasses import replace

import numpy as np
import pytest

from reya import pointcloud as pc


def test_residual_scales_use_other_points_and_reverse_with_the_coupling():
    rng = np.random.default_rng(27)
    x = rng.normal(size=(13, 3))
    y = x[:-1] + .2 * rng.normal(size=(12, 3))
    x[-1] = x[0] + .001  # The nearest neighbor of row zero has no reciprocal mass.
    p = .8 * np.eye(13, 12) + .2 / 12
    p[-1] = 1 / 12
    q = np.column_stack((.7 * np.eye(12) + .3 / 12, np.zeros(12)))
    fit = pc.register_point_coupling(x, y, p, q)
    moved = fit.refine_density(neighbors=4)
    sx, sy = fit.residual_scales(moved, scale=.5, neighbors=1)

    # With one neighbor its kernel weight is one. An unsupported neighbor
    # leaves just the global prior, even if the query itself has a strong vote.
    distances = np.linalg.norm(x[:, None] - x, axis=2)
    np.fill_diagonal(distances, np.inf)
    nearest = distances.argmin(axis=1)
    d2 = np.sum(((moved.aligned_source[:, None] - y) / .5)**2, axis=2)
    weights = p * q.T / (1 + d2)
    errors = weights * d2
    prior = errors.sum() / weights.sum()
    variance = (prior + errors.sum(1)[nearest]) / (1 + weights.sum(1)[nearest])
    np.testing.assert_allclose(sx**2, .5 * (1 + variance / np.median(variance)))
    reverse = pc.register_point_coupling(y, x, q, p)
    ry, rx = reverse.residual_scales(reverse.refine_density(neighbors=4), scale=.5, neighbors=1)
    np.testing.assert_allclose(rx, sx)
    np.testing.assert_allclose(ry, sy)


def test_zero_residuals_have_unit_scales_and_invalid_settings_fail():
    x = np.random.default_rng(19).normal(size=(12, 3))
    fit = pc.register_point_coupling(x, x, np.eye(12), np.eye(12))
    exact = replace(fit.refine_density(), aligned_source=x, aligned_target=x)
    np.testing.assert_array_equal(fit.residual_scales(exact, scale=1), np.ones((2, 12)))
    for scale in (0, -1, True, [1.0], "1", np.inf, np.nan):
        with pytest.raises(ValueError, match="scale"):
            fit.residual_scales(exact, scale=scale)
    with pytest.raises(ValueError):
        fit.residual_scales(exact, scale=1, neighbors=0)
    with pytest.raises(ValueError, match="coupling"):
        pc.register_point_clouds(x, x).residual_scales(exact, scale=1)


EMPTY = [(np.empty(0, dtype=int), np.empty((0, 3)))]


def test_bidirectional_site_penalty_precedes_balancing_and_ranking():
    p = np.eye(2, 3)
    q = np.array([[.7, .3], [.5, .5], [0, 1.]])
    x, y = np.arange(6).reshape(2, 3), np.eye(3)
    ax, ay = x + 1, y - 2
    sx, sy = np.array([1., 2.]), np.array([.5, 1., 3.])
    options = dict(spacing=2, align=False)
    positions = dict(
        source=x, target=y, aligned_source=ax, aligned_target=ay, position_scales=(sx, sy),
    )
    pairs, scores = pc.rank_point_sites(p, q, EMPTY, EMPTY, **options, **positions)
    assert set(map(tuple, pairs)) == {(0, 0), (1, 1)}
    # Each reciprocal edge is isolated, so its weight solves w = A (1 - w)^2.
    # With no rival the score is 2w / (1 + w).
    forward = np.linalg.norm(ax - y[:2], axis=1) / (4 * sx)
    reverse = np.linalg.norm(x - ay[:2], axis=1) / (4 * sy[:2])
    affinity = np.sqrt(q.diagonal()) * np.exp(-6) / (1 + (forward**2 + reverse**2) / 2)
    expected = 1 - 1 / np.sqrt(1 + 4 * affinity)
    np.testing.assert_allclose(scores, expected[pairs[:, 0]])

    swapped, values = pc.rank_point_sites(
        q, p, EMPTY, EMPTY, source=y, target=x, aligned_source=ay, aligned_target=ax,
        position_scales=(sy, sx), **options,
    )
    np.testing.assert_array_equal(swapped, pairs[:, ::-1])
    np.testing.assert_allclose(scores, values)


def test_position_defaults_and_invalid_frames_or_scales():
    args = np.eye(2), np.eye(2), EMPTY, EMPTY
    x = np.arange(6).reshape(2, 3)
    forward = dict(spacing=1, align=False, aligned_source=x, target=x + 2)
    both = dict(**forward, source=x, aligned_target=x + 2)
    _, original = pc.rank_point_sites(*args, **forward)
    _, scores = pc.rank_point_sites(*args, **both)
    np.testing.assert_allclose(scores, original)
    for key in ("source", "aligned_target", "target", "aligned_source"):
        for bad in (None, x[:1], x[:, :2], np.full(x.shape, np.nan)):
            with pytest.raises(ValueError):
                pc.rank_point_sites(*args, **{**both, key: bad})
    for bad in ([1], [[1, 1]], [1, 0], [-1, 1], [np.inf, 1], [1, np.nan]):
        for scales in ((bad, [1, 1]), ([1, 1], bad)):
            with pytest.raises(ValueError, match="position_scales"):
                pc.rank_point_sites(*args, **both, position_scales=scales)
    with pytest.raises(ValueError):
        pc.rank_point_sites(*args, **forward, position_scales=([1, 1], [1, 1]))
