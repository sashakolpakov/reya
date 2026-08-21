import numpy as np
import pytest

from reya import mobius_center, mobius_transform


def random_measure(seed: int = 4, count: int = 200):
    rng = np.random.default_rng(seed)
    points = rng.normal(size=(count, 3))
    points /= np.linalg.norm(points, axis=1)[:, None]
    weights = rng.random(count)
    weights /= weights.sum()
    return points, weights


def test_centering_balances_a_mobius_distorted_measure():
    points, weights = random_measure()
    distorted = mobius_transform(points, np.array([0.55, -0.2, 0.1]))
    result = mobius_center(distorted, weights)

    assert result.converged
    assert result.iterations < 10
    assert result.residual < 1e-9
    assert np.linalg.norm(np.sum(weights[:, None] * result.points, axis=0)) < 1e-9
    assert np.allclose(np.linalg.norm(result.points, axis=1), 1.0)


def test_centering_is_conformally_natural_up_to_rotation():
    points, weights = random_measure()
    transformed = mobius_transform(points, np.array([0.3, -0.25, 0.2]))
    source = mobius_center(points, weights).points
    target = mobius_center(transformed, weights).points
    u, _, vt = np.linalg.svd(source.T @ (weights[:, None] * target))
    rotation = vt.T @ u.T

    assert np.linalg.det(rotation) > 0
    assert np.max(np.linalg.norm(source @ rotation.T - target, axis=1)) < 1e-8


def test_noncollapse_guards_reject_boundary_and_unstable_measure():
    points, weights = random_measure(count=8)
    with pytest.raises(ValueError, match="strictly inside"):
        mobius_transform(points, np.array([1.0, 0.0, 0.0]))
    weights[:] = 0.5 / 7
    weights[0] = 0.5
    with pytest.raises(ValueError, match="unstable"):
        mobius_center(points, weights)

