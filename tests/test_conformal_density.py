import numpy as np
import pytest
from scipy.integrate import quad

from reya.pointcloud import register_point_clouds


@pytest.fixture(scope="module")
def axes():
    # Equal masses on antipodes make the balanced frame the unit frame,
    # even though the three pairs carry different amounts of mass.
    x = np.vstack((np.eye(3), -np.eye(3)))
    return register_point_clouds(
        x, x, source_weights=[1, 2, 4] * 2, target_weights=[4, 2, 1] * 2,
    )


@pytest.mark.parametrize("bandwidth", [.02, .4, 1.5])
def test_weighted_density_uses_normalized_sphere_kernel_and_euclidean_volume(axes, bandwidth):
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 0., -1.], [.4, .8, -.5], [3., 1., 2.]])
    # A polar slice on S³ has area 4π sin²(theta). Integrate independently
    # of the implementation's normalization formula.
    def slice_mass(theta):
        chord = 2 * np.sin(theta / 2)
        return 4 * np.pi * np.sin(theta)**2 * np.exp(-.5 * (chord / bandwidth)**2)

    normalizer = quad(slice_mass, 0, np.pi, epsabs=1e-14)[0]
    scale = 2 / (1 + np.sum(points**2, axis=1))
    dot = points * scale[:, None]
    # The six lifted centers lie on the equator, so their dot products
    # with a query are exactly the signed first three lifted coordinates.
    kernel = np.exp((np.column_stack((dot, -dot)) - 1) / bandwidth**2)
    for side, weights in (("source", [1, 2, 4] * 2), ("target", [4, 2, 1] * 2)):
        expected = np.average(kernel, axis=1, weights=weights) / normalizer
        spherical = axes.density(points, bandwidth=bandwidth, side=side, spherical=True)
        np.testing.assert_allclose(spherical, expected, rtol=1e-9, atol=1e-14)
        values = axes.density(points, bandwidth=bandwidth, side=side)
        assert values.shape == (len(points),)
        assert np.all(np.isfinite(values) & (values >= 0))
        np.testing.assert_allclose(values, scale**3 * expected, rtol=1e-9, atol=1e-14)


def test_very_wide_kernel_tends_to_uniform_surface_measure(axes):
    points = [[0, 0, 0], [1, 2, 3], [1, 0, 0]]
    density = axes.density(points, bandwidth=1e200, spherical=True)
    np.testing.assert_allclose(density, 1 / (2 * np.pi**2))


@pytest.mark.parametrize("invert", [False, True])
def test_density_transforms_with_absolute_jacobian_of_paired_clouds(invert):
    rng = np.random.default_rng(722)
    x = rng.normal(size=(48, 3))
    weights = rng.uniform(.3, 2, len(x))
    order = rng.permutation(len(x))
    center = np.array([1.5, -1., .7])

    def warp(points):
        q = points - center
        scale = np.full(len(q), 2.75)
        if invert:
            scale /= np.sum(q**2, axis=1)
        return q * scale[:, None] + [2, 3, -1], scale**3

    y, _ = warp(x[order])
    fit = register_point_clouds(
        x, y, orientation="reflected" if invert else "proper",
        source_weights=weights, target_weights=7 * weights[order],
    )
    query = rng.normal(size=(19, 3))
    moved, jacobian = warp(query)
    source = fit.density(query, bandwidth=.6)
    target = fit.density(moved, side="target", bandwidth=.6)
    assert np.all(source > 0)
    np.testing.assert_allclose(source, target * jacobian, rtol=1e-9)
    np.testing.assert_allclose(
        fit.density(query, bandwidth=.6, spherical=True),
        fit.density(moved, side="target", bandwidth=.6, spherical=True),
        rtol=1e-9,
    )


@pytest.mark.parametrize("bandwidth", [0, -.5, np.nan, np.inf, -np.inf, True, .5j, [.5], 1e-200])
def test_density_rejects_invalid_bandwidth(axes, bandwidth):
    with pytest.raises(ValueError, match="bandwidth"):
        axes.density([[0, 0, 0]], bandwidth=bandwidth)


def test_density_rejects_invalid_options_and_queries(axes):
    with pytest.raises(ValueError, match="side"):
        axes.density([[0, 0, 0]], bandwidth=.5, side="both")
    with pytest.raises(ValueError, match="spherical"):
        axes.density([[0, 0, 0]], bandwidth=.5, spherical="False")
    for points in ([0, 1, 2], [[0, 1]], np.zeros((1, 3, 1)), [[np.inf, 0, 0]], [[0, 0, np.nan]]):
        with pytest.raises(ValueError):
            axes.density(points, bandwidth=.5)
