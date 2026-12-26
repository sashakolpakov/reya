import numpy as np
import pytest

from reya.pointcloud import register_point_clouds


def test_refinement_methods_preserve_weighted_reflected_conformal_match():
    rng = np.random.default_rng(31)
    x = rng.normal(size=(96, 3))
    weights = rng.uniform(0.3, 2.0, len(x))
    order = rng.permutation(len(x))
    q = x[order] - [2, -1, 2]
    y = 4 * q / np.sum(q**2, axis=1, keepdims=True) + [5, 1, -2]
    fit = register_point_clouds(
        x, y, orientation="reflected", source_weights=weights, target_weights=weights[order],
    )
    with pytest.raises(ValueError, match="method"):
        fit.refine(method="unknown")
    for method in ("local", "robust"):
        refined = fit.refine(method=method)
        assert refined.method == method
        np.testing.assert_allclose(refined.aligned_source[order], y, atol=1e-8)
        np.testing.assert_allclose(refined.aligned_target, x[order], atol=1e-8)
        np.testing.assert_array_equal(refined.correspondence.dst_to_src, order)


def test_auto_requires_dense_distinct_samples_on_both_sides():
    rng = np.random.default_rng(3)
    repeated = np.repeat(rng.normal(size=(40, 3)), 4, axis=0)
    dense = repeated + rng.normal(scale=0.005, size=repeated.shape)
    # An exact duplicate should not lower the measured spacing to zero.
    for x, y in ((repeated, dense), (dense, repeated)):
        fit = register_point_clouds(x, y)
        assert fit.refine(method="auto").method == "local"


def test_robust_refinement_recovers_stretch_and_shear_with_crop_and_outliers():
    rng = np.random.default_rng(27)
    centers = rng.normal(size=(14, 3)) * [1.5, 0.9, 0.7]
    x = (centers[:, None, :] + rng.normal(scale=0.07, size=(14, 80, 3))).reshape(-1, 3)
    truth = x @ [[1.09, 0.09, 0], [0, 0.93, -0.06], [0, 0, -1]]
    ids = rng.permutation(np.flatnonzero(x[:, 0] < np.quantile(x[:, 0], 0.95)))
    y = np.vstack([truth[ids], rng.normal(size=(30, 3)) + [4, 3, 2]])
    original_x, original_y = x.copy(), y.copy()

    fit = register_point_clouds(x, y, seed=27, orientation="reflected")
    before = fit.transform(x)
    original_map = fit.correspondence.forward.copy()
    auto = fit.refine()
    repeat = fit.refine(method="robust")
    assert auto.method == repeat.method == "robust"
    np.testing.assert_allclose(auto.aligned_source, repeat.aligned_source)
    np.testing.assert_allclose(auto.aligned_target, repeat.aligned_target)
    np.testing.assert_array_equal(x, original_x)
    np.testing.assert_array_equal(y, original_y)
    np.testing.assert_array_equal(fit.transform(x), before)
    assert (original_map != fit.correspondence.forward).nnz == 0

    def error(aligned):
        return np.median(np.linalg.norm(aligned[ids] - truth[ids], axis=1))

    assert error(auto.aligned_source) < 0.1 * error(before)
    assert np.mean(auto.correspondence.src_to_dst[ids] == np.arange(len(ids))) > 0.90
    np.testing.assert_allclose(auto.correspondence.forward @ np.ones(len(y)), 1.0)
    np.testing.assert_allclose(auto.correspondence.backward @ np.ones(len(x)), 1.0)
