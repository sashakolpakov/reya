"""Transfer a field between two unordered clouds with optional extra measurements."""

import numpy as np
from scipy.spatial.transform import Rotation

from reya.pointcloud import match_point_features, register_point_clouds


def main():
    rng = np.random.default_rng(42)
    source = rng.normal(size=(1200, 3)) * [1.4, 0.7, 0.45]
    source[:, 1] += 0.25 * source[:, 0] ** 2
    order = rng.permutation(len(source))
    target = source[order].copy()
    target[:, 2] += 0.09 * np.sin(2 * target[:, 0])
    target = Rotation.from_rotvec([0.4, -1.3, 0.2]).apply(target) + [3, 2, 1]

    target += rng.normal(scale=0.04, size=target.shape)
    fit = register_point_clouds(source, target)
    local = fit.refine()
    target_values = source[order, 0]
    for name, matches in (("Global", fit.correspondence), ("Local", local.correspondence)):
        values = matches.forward @ target_values
        error = np.mean(np.abs(values - source[:, 0]))
        accuracy = np.mean(order[matches.src_to_dst] == np.arange(len(source)))
        print(f"{name} matches {accuracy:.1%}, mean absolute field error {error:.5f}")
        np.testing.assert_allclose(matches.forward @ np.ones(len(target)), 1.0)

    # Give each point three noisy observations of a shared synthetic signal.
    # Keep the test field and the shuffle out of the matching coordinates.
    signal = rng.normal(size=(len(source), 3))
    f = signal + rng.normal(scale=0.05, size=signal.shape)
    g = signal[order] + rng.normal(scale=0.05, size=signal.shape)
    forward = match_point_features(local.aligned_source, target, f, g, feature_weight=0.3)
    best = np.asarray(forward.argmax(axis=1)).ravel()
    accuracy = np.mean(order[best] == np.arange(len(source)))
    error = np.mean(np.abs(forward @ target_values - source[:, 0]))
    print(f"With features {accuracy:.1%}, mean absolute field error {error:.5f}")
    np.testing.assert_allclose(forward @ np.ones(len(target)), 1.0)


if __name__ == "__main__":
    main()
