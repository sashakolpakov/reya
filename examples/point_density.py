"""Align partial clouds whose neighboring points can move in different directions."""
import numpy as np

from reya.pointcloud import match_point_features, register_point_coupling


def run(seed=921):
    rng = np.random.default_rng(seed)
    n = 1200
    points = rng.normal(size=(n, 3)) * [1, .6, .45]
    rates = rng.gamma(1.5, 20, size=(n, 24))
    # Two interleaved populations have opposite shifts. The two
    # measurement channels give a noisy indication of population.
    side = rng.integers(2, size=n)
    channels = 1 + 60 * np.eye(2)[side]
    moved = 1.4 * points[:, [1, 2, 0]] + [3, 1, -2]
    moved[:, 0] += (2 * side - 1) * .18 + .06 * np.sin(2 * points[:, 1])

    def observe(xyz, size):
        ids = rng.permutation(n)[:size]
        xyz = xyz[ids] + rng.normal(scale=.01, size=(size, 3))
        features = np.sqrt(rng.poisson(rates[ids]))
        marks = np.sqrt(rng.poisson(channels[ids]))
        return xyz, features, marks, ids

    x, f, a, source = observe(points, 1050)
    y, g, b, target = observe(moved, 950)
    p = match_point_features(x, y, f, g, spatial_weight=0)
    q = match_point_features(y, x, g, f, spatial_weight=0)
    uniform = register_point_coupling(x, y, p, q, background=1)
    fit = register_point_coupling(x, y, p, q)
    smooth = fit.refine_density()
    marked = fit.refine_density(a, b)
    query = fit.refine_density(a, b, query_fraction=.5)
    sx, sy = fit.residual_scales(marked, scale=.2)
    lo, hi = np.percentile(np.r_[sx, sy], [5, 95])
    rho = fit.density(x, bandwidth=.2)

    # Only the evaluation uses known correspondences.
    _, i, j = np.intersect1d(source, target, return_indices=True)

    def median_error(aligned):
        return float(np.median(np.linalg.norm(aligned[i] - y[j], axis=1)))

    return {
        "seed": seed, "shared": len(i), "scale_percentiles_5_95": [float(lo), float(hi)],
        "median_source_density": float(np.median(rho)),
        "median_error": {
            "uniform": median_error(uniform.transform(x)),
            "reciprocal": median_error(fit.transform(x)),
            "local": median_error(smooth.aligned_source),
            "marked": median_error(marked.aligned_source),
            "query_conditioned": median_error(query.aligned_source),
        },
    }


def main():
    report = run()
    lo, hi = report["scale_percentiles_5_95"]
    print(f"The central 90% of position scale multipliers ranged from {lo:.2f} to {hi:.2f}")
    print(f"Median source density at sampled points was {report['median_source_density']:.4f} per unit volume")
    for name, error in report["median_error"].items():
        print(f"{name.replace('_', ' ').capitalize()} gave median error {error:.4f} "
              f"over {report['shared']} shared points")


if __name__ == "__main__":
    main()
