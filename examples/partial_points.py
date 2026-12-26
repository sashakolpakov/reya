"""Identify a subset of points from two incomplete, noisy directed networks."""

import numpy as np
from scipy.sparse import csr_matrix

from reya.pointcloud import match_point_features, rank_point_pairs, register_point_clouds


def main():
    rng = np.random.default_rng(11)
    n = 800
    xyz = rng.normal(size=(n, 3)) * [1.6, 0.9, 0.6]
    xyz[:, 1] += 0.3 * xyz[:, 0] ** 2
    # Many points share the same measurement. Their connections differ.
    signal = rng.normal(size=(24, 3))[rng.integers(24, size=n)]
    graph = csr_matrix(rng.random((n, n)) < 0.03, dtype=float)
    graph.setdiag(0)
    graph.eliminate_zeros()

    def observe(count):
        order = rng.permutation(n)[:count]
        points = xyz[order] + rng.normal(scale=0.15, size=(count, 3))
        features = signal[order] + rng.normal(scale=0.1, size=(count, 3))
        edges = graph[order][:, order]
        edges.data[rng.random(edges.nnz) < 0.15] = 0
        edges.eliminate_zeros()
        return points, features, edges, order

    x, f, a, src = observe(680)
    y, g, b, dst = observe(640)
    local = register_point_clouds(x, y).refine()
    forward = match_point_features(
        local.aligned_source, y, f, g, source_graph=a, target_graph=b, graph_mode="partners",
    )
    backward = match_point_features(
        local.aligned_target, x, g, f, source_graph=b, target_graph=a, graph_mode="partners",
    )
    ranked, scores = rank_point_pairs(forward, backward, a, b)
    i, j = ranked.T
    assert len(np.unique(i)) == len(np.unique(j)) == len(ranked)

    # Only evaluation uses the original indices.
    present = np.isin(src, dst)
    for cutoff in (20, 18):
        i, j = ranked[scores >= cutoff].T
        correct = (src[i] == dst[j]).sum()
        precision = f"{correct / len(i):.2%}" if len(i) else "undefined"
        print(f"Score >= {cutoff} gives {precision} precision and {correct / present.sum():.2%} recall")


if __name__ == "__main__":
    main()
