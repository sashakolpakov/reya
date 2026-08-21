import numpy as np

from benchmarks.benchmark_tosca_wolf import (
    add_edge_geodesic_metrics,
    geodesic_sample,
    unique_ground_truth_pairs,
)


def test_unique_ground_truth_pairs_excludes_ambiguous_labels():
    source = np.array([10, 11, 12, 12, 13])
    target = np.array([13, 10, 11, 11, 14])

    source_indices, target_indices, metadata = unique_ground_truth_pairs(
        source, target
    )

    assert np.array_equal(source_indices, [0, 4])
    assert np.array_equal(target_indices, [1, 0])
    assert metadata["unambiguous_shared_labels"] == 2
    assert metadata["source_evaluation_fraction"] == 0.4


def test_large_geodesic_sample_is_deterministic_and_includes_endpoints():
    first = geodesic_sample(6_000, 5)
    second = geodesic_sample(6_000, 5)

    assert np.array_equal(first, second)
    assert np.array_equal(first, [0, 1499, 2999, 4499, 5999])
    assert len(geodesic_sample(100, 5)) == 100


def test_sampled_edge_geodesic_uses_ground_truth_target_indices():
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    source_indices = np.array([1, 3])
    truth_indices = np.array([2, 0])
    prediction = np.array([3, 2, 1, 0])
    methods = {"exact": {}}

    _, metadata = add_edge_geodesic_metrics(
        methods,
        {"exact": prediction},
        vertices,
        faces,
        source_indices,
        truth_indices,
        area_scale=1.0,
        requested_samples=0,
    )

    assert methods["exact"]["normalized_edge_geodesic"]["mean"] == 0.0
    assert metadata["policy"] == "all unambiguous pairs"
