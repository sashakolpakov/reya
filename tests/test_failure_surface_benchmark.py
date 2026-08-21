from benchmarks.benchmark_failure_surface import (
    classify_failure,
    make_cases,
    octasphere,
    pinch_one_edge,
    remove_polar_cap,
    topology_metrics,
    triangle_metrics,
)


def test_failure_classes_are_stable_and_specific():
    assert classify_failure(ValueError("closed edge-manifold mesh")) == "topology_boundary"
    assert classify_failure(
        ValueError(
            "faces must describe a closed edge-manifold mesh "
            "(boundary edges=4, non-manifold edges=0)"
        )
    ) == "topology_boundary"
    assert classify_failure(ValueError("non-manifold edges")) == "topology_nonmanifold"
    assert classify_failure(
        RuntimeError("FLASH pole chart contains a numerically collapsed face")
    ) == "pole_chart_collapse"
    assert classify_failure(RuntimeError("not locally injective")) == "spherical_injectivity"


def test_controlled_families_reach_the_intended_input_conditions():
    vertices, faces = octasphere(2)
    healthy = triangle_metrics(vertices, faces)
    sliver = triangle_metrics(pinch_one_edge(vertices, faces, 0.01), faces)
    hole_vertices, hole_faces = remove_polar_cap(vertices, faces, 0.8)
    hole = topology_metrics(hole_vertices, hole_faces)

    assert healthy["minimum_triangle_quality"] > 0.8
    assert sliver["minimum_triangle_quality"] < healthy["minimum_triangle_quality"] / 10.0
    assert hole["boundary_edges"] > 0
    assert hole["nonmanifold_edges"] == 0


def test_smoke_profile_contains_geometry_and_topology_controls():
    families = {case["family"] for case in make_cases("smoke")}
    assert {
        "resolution",
        "elongation",
        "neck",
        "sampling",
        "sliver",
        "hole",
        "open_control",
        "nonmanifold_control",
    } <= families
