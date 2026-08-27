from __future__ import annotations

import numpy as np

from benchmarks.audit_surface_collection import (
    DEFECT_STRATA,
    _append_checkpoint,
    _checkpoint_records,
    family,
    stratified_topology,
    summarize,
)


def tetrahedron(offset: int = 0) -> np.ndarray:
    return offset + np.array(
        [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64
    )


def periodic_torus(size: int = 3) -> np.ndarray:
    def vertex(row: int, column: int) -> int:
        return (row % size) * size + column % size

    faces = []
    for row in range(size):
        for column in range(size):
            lower_left = vertex(row, column)
            lower_right = vertex(row, column + 1)
            upper_left = vertex(row + 1, column)
            upper_right = vertex(row + 1, column + 1)
            faces.extend(
                (
                    (lower_left, lower_right, upper_right),
                    (lower_left, upper_right, upper_left),
                )
            )
    return np.asarray(faces, dtype=np.int64)


def test_family_labels_are_deterministic() -> None:
    assert family("TOSCA", "gorilla14") == "gorilla"
    assert family("SCAPE", "mesh042") == "registered-human"
    assert family("SHREC07", "1") == "watertight-class-01"
    assert family("SHREC07", "400") == "watertight-class-20"


def test_summary_counts_rejections_separately() -> None:
    clean_topology = {
        "closed_genus_zero": True,
        "defect_stratum": DEFECT_STRATA[0],
        "repair_requirements": {
            "vertex_surgery": False,
            "boundary_surgery": False,
            "compression_disc_surgery": False,
        },
    }
    boundary_topology = {
        "closed_genus_zero": False,
        "defect_stratum": DEFECT_STRATA[2],
        "repair_requirements": {
            "vertex_surgery": False,
            "boundary_surgery": True,
            "compression_disc_surgery": False,
        },
    }
    records = [
        {
            "collection": "TOSCA",
            "family": "wolf",
            "topology": clean_topology,
            "parameterization": {"attempted": True, "certified": True},
        },
        {
            "collection": "TOSCA",
            "family": "wolf",
            "topology": boundary_topology,
            "parameterization": {
                "attempted": False,
                "certified": False,
                "failure_stage": "completion",
            },
        },
    ]
    observed = summarize(records)
    assert observed["mesh_count"] == 2
    assert observed["defect_strata"][DEFECT_STRATA[0]] == 1
    assert observed["defect_strata"][DEFECT_STRATA[2]] == 1
    assert observed["repair_requirements"]["boundary_surgery"] == 1
    assert observed["parameterizations_certified"] == 1
    assert observed["parameterizations_attempted"] == 1
    assert observed["parameterizations_rejected"] == 1
    assert observed["rejected_before_parameterization"] == 1


def test_clean_sphere_and_closed_torus_have_distinct_strata() -> None:
    sphere = stratified_topology(np.zeros((4, 3)), tetrahedron())
    torus_faces = periodic_torus()
    torus = stratified_topology(np.zeros((9, 3)), torus_faces)

    assert sphere["defect_stratum"] == DEFECT_STRATA[0]
    assert sphere["inferred_orientable_genus"] == 0
    assert sphere["nonmanifold_vertex_links"] == 0
    assert torus["defect_stratum"] == DEFECT_STRATA[3]
    assert torus["inferred_orientable_genus"] == 1
    assert torus["repair_requirements"]["compression_disc_surgery"] is True


def test_disconnected_vertex_link_is_not_mistaken_for_a_manifold() -> None:
    # Two tetrahedral spheres meeting only at vertex zero have manifold edges,
    # but the link of zero is two disjoint cycles.
    pinched_faces = np.vstack((tetrahedron(), tetrahedron()[[0, 1, 2, 3]]))
    pinched_faces[4:] = np.where(
        pinched_faces[4:] == 0, 0, pinched_faces[4:] + 3
    )
    observed = stratified_topology(np.zeros((7, 3)), pinched_faces)

    assert observed["nonmanifold_edges"] == 0
    assert observed["disconnected_vertex_links"] == 1
    assert observed["disconnected_vertex_link_vertices"] == [0]
    assert observed["nonmanifold_vertex_links"] == 1
    assert observed["defect_stratum"] == DEFECT_STRATA[1]
    assert observed["repair_requirements"]["vertex_surgery"] is True


def test_boundary_precedes_known_compression_disc_repair() -> None:
    punctured_torus = periodic_torus()[:-1]
    observed = stratified_topology(np.zeros((9, 3)), punctured_torus)

    assert observed["boundary_components"] == 1
    assert observed["inferred_orientable_genus"] == 1
    assert observed["defect_stratum"] == DEFECT_STRATA[2]
    assert observed["repair_requirements"] == {
        "vertex_surgery": False,
        "boundary_surgery": True,
        "compression_disc_surgery": True,
    }


def test_disconnected_manifold_components_are_residual_malformed() -> None:
    faces = np.vstack((tetrahedron(), tetrahedron(4)))
    observed = stratified_topology(np.zeros((8, 3)), faces)

    assert observed["connected_components"] == 2
    assert observed["nonmanifold_vertex_links"] == 0
    assert observed["defect_stratum"] == DEFECT_STRATA[4]


def test_surface_audit_checkpoint_round_trip_and_truncated_tail(tmp_path) -> None:
    path = tmp_path / "audit.jsonl"
    record = {
        "collection": "TOSCA",
        "shape": "wolf0",
        "parameterization": {"attempted": False},
    }
    _append_checkpoint(path, "run-key", record)
    with path.open("a") as stream:
        stream.write('{"interrupted":')

    recovered = _checkpoint_records(path, "run-key", {"TOSCA/wolf0"})

    assert recovered == {"TOSCA/wolf0": record}
