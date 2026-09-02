from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import benchmarks.audit_surface_collection as surface_audit
from benchmarks.audit_surface_collection import (
    DEFECT_STRATA,
    _append_checkpoint,
    _checkpoint_records,
    audit_one,
    family,
    stratified_topology,
    summarize,
)
from ._meshes import octasphere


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


def test_surface_audit_applies_and_receipts_vertex_link_repair(
    tmp_path, monkeypatch
) -> None:
    mesh = tmp_path / "SCAPE" / "Meshes" / "mesh000.off"
    mesh.parent.mkdir(parents=True)
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ]
    )
    faces = np.vstack((tetrahedron(), tetrahedron()))
    faces[4:] = np.where(faces[4:] == 0, 0, faces[4:] + 3)
    rows = ["OFF", f"{len(vertices)} {len(faces)} 0"]
    rows.extend(" ".join(map(str, vertex)) for vertex in vertices)
    rows.extend("3 " + " ".join(map(str, face)) for face in faces)
    mesh.write_text("\n".join(rows) + "\n")

    def passthrough_completion(repaired_vertices, repaired_faces, **_limits):
        return SimpleNamespace(
            vertices=repaired_vertices,
            faces=repaired_faces,
            boundary_edges=0,
            boundary_loops=0,
            added_vertices=0,
            added_faces=0,
            boundary_length_fraction=0.0,
        )

    def normalize_to_sphere(input_vertices, _input_faces, **_limits):
        repaired_vertices = np.vstack((input_vertices, [[0.0, 0.0, 2.0]]))
        ring = range(1, 7)
        repaired_faces = []
        for vertex in ring:
            successor = 1 + vertex % 6
            repaired_faces.extend(((0, vertex, successor), (7, successor, vertex)))
        return SimpleNamespace(
            vertices=repaired_vertices,
            faces=np.asarray(repaired_faces, dtype=np.int64),
            splits=(SimpleNamespace(original_vertex=0),),
        )

    monkeypatch.setattr(surface_audit, "normalize_vertex_links", normalize_to_sphere)
    monkeypatch.setattr(surface_audit, "cap_boundary_loops", passthrough_completion)
    monkeypatch.setattr(
        surface_audit,
        "spherical_parameterize",
        lambda *_args, **_kwargs: SimpleNamespace(
            method="flash",
            anchor_attempts=1,
            flash_fixed_fraction=0.1,
            min_spherical_face_area=1e-6,
            sphere_area=4.0 * np.pi,
            centering=SimpleNamespace(residual=0.0),
        ),
    )

    observed = audit_one(
        "SCAPE",
        str(mesh),
        str(tmp_path),
        True,
        "flash",
        8,
        8,
        True,
        8,
        2.5,
        8,
        4,
        64,
        0.1,
        0.25,
        512,
    )

    assert observed["topology"]["disconnected_vertex_links"] == 1
    assert "topology_after_repairs" in observed, observed
    assert observed["topology_after_repairs"]["disconnected_vertex_links"] == 0
    assert observed["repairs"][0]["operation"] == "normalize_vertex_links"
    assert observed["repairs"][0]["added_vertices"] == 1
    assert observed["repairs"][0]["original_indices_preserved"] is True
    assert observed["parameterization"]["certified"] is True


def test_surface_audit_applies_and_receipts_degenerate_face_repair(
    tmp_path, monkeypatch
) -> None:
    mesh = tmp_path / "watertight_shrec07" / "Meshes" / "351.off"
    mesh.parent.mkdir(parents=True)
    vertices, faces = octasphere(1)
    vertices = vertices.copy()
    first, second, collapsed = faces[0]
    vertices[collapsed] = 0.5 * (vertices[first] + vertices[second])
    rows = ["OFF", f"{len(vertices)} {len(faces)} 0"]
    rows.extend(" ".join(map(str, vertex)) for vertex in vertices)
    rows.extend("3 " + " ".join(map(str, face)) for face in faces)
    mesh.write_text("\n".join(rows) + "\n")

    monkeypatch.setattr(
        surface_audit,
        "spherical_parameterize",
        lambda *_args, **_kwargs: SimpleNamespace(
            method="flash",
            anchor_attempts=1,
            flash_fixed_fraction=0.1,
            min_spherical_face_area=1e-6,
            sphere_area=4.0 * np.pi,
            centering=SimpleNamespace(residual=0.0),
        ),
    )

    observed = audit_one(
        "SHREC07",
        str(mesh),
        str(tmp_path),
        True,
        "flash",
        8,
        8,
        True,
        8,
        2.5,
        8,
        4,
        64,
        0.1,
        0.25,
        512,
    )

    repair = observed["repairs"][0]
    assert repair["operation"] == "normalize_degenerate_faces"
    assert repair["original_indices_preserved"] is True
    assert repair["original_face_count_preserved"] is True
    assert repair["degenerate_faces_repaired"] == 1
    assert repair["flips"][0]["inserted_diagonal_ratio"] <= 2.5
    assert observed["topology_after_repairs"]["closed_genus_zero"] is True
    assert observed["parameterization"]["certified"] is True


def test_checked_wide_surface_audits_preserve_scope_and_rejections() -> None:
    root = Path(__file__).resolve().parents[1] / "docs" / "_data"

    topology = json.loads(
        (root / "surface_collection_topology_551.json").read_text()
    )["summary"]
    assert topology["mesh_count"] == 551
    assert topology["collections"] == {"SCAPE": 71, "SHREC07": 400, "TOSCA": 80}
    assert topology["defect_strata"] == {
        "clean_closed_genus_zero": 357,
        "vertex_link_or_nonmanifold_surgery": 71,
        "boundary_surgery": 64,
        "positive_genus_compression_disc_surgery": 59,
        "residual_malformed": 0,
    }

    tosca = json.loads(
        (root / "surface_collection_tosca_flash_80.json").read_text()
    )
    assert tosca["summary"]["parameterizations_certified"] == 53
    assert tosca["summary"]["parameterizations_rejected"] == 27
    tosca_cmcf = json.loads(
        (root / "surface_collection_tosca_cmcf_failures_27.json").read_text()
    )
    assert tosca_cmcf["summary"]["parameterizations_certified"] == 0
    assert tosca_cmcf["summary"]["parameterizations_rejected"] == 27

    shrec = json.loads(
        (root / "surface_collection_shrec_flash_400.json").read_text()
    )
    assert shrec["summary"]["parameterizations_certified"] == 300
    assert shrec["summary"]["parameterizations_rejected"] == 100
    assert shrec["summary"]["rejected_before_parameterization"] == 60
    shrec_cmcf = json.loads(
        (root / "surface_collection_shrec_cmcf_failures_40.json").read_text()
    )
    assert shrec_cmcf["summary"]["parameterizations_certified"] == 0
    assert shrec_cmcf["summary"]["parameterizations_rejected"] == 40

    scape = json.loads(
        (root / "surface_collection_scape_repaired_flash_71.json").read_text()
    )
    assert scape["summary"]["parameterizations_certified"] == 71
    assert scape["summary"]["parameterizations_rejected"] == 0
    assert all(
        record["topology_after_repairs"]["closed_genus_zero"]
        and record["repairs"][0]["original_indices_preserved"]
        for record in scape["records"]
    )

    genus_one = json.loads(
        (root / "surface_collection_shrec_genus1_repair_46.json").read_text()
    )
    assert genus_one["summary"]["parameterizations_certified"] == 1
    assert genus_one["summary"]["rejected_before_parameterization"] == 45
    cycle_rejections = [
        record
        for record in genus_one["records"]
        if "cycle has" in record["parameterization"].get("error", "")
    ]
    assert len(cycle_rejections) == 41

    degenerate = json.loads(
        (root / "surface_collection_shrec351_degenerate_repair.json").read_text()
    )
    assert degenerate["integrity"]["input_sha256"] == (
        "e21c6263eacd168c05602afc0d68749e3baaf92cba70f122b15c9e9e9f764465"
    )
    assert degenerate["repair"]["degenerate_faces_repaired"] == 5
    assert degenerate["repair"]["original_indices_preserved"] is True
    assert degenerate["repair"]["original_face_count_preserved"] is True
    assert max(
        flip["inserted_diagonal_ratio"]
        for flip in degenerate["repair"]["flips"]
    ) <= degenerate["policy"]["max_inserted_diagonal_ratio"]
    assert degenerate["result"]["parameterization_certified"] is True

    cycle_sensitivity = json.loads(
        (root / "surface_collection_shrec_genus1_cycle256_46.json").read_text()
    )
    boundary_rejections = [
        record
        for record in cycle_sensitivity["records"]
        if "boundary is too large" in record["parameterization"].get("error", "")
    ]
    assert len(boundary_rejections) == 45
