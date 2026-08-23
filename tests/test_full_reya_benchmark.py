from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.benchmark_full_reya import (
    UnsupportedRepairError,
    _append_checkpoint,
    _canonical_digest,
    _checkpoint_records,
    _quality_gates,
    _write_json,
    build_run_contract,
    repair_mesh,
)
from benchmarks.benchmark_protocol import (
    MANIFEST_PATH,
    landmark_indices,
    load_ground_truth,
    load_manifest,
    official_shrec_pairs,
    validate_manifest,
)
from reya import register_parameterizations, spherical_parameterize

from ._meshes import asymmetric_surface, octasphere, rotation


EXPECTED_PAIRS = {
    "tosca-wolf0-to-wolf1",
    "tosca-wolf0-to-wolf2",
    "shrec07-5-to-6",
    "scape-mesh000-to-mesh001",
    "tosca-cat0-to-cat1",
}


def test_committed_manifest_pins_the_declared_five_pair_panel() -> None:
    manifest = load_manifest()

    assert manifest["dataset"] == {
        "package": "surface-correspondence",
        "archive": "SurfCorr2.0.benchmarks.bins.zip",
        "bytes": 184438709,
        "sha256": "ee007e8bae590f3aef226fd44178714481dd6233f2b1988c86af892d2ad0bbc5",
        "benchmark_root": "CorrsBenchmark",
    }
    assert len(manifest["meshes"]) == 9
    assert {pair["id"] for pair in manifest["pairs"]} == EXPECTED_PAIRS
    assert manifest["meshes"]["shrec07-5"]["repair_operations"] == [
        "compress_handles"
    ]
    assert manifest["repair_policy"]["compress_handles"] == {
        "max_handles": 1,
        "max_generator_cycle_edges": 16,
        "max_cut_boundary_length_fraction": 0.1,
    }
    assert manifest["meshes"]["scape-mesh000"]["raw_topology"][
        "repair_requirements"
    ]["compression_disc_surgery"] is None
    sparse = next(pair for pair in manifest["pairs"] if pair["id"] == "shrec07-5-to-6")
    assert sparse["ground_truth"]["expected_population"] == 36
    assert sparse["ground_truth"]["query_record_one_based"] == 5


def test_manifest_rejects_path_escape_and_undeclared_repair() -> None:
    escaped = deepcopy(load_manifest())
    escaped["meshes"]["tosca-wolf0"]["path"] = "../wolf0.off"
    with pytest.raises(ValueError, match="cannot contain"):
        validate_manifest(escaped)

    omitted = deepcopy(load_manifest())
    omitted["meshes"]["tosca-cat0"]["repair_operations"] = []
    with pytest.raises(ValueError, match="repairs disagree"):
        validate_manifest(omitted)

    weakened = deepcopy(load_manifest())
    weakened["pairs"][0]["quality_gates"] = {}
    with pytest.raises(ValueError, match="quality gates changed"):
        validate_manifest(weakened)


def test_manifest_never_allows_dense_identity_for_shrec() -> None:
    manifest = deepcopy(load_manifest())
    sparse = next(pair for pair in manifest["pairs"] if pair["id"] == "shrec07-5-to-6")
    sparse["ground_truth"] = {
        "policy": "dense_compatible_vertex_numbering",
        "expected_population": 15154,
    }
    with pytest.raises(ValueError, match="ground_truth changed"):
        validate_manifest(manifest)


def test_official_shrec_query_parser_selects_global_same_class_pairs(tmp_path: Path) -> None:
    query = tmp_path / "Corr_SHREC.query"
    query.write_text(
        "SHREC\n1\n5\nSHREC\n1\n6\n"
        "SHREC\n20\n1\nSHREC\n20\n13\n"
    )

    assert official_shrec_pairs(query) == (("5", "6"), ("381", "393"))

    query.write_text("SHREC\n1\n5\nSHREC\n2\n6\n")
    with pytest.raises(ValueError, match="different classes"):
        official_shrec_pairs(query)


def test_landmarks_require_integral_unique_indices_and_matching_coordinates(
    tmp_path: Path,
) -> None:
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    landmarks = tmp_path / "sample.vts"
    landmarks.write_text("1 1 0 0\n3 0 0 1\n")
    assert np.array_equal(landmark_indices(landmarks, vertices), [1, 3])

    landmarks.write_text("1 1 0 0\n1 1 0 0\n")
    with pytest.raises(ValueError, match="duplicate"):
        landmark_indices(landmarks, vertices)

    landmarks.write_text("1 0 1 0\n")
    with pytest.raises(ValueError, match="disagree"):
        landmark_indices(landmarks, vertices)


def test_dense_ground_truth_depends_on_numbering_not_shared_faces() -> None:
    manifest = load_manifest()
    pair = next(pair for pair in manifest["pairs"] if pair["id"] == "tosca-wolf0-to-wolf1")
    source = np.zeros((4344, 3))
    target = np.ones((4344, 3))

    source_indices, target_indices, metadata = load_ground_truth(
        Path("/unused"), manifest, pair, source, target
    )

    assert np.array_equal(source_indices, np.arange(4344))
    assert np.array_equal(target_indices, source_indices)
    assert metadata["policy"] == "dense_compatible_vertex_numbering"


def test_boundary_repair_has_separate_receipt_and_preserves_original_indices() -> None:
    vertices, faces = octasphere(2)
    policy = {
        "cap_boundaries": {
            "max_boundary_length_fraction": 0.5,
            "max_boundary_edges": 512,
        }
    }

    repaired_vertices, repaired_faces, receipts, topology = repair_mesh(
        vertices, faces[1:], ["cap_boundaries"], policy
    )

    assert np.array_equal(repaired_vertices[: len(vertices)], vertices)
    assert len(repaired_vertices) == len(vertices) + 1
    assert len(repaired_faces) == len(faces) + 2
    assert receipts[0]["original_indices_preserved"] is True
    assert receipts[0]["before"]["boundary_edges"] == 3
    assert receipts[0]["after"]["boundary_edges"] == 0
    assert topology["closed_genus_zero"] is True


def test_undeclared_topology_repairs_fail_closed() -> None:
    vertices, faces = octasphere(1)
    with pytest.raises(UnsupportedRepairError, match="future_repair"):
        repair_mesh(
            vertices,
            faces,
            ["future_repair"],
            {"cap_boundaries": {}},
        )


def test_precomputed_parameterizations_use_the_same_registration_core() -> None:
    vertices, faces = asymmetric_surface(1)
    expected_rotation = rotation()
    permutation = np.random.default_rng(3).permutation(len(vertices))
    inverse = np.argsort(permutation)
    target_vertices = (vertices @ expected_rotation.T)[permutation]
    target_faces = inverse[faces]
    source = spherical_parameterize(vertices, faces)
    target = spherical_parameterize(target_vertices, target_faces)

    result = register_parameterizations(source, target, target_vertices)

    assert np.array_equal(result.src_to_dst, inverse)
    assert np.allclose(
        result.surface_transfer.surface_points,
        vertices @ expected_rotation.T,
        atol=1e-10,
    )


def test_quality_gates_report_every_observation() -> None:
    pair = {
        "quality_gates": {
            "normalized_euclidean_median_max": 0.025,
            "pck_0.10_min": 0.95,
        }
    }
    passing = _quality_gates(pair, {"median": 0.02, "pck_0.10": 0.96})
    failing = _quality_gates(pair, {"median": 0.03, "pck_0.10": 0.96})

    assert passing["passed"] is True
    assert failing["passed"] is False
    assert {check["metric"] for check in failing["checks"]} == set(
        pair["quality_gates"]
    )


def test_run_key_changes_with_solver_options_and_checkpoints_reject_mismatch(
    tmp_path: Path,
) -> None:
    manifest = load_manifest()
    pair_ids = ["tosca-wolf0-to-wolf1"]
    solver = {
        "flow_iterations": 80,
        "step_size": 0.1,
        "feature_weight": 0.25,
        "correspondence_feature_weight": 1.0,
        "trim_fraction": 1.0,
        "parameterization_method": "flash",
        "flash_anchor_trials": 8,
        "centering_measure": "triangle-3",
    }
    metric = {
        "geodesic_samples": 512,
        "skip_geodesic": False,
        "normalization": manifest["metric_policy"]["normalization"],
        "edge_geodesic": manifest["metric_policy"]["edge_geodesic"],
    }
    first = build_run_contract(manifest, MANIFEST_PATH, pair_ids, solver, metric)
    changed_solver = {**solver, "step_size": 0.2}
    second = build_run_contract(
        manifest, MANIFEST_PATH, pair_ids, changed_solver, metric
    )
    first_key, second_key = _canonical_digest(first), _canonical_digest(second)
    assert first_key != second_key

    checkpoint = tmp_path / "checkpoint.jsonl"
    record = {
        "pair_id": pair_ids[0],
        "status": "rejected",
        "failure_stage": "test",
        "failure": {"type": "RuntimeError", "message": "fixture"},
        "timing": {"pair_elapsed_seconds": 0.1},
        "peak_memory": {"process_peak_rss_bytes": 1},
    }
    _append_checkpoint(checkpoint, first_key, record)
    assert pair_ids[0] in _checkpoint_records(
        checkpoint, first_key, set(pair_ids)
    )
    with pytest.raises(ValueError, match="different run key"):
        _checkpoint_records(checkpoint, second_key)

    payload = json.loads(checkpoint.read_text())
    payload["record"]["pair_id"] = "different-pair"
    checkpoint.write_text(json.dumps(payload) + "\n")
    with pytest.raises(ValueError, match="identity"):
        _checkpoint_records(checkpoint, first_key, set(pair_ids))


def test_result_serialization_rejects_nonfinite_values() -> None:
    with pytest.raises(ValueError, match="Out of range float"):
        _write_json(None, {"metric": float("nan")})
