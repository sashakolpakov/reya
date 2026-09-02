from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from benchmarks.benchmark_full_reya import (
    UnsupportedRepairError,
    _append_checkpoint,
    _canonical_digest,
    _checkpoint_records,
    _paths_overlap,
    _quality_gates,
    _validate_query_details_artifact,
    _write_query_details,
    _write_json,
    build_run_contract,
    repair_mesh,
)
from benchmarks.benchmark_tosca_wolf import summary
from benchmarks.benchmark_protocol import (
    MANIFEST_PATH,
    landmark_indices,
    load_ground_truth,
    load_manifest,
    official_shrec_pairs,
    validate_manifest,
)
from reya import (
    register_parameterizations,
    select_registration_sign_candidate,
    spherical_parameterize,
)

from ._meshes import asymmetric_surface, octasphere, rotation


EXPECTED_PAIRS = {
    "tosca-wolf0-to-wolf1",
    "tosca-wolf0-to-wolf2",
    "shrec07-5-to-6",
    "scape-mesh000-to-mesh001",
    "tosca-cat0-to-cat1",
}
CURRENT_RECEIPT = (
    Path(__file__).resolve().parents[1] / "docs" / "_data" / "full_reya_smoke_v3.json"
)


def test_current_checked_receipt_completes_the_five_pair_gate() -> None:
    receipt = json.loads(CURRENT_RECEIPT.read_text())

    assert receipt["run_key"] == (
        "0575c2699443b673006468080b21751e9b24d10816108c4433b2a522401e3e26"
    )
    assert receipt["summary"] == {
        "panel_pairs_declared": 5,
        "pairs_selected": 5,
        "pairs_completed": 5,
        "pairs_rejected": 0,
        "quality_gate_failures": 0,
        "selected_checks_passed": True,
        "passed": True,
    }
    assert {record["pair_id"] for record in receipt["records"]} == EXPECTED_PAIRS
    assert all(record["status"] == "completed" for record in receipt["records"])
    assert all(record["quality_gates"]["passed"] for record in receipt["records"])

    solver = receipt["run_contract"]["solver_options"]
    assert solver["rotation_refinement_fraction"] == 0.7
    assert solver["rotation_candidate_rescore_margin"] == 0.001
    assert solver["rotation_candidate_recovery_margin"] == 0.005
    assert solver["rotation_candidate_recovery_ratio"] == 0.75

    expected = {
        "tosca-wolf0-to-wolf1": (0.018740491169510973, 0.9802025782688766),
        "tosca-wolf0-to-wolf2": (0.03554761632884708, 0.8911141804788214),
        "shrec07-5-to-6": (0.08767791377461027, 0.6388888888888888),
        "scape-mesh000-to-mesh001": (0.03123037618220434, 0.95552),
        "tosca-cat0-to-cat1": (0.08015698841660232, 0.6264429626442962),
    }
    for record in receipt["records"]:
        metrics = record["methods"]["full_reya_density_vertex"][
            "normalized_euclidean"
        ]
        median, pck = expected[record["pair_id"]]
        assert metrics["median"] == pytest.approx(median)
        assert metrics["pck_0.10"] == pytest.approx(pck)


def _query_detail_fixture() -> tuple[dict[str, np.ndarray], dict]:
    errors = {
        "full_reya_density_vertex": np.array([0.0, 0.5]),
        "sphere_nearest_vertex_ablation": np.array([0.0, 0.0]),
        "continuous_surface_transfer_ablation": np.array([0.1, 0.2]),
    }
    geodesics = {
        "full_reya_density_vertex": np.array([0.3]),
        "sphere_nearest_vertex_ablation": np.array([0.4]),
        "continuous_surface_transfer_ablation": np.array([0.5]),
    }
    values: dict[str, np.ndarray] = {
        "normalization_sqrt_raw_target_area": np.asarray(2.0, dtype="<f8"),
        "raw_source_vertex_count": np.asarray(2, dtype="<i8"),
        "repaired_source_vertex_count": np.asarray(3, dtype="<i8"),
        "raw_target_vertex_count": np.asarray(3, dtype="<i8"),
        "raw_target_face_count": np.asarray(1, dtype="<i8"),
        "repaired_target_vertex_count": np.asarray(4, dtype="<i8"),
        "repaired_target_face_count": np.asarray(2, dtype="<i8"),
        "q_source_raw_id": np.array([0, 1], dtype="<i8"),
        "q_truth_target_raw_id": np.array([1, 2], dtype="<i8"),
        "q_full_reya_density_vertex_target_repaired_id": np.array(
            [1, 3], dtype="<i8"
        ),
        "q_sphere_nearest_vertex_ablation_target_repaired_id": np.array(
            [1, 2], dtype="<i8"
        ),
        "transfer_source_repaired_id": np.arange(3, dtype="<i8"),
        "transfer_target_repaired_face_id": np.array([0, 1, 1], dtype="<i8"),
        "transfer_target_repaired_face_vertices": np.array(
            [[0, 1, 2], [0, 2, 3], [0, 2, 3]], dtype="<i8"
        ),
        "transfer_barycentric": np.array(
            [[1.0, 0.0, 0.0], [0.2, 0.3, 0.5], [0.1, 0.1, 0.8]],
            dtype="<f8",
        ),
        "transfer_locator_used_global_fallback": np.array([0, 0, 1], dtype="u1"),
        "transfer_preclip_min_barycentric": np.array([0.0, 0.2, 0.1]),
        "transfer_selected_face_chord_cross_norm": np.array([1.0, 0.8, 0.8]),
        "transfer_selected_face_gram_condition_number": np.array([1.0, 2.0, 2.0]),
        "transfer_ray_plane_abs_cosine": np.array([1.0, 0.8, 0.7]),
        "transfer_minimum_oriented_edge_margin": np.array([0.0, 0.1, -1e-12]),
        "g_query_position": np.array([1], dtype="<i8"),
    }
    methods = {}
    target_ids = {
        "full_reya_density_vertex": np.array([2], dtype="<i8"),
        "sphere_nearest_vertex_ablation": np.array([1], dtype="<i8"),
        "continuous_surface_transfer_ablation": np.array([0], dtype="<i8"),
    }
    for method in errors:
        values[f"q_{method}_normalized_euclidean"] = errors[method]
        values[f"g_{method}_target_raw_id"] = target_ids[method]
        values[f"g_{method}_normalized_edge_geodesic"] = geodesics[method]
        methods[method] = {
            "normalized_euclidean": summary(errors[method]),
            "normalized_edge_geodesic": summary(geodesics[method]),
        }
    methods["full_reya_density_vertex"]["exact_vertex_fraction"] = 0.5
    methods["sphere_nearest_vertex_ablation"]["exact_vertex_fraction"] = 1.0
    sample = values["g_query_position"]
    record = {
        "ground_truth": {"expected_population": 2},
        "methods": methods,
        "geodesic_evaluation": {
            "sample_count": 1,
            "population_count": 2,
            "sample_pair_index_sha256": hashlib.sha256(sample.tobytes()).hexdigest(),
        },
    }
    return values, record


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


def test_precomputed_parameterizations_can_skip_continuous_surface_transfer() -> None:
    vertices, faces = asymmetric_surface(1)
    source = spherical_parameterize(vertices, faces)
    target = spherical_parameterize(vertices, faces)

    result = register_parameterizations(
        source,
        target,
        compute_surface_transfer=False,
    )

    assert np.array_equal(result.src_to_dst, np.arange(len(vertices)))
    assert result.surface_transfer is None


def test_retained_sign_candidate_rebuilds_the_discrete_registration() -> None:
    vertices, faces = asymmetric_surface(1)
    source = spherical_parameterize(vertices, faces)
    target = spherical_parameterize(vertices, faces)
    result = register_parameterizations(
        source,
        target,
        rotation_candidate_rescore_margin=1.0,
        compute_surface_transfer=False,
    )
    current = result.rotation_refinement.selected_candidate_index
    candidate = 3 - current

    updated = select_registration_sign_candidate(result, candidate)

    assert updated.rotation_refinement.selected_candidate_index == candidate
    assert (
        updated.rotation_refinement.pre_collection_sign_selected_candidate_index
        == current
    )
    assert updated.rotation_refinement.collection_sign_switched is True
    assert np.array_equal(
        updated.rotation,
        result.rotation_refinement.candidate_refined_rotations[candidate],
    )
    assert updated.src_to_dst.shape == (len(vertices),)
    assert updated.surface_transfer is None


def test_surface_transfer_requires_target_vertices() -> None:
    vertices, faces = asymmetric_surface(1)
    source = spherical_parameterize(vertices, faces)
    with pytest.raises(ValueError, match="dst_vertices are required"):
        register_parameterizations(source, source)


def test_quality_gates_report_every_observation() -> None:
    pair = {
        "quality_gate_scope": "software_no_regression",
        "quality_gates": {
            "normalized_euclidean_median_max": 0.025,
            "pck_0.10_min": 0.95,
        }
    }
    passing = _quality_gates(pair, {"median": 0.02, "pck_0.10": 0.96})
    failing = _quality_gates(pair, {"median": 0.03, "pck_0.10": 0.96})

    assert passing["passed"] is True
    assert passing["scope"] == "software_no_regression"
    assert failing["passed"] is False
    assert {check["metric"] for check in failing["checks"]} == set(
        pair["quality_gates"]
    )

    registered = _quality_gates(
        {"quality_gates": pair["quality_gates"]},
        {"median": 0.02, "pck_0.10": 0.96},
    )
    assert registered["scope"] == "registered_accuracy"

    ungated = _quality_gates({}, {"median": 0.02, "pck_0.10": 0.96})
    assert ungated == {"scope": "none", "passed": True, "checks": []}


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
        "alignment_score_mode": "nearest",
        "parameterization_method": "flash",
        "flash_anchor_trials": 8,
        "flash_fallback_anchor_trials": 8,
        "centering_measure": "triangle-3",
    }
    metric = {
        "geodesic_samples": 512,
        "skip_geodesic": False,
        "normalization": manifest["metric_policy"]["normalization"],
        "edge_geodesic": manifest["metric_policy"]["edge_geodesic"],
    }
    first = build_run_contract(manifest, MANIFEST_PATH, pair_ids, solver, metric)
    changed_solver = {**solver, "alignment_score_mode": "moments"}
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


def test_query_details_are_deterministic_relocatable_and_record_bound(
    tmp_path: Path,
) -> None:
    values, record = _query_detail_fixture()
    run_key = "a" * 64
    pair_id = "fixture-pair"
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"

    first = _write_query_details(first_root, run_key, pair_id, values, record)
    opposite_endian = {}
    for name, value in reversed(values.items()):
        array = np.asarray(value)
        if array.dtype.itemsize > 1:
            array = array.astype(array.dtype.newbyteorder(">"))
        opposite_endian[name] = array
    opposite_endian["transfer_barycentric"] = np.asfortranarray(
        opposite_endian["transfer_barycentric"]
    )
    second = _write_query_details(
        second_root,
        run_key,
        pair_id,
        opposite_endian,
        record,
    )

    assert first["sha256"] == second["sha256"]
    assert first["semantic_sha256"] == second["semantic_sha256"]
    assert (first_root / first["relative_path"]).read_bytes() == (
        second_root / second["relative_path"]
    ).read_bytes()
    relocated_root = tmp_path / "relocated"
    shutil.copytree(first_root / run_key, relocated_root / run_key)
    _validate_query_details_artifact(
        relocated_root, first, run_key, pair_id, record
    )

    mismatched = deepcopy(record)
    mismatched["methods"]["full_reya_density_vertex"]["normalized_euclidean"][
        "median"
    ] = 999.0
    with pytest.raises(ValueError, match="Euclidean metrics"):
        _validate_query_details_artifact(
            relocated_root,
            first,
            run_key,
            pair_id,
            mismatched,
        )


def test_query_details_reject_incomplete_schema_tampering_and_symlink_escape(
    tmp_path: Path,
) -> None:
    run_key = "b" * 64
    pair_id = "fixture-pair"
    incomplete = {
        "q_source_raw_id": np.array([0], dtype="<i8"),
        "transfer_source_repaired_id": np.array([0], dtype="<i8"),
        "g_query_position": np.empty(0, dtype="<i8"),
    }
    with pytest.raises(ValueError, match="wrong array set"):
        _write_query_details(tmp_path / "incomplete", run_key, pair_id, incomplete)

    values, record = _query_detail_fixture()
    root = tmp_path / "valid"
    metadata = _write_query_details(root, run_key, pair_id, values, record)
    path = root / metadata["relative_path"]
    damaged = bytearray(path.read_bytes())
    damaged[len(damaged) // 2] ^= 1
    path.write_bytes(damaged)
    with pytest.raises(ValueError, match="file integrity"):
        _validate_query_details_artifact(root, metadata, run_key, pair_id, record)

    safe_root = tmp_path / "safe"
    outside = tmp_path / "outside"
    safe_root.mkdir()
    outside.mkdir()
    (safe_root / run_key).symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="run directory is unsafe"):
        _write_query_details(safe_root, run_key, pair_id, values, record)
    assert not any(outside.iterdir())


def test_query_detail_namespace_overlap_is_detected(tmp_path: Path) -> None:
    active = tmp_path / "details" / ("c" * 64)

    assert _paths_overlap(active / "pair.query-details-v1.npz", active)
    assert _paths_overlap(tmp_path / "details", active)
    assert not _paths_overlap(tmp_path / "result.json", active)


def test_result_serialization_rejects_nonfinite_values() -> None:
    with pytest.raises(ValueError, match="Out of range float"):
        _write_json(None, {"metric": float("nan")})
