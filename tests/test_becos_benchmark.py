from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.benchmark_becos import (
    REFERENCE_CONSUMER_COMMIT,
    _prepare_full_shape,
    becos_metrics,
    discover_pairs,
    run_pair,
)
from benchmarks.audit_surface_collection import stratified_topology
from reya._validation import validate_closed_genus_zero

from ._meshes import asymmetric_surface, rotation


def _write_off(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    rows = ["OFF", f"{len(vertices)} {len(faces)} 0"]
    rows.extend(" ".join(map(str, vertex)) for vertex in vertices)
    rows.extend("3 " + " ".join(map(str, face)) for face in faces)
    path.write_text("\n".join(rows) + "\n")


def _pair_directory(tmp_path: Path, *, open_source: bool = False) -> Path:
    pair = tmp_path / "test" / "3"
    pair.mkdir(parents=True)
    vertices, faces = asymmetric_surface(1)
    order = np.random.default_rng(71).permutation(len(vertices))
    inverse = np.argsort(order)
    target_vertices = (vertices @ rotation().T)[order]
    target_faces = inverse[faces]
    source_faces = faces[1:] if open_source else faces
    _write_off(pair / "0_source.off", vertices, source_faces)
    _write_off(pair / "1_target.off", target_vertices, target_faces)
    np.save(pair / "corres_01.npy", inverse)
    return pair


def _parameterization_options() -> dict:
    return {
        "flow_iterations": 80,
        "step_size": 0.1,
        "method": "flash",
        "flash_anchor_trials": 8,
        "centering_measure": "triangle-3",
    }


def _registration_options() -> dict:
    return {
        "feature_weight": 0.25,
        "correspondence_feature_weight": 1.0,
        "trim_fraction": 1.0,
        "alignment_score_mode": "nearest",
        "rotation_refinement_fraction": 0.7,
    }


def _open_sphere_with_canceling_flap() -> tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.0, 1e-3],
        ]
    )
    faces = np.asarray(
        [
            [0, 2, 1],
            [0, 1, 3],
            [2, 0, 3],
            [0, 1, 4],
            [1, 0, 4],
        ],
        dtype=np.int64,
    )
    return vertices, faces


def test_becos_full_to_full_pair_runs_without_surface_locator(tmp_path: Path) -> None:
    pair = _pair_directory(tmp_path)

    record = run_pair(
        pair,
        parameterization_options=_parameterization_options(),
        registration_options=_registration_options(),
        geodesic_batch_size=7,
    )

    assert record["status"] == "completed"
    assert record["diagnostics"]["surface_transfer_computed"] is False
    assert record["evaluation"]["exact_vertex_fraction"] == 1.0
    metric = record["evaluation"]["normalized_geodesic"]
    assert metric["distance_mode"] == "edge-graph"
    assert metric["auc_x100"] == 100.0
    assert metric["pck_0.01"] == 1.0


def test_becos_open_pair_is_rejected_with_topology_receipt(tmp_path: Path) -> None:
    pair = _pair_directory(tmp_path, open_source=True)

    record = run_pair(
        pair,
        parameterization_options=_parameterization_options(),
        registration_options=_registration_options(),
        skip_geodesic=True,
        allow_boundary_caps=False,
    )

    assert record["status"] == "rejected"
    assert record["failure_stage"] == "topology_audit"
    assert record["topology"]["source"]["raw"]["boundary_edges"] == 3
    assert "outside Full REYA's declared closed-sphere domain" in record["failure"]["message"]


def test_reference_matrix_mode_fails_closed_when_asset_is_missing(
    tmp_path: Path,
) -> None:
    pair = _pair_directory(tmp_path)

    record = run_pair(
        pair,
        parameterization_options=_parameterization_options(),
        registration_options=_registration_options(),
        geodesic_mode="reference-matrix",
    )

    assert record["status"] == "rejected"
    assert record["failure_stage"] == "pair_discovery"
    assert "1_geodesics.pt" in record["failure"]["message"]


def test_unknown_geodesic_mode_is_rejected(tmp_path: Path) -> None:
    pair = _pair_directory(tmp_path)
    with pytest.raises(ValueError, match="geodesic_mode"):
        run_pair(
            pair,
            parameterization_options=_parameterization_options(),
            registration_options=_registration_options(),
            geodesic_mode="unknown",
        )


def test_becos_full_shape_boundary_adapter_preserves_raw_query_prefix(
    tmp_path: Path,
) -> None:
    pair = _pair_directory(tmp_path, open_source=True)

    record = run_pair(
        pair,
        parameterization_options=_parameterization_options(),
        registration_options=_registration_options(),
        skip_geodesic=True,
        max_boundary_length_fraction=1.0,
    )

    assert record["status"] == "completed"
    repair = record["topology"]["source"]["repair"]
    assert repair["operation"] == "cap_boundaries"
    assert repair["original_indices_preserved"] is True
    assert record["evaluation"]["matched_queries"] == record["evaluation"][
        "source_vertices"
    ]


def test_becos_full_shape_adapter_composes_bounded_remesh_repairs() -> None:
    vertices, faces = _open_sphere_with_canceling_flap()
    raw_topology = stratified_topology(vertices, faces)

    repaired_vertices, repaired_faces, receipt, repaired_topology = (
        _prepare_full_shape(
            vertices,
            faces,
            raw_topology,
            allow_boundary_caps=True,
            allow_singularity_repairs=True,
            max_boundary_length_fraction=10.0,
            max_boundary_edges=16,
            max_canceling_face_pairs=1,
            max_apex_base_distance_fraction=0.01,
            max_split_vertices=1,
            max_link_components=2,
        )
    )

    validate_closed_genus_zero(repaired_vertices, repaired_faces)
    assert repaired_topology["closed_genus_zero"] is True
    assert np.array_equal(repaired_vertices[: len(vertices)], vertices)
    assert receipt is not None
    assert receipt["operation"] == "bounded_remesh_defect_pipeline"
    assert [step["operation"] for step in receipt["steps"]] == [
        "normalize_canceling_face_pairs",
        "cap_boundaries",
    ]


def test_becos_full_shape_adapter_can_disable_singularity_repairs() -> None:
    vertices, faces = _open_sphere_with_canceling_flap()
    raw_topology = stratified_topology(vertices, faces)

    with pytest.raises(ValueError, match="no enabled bounded"):
        _prepare_full_shape(
            vertices,
            faces,
            raw_topology,
            allow_boundary_caps=True,
            allow_singularity_repairs=False,
            max_boundary_length_fraction=10.0,
            max_boundary_edges=16,
            max_canceling_face_pairs=1,
            max_apex_base_distance_fraction=0.01,
            max_split_vertices=1,
            max_link_components=2,
        )


def test_becos_pair_discovery_uses_requested_official_folder_ids(tmp_path: Path) -> None:
    for pair_id in ("10", "2", "7"):
        (tmp_path / "test" / pair_id).mkdir(parents=True)
    assert [path.name for path in discover_pairs(tmp_path, "test")] == ["2", "7", "10"]
    assert [path.name for path in discover_pairs(tmp_path, "test", ["10", "2"])] == [
        "10",
        "2",
    ]


def test_becos_auc_matches_the_100_threshold_consumer_convention() -> None:
    errors = np.array([0.0, 0.5, 2.0])
    metric = becos_metrics(errors)
    thresholds = np.linspace(0.0, 1.0, 100)
    curve = np.mean(errors[None, :] <= thresholds[:, None], axis=1)
    expected = 100.0 * np.mean(curve)
    trapezoidal = 50.0 * np.sum(
        (curve[:-1] + curve[1:]) * np.diff(thresholds)
    )
    assert metric["auc_x100"] == expected
    assert metric["trapezoidal_auc_x100"] == trapezoidal
    assert metric["threshold_count"] == 100
    assert metric["pck_0.10"] == 1 / 3


def test_checked_public_becos_receipts_use_the_matched_reference_protocol() -> None:
    root = Path(__file__).resolve().parents[1] / "docs" / "_data"
    refined = json.loads((root / "becos_tosca_f2f_reference.json").read_text())
    ablation = json.loads(
        (root / "becos_tosca_f2f_no_refinement.json").read_text()
    )

    for payload in (refined, ablation):
        assert payload["summary"]["passed"] is True
        assert payload["summary"]["completed_pairs"] == 2
        assert payload["summary"]["rejected_pairs"] == 0
        assert payload["metric_policy"]["reference_consumer_commit"] == (
            REFERENCE_CONSUMER_COMMIT
        )
        assert payload["options"]["geodesic_mode"] == "reference-matrix"
        assert [record["pair_id"] for record in payload["records"]] == [
            "114",
            "120",
        ]
        assert all(
            record["evaluation"]["normalized_geodesic"]["distance_mode"]
            == "reference-matrix"
            for record in payload["records"]
        )

    assert refined["summary"]["macro_pair_auc_x100"] == pytest.approx(92.3856224341)
    assert ablation["summary"]["macro_pair_auc_x100"] == pytest.approx(68.0577875151)
    rescued = refined["records"][1]["diagnostics"]["rotation_refinement"]
    assert rescued["initial_candidate_index"] == 2
    assert rescued["selected_candidate_index"] == 1


def test_checked_available_becos_receipt_preserves_official_pair_ids() -> None:
    root = Path(__file__).resolve().parents[1] / "docs" / "_data"
    refined = json.loads((root / "becos_available_f2f_reference.json").read_text())
    ablation = json.loads(
        (root / "becos_faust_branch_recovery_ablation.json").read_text()
    )
    preparation = json.loads(
        (root / "becos_f2f_preparation_receipt.json").read_text()
    )
    cow_preparation = json.loads(
        (root / "becos_cow_f2f_preparation_receipt.json").read_text()
    )
    cow_extraction = json.loads(
        (root / "becos_cow_extraction_receipt.json").read_text()
    )
    geodesics = json.loads(
        (root / "becos_reference_geodesic_receipt.json").read_text()
    )
    cow_geodesics = json.loads(
        (root / "becos_cow_reference_geodesic_receipt.json").read_text()
    )

    official_ids = [
        "18",
        "27",
        "46",
        "54",
        "67",
        "73",
        "83",
        "114",
        "120",
        "135",
    ]
    assert [record["pair_id"] for record in refined["records"]] == official_ids
    assert refined["summary"] == {
        "requested_pairs": 10,
        "completed_pairs": 10,
        "rejected_pairs": 0,
        "passed": True,
        "macro_pair_auc_x100": pytest.approx(89.99249663026178),
        "query_weighted_auc_x100": pytest.approx(89.96172862686194),
    }
    assert refined["metric_policy"]["reference_consumer_commit"] == (
        REFERENCE_CONSUMER_COMMIT
    )
    assert preparation["requested_pair_count"] == 142
    assert preparation["prepared_pair_ids"] == [
        int(value) for value in official_ids[1:]
    ]
    assert preparation["missing_pair_count"] == 133
    assert all(
        "dt4d" in record["pair"] or "smal" in record["pair"]
        for record in preparation["missing_pairs"]
    )
    assert cow_preparation["prepared_pair_ids"] == [18]
    assert cow_preparation["same_triangulation_count_adapters"][0][
        "vertex_count"
    ] == 3_889
    remaining = [
        record for record in preparation["missing_pairs"] if record["pair_id"] != 18
    ]
    assert len(remaining) == 132
    assert all("dt4d" in record["pair"] for record in remaining)
    assert cow_extraction["archive"]["sha256"] == (
        "4e2f0db8355f186d4763ed2f8cbf3e9ba601783e2dc1b7c0506899d32fe1d43a"
    )
    assert cow_extraction["extracted_endpoint_count"] == 8
    assert geodesics["reference_consumer_commit"] == REFERENCE_CONSUMER_COMMIT
    assert [record["pair_id"] for record in geodesics["pairs"]] == [
        "27",
        "46",
        "54",
        "67",
        "73",
        "83",
        "135",
    ]
    assert [record["pair_id"] for record in cow_geodesics["pairs"]] == ["18"]
    generated_hashes = {
        record["pair_id"]: record["matrix"]["sha256"]
        for record in geodesics["pairs"]
    }
    generated_hashes.update(
        {
            record["pair_id"]: record["matrix"]["sha256"]
            for record in cow_geodesics["pairs"]
        }
    )
    for record in refined["records"]:
        if record["pair_id"] in generated_hashes:
            assert record["assets"]["target_geodesic_matrix"]["sha256"] == (
                generated_hashes[record["pair_id"]]
            )
    assert [record["pair_id"] for record in ablation["records"]] == ["27", "73"]
    assert ablation["summary"]["macro_pair_auc_x100"] == pytest.approx(
        23.871633952865903
    )
