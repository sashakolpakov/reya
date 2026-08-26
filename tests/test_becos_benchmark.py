from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.benchmark_becos import (
    REFERENCE_CONSUMER_COMMIT,
    becos_metrics,
    discover_pairs,
    run_pair,
)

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
