from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.benchmark_continuous_bulk import (
    BENCHMARK_ID,
    FIXED_FACE_BUDGET,
    METHOD_ID,
    _compose_repaired_to_raw,
    _evaluate,
    _repair_sheeted_surface,
    _run_contract,
    _run_fixed_pairs,
    _summary,
    _validate_sidecar,
    _write_sidecar,
)
from benchmarks.benchmark_protocol import PANEL_ID, load_manifest
from benchmarks.benchmark_tosca_wolf import summary as metric_summary
from reya.bulk import BulkTransfer

from ._meshes import octasphere


def _sidecar_fixture() -> tuple[dict[str, np.ndarray], dict]:
    sample = np.array([1], dtype="<i8")
    euclidean = np.array([0.0, 0.2], dtype="<f8")
    geodesic = np.array([0.3], dtype="<f8")
    values = {
        "normalization_sqrt_raw_target_area": np.asarray(2.0, dtype="<f8"),
        "raw_source_vertex_count": np.asarray(2, dtype="<i8"),
        "raw_source_face_count": np.asarray(1, dtype="<i8"),
        "source_sheet_vertex_count": np.asarray(2, dtype="<i8"),
        "raw_target_vertex_count": np.asarray(3, dtype="<i8"),
        "target_sheet_face_count": np.asarray(2, dtype="<i8"),
        "q_source_raw_id": np.array([0, 1], dtype="<i8"),
        "q_truth_target_raw_id": np.array([0, 2], dtype="<i8"),
        "q_target_surface_point": np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype="<f8"
        ),
        "q_target_sheet_face_id": np.array([0, 1], dtype="<i8"),
        "q_target_sheet_barycentric": np.array(
            [[1.0, 0.0, 0.0], [0.2, 0.3, 0.5]], dtype="<f8"
        ),
        "q_nearest_target_raw_id": np.array([0, 2], dtype="<i8"),
        "q_normalized_euclidean": euclidean,
        "transfer_source_raw_id": np.array([0, 1], dtype="<i8"),
        "transfer_target_sheet_face_id": np.array([0, 1], dtype="<i8"),
        "transfer_target_sheet_barycentric": np.array(
            [[1.0, 0.0, 0.0], [0.2, 0.3, 0.5]], dtype="<f8"
        ),
        "transfer_target_surface_point": np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype="<f8"
        ),
        "corner_source_raw_face_id": np.array([0, 0, 0], dtype="<i8"),
        "corner_source_raw_corner": np.array([0, 1, 2], dtype="<i8"),
        "corner_source_sheet_vertex_id": np.array([0, 1, 0], dtype="<i8"),
        "corner_target_sheet_face_id": np.array([0, 1, 1], dtype="<i8"),
        "corner_target_sheet_barycentric": np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.2, 0.3, 0.5]], dtype="<f8"
        ),
        "corner_target_surface_point": np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype="<f8"
        ),
        "source_raw_sphere": np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype="<f8"
        ),
        "target_raw_sphere": np.eye(3, dtype="<f8"),
        "g_query_position": sample,
        "g_target_raw_id": np.array([2], dtype="<i8"),
        "g_normalized_edge_geodesic": geodesic,
    }
    record = {
        "ground_truth": {"expected_population": 2},
        "methods": {
            METHOD_ID: {
                "normalized_euclidean": metric_summary(euclidean),
                "normalized_edge_geodesic": metric_summary(geodesic),
                "exact_raw_vertex_fraction": 1.0,
            }
        },
        "geodesic_evaluation": {
            "sample_count": 1,
            "population_count": 2,
            "sample_pair_index_sha256": hashlib.sha256(sample.tobytes()).hexdigest(),
        },
    }
    return values, record


def test_registered_repair_provenance_composes_closure_and_duplicate_ids() -> None:
    current_to_raw = np.array([0, 1, -1, 2], dtype=np.int64)
    next_to_current = np.array([0, 2, 3, 1, -1], dtype=np.int64)

    observed = _compose_repaired_to_raw(current_to_raw, next_to_current)

    assert np.array_equal(observed, [0, -1, 2, 1, -1])
    with pytest.raises(ValueError, match="invalid local provenance"):
        _compose_repaired_to_raw(current_to_raw, np.array([4]))


def test_boundary_repair_builds_one_sheeted_surface_with_zero_mass_caps() -> None:
    vertices, faces = octasphere(2)
    raw_faces = faces[1:]
    policy = {
        "cap_boundaries": {
            "max_boundary_length_fraction": 0.5,
            "max_boundary_edges": 512,
        }
    }

    surface, receipts, topology = _repair_sheeted_surface(
        vertices, raw_faces, ["cap_boundaries"], policy
    )

    assert receipts[0]["operation"] == "cap_boundaries"
    assert receipts[0]["original_indices_preserved"] is True
    assert topology["closed_genus_zero"] is True
    assert np.array_equal(surface.vertices[: len(vertices)], vertices)
    assert np.array_equal(
        surface.sheet_vertex_to_raw_vertex[: len(vertices)], np.arange(len(vertices))
    )
    assert np.all(surface.sheet_vertex_to_raw_vertex[len(vertices) :] == -1)
    assert np.all(surface.sheet_face_raw_area[: len(raw_faces)] > 0.0)
    assert np.all(surface.sheet_face_raw_area[len(raw_faces) :] == 0.0)
    assert surface.raw_corner_to_sheet_vertex.shape == raw_faces.shape


def test_fixed_runner_contract_is_experimental_and_reuses_only_v2_data_protocol() -> None:
    manifest = load_manifest()

    contract = _run_contract(manifest)

    assert BENCHMARK_ID != PANEL_ID
    assert contract["experimental"] is True
    assert contract["production_evidence"] is False
    assert contract["reference_data_protocol"] == PANEL_ID
    assert contract["fixed_face_budget"] == FIXED_FACE_BUDGET == 8192
    assert contract["fixed_charge_size"] == 8192
    assert contract["pair_retry_policy"] == "none"
    assert contract["intrinsic_uniformizer_retry_policy"] == "none"
    assert contract["intrinsic_uniformizer_fallback_policy"] == "none"
    assert "four determinant-positive" in contract["alignment_gauge_policy"]
    assert "tree-cotree" in contract["handle_cut_policy"]
    assert contract["native_extension"].startswith("_rivin.")
    assert len(contract["native_extension_sha256"]) == 64
    assert contract["pair_ids"] == [pair["id"] for pair in manifest["pairs"]]


def test_panel_continues_after_a_rejected_pair_and_reports_first_failure() -> None:
    pairs = [{"id": "first"}, {"id": "broken"}, {"id": "last"}]
    reached: list[str] = []

    def run_one(pair: dict) -> dict:
        reached.append(pair["id"])
        if pair["id"] == "broken":
            return {
                "pair_id": "broken",
                "status": "rejected",
                "failure_stage": "source_hierarchy_build",
                "failure": {"type": "ValueError", "message": "fixture"},
            }
        return {
            "pair_id": pair["id"],
            "status": "completed",
            "quality_gates": {"passed": True},
        }

    records = _run_fixed_pairs(pairs, run_one)
    observed = _summary(records)

    assert reached == ["first", "broken", "last"]
    assert observed["pairs_completed"] == 2
    assert observed["pairs_rejected"] == 1
    assert observed["first_rejection"] == {
        "pair_id": "broken",
        "failure_stage": "source_hierarchy_build",
        "failure": {"type": "ValueError", "message": "fixture"},
    }
    assert observed["passed"] is False


def test_continuous_bulk_sidecar_is_deterministic_and_self_identifying(
    tmp_path: Path,
) -> None:
    values, record = _sidecar_fixture()
    run_key = "a" * 64
    pair_id = "fixture-pair"

    first = _write_sidecar(tmp_path / "first", run_key, pair_id, values, record)
    second = _write_sidecar(
        tmp_path / "second",
        run_key,
        pair_id,
        dict(reversed(values.items())),
        record,
    )

    assert first["sha256"] == second["sha256"]
    assert first["semantic_sha256"] == second["semantic_sha256"]
    arrays = _validate_sidecar(tmp_path / "first", first, run_key, pair_id, record)
    assert bytes(arrays["meta_pair_id_utf8"]).decode() == pair_id
    assert arrays["q_source_raw_id"].dtype.str == "<i8"

    with pytest.raises(ValueError, match="wrong array set"):
        _write_sidecar(
            tmp_path / "partial",
            run_key,
            pair_id,
            {"q_source_raw_id": np.array([0], dtype="<i8")},
            record,
        )
    with pytest.raises(ValueError, match="pair ID is unsafe"):
        _write_sidecar(tmp_path / "unsafe", run_key, "../escape", values, record)
    with pytest.raises(ValueError, match="run key"):
        _write_sidecar(tmp_path / "unsafe-key", "not-a-digest", pair_id, values, record)

    tampered = deepcopy(record)
    tampered["methods"][METHOD_ID]["normalized_euclidean"]["median"] = 99.0
    with pytest.raises(ValueError, match="E/PCK"):
        _validate_sidecar(tmp_path / "first", first, run_key, pair_id, tampered)

    sidecar_path = tmp_path / "first" / first["relative_path"]
    payload_path = sidecar_path.with_name("saved-payload.npz")
    sidecar_path.rename(payload_path)
    sidecar_path.symlink_to(payload_path.name)
    with pytest.raises(ValueError, match="unsafe path"):
        _validate_sidecar(tmp_path / "first", first, run_key, pair_id, record)


def test_continuous_metrics_use_surface_points_and_unique_raw_target_edges() -> None:
    vertices = np.array(
        [
            [1.0, 1.0, 1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, -1.0, -1.0],
        ]
    )
    faces = np.array(
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64
    )
    count = len(vertices)
    transfer = BulkTransfer(
        target_sheet_face_indices=np.zeros(count, dtype=np.int64),
        target_sheet_barycentric=np.tile([1.0, 0.0, 0.0], (count, 1)),
        target_surface_points=vertices.copy(),
    )
    corner_count = faces.size
    corner_transfer = BulkTransfer(
        target_sheet_face_indices=np.zeros(corner_count, dtype=np.int64),
        target_sheet_barycentric=np.tile([1.0, 0.0, 0.0], (corner_count, 1)),
        target_surface_points=np.repeat(vertices[:1], corner_count, axis=0),
    )
    result = SimpleNamespace(
        primary_vertex_transfer=transfer,
        raw_corner_transfer=corner_transfer,
        source_raw_sphere=vertices / np.linalg.norm(vertices, axis=1)[:, None],
        target_raw_sphere=vertices / np.linalg.norm(vertices, axis=1)[:, None],
    )
    surface = SimpleNamespace(
        raw_vertices=vertices,
        raw_faces=faces,
        vertices=vertices,
        faces=faces,
        raw_corner_to_sheet_vertex=faces,
    )
    indices = np.arange(count, dtype=np.int64)

    methods, geodesic, arrays, _ = _evaluate(
        result, surface, surface, vertices, faces, indices, indices
    )

    assert methods[METHOD_ID]["normalized_euclidean"]["median"] == 0.0
    assert methods[METHOD_ID]["normalized_edge_geodesic"]["median"] == 0.0
    assert geodesic["target_graph"] == "unique undirected raw-target mesh edges"
    assert np.array_equal(arrays["g_target_raw_id"], indices)
