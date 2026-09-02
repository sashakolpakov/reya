from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from benchmarks.benchmark_faust_registrations import (
    FaustAssetStore,
    REGISTRATION_IDS,
    _canonical_digest,
    _checkpoint_records,
    _metric,
    _read_faust_ply,
    _runner_code_sha256,
    load_registration,
    load_parameterization_cache,
    parse_mesh_id,
    parse_pair,
    save_parameterization_cache,
    select_pairs,
    summarize,
)
from benchmarks.aggregate_faust_results import aggregate
from benchmarks.compare_faust_selector_results import (
    _contract_without_declared_differences,
    _sha256 as selector_file_sha256,
    _validated_incremental_source_update,
    compare,
)
from benchmarks.compare_faust_selector_external_gates import (
    compare as compare_external_gates,
)
from benchmarks.materialize_faust_selector_candidate import candidate_selected_index
from benchmarks.materialize_faust_charge_restore import (
    _comparison as compare_charge_restore,
    charge_selected_index,
)
from benchmarks.materialize_faust_parameterization_candidate import (
    DEFAULT_CHANGED_MESH_IDS,
    affected_pair_ids,
)
from benchmarks.analyze_faust_residual_branches import (
    _proper_rotation_mean,
    _symmetric_descriptor_rotation,
)
from benchmarks.analyze_faust_failures import _failure_signal_audit
from benchmarks.summarize_faust_results import build_summary
from benchmarks.summarize_faust_branch_audit import density_coverage_summary
from reya import CenteringResult, ParameterizationResult


@pytest.mark.parametrize(
    "script_name",
    (
        "summarize_faust_results.py",
        "compare_faust_selector_results.py",
        "materialize_faust_selector_candidate.py",
        "run_faust_selector_delta.py",
        "materialize_faust_charge_restore.py",
        "run_faust_charge_restore_delta.py",
        "compare_faust_selector_external_gates.py",
        "analyze_faust_failures.py",
        "analyze_faust_residual_branches.py",
        "materialize_faust_symmetric_cycle_retry.py",
        "materialize_faust_parameterization_candidate.py",
        "summarize_faust_branch_audit.py",
        "benchmark_registered_smal.py",
    ),
)
def test_faust_report_clis_run_directly_outside_repository(
    tmp_path: Path, script_name: str
) -> None:
    repository_root = Path(__file__).resolve().parents[1]

    completed = subprocess.run(
        [sys.executable, str(repository_root / "benchmarks" / script_name), "--help"],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "usage:" in completed.stdout


def test_faust_selector_delta_uses_cycle_then_charge_and_only_inside_margin() -> None:
    record = {
        "pair_id": "000-to-001",
        "diagnostics": {
            "alignment_candidate_margin": 0.004,
            "rotation_refinement": {
                "selected_candidate_index": 1,
                "candidate_cycle_scores": [0.1, 0.2, 0.5, 0.5],
                "candidate_scores": [0.4, 0.3, 0.2, 0.1],
            },
        },
    }

    assert candidate_selected_index(record, 0.005) == 3
    assert candidate_selected_index(record, 0.001) == 1


def test_faust_charge_restore_uses_charge_only_inside_tight_margin() -> None:
    record = {
        "pair_id": "000-to-001",
        "diagnostics": {
            "alignment_candidate_margin": 0.0005,
            "rotation_refinement": {
                "selected_candidate_index": 2,
                "candidate_scores": [0.4, 0.1, 0.3, 0.2],
            },
        },
    }

    assert charge_selected_index(record, 0.001) == 1
    record["diagnostics"]["alignment_candidate_margin"] = 0.002
    assert charge_selected_index(record, 0.001) == 2


def test_faust_charge_restore_comparison_counts_failure_transitions() -> None:
    def record(pair_id: str, median: float) -> dict:
        return {
            "pair_id": pair_id,
            "methods": {"reya_density_vertex": {"median": median}},
        }

    baseline = [
        record("000-to-001", 0.6),
        record("000-to-002", 0.2),
        record("000-to-003", 0.7),
        record("000-to-004", 0.1),
    ]
    restored = [
        record("000-to-001", 0.3),
        record("000-to-002", 0.8),
        record("000-to-003", 0.9),
        record("000-to-004", 0.1),
    ]

    result = compare_charge_restore(baseline, restored)

    assert result["baseline_catastrophic_pairs"] == 2
    assert result["restored_catastrophic_pairs"] == 2
    assert result["resolved_catastrophic_pairs"] == 1
    assert result["new_catastrophic_pairs"] == 1
    assert result["persistent_catastrophic_pairs"] == 1
    assert result["pairs_with_lower_median"] == 1
    assert result["pairs_with_higher_median"] == 2
    assert result["pairs_with_equal_median"] == 1


def test_symmetric_faust_audit_refinement_is_inverse_equivariant() -> None:
    random = np.random.default_rng(19)
    source = random.normal(size=(64, 3))
    source /= np.linalg.norm(source, axis=1)[:, None]
    left, _, right = np.linalg.svd(random.normal(size=(3, 3)))
    rotation = left @ right
    if np.linalg.det(rotation) < 0.0:
        left[:, -1] *= -1.0
        rotation = left @ right
    target = source @ rotation.T
    features = random.normal(size=(len(source), 1))

    forward = _symmetric_descriptor_rotation(
        source, target, rotation, features, features, 1.0, 0.7
    )
    reverse = _symmetric_descriptor_rotation(
        target, source, rotation.T, features, features, 1.0, 0.7
    )

    assert np.allclose(forward, rotation, atol=1e-12)
    assert np.allclose(reverse, rotation.T, atol=1e-12)
    assert np.allclose(forward.T, reverse, atol=1e-12)

    def around_z(angle: float) -> np.ndarray:
        cosine = np.cos(angle)
        sine = np.sin(angle)
        return np.asarray(
            [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
        )

    mean = _proper_rotation_mean(around_z(0.2), around_z(0.6))
    inverse_mean = _proper_rotation_mean(around_z(0.2).T, around_z(0.6).T)
    assert np.allclose(mean, around_z(0.4), atol=1e-12)
    assert np.allclose(mean.T, inverse_mean, atol=1e-12)

    unequal_target = random.normal(size=(53, 3))
    unequal_target /= np.linalg.norm(unequal_target, axis=1)[:, None]
    unequal_target_features = random.normal(size=(len(unequal_target), 1))
    forward = _symmetric_descriptor_rotation(
        source,
        unequal_target,
        rotation,
        features,
        unequal_target_features,
        1.0,
        0.7,
    )
    reverse = _symmetric_descriptor_rotation(
        unequal_target,
        source,
        rotation.T,
        unequal_target_features,
        features,
        1.0,
        0.7,
    )
    assert np.allclose(forward.T, reverse, atol=1e-12)


def test_faust_failure_signal_audit_handles_missing_values() -> None:
    def record(pair_id: str, median: float, source: str) -> dict:
        return {
            "pair_id": pair_id,
            "source": source,
            "methods": {"reya_density_vertex": {"median": median}},
        }

    records = [
        record("000-to-001", 0.8, "000"),
        record("000-to-002", 0.2, "000"),
        record("050-to-001", 0.7, "050"),
        record("050-to-002", 0.1, "050"),
    ]
    result = _failure_signal_audit(
        records,
        [0.1, 0.9, None, 0.8],
        risk_direction="lower",
    )

    assert result["available_pair_count"] == 3
    assert result["missing_pair_count"] == 1
    assert result["available_catastrophic_count"] == 1
    assert result["roc_auc"] == 1.0
    assert result["source_split_posthoc_threshold_transfer"][1][
        "holdout_sources_050_099"
    ] == {
        "pair_count": 1,
        "catastrophic_count": 0,
        "flagged_count": 0,
        "catastrophic_recall": None,
        "noncatastrophic_false_positive_rate": 0.0,
    }

    empty = _failure_signal_audit(
        records,
        [None, None, None, None],
        risk_direction="lower",
    )
    assert empty["available_pair_count"] == 0
    assert empty["roc_auc"] is None
    with pytest.raises(ValueError, match="nonfinite"):
        _failure_signal_audit(
            records,
            [0.1, np.nan, None, 0.8],
            risk_direction="lower",
        )


def test_selector_external_comparison_rejects_regressions(tmp_path: Path) -> None:
    def smoke_record(median: float, pck: float, branch: int, passed: bool) -> dict:
        return {
            "pair_id": "smoke",
            "status": "completed",
            "methods": {
                "full_reya_density_vertex": {
                    "normalized_euclidean": {
                        "median": median,
                        "pck_0.10": pck,
                    }
                }
            },
            "diagnostics": {
                "rotation_refinement": {"selected_candidate_index": branch}
            },
            "quality_gates": {"passed": passed},
        }

    def becos_record(auc: float, branch: int) -> dict:
        return {
            "pair_id": "67",
            "status": "completed",
            "evaluation": {"normalized_geodesic": {"auc_x100": auc}},
            "diagnostics": {
                "rotation_refinement": {"selected_candidate_index": branch}
            },
        }

    documents = {
        "smoke_baseline": {
            "summary": {"passed": True},
            "records": [smoke_record(0.08, 0.7, 3, True)],
        },
        "smoke_candidate": {
            "summary": {"passed": False},
            "records": [smoke_record(0.19, 0.1, 0, False)],
        },
        "becos_baseline": {
            "summary": {"macro_pair_auc_x100": 90.0},
            "records": [becos_record(90.0, 2)],
        },
        "becos_candidate": {
            "summary": {"macro_pair_auc_x100": 50.0},
            "records": [becos_record(50.0, 1)],
        },
    }
    paths = {}
    for name, document in documents.items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(document))
        paths[name] = path

    result = compare_external_gates(
        documents["smoke_baseline"],
        documents["smoke_candidate"],
        documents["becos_baseline"],
        documents["becos_candidate"],
        paths=paths,
    )

    assert result["acceptance"] == {
        "smoke_all_declared_quality_gates_passed": False,
        "available_becos_macro_auc_not_lower": False,
        "candidate_accepted_for_production": False,
    }
    assert result["smoke"]["changed_branch_count"] == 1
    assert result["becos"]["candidate_minus_baseline_macro_auc_x100"] == -40.0

    strict = compare_external_gates(
        documents["smoke_baseline"],
        documents["smoke_candidate"],
        documents["becos_baseline"],
        documents["becos_candidate"],
        paths=paths,
        require_inactive_exact=True,
    )
    assert strict["gate_policy"]["require_inactive_exact"] is True
    assert strict["acceptance"][
        "smoke_all_shared_sampling_ineligible"
    ] is False
    assert strict["acceptance"][
        "becos_all_shared_sampling_ineligible"
    ] is False
    assert strict["acceptance"]["candidate_accepted_for_production"] is False


def _tetrahedron() -> tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ]
    )
    faces = np.asarray(
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64
    )
    return vertices, faces


def _binary_ply(vertices: np.ndarray, faces: np.ndarray) -> bytes:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(vertices)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        f"element face {len(faces)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")
    face_dtype = np.dtype([("size", "u1"), ("vertices", "<i4", (3,))])
    records = np.empty(len(faces), dtype=face_dtype)
    records["size"] = 3
    records["vertices"] = faces
    return header + vertices.astype("<f4").tobytes() + records.tobytes()


def _parameterization() -> ParameterizationResult:
    vertices, faces = _tetrahedron()
    sphere = vertices / np.linalg.norm(vertices, axis=1)[:, None]
    centering = CenteringResult(
        points=sphere + 0.01,
        iterations=3,
        residual=1e-9,
        converged=True,
        min_jacobian_eigenvalue=0.4,
        transported_points=sphere,
        transform_centers=(np.asarray([0.1, 0.0, 0.0]),),
        log_area_scale=np.arange(4, dtype=float),
        transported_log_area_scale=np.arange(4, dtype=float) + 0.5,
    )
    return ParameterizationResult(
        sphere_vertices=sphere,
        faces=faces,
        original_face_areas=np.full(4, 1.5),
        original_vertex_weights=np.full(4, 0.25),
        face_log_scale=np.linspace(0.0, 0.3, 4),
        vertex_log_scale=np.linspace(0.0, 0.6, 4),
        flow_iterations=80,
        radial_deviation=1e-12,
        sphere_area=4.0 * np.pi,
        min_spherical_face_area=0.2,
        centering=centering,
        method="flash",
        anchor_attempts=2,
        flash_initializer="mean-value",
        flash_fixed_fraction=0.5,
        centering_measure="triangle-3",
        centering_samples=12,
        charge_points=sphere,
        charge_weights=np.full(4, 0.25),
        charge_features=np.arange(4, dtype=float),
        precenter_sphere_vertices=sphere - 0.01,
    )


def test_exact_faust_binary_ply_layout_is_read_without_trimesh() -> None:
    vertices, faces = _tetrahedron()

    observed_vertices, observed_faces = _read_faust_ply(
        io.BytesIO(_binary_ply(vertices, faces))
    )

    assert np.array_equal(observed_vertices, vertices)
    assert np.array_equal(observed_faces, faces)


def test_faust_ply_reader_rejects_non_triangular_records() -> None:
    vertices, faces = _tetrahedron()
    payload = bytearray(_binary_ply(vertices, faces))
    body_offset = payload.index(b"end_header\n") + len(b"end_header\n")
    payload[body_offset + 12 * len(vertices)] = 4

    with pytest.raises(ValueError, match="non-triangular"):
        _read_faust_ply(io.BytesIO(payload))


def test_all_directed_pairs_are_deterministic_and_shard_without_overlap() -> None:
    complete = select_pairs(None, all_pairs=True)
    shards = [
        select_pairs(None, all_pairs=True, shard_count=4, shard_index=index)
        for index in range(4)
    ]

    assert len(complete) == 9_900
    assert len(set(complete)) == 9_900
    assert all(source != target for source, target in complete)
    assert set().union(*map(set, shards)) == set(complete)
    assert sum(map(len, shards)) == len(complete)


def test_pair_parser_accepts_arrow_and_rejects_identity() -> None:
    assert parse_pair("000->099") == ("000", "099")
    with pytest.raises(Exception, match="must differ"):
        parse_pair("003:003")


def test_touching_mesh_selection_is_a_deduplicated_directed_union() -> None:
    mesh_ids = ["025", "026", "055", "059", "066", "092", "096", "099"]
    selected = select_pairs(None, all_pairs=False, touching_meshes=mesh_ids)
    shards = [
        select_pairs(
            None,
            all_pairs=False,
            touching_meshes=mesh_ids,
            shard_count=3,
            shard_index=index,
        )
        for index in range(3)
    ]

    assert len(selected) == 1_528
    assert len(selected) == len(set(selected))
    assert all(source in mesh_ids or target in mesh_ids for source, target in selected)
    assert set().union(*map(set, shards)) == set(selected)
    assert sum(map(len, shards)) == len(selected)
    assert parse_mesh_id("025") == "025"
    with pytest.raises(Exception, match="000 through 099"):
        parse_mesh_id("25")
    with pytest.raises(ValueError, match="cannot repeat"):
        select_pairs(
            None,
            all_pairs=False,
            touching_meshes=["025", "025"],
        )


def test_faust_parameterization_delta_covers_exact_affected_union() -> None:
    pair_ids = affected_pair_ids(DEFAULT_CHANGED_MESH_IDS)

    assert len(pair_ids) == 1_528
    assert len(pair_ids) == len(set(pair_ids))
    assert pair_ids[0] == "000-to-025"
    assert pair_ids[-1] == "099-to-098"


def test_density_coverage_audit_selects_without_using_error() -> None:
    rows = [
        {
            "pair_id": "000-to-001",
            "aggregate_median": 0.8,
            "aggregate_selected_candidate_index": 0,
            "forward_directional": {
                "candidates": [
                    {
                        "candidate_index": index,
                        "reya_density_vertex": {
                            "median": median,
                            "unique_target_fraction": coverage,
                        },
                    }
                    for index, (median, coverage) in enumerate(
                        ((0.8, 0.2), (0.1, 0.4), (0.2, 0.3), (0.7, 0.1))
                    )
                ]
            },
        },
        {
            "pair_id": "000-to-002",
            "aggregate_median": 0.1,
            "aggregate_selected_candidate_index": 0,
            "forward_directional": {
                "candidates": [
                    {
                        "candidate_index": index,
                        "reya_density_vertex": {
                            "median": median,
                            "unique_target_fraction": coverage,
                        },
                    }
                    for index, (median, coverage) in enumerate(
                        ((0.1, 0.5), (0.9, 0.1), (0.8, 0.2), (0.7, 0.3))
                    )
                ]
            },
        },
    ]
    rows[0]["forward_directional"]["candidates"].reverse()

    observed = density_coverage_summary(rows)

    assert observed["resolved_catastrophic_count"] == 1
    assert observed["new_catastrophic_count"] == 0
    assert observed["catastrophic_count"] == 0
    assert observed["changed_pair_ids"] == ["000-to-001"]


def test_parameterization_cache_round_trip_is_pickle_free(tmp_path: Path) -> None:
    path = tmp_path / "parameterization.npz"
    expected = _parameterization()
    metadata = {"cache_key": "stable-key", "mesh_id": "000"}

    save_parameterization_cache(path, expected, metadata)
    observed, receipt = load_parameterization_cache(path, "stable-key")

    assert receipt["cache_key"] == "stable-key"
    assert observed.method == expected.method
    assert observed.flash_initializer == expected.flash_initializer
    assert observed.centering.transform_centers[0].tolist() == [0.1, 0.0, 0.0]
    for name in (
        "sphere_vertices",
        "faces",
        "face_log_scale",
        "charge_points",
        "charge_features",
        "precenter_sphere_vertices",
    ):
        assert np.array_equal(getattr(observed, name), getattr(expected, name))


def test_faust_asset_store_bounds_resident_parameterizations(tmp_path: Path) -> None:
    archive_path = tmp_path / "faust.zip"
    cache_directory = tmp_path / "cache"
    cache_directory.mkdir()
    vertices, faces = _tetrahedron()
    with zipfile.ZipFile(archive_path, "w") as archive:
        for mesh_id in ("000", "001", "002"):
            archive.writestr(
                f"MPI-FAUST/training/registrations/tr_reg_{mesh_id}.ply",
                _binary_ply(vertices, faces),
            )

    mesh_receipts = {}
    cache_receipts = {}
    with zipfile.ZipFile(archive_path) as archive:
        for mesh_id in ("000", "001", "002"):
            _, _, mesh_receipts[mesh_id] = load_registration(archive, mesh_id)
            cache_file = f"{mesh_id}.npz"
            cache_key = f"cache-{mesh_id}"
            save_parameterization_cache(
                cache_directory / cache_file,
                _parameterization(),
                {"cache_key": cache_key, "mesh_id": mesh_id},
            )
            cache_receipts[mesh_id] = {
                "mesh_id": mesh_id,
                "cache_file": cache_file,
                "cache_key": cache_key,
            }

        store = FaustAssetStore(
            archive,
            mesh_receipts,
            cache_receipts,
            cache_directory,
            capacity=2,
        )
        store.load("000")
        store.load("001")
        store.load("000")
        store.load("002")

    assert list(store.assets) == ["000", "002"]
    assert store.receipt() == {
        "enabled": True,
        "policy": "least-recently-used prepared FAUST mesh/parameterization assets",
        "capacity": 2,
        "loads": 3,
        "hits": 1,
        "evictions": 1,
        "maximum_resident_assets": 2,
        "resident_assets_at_finish": 2,
    }


def test_checkpoint_verifies_record_checksum_and_tolerates_torn_tail(
    tmp_path: Path,
) -> None:
    path = tmp_path / "checkpoint.jsonl"
    record = {"pair_id": "000-to-001", "status": "completed"}
    row = {
        "schema_version": 1,
        "run_key": "run",
        "pair_id": record["pair_id"],
        "record_sha256": _canonical_digest(record),
        "record": record,
    }
    path.write_text(json.dumps(row) + "\n{\"torn\":")

    recovered = _checkpoint_records(path, "run", {"000-to-001"})

    assert recovered == {"000-to-001": record}


def test_identity_metric_is_exact() -> None:
    vertices, faces = _tetrahedron()

    metric = _metric(vertices, faces, np.arange(len(vertices)))

    assert metric["median"] == 0.0
    assert metric["pck_0.10"] == 1.0
    assert metric["exact_vertex_fraction"] == 1.0


def _faust_shard(shard_index: int, *, shard_count: int = 9_900) -> dict:
    pairs = select_pairs(
        None,
        all_pairs=True,
        shard_count=shard_count,
        shard_index=shard_index,
    )
    pair_ids = [f"{source}-to-{target}" for source, target in pairs]
    records = [
        {
            "pair_id": pair_id,
            "source": source,
            "target": target,
            "status": "completed",
            "methods": {
                "reya_density_vertex": {"median": 0.01, "pck_0.10": 0.9}
            },
        }
        for pair_id, (source, target) in zip(pair_ids, pairs, strict=True)
    ]
    contract = {
        "benchmark": "REYA on MPI-FAUST registered training meshes",
        "git_sha": "abc",
        "runner_code_sha256": "runner",
        "archive_sha256": "archive",
        "pair_ids": pair_ids,
        "all_pairs": True,
        "shard_count": shard_count,
        "shard_index": shard_index,
        "max_pairs": None,
        "asset_cache_size": 2,
        "parameterization_options": {"method": "flash"},
        "registration_options": {"feature_weight": 0.25},
        "prepare_only": False,
        "environment": {"python": "test"},
    }
    parameterizations = [
        {
            "mesh": {"member": f"tr_reg_{mesh_id}.ply"},
            "cache": {
                "mesh_id": mesh_id,
                "cache_key": f"cache-{mesh_id}",
                "cache_hit": bool(shard_index),
                "elapsed_seconds": float(shard_index),
            },
        }
        for mesh_id in (f"{index:03d}" for index in range(100))
    ]
    return {
        "benchmark": contract["benchmark"],
        "scope": "registered meshes only",
        "run_key": _canonical_digest(contract),
        "run_contract": contract,
        "archive": {"expected_sha256": "archive"},
        "ground_truth": {"queries_per_pair": 6_890},
        "pair_space": {
            "selected_pairs": len(pair_ids),
            "complete_directed_pairs": 9_900,
            "shard_count": shard_count,
            "shard_index": shard_index,
        },
        "topology": {"closed_genus_zero_validated_per_selected_mesh": True},
        "parameterizations": parameterizations,
        "execution_asset_cache": {
            "enabled": True,
            "policy": "least-recently-used prepared FAUST mesh/parameterization assets",
            "capacity": 2,
            "loads": 2,
            "hits": 0,
            "evictions": 0,
            "maximum_resident_assets": 2,
            "resident_assets_at_finish": 2,
        },
        "summary": summarize(records),
        "timing": {"total_elapsed_seconds": 2.0},
        "peak_memory": {"process_peak_rss_bytes": 100 + shard_index},
        "records": records,
    }


def test_faust_aggregation_verifies_shards_and_recomputes_summary(
    tmp_path: Path,
) -> None:
    paths = []
    for shard_index in (1, 0):
        path = tmp_path / f"shard-{shard_index}.json"
        path.write_text(json.dumps(_faust_shard(shard_index)))
        paths.append(path)

    combined = aggregate(paths, require_complete=False)

    assert [record["pair_id"] for record in combined["records"]] == [
        "000-to-001",
        "000-to-002",
    ]
    assert combined["summary"]["selected_pairs"] == 2
    assert combined["summary"]["macro_pair_pck_0.10"] == pytest.approx(0.9)
    assert combined["pair_space"]["complete"] is False
    assert combined["execution_asset_cache"] == {
        "policy": "bounded independently in each shard process",
        "capacity_per_shard": 2,
        "maximum_resident_assets": 2,
        "total_loads": 4,
        "total_hits": 0,
        "total_evictions": 0,
    }
    assert [
        source["shard_index"]
        for source in combined["aggregation"]["source_results"]
    ] == [0, 1]


def test_faust_aggregation_refuses_to_label_partial_campaign_complete(
    tmp_path: Path,
) -> None:
    path = tmp_path / "shard-0.json"
    path.write_text(json.dumps(_faust_shard(0)))

    with pytest.raises(ValueError, match="omitted shard indices"):
        aggregate([path])


def test_faust_aggregation_rejects_asset_cache_capacity_violation(
    tmp_path: Path,
) -> None:
    document = _faust_shard(0)
    document["execution_asset_cache"]["maximum_resident_assets"] = 3
    path = tmp_path / "shard-0.json"
    path.write_text(json.dumps(document))

    with pytest.raises(ValueError, match="exceeded its asset-cache capacity"):
        aggregate([path], require_complete=False)


def _compact_summary_fixture(pair_ids: list[str]) -> dict:
    records = []
    for index, pair_id in enumerate(pair_ids):
        source, target = pair_id.split("-to-")
        median = 0.01 * (index + 1)
        metric = {
            "mean": median + 0.01,
            "median": median,
            "p75": median + 0.02,
            "p90": median + 0.03,
            "p95": median + 0.04,
            "p99": median + 0.05,
            "pck_0.01": 0.1,
            "pck_0.05": 0.2,
            "pck_0.10": 1.0 - median,
            "exact_vertex_fraction": 0.01,
            "unique_target_fraction": 0.8,
        }
        records.append(
            {
                "pair_id": pair_id,
                "source": source,
                "target": target,
                "status": "completed",
                "methods": {
                    "reya_density_vertex": metric,
                    "sphere_nearest_vertex_ablation": {
                        **metric,
                        "median": median + 0.1,
                    },
                },
                "diagnostics": {
                    "rotation_refinement": {
                        "initial_candidate_index": 0,
                        "selected_candidate_index": index % 2,
                        "selection_policy": "fixture policy",
                        "candidate_margin": 0.001,
                        "candidate_cycle_margin": 0.002,
                        "candidate_recovery_ratio": 0.5,
                    }
                },
            }
        )
    return {
        "benchmark": "fixture",
        "scope": "test",
        "run_key": "aggregate-run",
        "run_contract": {"pair_ids_sha256": "pairs"},
        "archive": {"sha256": "archive"},
        "ground_truth": {"policy": "identity"},
        "pair_space": {
            "aggregated_pairs": len(pair_ids),
            "complete": True,
        },
        "topology": {"validated": True},
        "summary": summarize(records),
        "aggregation": {
            "source_results": [
                {
                    "path": "/external/shard-0.json",
                    "sha256": "shard",
                    "run_key": "shard-run",
                    "shard_index": 0,
                    "pair_count": len(pair_ids),
                }
            ]
        },
        "execution_asset_cache": {"capacity_per_shard": 2},
        "timing": {"maximum_shard_elapsed_seconds": 3.0},
        "peak_memory": {"maximum_process_peak_rss_bytes": 123},
        "records": records,
    }


def test_compact_faust_summary_preserves_tails_blocks_and_integrity(
    tmp_path: Path,
) -> None:
    mesh_ids = ("000", "001", "010", "011")
    pair_ids = [
        f"{source}-to-{target}"
        for source in mesh_ids
        for target in mesh_ids
        if source != target
    ]
    aggregate_payload = _compact_summary_fixture(pair_ids)
    aggregate_payload["surface_conflict_aggregation"] = {
        "switch_count": 2,
        "decision_summary": {
            "novel_final_test": {
                "switches_with_higher_pair_median": 0,
                "switched_pair_ids_with_higher_median": [],
                "threshold_counts": {
                    "median_at_least_0.20": {
                        "current": 3,
                        "selected": 1,
                        "persistent_pair_ids": ["010-to-011"],
                    }
                },
            }
        },
    }
    aggregate_payload["comparison_to_surface_sampling_baseline"] = {
        "pairs_with_lower_median": 2,
        "median_at_least_0.20": {
            "baseline": 3,
            "candidate": 1,
            "persistent_pair_ids": ["010-to-011"],
        },
    }
    aggregate_payload["records"][-1]["diagnostics"]["rotation_refinement"][
        "candidate_cycle_margin"
    ] = None
    aggregate_path = tmp_path / "faust-full.json"
    aggregate_path.write_text(json.dumps(aggregate_payload))

    compact = build_summary(
        aggregate_payload,
        aggregate_path,
        expected_pair_ids=pair_ids,
    )

    assert compact["integrity"]["source_aggregate_file"] == "faust-full.json"
    assert len(compact["integrity"]["source_aggregate_sha256"]) == 64
    assert len(compact["integrity"]["summarizer_code_sha256"]) == 64
    assert compact["integrity"]["source_shards"][0]["file"] == "shard-0.json"
    assert compact["status_counts"] == {"completed": 12}
    assert compact["method_pair_distributions"]["reya_density_vertex"][
        "threshold_counts"
    ]["pair_median_at_most_0.10"] == 10
    assert compact["paired_method_comparison"]["pairs_reya_has_lower_median"] == 12
    assert compact["numeric_decade_analysis"]["same_decade"][
        "reya_density_vertex"
    ]["pair_count"] == 4
    assert compact["numeric_decade_analysis"]["different_decade"][
        "reya_density_vertex"
    ]["pair_count"] == 8
    assert len(compact["per_source"]) == 4
    assert compact["directed_reciprocity"]["unordered_pair_count"] == 6
    assert compact["rotation_refinement"]["changed_sign_branch"] == 6
    assert compact["rotation_refinement"]["candidate_cycle_margin"]["missing"] == 1
    assert compact["reya_pair_extremes"]["worst_20_by_median"][0][
        "pair_id"
    ] == pair_ids[-1]
    assert compact["surface_conflict_aggregation"]["switch_count"] == 2
    assert "persistent_pair_ids" not in compact["surface_conflict_aggregation"][
        "decision_summary"
    ]["novel_final_test"]["threshold_counts"]["median_at_least_0.20"]
    assert "switched_pair_ids_with_higher_median" not in compact[
        "surface_conflict_aggregation"
    ]["decision_summary"]["novel_final_test"]
    assert "persistent_pair_ids" not in compact[
        "comparison_to_surface_sampling_baseline"
    ]["median_at_least_0.20"]


def test_compact_faust_summary_rejects_incomplete_pair_order(tmp_path: Path) -> None:
    pair_ids = ["000-to-001", "001-to-000"]
    aggregate_payload = _compact_summary_fixture(list(reversed(pair_ids)))
    aggregate_path = tmp_path / "faust-full.json"
    aggregate_path.write_text(json.dumps(aggregate_payload))

    with pytest.raises(ValueError, match="complete ordered"):
        build_summary(
            aggregate_payload,
            aggregate_path,
            expected_pair_ids=pair_ids,
        )


def test_faust_cycle_selector_holdout_is_disjoint_and_predeclared() -> None:
    path = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "manifests"
        / "faust_cycle_selector_holdout_v1.json"
    )
    protocol = json.loads(path.read_text())
    development = set(REGISTRATION_IDS[:50])
    holdout = set(REGISTRATION_IDS[50:])

    assert development.isdisjoint(holdout)
    assert development | holdout == set(REGISTRATION_IDS)
    assert protocol["split"]["development_source_ids"] == "000-049"
    assert protocol["split"]["holdout_source_ids"] == "050-099"
    assert protocol["split"]["development_directed_pairs"] == 50 * 99
    assert protocol["split"]["holdout_directed_pairs"] == 50 * 99
    assert protocol["freeze_state"]["holdout_source_errors_inspected"] is False
    assert protocol["candidate"]["rotation_candidate_rescore_margin"] == protocol[
        "baseline"
    ]["rotation_candidate_recovery_margin"]
    assert len(protocol["baseline"]["runner_code_sha256"]) == 64
    assert len(protocol["baseline"]["archive_sha256"]) == 64


def test_checked_guarded_symmetric_cycle_receipts_support_the_claims() -> None:
    data = Path(__file__).resolve().parents[1] / "docs" / "_data"
    summary = json.loads(
        (data / "faust_symmetric_cycle_guarded_summary.json").read_text()
    )
    external = json.loads(
        (data / "faust_symmetric_cycle_guarded_external_gates.json").read_text()
    )

    aggregate = summary["aggregate_summary"]
    thresholds = summary["method_pair_distributions"]["reya_density_vertex"][
        "threshold_counts"
    ]
    assert aggregate["selected_pairs"] == 9_900
    assert aggregate["completed_pairs"] == 9_900
    assert aggregate["rejected_pairs"] == 0
    assert aggregate["worst_pair_median_normalized_euclidean"] == pytest.approx(
        0.3184145828483433
    )
    assert thresholds["pair_median_at_least_0.50"] == 0
    assert summary["run_contract"]["selection"][
        "ground_truth_used_for_selection"
    ] is False

    assert all(external["acceptance"].values())
    assert external["gate_policy"]["require_inactive_exact"] is True
    assert external["smoke"]["pair_count"] == 5
    assert external["becos"]["pair_count"] == 10
    for row in external["smoke"]["rows"]:
        assert row["candidate_shared_sampling_eligible"] is False
        assert row["candidate_retry_activated"] is False
        assert row["metric_object_exactly_equal"] is True
    for row in external["becos"]["rows"]:
        assert row["candidate_shared_sampling_eligible"] is False
        assert row["candidate_retry_activated"] is False
        assert row["evaluation_object_exactly_equal"] is True


def _selector_comparison_fixture(
    pair_ids: list[str], *, rescore_margin: float, git_sha: str, shard_count: int
) -> dict:
    payload = _compact_summary_fixture(pair_ids)
    payload["run_contract"] = {
        "git_sha": git_sha,
        "runner_code_sha256": "r" * 64,
        "archive_sha256": "a" * 64,
        "shard_count": shard_count,
        "aggregated_shard_count": shard_count,
        "pair_ids_sha256": "pairs",
        "parameterization_options": {"method": "flash"},
        "registration_options": {
            "feature_weight": 0.25,
            "rotation_candidate_rescore_margin": rescore_margin,
            "rotation_candidate_recovery_margin": 0.005,
            "rotation_candidate_recovery_ratio": 0.75,
        },
    }
    payload["archive"] = {"sha256": "a" * 64, "path": "/external/faust.zip"}
    payload["parameterizations"] = [{"mesh": "fixture", "cache": "same"}]
    payload["run_key"] = _canonical_digest(payload["run_contract"])
    return payload


def test_faust_selector_comparison_applies_frozen_holdout_checks(
    tmp_path: Path,
) -> None:
    mesh_ids = ("000", "001", "050", "051")
    pair_ids = [
        f"{source}-to-{target}"
        for source in mesh_ids
        for target in mesh_ids
        if source != target
    ]
    baseline = _selector_comparison_fixture(
        pair_ids, rescore_margin=0.001, git_sha="baseline", shard_count=2
    )
    candidate = json.loads(json.dumps(baseline))
    candidate["run_contract"]["git_sha"] = "candidate"
    candidate["run_contract"]["shard_count"] = 3
    candidate["run_contract"]["aggregated_shard_count"] = 3
    candidate["run_contract"]["registration_options"][
        "rotation_candidate_rescore_margin"
    ] = 0.005
    for record in candidate["records"]:
        if int(record["source"]) < 50:
            continue
        metric = record["methods"]["reya_density_vertex"]
        metric["median"] *= 0.5
        metric["pck_0.10"] = min(1.0, metric["pck_0.10"] + 0.05)
        refinement = record["diagnostics"]["rotation_refinement"]
        refinement["selected_candidate_index"] = (
            refinement["selected_candidate_index"] + 1
        ) % 4
    candidate["run_key"] = _canonical_digest(candidate["run_contract"])
    candidate["summary"] = summarize(candidate["records"])
    protocol = {
        "protocol": "fixture",
        "baseline": {
            "git_sha": "baseline",
            "runner_code_sha256": "r" * 64,
            "archive_sha256": "a" * 64,
            "rotation_candidate_rescore_margin": 0.001,
            "rotation_candidate_recovery_margin": 0.005,
            "rotation_candidate_recovery_ratio": 0.75,
        },
        "candidate": {
            "rotation_candidate_rescore_margin": 0.005,
            "rotation_candidate_recovery_margin": 0.005,
            "rotation_candidate_recovery_ratio": 0.75,
        },
    }
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    protocol_path = tmp_path / "protocol.json"
    baseline_path.write_text(json.dumps(baseline))
    candidate_path.write_text(json.dumps(candidate))
    protocol_path.write_text(json.dumps(protocol))

    result = compare(
        baseline,
        candidate,
        protocol,
        baseline_path=baseline_path,
        candidate_path=candidate_path,
        protocol_path=protocol_path,
        expected_pair_ids=pair_ids,
        expected_holdout_pairs=6,
    )

    assert result["holdout_accepted"] is True
    assert all(result["holdout_acceptance_checks"].values())
    assert result["selector_changes"]["changed_pair_count"] == 6
    assert result["split_results"]["holdout_sources_050_099"]["candidate"][
        "pair_count"
    ] == 6
    assert result["declared_option_change"]["runner_code_sha256_equal"] is True


def test_faust_selector_comparison_validates_current_incremental_source(
    tmp_path: Path,
) -> None:
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text("{}\n")
    baseline_contract = {
        "runner_code_sha256": "frozen-runner",
        "parameterization_options": {"flash_anchor_trials": 8},
        "registration_options": {"feature_weight": 0.25},
    }
    candidate_contract = {
        "runner_code_sha256": _runner_code_sha256(),
        "parameterization_options": {
            "flash_anchor_trials": 8,
            "flash_fallback_anchor_trials": 8,
        },
        "registration_options": {
            "feature_weight": 0.25,
            "rotation_candidate_rescore_policy": "shared-sampling-cycle",
        },
    }
    baseline = {
        "run_key": "frozen-run-key",
        "run_contract": baseline_contract,
        "records": [{"pair_id": "000-to-001"}],
    }
    materializer = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "materialize_faust_selector_candidate.py"
    )
    candidate = {
        "run_contract": candidate_contract,
        "records": [{"pair_id": "000-to-001"}],
        "candidate_incremental_evaluation": {
            "baseline_aggregate": {
                "sha256": selector_file_sha256(baseline_path),
                "run_key": baseline["run_key"],
            },
            "materializer_code_sha256": selector_file_sha256(materializer),
            "recomputed_changed_branch_rows": 1,
            "exact_reused_rows": 0,
        },
    }

    assert _validated_incremental_source_update(
        baseline,
        candidate,
        baseline_path=baseline_path,
    )
    assert _contract_without_declared_differences(
        baseline_contract, ignore_runner_hash=True
    ) == _contract_without_declared_differences(
        candidate_contract, ignore_runner_hash=True
    )


def test_faust_selector_comparison_rejects_an_extra_option_change(
    tmp_path: Path,
) -> None:
    pair_ids = ["000-to-050", "050-to-000"]
    baseline = _selector_comparison_fixture(
        pair_ids, rescore_margin=0.001, git_sha="baseline", shard_count=1
    )
    candidate = json.loads(json.dumps(baseline))
    candidate["run_contract"]["registration_options"][
        "rotation_candidate_rescore_margin"
    ] = 0.005
    candidate["run_contract"]["registration_options"]["feature_weight"] = 0.5
    candidate["run_key"] = _canonical_digest(candidate["run_contract"])
    protocol = {
        "protocol": "fixture",
        "baseline": {
            "git_sha": "baseline",
            "runner_code_sha256": "r" * 64,
            "archive_sha256": "a" * 64,
            "rotation_candidate_rescore_margin": 0.001,
            "rotation_candidate_recovery_margin": 0.005,
            "rotation_candidate_recovery_ratio": 0.75,
        },
        "candidate": {
            "rotation_candidate_rescore_margin": 0.005,
            "rotation_candidate_recovery_margin": 0.005,
            "rotation_candidate_recovery_ratio": 0.75,
        },
    }
    paths = [tmp_path / name for name in ("baseline.json", "candidate.json", "protocol.json")]
    for path, payload in zip(paths, (baseline, candidate, protocol), strict=True):
        path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="differ beyond"):
        compare(
            baseline,
            candidate,
            protocol,
            baseline_path=paths[0],
            candidate_path=paths[1],
            protocol_path=paths[2],
            expected_pair_ids=pair_ids,
            expected_holdout_pairs=1,
        )
