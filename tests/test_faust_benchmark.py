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
    load_registration,
    load_parameterization_cache,
    parse_pair,
    save_parameterization_cache,
    select_pairs,
    summarize,
)
from benchmarks.aggregate_faust_results import aggregate
from benchmarks.compare_faust_selector_results import compare
from benchmarks.materialize_faust_selector_candidate import candidate_selected_index
from benchmarks.materialize_faust_charge_restore import charge_selected_index
from benchmarks.summarize_faust_results import build_summary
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
