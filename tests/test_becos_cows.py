from __future__ import annotations

import io
import json
from pathlib import Path
import tarfile

import numpy as np
import pytest

from benchmarks.aggregate_becos_results import aggregate
from benchmarks.benchmark_registered_smal import _canonical_faces, compare_baseline
from benchmarks.prepare_becos_smal_cows import EXPECTED_COWS, extract_smal_cows


def _ply_payload(*, vertices: int = 3_889, faces: int = 7_774) -> bytes:
    return (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {vertices}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        f"element face {faces}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode() + b"binary payload"


def _cow_archive(path: Path, names: tuple[str, ...] = EXPECTED_COWS) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for name in names:
            payload = _ply_payload()
            member = tarfile.TarInfo(f"cows/{name}.ply")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))


def test_registered_cow_extractor_selects_all_official_endpoints(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "cows_results.tgz"
    _cow_archive(archive)

    receipt = extract_smal_cows(archive, tmp_path / "data")

    assert receipt["extracted_endpoint_count"] == 8
    assert {record["file"] for record in receipt["outputs"]} == {
        f"{name}.ply" for name in EXPECTED_COWS
    }
    assert all(record["vertices"] == 3_889 for record in receipt["outputs"])
    assert all(Path(record["output"]).is_file() for record in receipt["outputs"])


def test_registered_cow_extractor_rejects_incomplete_archive(tmp_path: Path) -> None:
    archive = tmp_path / "cows_results.tgz"
    _cow_archive(archive, EXPECTED_COWS[:-1])

    with pytest.raises(ValueError, match="missing required"):
        extract_smal_cows(archive, tmp_path / "data")


def test_registered_smal_connectivity_ignores_face_order_and_winding() -> None:
    faces = np.asarray([[0, 1, 2], [2, 3, 0]], dtype=np.int64)
    reordered = np.asarray([[0, 3, 2], [2, 1, 0]], dtype=np.int64)

    assert np.array_equal(_canonical_faces(faces), _canonical_faces(reordered))


def test_registered_smal_comparison_accepts_the_historical_receipt_schema() -> None:
    metric = {"median": 0.1, "pck_0.10": 0.5}
    baseline = {
        "rows": [{"pair_id": "a-to-b", "current_metrics": metric}]
    }
    candidate = [
        {
            "pair_id": "a-to-b",
            "methods": {"reya_density_vertex": dict(metric)},
        }
    ]

    comparison = compare_baseline(baseline, candidate)

    assert comparison["exact_metric_object_count"] == 1
    assert comparison["pairs_with_higher_median"] == 0
    assert comparison["no_regression_passed"] is True


def _result(pair_id: str, auc: float, queries: int, dataset_root: str) -> dict:
    curve_value = auc / 100.0
    return {
        "benchmark": "BeCoS generated full-to-full consumer",
        "created_utc": "2026-08-27T00:00:00+00:00",
        "dataset_root": dataset_root,
        "split": "test",
        "scope": "full-to-full",
        "metric_policy": {"geodesic_skipped": False},
        "options": {"geodesic_mode": "reference-matrix"},
        "environment": {"python": "test"},
        "summary": {},
        "timing": {"total_elapsed_seconds": 2.0},
        "records": [
            {
                "pair_id": pair_id,
                "status": "completed",
                "evaluation": {
                    "matched_queries": queries,
                    "normalized_geodesic": {
                        "auc_x100": auc,
                        "pck_curve": [curve_value] * 100,
                    },
                },
            }
        ],
    }


def test_result_aggregation_recomputes_unique_pair_summary(tmp_path: Path) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text(json.dumps(_result("27", 80.0, 3, "/data/a")))
    second.write_text(json.dumps(_result("18", 100.0, 1, "/data/b")))

    combined = aggregate([first, second])

    assert [record["pair_id"] for record in combined["records"]] == ["18", "27"]
    assert combined["summary"]["macro_pair_auc_x100"] == pytest.approx(90.0)
    assert combined["summary"]["query_weighted_auc_x100"] == pytest.approx(85.0)
    assert combined["dataset_roots"] == ["/data/a", "/data/b"]
    assert combined["environment"] == {"python": "test"}
    assert len(combined["aggregation"]["source_results"]) == 2


def test_result_aggregation_rejects_duplicate_pair_ids(tmp_path: Path) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text(json.dumps(_result("18", 80.0, 3, "/data/a")))
    second.write_text(json.dumps(_result("18", 90.0, 2, "/data/b")))

    with pytest.raises(ValueError, match="repeat pair IDs"):
        aggregate([first, second])
