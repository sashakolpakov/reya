from __future__ import annotations

import json

from benchmarks.make_manifest import MANIFEST, build_manifest


def test_checked_benchmark_manifest_is_current() -> None:
    assert json.loads(MANIFEST.read_text()) == build_manifest()


def test_manifest_preserves_full_reya_receipts_and_sidecar_runs() -> None:
    manifest = build_manifest()
    result_paths = {record["path"] for record in manifest["results"]}
    assert {
        "docs/_data/full_reya_smoke_v1.json",
        "docs/_data/full_reya_smoke_v2.json",
        "docs/_data/full_reya_smoke_v3.json",
    } <= result_paths

    smoke_details = [
        record
        for record in manifest["query_details"]
        if record["receipt"].startswith("docs/_data/full_reya_smoke_v")
    ]
    assert len(smoke_details) == 10
    assert len({record["run_key"] for record in smoke_details}) == 2
    assert all(record["path"].startswith("docs/_data/query_details/") for record in smoke_details)
