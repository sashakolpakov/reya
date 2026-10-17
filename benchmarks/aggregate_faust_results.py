#!/usr/bin/env python3
"""Verify and combine a complete sharded MPI-FAUST benchmark campaign.

The FAUST runner gives every shard a different run key because the selected
pair IDs and shard index are part of its checkpoint contract.  This consumer
checks each contract, reconstructs the deterministic modulo assignment, and
refuses to call an aggregate complete unless every one of the 9,900 directed
pairs occurs exactly once.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.benchmark_faust_registrations import (
    REGISTRATION_IDS,
    _canonical_digest,
    select_pairs,
    summarize,
)


SHARED_DOCUMENT_KEYS = ("benchmark", "scope", "archive", "ground_truth", "topology")
SHARD_CONTRACT_KEYS = ("pair_ids", "shard_index")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _shared_contract(contract: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in contract.items()
        if key not in SHARD_CONTRACT_KEYS
    }


def _pair_ids(shard_count: int, shard_index: int) -> list[str]:
    return [
        f"{source}-to-{target}"
        for source, target in select_pairs(
            None,
            all_pairs=True,
            shard_count=shard_count,
            shard_index=shard_index,
        )
    ]


def _normalized_parameterizations(document: dict[str, Any]) -> list[dict[str, Any]]:
    receipts = document.get("parameterizations")
    if not isinstance(receipts, list) or len(receipts) != len(REGISTRATION_IDS):
        raise ValueError("each full FAUST shard must load all 100 parameterizations")
    normalized = []
    observed_ids = []
    for receipt in receipts:
        mesh = receipt.get("mesh")
        cache = receipt.get("cache")
        if not isinstance(mesh, dict) or not isinstance(cache, dict):
            raise ValueError("FAUST parameterization receipt is malformed")
        mesh_id = str(cache.get("mesh_id"))
        observed_ids.append(mesh_id)
        stable_cache = {
            key: value
            for key, value in cache.items()
            if key not in {"cache_hit", "elapsed_seconds"}
        }
        normalized.append({"mesh": mesh, "cache": stable_cache})
    if observed_ids != list(REGISTRATION_IDS):
        raise ValueError("FAUST parameterization receipts are not ordered 000 through 099")
    return normalized


def _validated_asset_cache(
    path: Path, document: dict[str, Any], contract: dict[str, Any]
) -> dict[str, Any]:
    receipt = document.get("execution_asset_cache")
    capacity = contract.get("asset_cache_size")
    if (
        not isinstance(receipt, dict)
        or receipt.get("enabled") is not True
        or not isinstance(capacity, int)
        or isinstance(capacity, bool)
        or capacity < 2
        or receipt.get("capacity") != capacity
    ):
        raise ValueError(f"FAUST shard omitted its bounded asset-cache receipt: {path}")
    for key in (
        "loads",
        "hits",
        "evictions",
        "maximum_resident_assets",
        "resident_assets_at_finish",
    ):
        value = receipt.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"FAUST shard asset-cache count is invalid: {path}")
    if (
        receipt["maximum_resident_assets"] > capacity
        or receipt["resident_assets_at_finish"] > capacity
    ):
        raise ValueError(f"FAUST shard exceeded its asset-cache capacity: {path}")
    return receipt


def _validate_shard(path: Path, document: dict[str, Any]) -> dict[str, Any]:
    contract = document.get("run_contract")
    if not isinstance(contract, dict):
        raise ValueError(f"FAUST shard omitted its run contract: {path}")
    if document.get("run_key") != _canonical_digest(contract):
        raise ValueError(f"FAUST shard run-key checksum changed: {path}")
    if contract.get("all_pairs") is not True:
        raise ValueError(f"FAUST shard is not an --all-pairs run: {path}")
    if contract.get("max_pairs") is not None or contract.get("prepare_only") is not False:
        raise ValueError(f"FAUST shard is capped or preparation-only: {path}")

    shard_count = contract.get("shard_count")
    shard_index = contract.get("shard_index")
    if (
        not isinstance(shard_count, int)
        or isinstance(shard_count, bool)
        or shard_count < 1
        or not isinstance(shard_index, int)
        or isinstance(shard_index, bool)
        or not 0 <= shard_index < shard_count
    ):
        raise ValueError(f"FAUST shard index/count is invalid: {path}")
    expected_ids = _pair_ids(shard_count, shard_index)
    if contract.get("pair_ids") != expected_ids:
        raise ValueError(f"FAUST shard pair assignment changed: {path}")

    records = document.get("records")
    if not isinstance(records, list):
        raise ValueError(f"FAUST shard records are missing: {path}")
    observed_ids = [record.get("pair_id") for record in records]
    if observed_ids != expected_ids:
        raise ValueError(f"FAUST shard is incomplete or out of order: {path}")
    if document.get("summary") != summarize(records):
        raise ValueError(f"FAUST shard summary does not match its records: {path}")
    pair_space = document.get("pair_space")
    if not isinstance(pair_space, dict) or (
        pair_space.get("selected_pairs") != len(expected_ids)
        or pair_space.get("shard_count") != shard_count
        or pair_space.get("shard_index") != shard_index
        or pair_space.get("complete_directed_pairs") != 9_900
    ):
        raise ValueError(f"FAUST shard pair-space receipt changed: {path}")
    return {
        "contract": contract,
        "shard_count": shard_count,
        "shard_index": shard_index,
        "expected_ids": expected_ids,
        "records": records,
        "parameterizations": _normalized_parameterizations(document),
        "asset_cache": _validated_asset_cache(path, document, contract),
    }


def aggregate(paths: list[Path], *, require_complete: bool = True) -> dict[str, Any]:
    if not paths:
        raise ValueError("at least one FAUST result shard is required")
    resolved = [path.resolve() for path in paths]
    if len(resolved) != len(set(resolved)):
        raise ValueError("FAUST result shard paths cannot repeat")

    documents = [json.loads(path.read_text()) for path in resolved]
    validated = [
        _validate_shard(path, document)
        for path, document in zip(resolved, documents, strict=True)
    ]
    base_document = documents[0]
    base_contract = _shared_contract(validated[0]["contract"])
    base_parameterizations = validated[0]["parameterizations"]
    shard_count = validated[0]["shard_count"]
    records: list[dict[str, Any]] = []
    seen_pair_ids: set[str] = set()
    seen_shard_indices: set[int] = set()
    source_results = []

    for path, document, shard in zip(resolved, documents, validated, strict=True):
        for key in SHARED_DOCUMENT_KEYS:
            if document.get(key) != base_document.get(key):
                raise ValueError(f"FAUST shards disagree on {key}: {path}")
        if shard["shard_count"] != shard_count:
            raise ValueError(f"FAUST shards disagree on shard_count: {path}")
        if _shared_contract(shard["contract"]) != base_contract:
            raise ValueError(f"FAUST shards disagree on their shared run contract: {path}")
        if shard["parameterizations"] != base_parameterizations:
            raise ValueError(f"FAUST shards disagree on mesh parameterizations: {path}")
        shard_index = shard["shard_index"]
        if shard_index in seen_shard_indices:
            raise ValueError(f"FAUST shard index repeats: {shard_index}")
        seen_shard_indices.add(shard_index)
        duplicates = sorted(set(shard["expected_ids"]) & seen_pair_ids)
        if duplicates:
            raise ValueError("FAUST pair IDs repeat across shards: " + ", ".join(duplicates))
        seen_pair_ids.update(shard["expected_ids"])
        records.extend(shard["records"])
        source_results.append(
            {
                "path": path.as_posix(),
                "sha256": _sha256(path),
                "run_key": document["run_key"],
                "shard_index": shard_index,
                "pair_count": len(shard["records"]),
                "execution_asset_cache": shard["asset_cache"],
            }
        )

    expected_all_ids = _pair_ids(1, 0)
    if require_complete:
        if seen_shard_indices != set(range(shard_count)):
            missing = sorted(set(range(shard_count)) - seen_shard_indices)
            raise ValueError(f"FAUST campaign omitted shard indices: {missing}")
        if seen_pair_ids != set(expected_all_ids):
            missing = sorted(set(expected_all_ids) - seen_pair_ids)
            raise ValueError(
                f"FAUST campaign omitted {len(missing)} directed pairs; first: {missing[:5]}"
            )

    records.sort(key=lambda record: (int(record["source"]), int(record["target"])))
    source_results.sort(key=lambda record: record["shard_index"])
    complete = seen_pair_ids == set(expected_all_ids)
    combined_contract = {
        **base_contract,
        "pair_ids_sha256": _canonical_digest(
            [record["pair_id"] for record in records]
        ),
        "aggregated_shard_count": shard_count,
        "complete_pair_space": complete,
    }
    return {
        "benchmark": base_document["benchmark"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": base_document["scope"],
        "run_key": _canonical_digest(combined_contract),
        "run_contract": combined_contract,
        "archive": base_document["archive"],
        "ground_truth": base_document["ground_truth"],
        "pair_space": {
            "registered_meshes": len(REGISTRATION_IDS),
            "complete_directed_pairs": len(expected_all_ids),
            "aggregated_pairs": len(records),
            "complete": complete,
            "source_shards": len(paths),
        },
        "topology": base_document["topology"],
        "parameterizations": base_parameterizations,
        "execution_asset_cache": {
            "policy": "bounded independently in each shard process",
            "capacity_per_shard": base_contract["asset_cache_size"],
            "maximum_resident_assets": max(
                shard["asset_cache"]["maximum_resident_assets"]
                for shard in validated
            ),
            "total_loads": sum(
                shard["asset_cache"]["loads"] for shard in validated
            ),
            "total_hits": sum(
                shard["asset_cache"]["hits"] for shard in validated
            ),
            "total_evictions": sum(
                shard["asset_cache"]["evictions"] for shard in validated
            ),
        },
        "aggregation": {
            "policy": (
                "verify each deterministic modulo shard and run-key checksum, "
                "require every shard index and directed pair exactly once, sort "
                "by numeric source/target ID, and recompute the summary"
            ),
            "source_results": source_results,
        },
        "summary": summarize(records),
        "timing": {
            "summed_shard_elapsed_seconds": sum(
                float(document.get("timing", {}).get("total_elapsed_seconds", 0.0))
                for document in documents
            ),
            "maximum_shard_elapsed_seconds": max(
                float(document.get("timing", {}).get("total_elapsed_seconds", 0.0))
                for document in documents
            ),
        },
        "peak_memory": {
            "maximum_process_peak_rss_bytes": max(
                int(document.get("peak_memory", {}).get("process_peak_rss_bytes", 0))
                for document in documents
            ),
            "scope": "maximum of independent shard-process peaks; not their sum",
        },
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    if any(path.resolve() == output for path in arguments.inputs):
        parser.error("--output must not overwrite an input shard")
    try:
        payload = aggregate(arguments.inputs)
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(json.dumps(payload["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
