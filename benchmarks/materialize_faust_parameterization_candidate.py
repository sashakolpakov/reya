#!/usr/bin/env python3
"""Materialize a checked FAUST parameterization delta over 9,900 pairs.

Only pairs touching a map whose registered eight-anchor FLASH result was a
harmonic fallback can change when the fallback anchor budget is expanded. This
consumer validates and substitutes that exact directed-pair union; every other
row is reused only after the cached parameterization receipts prove that its
two corrected charts are unchanged.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from benchmarks.benchmark_faust_registrations import (
    _canonical_digest,
    select_pairs,
    summarize,
)


DEFAULT_CHANGED_MESH_IDS = (
    "025",
    "026",
    "055",
    "059",
    "066",
    "092",
    "096",
    "099",
)
SEMANTIC_CACHE_FIELDS = (
    "method",
    "flash_initializer",
    "flash_fixed_fraction",
    "minimum_spherical_face_area",
    "centering_residual",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def affected_pair_ids(changed_mesh_ids: tuple[str, ...]) -> list[str]:
    return [
        f"{source}-to-{target}"
        for source, target in select_pairs(
            None,
            all_pairs=False,
            touching_meshes=list(changed_mesh_ids),
        )
    ]


def _expected_complete_pair_ids() -> list[str]:
    return [
        f"{source}-to-{target}"
        for source, target in select_pairs(None, all_pairs=True)
    ]


def _parameterizations_by_id(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = document.get("parameterizations")
    if not isinstance(rows, list):
        raise ValueError("aggregate omitted parameterization receipts")
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        mesh_id = row.get("cache", {}).get("mesh_id")
        if mesh_id in result or not isinstance(mesh_id, str):
            raise ValueError("parameterization mesh IDs are invalid or repeated")
        result[mesh_id] = row
    if len(result) != 100:
        raise ValueError("parameterization receipts do not cover all 100 meshes")
    return result


def _semantic_parameterization(row: dict[str, Any]) -> dict[str, Any]:
    cache = row.get("cache")
    mesh = row.get("mesh")
    if not isinstance(cache, dict) or not isinstance(mesh, dict):
        raise ValueError("malformed parameterization receipt")
    return {
        "mesh": mesh,
        **{field: cache.get(field) for field in SEMANTIC_CACHE_FIELDS},
    }


def _validate_baseline(
    document: dict[str, Any], changed_mesh_ids: tuple[str, ...]
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    expected_ids = _expected_complete_pair_ids()
    records = document.get("records")
    contract = document.get("run_contract")
    if (
        not isinstance(records, list)
        or not isinstance(contract, dict)
        or [record.get("pair_id") for record in records] != expected_ids
        or document.get("summary") != summarize(records)
        or document.get("run_key") != _canonical_digest(contract)
        or document.get("pair_space", {}).get("complete") is not True
    ):
        raise ValueError("baseline is not a checked complete FAUST aggregate")
    if Counter(record.get("status") for record in records) != {
        "completed": len(expected_ids)
    }:
        raise ValueError("baseline is not rejection-free")
    parameterizations = _parameterizations_by_id(document)
    harmonic_ids = tuple(
        mesh_id
        for mesh_id in sorted(parameterizations)
        if parameterizations[mesh_id]["cache"].get("flash_fixed_fraction") is None
    )
    if harmonic_ids != changed_mesh_ids:
        raise ValueError(
            "changed mesh IDs do not exactly match baseline harmonic fallbacks"
        )
    parameterization_options = contract.get("parameterization_options", {})
    registration_options = contract.get("registration_options", {})
    if (
        parameterization_options.get("method") != "flash"
        or parameterization_options.get("flash_anchor_trials") != 8
        or parameterization_options.get("flash_fallback_anchor_trials", 8) != 8
        or registration_options.get(
            "rotation_candidate_rescore_policy", "shared-sampling-cycle"
        )
        != "shared-sampling-cycle"
    ):
        raise ValueError("baseline is not the eight-anchor shared-cycle candidate")
    return records, parameterizations


def _candidate_options(
    baseline_contract: dict[str, Any], fallback_anchor_trials: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    parameterization = dict(baseline_contract["parameterization_options"])
    parameterization["flash_fallback_anchor_trials"] = fallback_anchor_trials
    registration = dict(baseline_contract["registration_options"])
    registration["rotation_candidate_rescore_policy"] = "shared-sampling-cycle"
    return parameterization, registration


def _comparison(
    before_records: list[dict[str, Any]], after_records: list[dict[str, Any]]
) -> dict[str, Any]:
    before = np.asarray(
        [record["methods"]["reya_density_vertex"]["median"] for record in before_records],
        dtype=float,
    )
    after = np.asarray(
        [record["methods"]["reya_density_vertex"]["median"] for record in after_records],
        dtype=float,
    )
    if not np.all(np.isfinite(before)) or not np.all(np.isfinite(after)):
        raise ValueError("comparison contains nonfinite pair medians")
    before_bad = before >= 0.5
    after_bad = after >= 0.5
    pair_ids = [record["pair_id"] for record in before_records]
    return {
        "catastrophic_threshold": 0.5,
        "baseline_catastrophic_pairs": int(np.count_nonzero(before_bad)),
        "candidate_catastrophic_pairs": int(np.count_nonzero(after_bad)),
        "resolved_catastrophic_pairs": int(np.count_nonzero(before_bad & ~after_bad)),
        "new_catastrophic_pairs": int(np.count_nonzero(~before_bad & after_bad)),
        "persistent_catastrophic_pairs": int(np.count_nonzero(before_bad & after_bad)),
        "resolved_pair_ids": [
            pair_id
            for pair_id, selected in zip(pair_ids, before_bad & ~after_bad, strict=True)
            if selected
        ],
        "new_pair_ids": [
            pair_id
            for pair_id, selected in zip(pair_ids, ~before_bad & after_bad, strict=True)
            if selected
        ],
        "persistent_pair_ids": [
            pair_id
            for pair_id, selected in zip(pair_ids, before_bad & after_bad, strict=True)
            if selected
        ],
        "pairs_with_lower_median": int(np.count_nonzero(after < before)),
        "pairs_with_higher_median": int(np.count_nonzero(after > before)),
        "pairs_with_equal_median": int(np.count_nonzero(after == before)),
    }


def materialize(
    baseline: dict[str, Any],
    delta_documents: list[dict[str, Any]],
    *,
    baseline_path: Path,
    delta_paths: list[Path],
    changed_mesh_ids: tuple[str, ...] = DEFAULT_CHANGED_MESH_IDS,
    fallback_anchor_trials: int = 32,
) -> dict[str, Any]:
    if fallback_anchor_trials <= 8:
        raise ValueError("fallback anchor budget must exceed the baseline budget")
    if not delta_documents or len(delta_documents) != len(delta_paths):
        raise ValueError("provide every parameterization-delta shard")
    baseline_records, baseline_parameterizations = _validate_baseline(
        baseline, changed_mesh_ids
    )
    baseline_by_id = {record["pair_id"]: record for record in baseline_records}
    baseline_contract = baseline["run_contract"]
    affected = affected_pair_ids(changed_mesh_ids)
    affected_set = set(affected)
    parameterization_options, registration_options = _candidate_options(
        baseline_contract, fallback_anchor_trials
    )
    shard_count = len(delta_documents)
    ordered = sorted(
        zip(delta_paths, delta_documents, strict=True),
        key=lambda item: int(item[1].get("run_contract", {}).get("shard_index", -1)),
    )
    if {
        int(document.get("run_contract", {}).get("shard_index", -1))
        for _, document in ordered
    } != set(range(shard_count)):
        raise ValueError("delta shard indices are incomplete or repeated")

    replacements: dict[str, tuple[dict[str, Any], int]] = {}
    delta_receipts = []
    common_git_shas = set()
    common_runner_hashes = set()
    candidate_parameterizations: dict[str, dict[str, Any]] | None = None
    for path, document in ordered:
        contract = document.get("run_contract")
        if not isinstance(contract, dict):
            raise ValueError(f"delta shard omitted its run contract: {path}")
        shard_index = int(contract["shard_index"])
        expected_ids = [
            pair_id
            for index, pair_id in enumerate(affected)
            if index % shard_count == shard_index
        ]
        if (
            contract.get("pair_ids") != expected_ids
            or contract.get("all_pairs") is not False
            or contract.get("touching_meshes") != list(changed_mesh_ids)
            or contract.get("shard_count") != shard_count
            or contract.get("max_pairs") is not None
            or contract.get("prepare_only") is not False
            or contract.get("asset_cache_size") != baseline_contract["asset_cache_size"]
            or contract.get("archive_sha256") != baseline_contract["archive_sha256"]
            or contract.get("parameterization_options") != parameterization_options
            or contract.get("registration_options") != registration_options
        ):
            raise ValueError(f"delta shard {shard_index} contract changed")
        if document.get("run_key") != _canonical_digest(contract):
            raise ValueError(f"delta shard {shard_index} run-key checksum changed")
        rows = document.get("records")
        if (
            not isinstance(rows, list)
            or [record.get("pair_id") for record in rows] != expected_ids
            or document.get("summary") != summarize(rows)
            or any(record.get("status") != "completed" for record in rows)
        ):
            raise ValueError(f"delta shard {shard_index} is incomplete")
        cache = document.get("execution_asset_cache")
        if (
            not isinstance(cache, dict)
            or cache.get("maximum_resident_assets", math.inf)
            > baseline_contract["asset_cache_size"]
        ):
            raise ValueError(f"delta shard {shard_index} exceeded its cache bound")

        observed_parameterizations = _parameterizations_by_id(document)
        observed_semantics = {
            mesh_id: _semantic_parameterization(row)
            for mesh_id, row in observed_parameterizations.items()
        }
        if candidate_parameterizations is None:
            candidate_parameterizations = observed_parameterizations
            for mesh_id, baseline_row in baseline_parameterizations.items():
                before = _semantic_parameterization(baseline_row)
                after = observed_semantics[mesh_id]
                if mesh_id in changed_mesh_ids:
                    if after["flash_fixed_fraction"] is None:
                        raise ValueError(f"expanded search did not correct mesh {mesh_id}")
                elif after != before:
                    raise ValueError(
                        f"unaffected mesh {mesh_id} changed parameterization semantics"
                    )
        else:
            expected_semantics = {
                mesh_id: _semantic_parameterization(row)
                for mesh_id, row in candidate_parameterizations.items()
            }
            if observed_semantics != expected_semantics:
                raise ValueError("delta shards disagree on parameterization semantics")

        common_git_shas.add(contract.get("git_sha"))
        common_runner_hashes.add(contract.get("runner_code_sha256"))
        for record in rows:
            pair_id = record["pair_id"]
            before = baseline_by_id[pair_id]
            if (
                pair_id in replacements
                or record.get("source") != before.get("source")
                or record.get("target") != before.get("target")
                or record.get("assets") != before.get("assets")
            ):
                raise ValueError(f"delta row identity changed or repeated: {pair_id}")
            replacements[pair_id] = (record, shard_index)
        delta_receipts.append(
            {
                "path": path.resolve().as_posix(),
                "sha256": _sha256(path),
                "run_key": document["run_key"],
                "shard_index": shard_index,
                "pair_count": len(rows),
                "execution_asset_cache": cache,
            }
        )
    if set(replacements) != affected_set:
        raise ValueError("parameterization delta does not exactly cover affected pairs")
    if (
        len(common_git_shas) != 1
        or None in common_git_shas
        or len(common_runner_hashes) != 1
        or None in common_runner_hashes
        or candidate_parameterizations is None
    ):
        raise ValueError("delta shards disagree on candidate source identity")

    records = []
    for before in baseline_records:
        pair_id = before["pair_id"]
        if pair_id in replacements:
            observed, shard_index = replacements[pair_id]
            record = deepcopy(observed)
            record["parameterization_evaluation"] = {
                "mode": "recomputed affected-endpoint row",
                "delta_shard_index": shard_index,
                "baseline_record_sha256": _canonical_digest(before),
            }
        else:
            record = deepcopy(before)
            record["parameterization_evaluation"] = {
                "mode": (
                    "exact baseline reuse; both corrected eight-anchor charts make "
                    "the expanded harmonic-fallback branch unreachable"
                ),
                "baseline_record_sha256": _canonical_digest(before),
            }
        records.append(record)

    candidate_contract = deepcopy(baseline_contract)
    candidate_contract.update(
        {
            "git_sha": next(iter(common_git_shas)),
            "runner_code_sha256": next(iter(common_runner_hashes)),
            "parameterization_options": parameterization_options,
            "registration_options": registration_options,
            "shard_count": shard_count,
            "aggregated_shard_count": shard_count,
            "flash_harmonic_retry_mesh_ids": list(changed_mesh_ids),
        }
    )
    materializer_path = Path(__file__).resolve()
    delta_elapsed = [
        float(document.get("timing", {}).get("total_elapsed_seconds", 0.0))
        for document in delta_documents
    ]
    result = deepcopy(baseline)
    result.update(
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "run_contract": candidate_contract,
            "run_key": _canonical_digest(candidate_contract),
            "parameterizations": [
                candidate_parameterizations[mesh_id]
                for mesh_id in sorted(candidate_parameterizations)
            ],
            "pair_space": {
                **baseline["pair_space"],
                "source_shards": shard_count,
                "parameterization_delta_recomputed_pairs": len(affected),
                "parameterization_exact_reused_pairs": len(records) - len(affected),
            },
            "summary": summarize(records),
            "records": records,
            "comparison_to_baseline": _comparison(baseline_records, records),
            "parameterization_incremental_evaluation": {
                "policy": (
                    "recompute every row touching an eight-anchor harmonic fallback; "
                    "reuse all other rows only after exact semantic receipt comparison"
                ),
                "changed_mesh_ids": list(changed_mesh_ids),
                "affected_directed_pairs": len(affected),
                "exact_reused_pairs": len(records) - len(affected),
                "baseline_aggregate": {
                    "file": baseline_path.name,
                    "bytes": baseline_path.stat().st_size,
                    "sha256": _sha256(baseline_path),
                    "run_key": baseline["run_key"],
                },
                "materializer_code_sha256": _sha256(materializer_path),
                "delta_shards": delta_receipts,
            },
            "execution_asset_cache": {
                "policy": (
                    "affected rows recomputed in independently bounded shards; "
                    "unaffected rows reused after parameterization invariance checks"
                ),
                "capacity_per_delta_shard": baseline_contract["asset_cache_size"],
                "maximum_resident_assets": max(
                    receipt["execution_asset_cache"]["maximum_resident_assets"]
                    for receipt in delta_receipts
                ),
            },
            "aggregation": {
                "policy": "checked exact harmonic-fallback parameterization delta",
                "source_results": [
                    {
                        "path": baseline_path.resolve().as_posix(),
                        "sha256": _sha256(baseline_path),
                        "run_key": baseline["run_key"],
                        "pair_count": len(records) - len(affected),
                    },
                    *delta_receipts,
                ],
            },
            "timing": {
                "scope": (
                    "affected parameterization delta only; invariant baseline work "
                    "is not double-counted"
                ),
                "summed_delta_shard_elapsed_seconds": sum(delta_elapsed),
                "maximum_delta_shard_elapsed_seconds": max(delta_elapsed),
            },
            "peak_memory": {
                "maximum_process_peak_rss_bytes": max(
                    int(document.get("peak_memory", {}).get("process_peak_rss_bytes", 0))
                    for document in delta_documents
                ),
                "scope": "maximum of independent parameterization-delta shard processes",
            },
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("deltas", nargs="+", type=Path)
    parser.add_argument("--fallback-anchor-trials", type=int, default=32)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    inputs = [arguments.baseline.resolve(), *(path.resolve() for path in arguments.deltas)]
    if output in inputs:
        parser.error("--output must not overwrite an input artifact")
    try:
        payload = materialize(
            json.loads(inputs[0].read_text()),
            [json.loads(path.read_text()) for path in inputs[1:]],
            baseline_path=inputs[0],
            delta_paths=inputs[1:],
            fallback_anchor_trials=arguments.fallback_anchor_trials,
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(json.dumps(payload["summary"], indent=2, allow_nan=False))
    print(json.dumps(payload["comparison_to_baseline"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
