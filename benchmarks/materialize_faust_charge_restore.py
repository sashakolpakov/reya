#!/usr/bin/env python3
"""Materialize the production FAUST charge-selector restore by exact delta."""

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
    _runner_code_sha256,
    select_pairs,
    summarize,
)


INVARIANT_REFINEMENT_KEYS = (
    "initial_candidate_index",
    "candidate_scores",
    "candidate_margin",
    "candidate_angular_updates",
    "candidate_angular_medians",
    "candidate_forward_unique_fractions",
    "candidate_reverse_unique_fractions",
    "candidate_mutual_fractions",
    "candidate_cycle_scores",
    "candidate_cycle_margin",
    "candidate_recovery_ratio",
)
CATASTROPHIC_THRESHOLD = 0.5


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _finite(value: Any, context: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"nonfinite {context}")
    return result


def _comparison(
    baseline: list[dict[str, Any]], restored: list[dict[str, Any]]
) -> dict[str, Any]:
    if len(baseline) != len(restored):
        raise ValueError("charge-restore comparison pair counts differ")
    old = np.asarray(
        [
            _finite(
                record["methods"]["reya_density_vertex"]["median"],
                f"{record.get('pair_id')}:baseline median",
            )
            for record in baseline
        ]
    )
    new = np.asarray(
        [
            _finite(
                record["methods"]["reya_density_vertex"]["median"],
                f"{record.get('pair_id')}:restored median",
            )
            for record in restored
        ]
    )
    old_bad = old >= CATASTROPHIC_THRESHOLD
    new_bad = new >= CATASTROPHIC_THRESHOLD
    return {
        "catastrophic_pair_threshold": CATASTROPHIC_THRESHOLD,
        "baseline_catastrophic_pairs": int(np.count_nonzero(old_bad)),
        "restored_catastrophic_pairs": int(np.count_nonzero(new_bad)),
        "resolved_catastrophic_pairs": int(np.count_nonzero(old_bad & ~new_bad)),
        "new_catastrophic_pairs": int(np.count_nonzero(~old_bad & new_bad)),
        "persistent_catastrophic_pairs": int(np.count_nonzero(old_bad & new_bad)),
        "pairs_with_lower_median": int(np.count_nonzero(new < old - 1e-15)),
        "pairs_with_higher_median": int(np.count_nonzero(new > old + 1e-15)),
        "pairs_with_equal_median": int(np.count_nonzero(np.abs(new - old) <= 1e-15)),
        "restored_minus_baseline_mean_pair_median": float(
            np.mean(new) - np.mean(old)
        ),
        "restored_minus_baseline_median_pair_median": float(
            np.median(new) - np.median(old)
        ),
    }


def _expected_pair_ids() -> list[str]:
    return [
        f"{source}-to-{target}"
        for source, target in select_pairs(None, all_pairs=True)
    ]


def validate_baseline(
    document: dict[str, Any], protocol: dict[str, Any], *, baseline_path: Path
) -> list[dict[str, Any]]:
    expected = _expected_pair_ids()
    records = document.get("records")
    pair_space = document.get("pair_space")
    contract = document.get("run_contract")
    frozen = protocol["baseline"]
    if (
        not isinstance(records, list)
        or not isinstance(pair_space, dict)
        or not isinstance(contract, dict)
        or pair_space.get("complete") is not True
        or pair_space.get("aggregated_pairs") != len(expected)
        or [record.get("pair_id") for record in records] != expected
    ):
        raise ValueError("baseline is not a complete ordered FAUST aggregate")
    if document.get("run_key") != _canonical_digest(contract):
        raise ValueError("baseline run-key checksum changed")
    if document.get("summary") != summarize(records):
        raise ValueError("baseline summary does not match its records")
    if Counter(record.get("status") for record in records) != {"completed": len(expected)}:
        raise ValueError("baseline is not rejection-free")
    if (
        _sha256(baseline_path) != frozen["aggregate_sha256"]
        or document.get("run_key") != frozen["run_key"]
        or contract.get("git_sha") != frozen["git_sha"]
        or contract.get("runner_code_sha256") != frozen["runner_code_sha256"]
        or contract.get("archive_sha256") != frozen["archive_sha256"]
        or contract.get("registration_options", {}).get(
            "rotation_candidate_rescore_margin"
        )
        != frozen["tight_margin"]
    ):
        raise ValueError("baseline does not match the frozen charge-restore protocol")
    return records


def charge_selected_index(record: dict[str, Any], tight_margin: float) -> int:
    diagnostics = record["diagnostics"]
    refinement = diagnostics["rotation_refinement"]
    old_index = int(refinement["selected_candidate_index"])
    margin = _finite(
        diagnostics["alignment_candidate_margin"],
        f"{record.get('pair_id')}:alignment_candidate_margin",
    )
    if margin > tight_margin:
        return old_index
    scores = np.asarray(refinement.get("candidate_scores"), dtype=float)
    if scores.shape != (4,) or not np.all(np.isfinite(scores)):
        raise ValueError(f"{record.get('pair_id')} lacks all-four charge scores")
    return int(np.argmin(scores))


def _candidate_parameterization_options(
    baseline_contract: dict[str, Any],
) -> dict[str, Any]:
    result = dict(baseline_contract["parameterization_options"])
    result.setdefault("flash_fallback_anchor_trials", 8)
    return result


def _candidate_registration_options(
    baseline_contract: dict[str, Any],
) -> dict[str, Any]:
    result = dict(baseline_contract["registration_options"])
    result["rotation_candidate_rescore_policy"] = "charge"
    return result


def changed_pair_ids(
    document: dict[str, Any],
    protocol: dict[str, Any],
    *,
    baseline_path: Path,
) -> list[str]:
    records = validate_baseline(document, protocol, baseline_path=baseline_path)
    tight_margin = float(protocol["candidate"]["tight_margin"])
    changed = [
        record["pair_id"]
        for record in records
        if charge_selected_index(record, tight_margin)
        != int(
            record["diagnostics"]["rotation_refinement"][
                "selected_candidate_index"
            ]
        )
    ]
    if not changed:
        raise ValueError("charge restore changes no FAUST pair")
    return changed


def _validate_delta_contract(
    contract: dict[str, Any],
    baseline_contract: dict[str, Any],
    protocol: dict[str, Any],
    expected_ids: list[str],
    shard_count: int,
    shard_index: int,
) -> None:
    if contract.get("pair_ids") != expected_ids:
        raise ValueError(f"delta shard {shard_index} pair assignment changed")
    if (
        contract.get("all_pairs") is not False
        or contract.get("touching_meshes") is not None
        or contract.get("max_pairs") is not None
        or contract.get("prepare_only") is not False
        or contract.get("shard_count") != shard_count
        or contract.get("shard_index") != shard_index
    ):
        raise ValueError(f"delta shard {shard_index} selection contract changed")
    for key in (
        "benchmark",
        "archive_sha256",
        "asset_cache_size",
        "environment",
    ):
        if contract.get(key) != baseline_contract.get(key):
            raise ValueError(f"delta shard {shard_index} changed {key}")
    if contract.get("runner_code_sha256") != _runner_code_sha256():
        raise ValueError(f"delta shard {shard_index} used a different runner")
    if contract.get("parameterization_options") != (
        _candidate_parameterization_options(baseline_contract)
    ):
        raise ValueError(
            f"delta shard {shard_index} changed parameterization options"
        )
    if contract.get("registration_options") != _candidate_registration_options(
        baseline_contract
    ):
        raise ValueError(f"delta shard {shard_index} changed registration options")
    if contract.get("git_sha") is None:
        raise ValueError(f"delta shard {shard_index} omitted its Git SHA")


def _validate_invariant_diagnostics(
    before: dict[str, Any], after: dict[str, Any], expected_index: int
) -> None:
    old = before["diagnostics"]
    new = after["diagnostics"]
    for key in ("alignment_candidate", "alignment_candidate_margin"):
        if old.get(key) != new.get(key):
            raise ValueError(f"{before['pair_id']} changed invariant {key}")
    old_refinement = old["rotation_refinement"]
    new_refinement = new["rotation_refinement"]
    for key in INVARIANT_REFINEMENT_KEYS:
        if old_refinement.get(key) != new_refinement.get(key):
            raise ValueError(
                f"{before['pair_id']} changed invariant refinement diagnostic {key}"
            )
    if int(new_refinement["selected_candidate_index"]) != expected_index:
        raise ValueError(f"{before['pair_id']} did not select the charge minimum")
    if new_refinement.get("selection_policy") != "minimum continuous symmetric charge score":
        raise ValueError(f"{before['pair_id']} omitted the restored policy")


def materialize(
    baseline: dict[str, Any],
    delta_documents: list[dict[str, Any]],
    protocol: dict[str, Any],
    *,
    baseline_path: Path,
    delta_paths: list[Path],
    protocol_path: Path,
) -> dict[str, Any]:
    baseline_records = validate_baseline(
        baseline, protocol, baseline_path=baseline_path
    )
    baseline_contract = baseline["run_contract"]
    changed = changed_pair_ids(
        baseline, protocol, baseline_path=baseline_path
    )
    changed_set = set(changed)
    if not delta_documents or len(delta_documents) != len(delta_paths):
        raise ValueError("provide every charge-restore delta shard")
    shard_count = len(delta_documents)
    validated_delta: dict[str, tuple[dict[str, Any], int]] = {}
    delta_receipts = []
    git_shas = set()
    runner_hashes = set()
    ordered = sorted(
        zip(delta_paths, delta_documents, strict=True),
        key=lambda item: int(item[1].get("run_contract", {}).get("shard_index", -1)),
    )
    if {
        int(document.get("run_contract", {}).get("shard_index", -1))
        for _, document in ordered
    } != set(range(shard_count)):
        raise ValueError("charge-restore shard indices are incomplete or repeated")

    for path, document in ordered:
        contract = document.get("run_contract")
        if not isinstance(contract, dict):
            raise ValueError(f"delta shard omitted its run contract: {path}")
        shard_index = int(contract["shard_index"])
        expected_ids = [
            pair_id
            for index, pair_id in enumerate(changed)
            if index % shard_count == shard_index
        ]
        _validate_delta_contract(
            contract,
            baseline_contract,
            protocol,
            expected_ids,
            shard_count,
            shard_index,
        )
        records = document.get("records")
        if (
            document.get("run_key") != _canonical_digest(contract)
            or not isinstance(records, list)
            or [record.get("pair_id") for record in records] != expected_ids
            or document.get("summary") != summarize(records)
            or any(record.get("status") != "completed" for record in records)
        ):
            raise ValueError(f"delta shard is incomplete or inconsistent: {path}")
        cache = document.get("execution_asset_cache")
        if (
            not isinstance(cache, dict)
            or cache.get("maximum_resident_assets", math.inf)
            > baseline_contract["asset_cache_size"]
        ):
            raise ValueError(f"delta shard exceeded its asset-cache bound: {path}")
        git_shas.add(contract["git_sha"])
        runner_hashes.add(contract.get("runner_code_sha256"))
        for record in records:
            if record["pair_id"] in validated_delta:
                raise ValueError(f"delta pair repeated: {record['pair_id']}")
            validated_delta[record["pair_id"]] = (record, shard_index)
        delta_receipts.append(
            {
                "path": path.resolve().as_posix(),
                "sha256": _sha256(path),
                "run_key": document["run_key"],
                "shard_index": shard_index,
                "pair_count": len(records),
                "execution_asset_cache": cache,
            }
        )
    if set(validated_delta) != changed_set:
        raise ValueError("charge-restore delta pair set is incomplete")
    if (
        len(git_shas) != 1
        or len(runner_hashes) != 1
        or None in runner_hashes
    ):
        raise ValueError("charge-restore shards disagree on candidate source identity")

    tight_margin = float(protocol["candidate"]["tight_margin"])
    records = []
    normalized_policy_rows = 0
    for before in baseline_records:
        pair_id = before["pair_id"]
        predicted = charge_selected_index(before, tight_margin)
        if pair_id in validated_delta:
            observed, shard_index = validated_delta[pair_id]
            if (
                observed.get("source") != before.get("source")
                or observed.get("target") != before.get("target")
                or observed.get("assets") != before.get("assets")
            ):
                raise ValueError(f"delta pair identity changed: {pair_id}")
            _validate_invariant_diagnostics(before, observed, predicted)
            record = deepcopy(observed)
            record["candidate_evaluation"] = {
                "mode": "recomputed charge-restore delta row",
                "delta_shard_index": shard_index,
                "baseline_record_sha256": _canonical_digest(before),
            }
        else:
            old_index = int(
                before["diagnostics"]["rotation_refinement"][
                    "selected_candidate_index"
                ]
            )
            if predicted != old_index:
                raise ValueError(f"changed charge row was not recomputed: {pair_id}")
            record = deepcopy(before)
            margin = _finite(
                before["diagnostics"]["alignment_candidate_margin"],
                f"{pair_id}:alignment_candidate_margin",
            )
            normalized = margin <= tight_margin
            if normalized:
                record["diagnostics"]["rotation_refinement"][
                    "selection_policy"
                ] = "minimum continuous symmetric charge score"
                normalized_policy_rows += 1
            record["candidate_evaluation"] = {
                "mode": "exact baseline reuse; restored selector chose the same refined rotation",
                "baseline_record_sha256": _canonical_digest(before),
                "selection_policy_metadata_normalized": normalized,
            }
        records.append(record)

    candidate_contract = deepcopy(baseline_contract)
    candidate_contract["git_sha"] = next(iter(git_shas))
    candidate_contract["runner_code_sha256"] = next(iter(runner_hashes))
    candidate_contract["parameterization_options"] = (
        _candidate_parameterization_options(baseline_contract)
    )
    candidate_contract["registration_options"] = _candidate_registration_options(
        baseline_contract
    )
    candidate_contract["shard_count"] = shard_count
    candidate_contract["aggregated_shard_count"] = shard_count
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
            "pair_space": {
                **baseline["pair_space"],
                "source_shards": shard_count,
                "charge_restore_recomputed_pairs": len(changed),
                "charge_restore_exact_reused_pairs": len(records) - len(changed),
            },
            "summary": summarize(records),
            "records": records,
            "charge_restore_incremental_evaluation": {
                "policy": protocol["exact_delta_policy"],
                "baseline_aggregate": {
                    "file": baseline_path.name,
                    "bytes": baseline_path.stat().st_size,
                    "sha256": _sha256(baseline_path),
                    "run_key": baseline["run_key"],
                },
                "protocol": {
                    "file": protocol_path.name,
                    "sha256": _sha256(protocol_path),
                },
                "materializer_code_sha256": _sha256(Path(__file__).resolve()),
                "recomputed_changed_branch_rows": len(changed),
                "exact_reused_rows": len(records) - len(changed),
                "invariant_tight_margin_policy_rows_normalized": normalized_policy_rows,
                "delta_shards": delta_receipts,
            },
            "comparison_to_baseline": _comparison(baseline_records, records),
            "execution_asset_cache": {
                "policy": "changed rows recomputed in independently bounded shards",
                "capacity_per_delta_shard": baseline_contract["asset_cache_size"],
                "maximum_resident_assets": max(
                    receipt["execution_asset_cache"]["maximum_resident_assets"]
                    for receipt in delta_receipts
                ),
            },
            "aggregation": {
                "policy": "checked exact charge-restore delta materialization",
                "source_results": [
                    {
                        "path": baseline_path.resolve().as_posix(),
                        "sha256": _sha256(baseline_path),
                        "run_key": baseline["run_key"],
                        "shard_index": "invariant-baseline-reuse",
                        "pair_count": len(records) - len(changed),
                    },
                    *delta_receipts,
                ],
            },
            "timing": {
                "scope": "changed-branch delta only; invariant baseline work is not double-counted",
                "summed_delta_shard_elapsed_seconds": sum(delta_elapsed),
                "maximum_delta_shard_elapsed_seconds": max(delta_elapsed),
            },
            "peak_memory": {
                "maximum_process_peak_rss_bytes": max(
                    int(document.get("peak_memory", {}).get("process_peak_rss_bytes", 0))
                    for document in delta_documents
                ),
                "scope": "maximum of independent charge-restore delta shard processes",
            },
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("deltas", nargs="+", type=Path)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=(
            Path(__file__).resolve().parent
            / "manifests"
            / "faust_charge_restore_v1.json"
        ),
    )
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    inputs = [
        arguments.baseline.resolve(),
        *(path.resolve() for path in arguments.deltas),
    ]
    output = arguments.output.resolve()
    if output in inputs:
        parser.error("--output must not overwrite an input artifact")
    try:
        protocol_path = arguments.protocol.resolve()
        payload = materialize(
            json.loads(inputs[0].read_text()),
            [json.loads(path.read_text()) for path in inputs[1:]],
            json.loads(protocol_path.read_text()),
            baseline_path=inputs[0],
            delta_paths=inputs[1:],
            protocol_path=protocol_path,
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(json.dumps(payload["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
