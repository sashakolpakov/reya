#!/usr/bin/env python3
"""Materialize the frozen FAUST selector candidate by an exact checked delta.

The baseline's recovery audit already evaluates all four refined sign branches
whenever the initial alignment margin is at most 0.005.  Raising the rescore
margin from 0.001 to 0.005 can therefore change the final correspondence only
when the maximum-cycle branch differs from the baseline-selected branch.  This
consumer requires those rows to be recomputed and reuses a baseline row only
after proving that its selected refined rotation is invariant.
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
    _runner_code_sha256,
    select_pairs,
    summarize,
)


CYCLE_SELECTION_POLICY = (
    "maximum bidirectional cycle coverage with continuous symmetric charge "
    "score tie-break"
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
)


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


def _expected_pair_ids() -> list[str]:
    return [
        f"{source}-to-{target}"
        for source, target in select_pairs(None, all_pairs=True)
    ]


def _selector_options(protocol: dict[str, Any], section: str) -> dict[str, float]:
    return {
        key: _finite(protocol[section][key], f"{section}:{key}")
        for key in (
            "rotation_candidate_rescore_margin",
            "rotation_candidate_recovery_margin",
            "rotation_candidate_recovery_ratio",
        )
    }


def validate_baseline(
    document: dict[str, Any], protocol: dict[str, Any]
) -> list[dict[str, Any]]:
    expected = _expected_pair_ids()
    records = document.get("records")
    pair_space = document.get("pair_space")
    contract = document.get("run_contract")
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
    statuses = Counter(record.get("status") for record in records)
    if statuses != {"completed": len(expected)}:
        raise ValueError(f"baseline is not rejection-free: {dict(statuses)}")

    baseline_options = _selector_options(protocol, "baseline")
    registration = contract.get("registration_options")
    if (
        contract.get("git_sha") != protocol["baseline"]["git_sha"]
        or contract.get("runner_code_sha256")
        != protocol["baseline"]["runner_code_sha256"]
        or contract.get("archive_sha256")
        != protocol["baseline"]["archive_sha256"]
        or not isinstance(registration, dict)
        or any(registration.get(key) != value for key, value in baseline_options.items())
    ):
        raise ValueError("baseline does not match the frozen selector protocol")
    if baseline_options["rotation_candidate_rescore_margin"] > _selector_options(
        protocol, "candidate"
    )["rotation_candidate_rescore_margin"]:
        raise ValueError("candidate rescore margin is smaller than the baseline margin")
    return records


def candidate_selected_index(
    record: dict[str, Any], candidate_rescore_margin: float
) -> int:
    diagnostics = record.get("diagnostics")
    if not isinstance(diagnostics, dict):
        raise ValueError(f"{record.get('pair_id')} omitted diagnostics")
    refinement = diagnostics.get("rotation_refinement")
    if not isinstance(refinement, dict):
        raise ValueError(f"{record.get('pair_id')} omitted refinement diagnostics")
    selected = int(refinement["selected_candidate_index"])
    alignment_margin = _finite(
        diagnostics["alignment_candidate_margin"],
        f"{record.get('pair_id')}:alignment_candidate_margin",
    )
    if alignment_margin > candidate_rescore_margin:
        return selected
    scores = np.asarray(refinement.get("candidate_scores"), dtype=float)
    cycles = np.asarray(refinement.get("candidate_cycle_scores"), dtype=float)
    if (
        scores.shape != (4,)
        or cycles.shape != (4,)
        or not np.all(np.isfinite(scores))
        or not np.all(np.isfinite(cycles))
    ):
        raise ValueError(
            f"{record.get('pair_id')} lacks finite all-four candidate diagnostics"
        )
    return int(np.lexsort((scores, -cycles))[0])


def changed_pair_ids(
    document: dict[str, Any], protocol: dict[str, Any]
) -> list[str]:
    records = validate_baseline(document, protocol)
    baseline_margin = _selector_options(protocol, "baseline")[
        "rotation_candidate_rescore_margin"
    ]
    candidate_margin = _selector_options(protocol, "candidate")[
        "rotation_candidate_rescore_margin"
    ]
    changed = []
    for record in records:
        diagnostics = record["diagnostics"]
        margin = _finite(
            diagnostics["alignment_candidate_margin"],
            f"{record['pair_id']}:alignment_candidate_margin",
        )
        refinement = diagnostics["rotation_refinement"]
        old = int(refinement["selected_candidate_index"])
        predicted = candidate_selected_index(record, candidate_margin)
        if margin <= baseline_margin and predicted != old:
            raise ValueError(
                f"baseline selector is inconsistent with its threshold: {record['pair_id']}"
            )
        if predicted != old:
            changed.append(record["pair_id"])
    if not changed:
        raise ValueError("frozen selector candidate changes no FAUST pair")
    return changed


def _candidate_registration_options(
    baseline_contract: dict[str, Any], protocol: dict[str, Any]
) -> dict[str, Any]:
    result = dict(baseline_contract["registration_options"])
    result.update(_selector_options(protocol, "candidate"))
    result["rotation_candidate_rescore_policy"] = "shared-sampling-cycle"
    return result


def _candidate_parameterization_options(
    baseline_contract: dict[str, Any],
) -> dict[str, Any]:
    result = dict(baseline_contract["parameterization_options"])
    result.setdefault("flash_fallback_anchor_trials", 8)
    return result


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
        baseline_contract, protocol
    ):
        raise ValueError(f"delta shard {shard_index} changed candidate options")


def _same_invariant_diagnostics(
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
        raise ValueError(f"{before['pair_id']} did not select the predicted branch")
    if new_refinement.get("selection_policy") != CYCLE_SELECTION_POLICY:
        raise ValueError(f"{before['pair_id']} omitted candidate selection policy")


def materialize(
    baseline: dict[str, Any],
    delta_documents: list[dict[str, Any]],
    protocol: dict[str, Any],
    *,
    baseline_path: Path,
    delta_paths: list[Path],
    protocol_path: Path,
) -> dict[str, Any]:
    baseline_records = validate_baseline(baseline, protocol)
    baseline_contract = baseline["run_contract"]
    changed = changed_pair_ids(baseline, protocol)
    changed_set = set(changed)
    if not delta_documents or len(delta_documents) != len(delta_paths):
        raise ValueError("provide every selector-delta shard")
    shard_count = len(delta_documents)
    validated_delta: dict[str, tuple[dict[str, Any], int]] = {}
    delta_receipts = []
    git_shas = set()
    runner_hashes = set()

    ordered = sorted(
        zip(delta_paths, delta_documents, strict=True),
        key=lambda item: int(item[1].get("run_contract", {}).get("shard_index", -1)),
    )
    observed_indices = {
        int(document.get("run_contract", {}).get("shard_index", -1))
        for _, document in ordered
    }
    if observed_indices != set(range(shard_count)):
        raise ValueError("selector-delta shard indices are incomplete or repeated")

    for path, document in ordered:
        contract = document.get("run_contract")
        if not isinstance(contract, dict):
            raise ValueError(f"delta shard omitted its run contract: {path}")
        shard_index = int(contract["shard_index"])
        expected_ids = [
            pair_id for index, pair_id in enumerate(changed) if index % shard_count == shard_index
        ]
        _validate_delta_contract(
            contract,
            baseline_contract,
            protocol,
            expected_ids,
            shard_count,
            shard_index,
        )
        if document.get("run_key") != _canonical_digest(contract):
            raise ValueError(f"delta shard run-key checksum changed: {path}")
        records = document.get("records")
        if (
            not isinstance(records, list)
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
        git_shas.add(contract.get("git_sha"))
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
        missing = sorted(changed_set - set(validated_delta))
        extra = sorted(set(validated_delta) - changed_set)
        raise ValueError(
            f"selector delta mismatch: {len(missing)} missing, {len(extra)} extra"
        )
    if (
        len(git_shas) != 1
        or None in git_shas
        or len(runner_hashes) != 1
        or None in runner_hashes
    ):
        raise ValueError("selector-delta shards disagree on candidate source identity")

    candidate_margin = _selector_options(protocol, "candidate")[
        "rotation_candidate_rescore_margin"
    ]
    baseline_margin = _selector_options(protocol, "baseline")[
        "rotation_candidate_rescore_margin"
    ]
    records = []
    activated_count = 0
    activated_reused_count = 0
    for before in baseline_records:
        pair_id = before["pair_id"]
        predicted = candidate_selected_index(before, candidate_margin)
        alignment_margin = _finite(
            before["diagnostics"]["alignment_candidate_margin"],
            f"{pair_id}:alignment_candidate_margin",
        )
        newly_activated = baseline_margin < alignment_margin <= candidate_margin
        activated_count += int(newly_activated)
        if pair_id in validated_delta:
            observed, shard_index = validated_delta[pair_id]
            if observed.get("source") != before.get("source") or observed.get(
                "target"
            ) != before.get("target"):
                raise ValueError(f"delta pair endpoints changed: {pair_id}")
            if observed.get("assets") != before.get("assets"):
                raise ValueError(f"delta pair assets changed: {pair_id}")
            _same_invariant_diagnostics(before, observed, predicted)
            record = deepcopy(observed)
            record["candidate_evaluation"] = {
                "mode": "recomputed selector-delta row",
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
                raise ValueError(f"changed selector row was not recomputed: {pair_id}")
            record = deepcopy(before)
            if newly_activated:
                activated_reused_count += 1
                refinement = record["diagnostics"]["rotation_refinement"]
                refinement["selection_policy"] = CYCLE_SELECTION_POLICY
                angular = np.asarray(refinement["candidate_angular_medians"], dtype=float)
                initial = int(refinement["initial_candidate_index"])
                refinement["candidate_recovery_ratio"] = float(
                    np.min(angular) / max(float(angular[initial]), np.finfo(float).tiny)
                )
            record["candidate_evaluation"] = {
                "mode": "exact baseline reuse; frozen candidate selected the same refined rotation",
                "baseline_record_sha256": _canonical_digest(before),
                "newly_activated_cycle_rescore": newly_activated,
            }
        records.append(record)

    candidate_contract = deepcopy(baseline_contract)
    candidate_contract["git_sha"] = next(iter(git_shas))
    candidate_contract["runner_code_sha256"] = next(iter(runner_hashes))
    candidate_contract["parameterization_options"] = (
        _candidate_parameterization_options(baseline_contract)
    )
    candidate_contract["registration_options"] = _candidate_registration_options(
        baseline_contract, protocol
    )
    candidate_contract["shard_count"] = shard_count
    candidate_contract["aggregated_shard_count"] = shard_count
    materializer_path = Path(__file__).resolve()
    baseline_receipt = {
        "path": baseline_path.resolve().as_posix(),
        "sha256": _sha256(baseline_path),
        "run_key": baseline["run_key"],
        "shard_index": "invariant-baseline-reuse",
        "pair_count": len(records) - len(changed),
    }
    delta_peak = max(
        int(document.get("peak_memory", {}).get("process_peak_rss_bytes", 0))
        for document in delta_documents
    )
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
                "candidate_delta_recomputed_pairs": len(changed),
                "candidate_exact_reused_pairs": len(records) - len(changed),
            },
            "summary": summarize(records),
            "records": records,
            "candidate_incremental_evaluation": {
                "policy": (
                    "recompute every row whose frozen selector changes the selected "
                    "refined sign branch; reuse a baseline row only after the stored "
                    "all-four diagnostics prove that the selected rotation is invariant"
                ),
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
                "materializer_code_sha256": _sha256(materializer_path),
                "newly_activated_rows": activated_count,
                "recomputed_changed_branch_rows": len(changed),
                "exact_reused_rows": len(records) - len(changed),
                "newly_activated_same_branch_rows": activated_reused_count,
                "delta_shards": delta_receipts,
            },
            "execution_asset_cache": {
                "policy": (
                    "baseline records reused only for invariant selected rotations; "
                    "changed-branch rows recomputed in independently bounded shards"
                ),
                "capacity_per_delta_shard": baseline_contract["asset_cache_size"],
                "maximum_resident_assets": max(
                    receipt["execution_asset_cache"]["maximum_resident_assets"]
                    for receipt in delta_receipts
                ),
            },
            "aggregation": {
                "policy": "checked exact selector-delta materialization",
                "source_results": [baseline_receipt, *delta_receipts],
            },
            "timing": {
                "scope": "changed-branch selector delta only; invariant baseline work is not double-counted",
                "summed_delta_shard_elapsed_seconds": sum(delta_elapsed),
                "maximum_delta_shard_elapsed_seconds": max(delta_elapsed),
            },
            "peak_memory": {
                "maximum_process_peak_rss_bytes": delta_peak,
                "scope": "maximum of independent changed-branch delta shard processes",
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
            / "faust_cycle_selector_holdout_v1.json"
        ),
    )
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    inputs = [arguments.baseline.resolve(), *(path.resolve() for path in arguments.deltas)]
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
