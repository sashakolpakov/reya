#!/usr/bin/env python3
"""Combine independently generated, protocol-identical BeCoS result shards."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.benchmark_becos import summarize


PROTOCOL_KEYS = ("benchmark", "split", "scope", "metric_policy", "options")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pair_sort_key(record: dict[str, Any]) -> tuple[int, int | str]:
    pair_id = str(record["pair_id"])
    return (0, int(pair_id)) if pair_id.isdigit() else (1, pair_id)


def aggregate(paths: list[Path]) -> dict[str, Any]:
    if not paths:
        raise ValueError("at least one result shard is required")
    documents = [json.loads(path.read_text()) for path in paths]
    base = documents[0]
    for key in PROTOCOL_KEYS:
        if key not in base:
            raise ValueError(f"result shard is missing protocol key: {key}")
    records: list[dict[str, Any]] = []
    source_results = []
    seen: set[str] = set()
    for path, document in zip(paths, documents):
        for key in PROTOCOL_KEYS:
            if document.get(key) != base[key]:
                raise ValueError(f"result shards disagree on {key}: {path}")
        shard_records = document.get("records")
        if not isinstance(shard_records, list) or not shard_records:
            raise ValueError(f"result shard has no records: {path}")
        pair_ids = [str(record["pair_id"]) for record in shard_records]
        duplicates = sorted(set(pair_ids) & seen)
        if duplicates:
            raise ValueError(
                "result shards repeat pair IDs: " + ", ".join(duplicates)
            )
        seen.update(pair_ids)
        records.extend(shard_records)
        source_results.append(
            {
                "path": path.as_posix(),
                "sha256": _sha256(path),
                "pair_ids": pair_ids,
            }
        )

    records.sort(key=_pair_sort_key)
    geodesic_requested = not base["metric_policy"].get("geodesic_skipped", False)
    dataset_roots = list(
        dict.fromkeys(
            str(document["dataset_root"])
            for document in documents
            if "dataset_root" in document
        )
    )
    environments = []
    for document in documents:
        environment = document.get("environment")
        if environment is not None and environment not in environments:
            environments.append(environment)
    return {
        "benchmark": base["benchmark"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_roots": dataset_roots,
        "split": base["split"],
        "scope": base["scope"],
        "metric_policy": base["metric_policy"],
        "options": base["options"],
        "environment": (
            environments[0]
            if len(environments) == 1
            else {"note": "multiple shard environments; see environments"}
        ),
        "environments": environments,
        "aggregation": {
            "policy": (
                "concatenate unique official pair IDs from protocol-identical "
                "benchmark shards, sort by numeric ID, and recompute summary"
            ),
            "source_results": source_results,
        },
        "summary": summarize(
            records, geodesic_requested=geodesic_requested
        ),
        "timing": {
            "total_elapsed_seconds": sum(
                float(document.get("timing", {}).get("total_elapsed_seconds", 0.0))
                for document in documents
            )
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
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
