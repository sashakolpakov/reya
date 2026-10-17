#!/usr/bin/env python3
"""Execute one shard of the exact frozen FAUST selector delta."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from benchmarks.materialize_faust_selector_candidate import (
    changed_pair_ids,
)


def _option(arguments: list[str], name: str, value: Any) -> None:
    arguments.extend((name, str(value)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--cache-directory", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shard-count", required=True, type=int)
    parser.add_argument("--shard-index", required=True, type=int)
    arguments = parser.parse_args()

    try:
        baseline = json.loads(arguments.baseline.read_text())
        protocol = json.loads(arguments.protocol.read_text())
        pairs = changed_pair_ids(baseline, protocol)
        contract = baseline["run_contract"]
        parameterization = contract["parameterization_options"]
        registration = dict(contract["registration_options"])
        for key in (
            "rotation_candidate_rescore_margin",
            "rotation_candidate_recovery_margin",
            "rotation_candidate_recovery_ratio",
        ):
            registration[key] = protocol["candidate"][key]
        if len(baseline["records"]) != 9_900:
            raise ValueError("selector delta requires the complete FAUST baseline")
        if arguments.shard_count < 1 or not 0 <= arguments.shard_index < arguments.shard_count:
            raise ValueError("shard index must lie in [0, shard count)")
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))

    runner = Path(__file__).resolve().with_name("benchmark_faust_registrations.py")
    command = [sys.executable, str(runner), str(arguments.archive.resolve())]
    for pair_id in pairs:
        source, target = pair_id.split("-to-")
        command.extend(("--pair", f"{source}:{target}"))
    _option(command, "--shard-count", arguments.shard_count)
    _option(command, "--shard-index", arguments.shard_index)
    _option(command, "--asset-cache-size", contract["asset_cache_size"])
    _option(command, "--cache-directory", arguments.cache_directory.resolve())
    _option(command, "--checkpoint", arguments.checkpoint.resolve())
    _option(command, "--output", arguments.output.resolve())
    _option(command, "--flow-iterations", parameterization["flow_iterations"])
    _option(command, "--step-size", parameterization["step_size"])
    _option(command, "--parameterization-method", parameterization["method"])
    _option(command, "--flash-anchor-trials", parameterization["flash_anchor_trials"])
    _option(
        command,
        "--flash-fallback-anchor-trials",
        parameterization.get("flash_fallback_anchor_trials", 8),
    )
    _option(command, "--centering-measure", parameterization["centering_measure"])
    _option(command, "--feature-weight", registration["feature_weight"])
    _option(
        command,
        "--correspondence-feature-weight",
        registration["correspondence_feature_weight"],
    )
    _option(command, "--trim-fraction", registration["trim_fraction"])
    _option(command, "--alignment-score-mode", registration["alignment_score_mode"])
    _option(
        command,
        "--rotation-refinement-fraction",
        registration["rotation_refinement_fraction"],
    )
    _option(
        command,
        "--rotation-candidate-rescore-margin",
        registration["rotation_candidate_rescore_margin"],
    )
    _option(
        command,
        "--rotation-candidate-rescore-policy",
        "shared-sampling-cycle",
    )
    _option(
        command,
        "--rotation-candidate-recovery-margin",
        registration["rotation_candidate_recovery_margin"],
    )
    _option(
        command,
        "--rotation-candidate-recovery-ratio",
        registration["rotation_candidate_recovery_ratio"],
    )
    environment = dict(os.environ)
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        environment[name] = "1"
    os.execve(sys.executable, command, environment)


if __name__ == "__main__":
    main()
