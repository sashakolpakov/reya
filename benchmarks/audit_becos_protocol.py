#!/usr/bin/env python3
"""Verify the official BeCoS protocol artifacts and dataset readiness."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
from typing import Any


OFFICIAL_REPOSITORY = "https://github.com/NafieAmrani/becos-code"
OFFICIAL_COMMIT = "56985518904251bb0da84288516c24b5078d9854"
ARTIFACTS = {
    "config/general_config.yaml": {
        "bytes": 1502,
        "sha256": "58e613cdd3e64bbef95c1fa5de06d54ba1bfca9c587e8e33b3d6f7c69f4b3b19",
    },
    "config/pairings_original_full_full.pkl": {
        "bytes": 1699966,
        "sha256": "5571307731fa6e885f0dfad8055465562eb355dc09ec1e5675b9eccf54163f26",
    },
    "config/pairings_original_partial_full.pkl": {
        "bytes": 7371142,
        "sha256": "43d45ce322e8cb00ab41f98439e9186a018b1b3ad2944d3460f9e421a0a19327",
    },
    "config/pairings_original_partial_partial.pkl": {
        "bytes": 2534250,
        "sha256": "51f9023fe3a4b62f5527bac1ec7d9cee7c936f881719ce47f6616197f74688c3",
    },
}
EXPECTED_PAIR_COUNTS = {
    "full_full": {"train": 10185, "test": 142, "val": 137},
    "partial_full": {"train": 19742, "test": 284, "val": 269},
    "partial_partial": {"train": 10185, "test": 142, "val": 137},
}
DATASET_COMPONENTS = {
    "faust": {
        "path": "MPI-FAUST/training/registrations",
        "acquisition": "account-gated manual download",
    },
    "scape": {"path": "SCAPE/Meshes", "acquisition": "manual dataset placement"},
    "kids": {"path": "KIDS/off", "acquisition": "official automatic_download.py"},
    "dt4d_human": {
        "path": "dt4d_humanoids",
        "acquisition": "email/form-gated manual download and preprocessing",
    },
    "tosca": {"path": "tosca-off", "acquisition": "bundled by the official repository"},
    "shrec20": {
        "path": "Shrec20/SHREC20b_hires/models",
        "acquisition": "official automatic_download.py",
    },
    "smal": {"path": "smal", "acquisition": "account-gated manual download"},
    "dt4d_animal": {
        "path": "dt4d_animals",
        "acquisition": "email/form-gated manual download and preprocessing",
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _commit(root: Path) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _pair_description(index: int, pair: tuple[dict, dict]) -> dict[str, Any]:
    source, target = pair
    return {
        "pair_id": index,
        "source": {
            "name": source["name"],
            "dataset": source["org_dataset"],
            "desired_faces": source["desired_n_face_remeshed"],
        },
        "target": {
            "name": target["name"],
            "dataset": target["org_dataset"],
            "desired_faces": target["desired_n_face_remeshed"],
        },
    }


def _inspect_pairings(
    root: Path,
) -> tuple[dict[str, Any], bool, dict[str, list[str]]]:
    inventories: dict[str, Any] = {}
    required_paths: dict[str, set[str]] = {}
    counts_match = True
    for setting, expected in EXPECTED_PAIR_COUNTS.items():
        path = root / "config" / f"pairings_original_{setting}.pkl"
        # Deserialization is permitted only after byte identity with the pinned
        # official artifact has already been established by audit_protocol.
        with path.open("rb") as stream:
            train, test, val = pickle.load(stream)
        counts = {"train": len(train), "test": len(test), "val": len(val)}
        counts_match &= counts == expected
        for split_pairs in (train, test, val):
            for pair in split_pairs:
                for shape in pair:
                    relative = Path(shape["file_path"])
                    if relative.parts and relative.parts[0] == "data":
                        relative = Path(*relative.parts[1:])
                    required_paths.setdefault(shape["org_dataset"], set()).add(
                        relative.as_posix()
                    )
        inventory: dict[str, Any] = {"pair_counts": counts}
        if setting == "full_full":
            descriptions = [
                _pair_description(index, pair) for index, pair in enumerate(test)
            ]
            inventory["test_tosca_to_tosca"] = [
                pair
                for pair in descriptions
                if pair["source"]["dataset"] == "tosca"
                and pair["target"]["dataset"] == "tosca"
            ]
            inventory["test_pairs_involving_tosca_cat"] = [
                pair
                for pair in descriptions
                if pair["source"]["name"].startswith("cat")
                or pair["target"]["name"].startswith("cat")
            ]
        inventories[setting] = inventory
    return (
        inventories,
        counts_match,
        {name: sorted(paths) for name, paths in required_paths.items()},
    )


def audit_protocol(root: Path, generated_root: Path | None = None) -> dict[str, Any]:
    root = root.resolve()
    observed_commit = _commit(root)
    artifact_records: dict[str, Any] = {}
    artifacts_match = True
    for relative, expected in ARTIFACTS.items():
        path = root / relative
        record: dict[str, Any] = {
            "exists": path.is_file(),
            "expected_bytes": expected["bytes"],
            "expected_sha256": expected["sha256"],
        }
        if path.is_file():
            record["observed_bytes"] = path.stat().st_size
            record["observed_sha256"] = _sha256(path)
            record["matches"] = (
                record["observed_bytes"] == expected["bytes"]
                and record["observed_sha256"] == expected["sha256"]
            )
        else:
            record["matches"] = False
        artifacts_match &= record["matches"]
        artifact_records[relative] = record

    pairings: dict[str, Any] | None = None
    pair_counts_match = False
    required_paths: dict[str, list[str]] = {}
    if artifacts_match:
        pairings, pair_counts_match, required_paths = _inspect_pairings(root)

    data_root = root / "data"
    datasets = {}
    for name, specification in DATASET_COMPONENTS.items():
        required = required_paths.get(name, [])
        missing = [relative for relative in required if not (data_root / relative).is_file()]
        datasets[name] = {
            **specification,
            "directory_exists": (data_root / specification["path"]).is_dir(),
            "required_shape_files": len(required),
            "present_shape_files": len(required) - len(missing),
            "complete_for_pinned_pairings": bool(required) and not missing,
            "missing_shape_files": missing,
        }
    generated = None
    if generated_root is not None:
        generated_root = generated_root.resolve()
        generated = {
            split: {
                "directory": str(generated_root / split),
                "pair_folders": (
                    len([path for path in (generated_root / split).iterdir() if path.is_dir()])
                    if (generated_root / split).is_dir()
                    else 0
                ),
            }
            for split in ("train", "test", "val")
        }

    protocol_verified = (
        observed_commit == OFFICIAL_COMMIT and artifacts_match and pair_counts_match
    )
    datasets_present = all(
        record["complete_for_pinned_pairings"] for record in datasets.values()
    )
    return {
        "audit": "official BeCoS protocol and acquisition readiness",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "official_repository": OFFICIAL_REPOSITORY,
        "official_code_root": str(root),
        "expected_commit": OFFICIAL_COMMIT,
        "observed_commit": observed_commit,
        "artifacts": artifact_records,
        "pairings": pairings,
        "datasets": datasets,
        "generated_output": generated,
        "summary": {
            "protocol_verified": protocol_verified,
            "artifact_bytes_verified": artifacts_match,
            "pair_counts_verified": pair_counts_match,
            "all_source_datasets_present": datasets_present,
            "generation_ready": protocol_verified and datasets_present,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("official_code_root", type=Path)
    parser.add_argument("--generated-root", type=Path)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    payload = audit_protocol(arguments.official_code_root, arguments.generated_root)
    rendered = json.dumps(payload, indent=2) + "\n"
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(rendered)
    print(rendered, end="")
    if not payload["summary"]["protocol_verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
