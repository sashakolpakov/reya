#!/usr/bin/env python3
"""Prepare a license-filtered Hugging Face dataset repository without uploading it."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from fetch_benchmarks import CATALOG_PATH, sha256, validate


ROOT = Path(__file__).resolve().parents[1]


def _record_by_package(acquisition: dict) -> dict[str, dict]:
    return {record["package"]: record for record in acquisition.get("records", [])}


def prepare_bundle(catalog: dict, acquisition: dict, destination: Path) -> dict:
    """Copy only explicitly mirrorable archives and write pointers for the rest."""
    destination.mkdir(parents=True, exist_ok=True)
    archives = destination / "archives"
    archives.mkdir(exist_ok=True)
    acquired = _record_by_package(acquisition)
    packages: list[dict] = []

    for name, specification in catalog["packages"].items():
        policy = specification.get("mirror_policy", "pointer-only")
        entry = {
            "package": name,
            "mirror_policy": policy,
            "archive": specification["archive"],
            "bytes": specification["bytes"],
            "sha256": specification["sha256"],
            "source_page": specification["source_page"],
            "primary_urls": specification["primary_urls"],
            "ground_truth": specification["ground_truth"],
            "redistribution": specification["redistribution"],
            "included": False,
        }
        if policy == "archive-with-terms":
            if name not in acquired:
                entry["reason_not_included"] = "archive was not acquired"
            else:
                source = Path(acquired[name]["archive"])
                validate(source, specification)
                target = archives / specification["archive"]
                shutil.copy2(source, target)
                entry["included"] = True
                entry["path"] = str(target.relative_to(destination))
        elif policy != "pointer-only":
            raise ValueError(f"unknown mirror policy for {name}: {policy}")
        packages.append(entry)

    manifest = {
        "schema_version": 1,
        "prepared_utc": datetime.now(timezone.utc).isoformat(),
        "principle": (
            "An archive is included only when the catalog records explicit "
            "redistribution permission. Restricted or unclear packages are pointers."
        ),
        "packages": packages,
    }
    manifest_path = destination / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    included = [item for item in packages if item["included"]]
    pointers = [item for item in packages if not item["included"]]
    lines = [
        "---",
        "license: other",
        "pretty_name: REYA benchmark preservation manifest",
        "---",
        "",
        "# REYA benchmark preservation manifest",
        "",
        "This repository preserves only archives whose source explicitly permits redistribution. "
        "Every other entry is a verified pointer with an exact byte count and Secure Hash "
        "Algorithm 256 digest.",
        "",
        "The presence of a dataset here does not make it correspondence ground truth. REYA's "
        "accuracy tables use only entries whose manifest states a ground-truth correspondence.",
        "",
        "## Included archives",
        "",
    ]
    if included:
        for item in included:
            lines.append(
                f"- `{item['package']}`: `{item['path']}`, {item['bytes']} bytes, "
                f"digest `{item['sha256']}`. {item['redistribution']}"
            )
    else:
        lines.append("- None were present in the acquisition record used to prepare this bundle.")
    lines.extend(["", "## Verified external pointers", ""])
    for item in pointers:
        lines.append(
            f"- `{item['package']}`: {item['source_page']}; archive `{item['archive']}`, "
            f"{item['bytes']} bytes, digest `{item['sha256']}`. {item['redistribution']}"
        )
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "Use `benchmarks/fetch_benchmarks.py`. It tries user supplied mirrors first, then "
            "the primary sources, and refuses archives with the wrong length or digest.",
            "",
        ]
    )
    (destination / "README.md").write_text("\n".join(lines))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("acquisition", type=Path)
    parser.add_argument("destination", type=Path)
    arguments = parser.parse_args()
    catalog = json.loads(CATALOG_PATH.read_text())
    acquisition = json.loads(arguments.acquisition.read_text())
    manifest = prepare_bundle(catalog, acquisition, arguments.destination)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
