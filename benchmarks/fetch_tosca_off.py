#!/usr/bin/env python3
"""Fetch pinned original TOSCA OFF meshes from the official BeCoS artifact."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen


REPOSITORY = "https://github.com/NafieAmrani/becos-code"
COMMIT = "9fe938335458d92a03c43db7604fc5ef9c7c7570"
RAW = "https://raw.githubusercontent.com/NafieAmrani/becos-code"
DEFAULT_PAIRS = (
    ("cat0", "cat10"),
    ("centaur0", "centaur5"),
    ("dog0", "dog10"),
    ("horse0", "horse17"),
    ("david0", "david13"),
    ("michael0", "michael19"),
    ("victoria0", "victoria25"),
)
POSE_PATTERN = re.compile(r"[A-Za-z]+[0-9]+")


def parse_pair(value: str) -> tuple[str, str]:
    fields = value.split(":")
    if len(fields) != 2 or any(
        POSE_PATTERN.fullmatch(field) is None for field in fields
    ):
        raise argparse.ArgumentTypeError(
            "pairs must have the form source:target, e.g. cat0:cat10"
        )
    classes = [
        re.match(r"[A-Za-z]+", field).group(0).lower() for field in fields
    ]
    if classes[0] != classes[1]:
        raise argparse.ArgumentTypeError(
            "source and target must belong to the same TOSCA class"
        )
    return fields[0].lower(), fields[1].lower()


def _validate_off(payload: bytes, name: str) -> tuple[int, int]:
    lines = payload.splitlines()
    if len(lines) < 3 or lines[0].strip() != b"OFF":
        raise RuntimeError(f"{name} is not an ASCII OFF mesh")
    fields = lines[1].split()
    if len(fields) != 3:
        raise RuntimeError(f"{name} has a malformed OFF count line")
    vertices, faces, _ = map(int, fields)
    if vertices < 4 or faces < 4 or len(lines) != vertices + faces + 2:
        raise RuntimeError(f"{name} has inconsistent OFF counts")
    return vertices, faces


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--pair",
        action="append",
        type=parse_pair,
        metavar="SOURCE:TARGET",
        help="complete-shape pair to fetch; repeat for more pairs",
    )
    parser.add_argument("--commit", default=COMMIT)
    args = parser.parse_args()
    pairs = DEFAULT_PAIRS if args.pair is None else tuple(args.pair)
    poses = sorted({pose for pair in pairs for pose in pair})
    args.output.mkdir(parents=True, exist_ok=True)

    records = []
    for pose in poses:
        relative = f"data/tosca-off/{pose}.off"
        url = f"{RAW}/{args.commit}/{relative}"
        with urlopen(url, timeout=120) as response:
            payload = response.read()
        vertex_count, face_count = _validate_off(payload, f"{pose}.off")
        destination = args.output / f"{pose}.off"
        destination.write_bytes(payload)
        records.append(
            {
                "file": destination.name,
                "url": url,
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "vertices": vertex_count,
                "faces": face_count,
            }
        )

    provenance = {
        "source_repository": REPOSITORY,
        "source_commit": args.commit,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "ground_truth": (
            "Original TOSCA meshes within each class use compatible vertex numbering."
        ),
        "requested_pairs": [f"{source}:{target}" for source, target in pairs],
        "members": records,
    }
    (args.output / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
