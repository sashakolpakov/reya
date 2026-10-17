#!/usr/bin/env python3
"""Extract the registered SMAL cow endpoints used by BeCoS F2F."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
from typing import Any


EXPECTED_COWS = (
    "Davis_cow_00000",
    "cow2",
    "cow_alph",
    "cow_alph4",
    "cow_alph5",
    "muybridge_076_04",
    "muybridge_087_04",
    "timthumb",
)
EXPECTED_VERTICES = 3_889
EXPECTED_FACES = 7_774


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _ply_header_counts(payload: bytes, member_name: str) -> tuple[int, int]:
    marker = b"end_header\n"
    end = payload.find(marker)
    if end < 0:
        marker = b"end_header\r\n"
        end = payload.find(marker)
    if end < 0:
        raise ValueError(f"PLY member has no end_header marker: {member_name}")
    try:
        header = payload[: end + len(marker)].decode("ascii")
    except UnicodeDecodeError as error:
        raise ValueError(f"PLY member has a non-ASCII header: {member_name}") from error
    if not header.startswith("ply\n") and not header.startswith("ply\r\n"):
        raise ValueError(f"PLY member has an invalid magic line: {member_name}")
    if "format binary_little_endian 1.0" not in header.splitlines():
        raise ValueError(
            f"PLY member is not binary_little_endian 1.0: {member_name}"
        )
    counts: dict[str, int] = {}
    for line in header.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[0] == "element" and fields[1] in {
            "vertex",
            "face",
        }:
            counts[fields[1]] = int(fields[2])
    if set(counts) != {"vertex", "face"}:
        raise ValueError(f"PLY member has incomplete element counts: {member_name}")
    return counts["vertex"], counts["face"]


def extract_smal_cows(
    archive_path: Path, data_root: Path, *, force: bool = False
) -> dict[str, Any]:
    archive_path = archive_path.resolve()
    data_root = data_root.resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"SMAL cow archive does not exist: {archive_path}")

    expected_files = {f"{name}.ply" for name in EXPECTED_COWS}
    selected: dict[str, tuple[str, bytes]] = {}
    with tarfile.open(archive_path, mode="r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            parts = PurePosixPath(member.name).parts
            basename = parts[-1] if parts else ""
            if basename not in expected_files:
                continue
            if not member.isfile():
                raise ValueError(
                    f"required SMAL member is not a regular file: {member.name}"
                )
            if basename in selected:
                raise ValueError(f"duplicate required SMAL member: {basename}")
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"cannot read required SMAL member: {member.name}")
            selected[basename] = (member.name, stream.read())

    missing = sorted(expected_files - selected.keys())
    if missing:
        raise ValueError(
            "SMAL cow archive is missing required BeCoS endpoints: "
            + ", ".join(missing)
        )

    validated: list[dict[str, Any]] = []
    for filename in sorted(selected):
        member_name, payload = selected[filename]
        vertices, faces = _ply_header_counts(payload, member_name)
        if (vertices, faces) != (EXPECTED_VERTICES, EXPECTED_FACES):
            raise ValueError(
                f"{member_name} has {vertices} vertices/{faces} faces; expected "
                f"{EXPECTED_VERTICES}/{EXPECTED_FACES}"
            )
        validated.append(
            {
                "member": member_name,
                "file": filename,
                "bytes": len(payload),
                "sha256": _sha256_bytes(payload),
                "vertices": vertices,
                "faces": faces,
            }
        )

    output_directory = data_root / "smal" / "cows"
    for record in validated:
        output = output_directory / record["file"]
        payload = selected[record["file"]][1]
        if output.exists() and output.read_bytes() != payload and not force:
            raise FileExistsError(
                f"refusing to replace differing SMAL endpoint without --force: {output}"
            )
    output_directory.mkdir(parents=True, exist_ok=True)
    for record in validated:
        output = output_directory / record["file"]
        payload = selected[record["file"]][1]
        if not output.exists() or output.read_bytes() != payload:
            output.write_bytes(payload)
        record["output"] = str(output)

    return {
        "preparation": "targeted registered-SMAL cow extraction for BeCoS F2F",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "archive": {
            "path": str(archive_path),
            "bytes": archive_path.stat().st_size,
            "sha256": _sha256(archive_path),
        },
        "data_root": str(data_root),
        "output_directory": str(output_directory),
        "expected_endpoint_count": len(EXPECTED_COWS),
        "extracted_endpoint_count": len(validated),
        "ignored_archive_members": len(members) - len(validated),
        "outputs": validated,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()

    try:
        receipt = extract_smal_cows(
            arguments.archive, arguments.data_root, force=arguments.force
        )
    except (
        FileExistsError,
        FileNotFoundError,
        OSError,
        tarfile.TarError,
        ValueError,
    ) as error:
        parser.error(str(error))
    receipt_path = (
        arguments.receipt
        if arguments.receipt is not None
        else arguments.data_root / "becos-smal-cows-extraction-receipt.json"
    )
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
