#!/usr/bin/env python3
"""Range-fetch selected complete-shape pairs from the public TOSCA archive.

The official TUM archive is about 295 MB.  This script reads its ZIP directory
and only the requested members with HTTP byte ranges.  With no ``--pair``
arguments it preserves the original wolf0/wolf1/wolf2 reproduction slice.
The original dataset is never redistributed with REYA.
"""

from __future__ import annotations

import argparse
import binascii
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import struct
from urllib.request import Request, urlopen
import zlib


URL = "https://cvg.cit.tum.de/_media/data/datasets/partial_ascii.zip"
DEFAULT_PAIRS = (("wolf0", "wolf1"), ("wolf0", "wolf2"))
POSE_PATTERN = re.compile(r"[A-Za-z]+[0-9]+")


def _pair(value: str) -> tuple[str, str]:
    fields = value.split(":")
    if len(fields) != 2 or any(POSE_PATTERN.fullmatch(field) is None for field in fields):
        raise argparse.ArgumentTypeError("pairs must have the form source:target, e.g. cat0:cat10")
    source_class = re.match(r"[A-Za-z]+", fields[0]).group(0).lower()
    target_class = re.match(r"[A-Za-z]+", fields[1]).group(0).lower()
    if source_class != target_class:
        raise argparse.ArgumentTypeError("source and target must belong to the same TOSCA class")
    return fields[0].lower(), fields[1].lower()


def _members(pairs: list[tuple[str, str]]) -> tuple[str, ...]:
    poses = sorted({pose for pair in pairs for pose in pair})
    return tuple(
        f"SGP_dataset_ascii/null/{pose}.{suffix}"
        for pose in poses
        for suffix in ("gt", "tri", "xyz")
    )


def _archive_size(url: str) -> int:
    with urlopen(Request(url, method="HEAD"), timeout=60) as response:
        value = response.headers.get("Content-Length")
    if value is None:
        raise RuntimeError("dataset server did not report Content-Length")
    return int(value)


def _range(url: str, start: int, end: int) -> bytes:
    request = Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urlopen(request, timeout=60) as response:
        payload = response.read()
        content_range = response.headers.get("Content-Range")
    expected = end - start + 1
    if len(payload) != expected or content_range is None:
        raise RuntimeError("dataset server did not honor the requested byte range")
    return payload


def _directory(url: str, size: int) -> dict[str, tuple[int, int, int, int, int]]:
    tail_size = min(size, 65_557)
    tail = _range(url, size - tail_size, size - 1)
    marker = tail.rfind(b"PK\x05\x06")
    if marker < 0:
        raise RuntimeError("ZIP end-of-directory record was not found")
    eocd = struct.unpack_from("<4s4H2LH", tail, marker)
    entry_count, directory_size, directory_offset = eocd[4], eocd[5], eocd[6]
    raw = _range(url, directory_offset, directory_offset + directory_size - 1)
    entries: dict[str, tuple[int, int, int, int, int]] = {}
    position = 0
    for _ in range(entry_count):
        header = struct.unpack_from("<4s6H3L5H2L", raw, position)
        if header[0] != b"PK\x01\x02":
            raise RuntimeError("malformed ZIP central directory")
        name_length, extra_length, comment_length = header[10:13]
        start = position + 46
        name = raw[start : start + name_length].decode("utf-8")
        entries[name] = (header[16], header[8], header[9], header[4], header[7])
        position += 46 + name_length + extra_length + comment_length
    return entries


def _member(
    url: str,
    entry: tuple[int, int, int, int, int],
) -> tuple[bytes, int]:
    offset, compressed_size, uncompressed_size, method, expected_crc = entry
    header = _range(url, offset, offset + 29)
    local = struct.unpack("<4s5H3L2H", header)
    if local[0] != b"PK\x03\x04":
        raise RuntimeError("malformed ZIP local header")
    data_offset = offset + 30 + local[9] + local[10]
    compressed = _range(url, data_offset, data_offset + compressed_size - 1)
    if method == 0:
        payload = compressed
    elif method == 8:
        payload = zlib.decompress(compressed, -15)
    else:
        raise RuntimeError(f"unsupported ZIP compression method {method}")
    if len(payload) != uncompressed_size:
        raise RuntimeError("ZIP member size does not match its directory record")
    crc = binascii.crc32(payload) & 0xFFFFFFFF
    if crc != expected_crc:
        raise RuntimeError("ZIP member failed its CRC-32 check")
    return payload, crc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, help="directory for selected TOSCA members")
    parser.add_argument("--url", default=URL)
    parser.add_argument(
        "--pair",
        action="append",
        type=_pair,
        metavar="SOURCE:TARGET",
        help="complete-shape pair to fetch; repeat for more pairs",
    )
    args = parser.parse_args()
    pairs = DEFAULT_PAIRS if args.pair is None else tuple(args.pair)
    members = _members(list(pairs))

    size = _archive_size(args.url)
    entries = _directory(args.url, size)
    missing = sorted(set(members) - entries.keys())
    if missing:
        raise RuntimeError(f"dataset archive is missing: {', '.join(missing)}")
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for name in members:
        payload, crc = _member(args.url, entries[name])
        destination = args.output / Path(name).name
        destination.write_bytes(payload)
        records.append(
            {
                "member": name,
                "file": destination.name,
                "bytes": len(payload),
                "crc32": f"{crc:08x}",
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    provenance = {
        "source_url": args.url,
        "archive_bytes": size,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "requested_pairs": [f"{source}:{target}" for source, target in pairs],
        "members": records,
    }
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
