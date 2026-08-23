#!/usr/bin/env python3
"""Fetch large benchmark packages with hashes, mirrors, and safe extraction."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen
import zipfile


ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "benchmarks" / "data_catalog.json"
BUFFER_SIZE = 1024 * 1024


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(BUFFER_SIZE):
            result.update(block)
    return result.hexdigest()


def validate(path: Path, specification: dict) -> None:
    if path.stat().st_size != specification["bytes"]:
        raise ValueError(
            f"{path.name} has {path.stat().st_size} bytes; expected {specification['bytes']}"
        )
    observed = sha256(path)
    if observed != specification["sha256"]:
        raise ValueError(
            f"{path.name} has Secure Hash Algorithm 256 digest {observed}; "
            f"expected {specification['sha256']}"
        )


def mirror_urls(archive: str, command_line: list[str]) -> list[str]:
    environment = os.environ.get("REYA_BENCHMARK_MIRRORS", "")
    bases = [value.strip() for value in environment.split(",") if value.strip()]
    bases.extend(command_line)
    return [urljoin(base.rstrip("/") + "/", archive) for base in bases]


def _download(url: str, destination: Path) -> None:
    partial = destination.with_suffix(destination.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "REYA-reproducibility-artifact/0.1"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = Request(url, headers=headers)
    with urlopen(request, timeout=120) as response:
        append = offset > 0 and response.status == 206
        mode = "ab" if append else "wb"
        with partial.open(mode) as stream:
            shutil.copyfileobj(response, stream, length=BUFFER_SIZE)
    partial.replace(destination)


def acquire(
    name: str,
    specification: dict,
    output: Path,
    mirrors: list[str],
    local_archive: Path | None,
) -> tuple[Path, str, list[dict]]:
    downloads = output / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    destination = downloads / specification["archive"]
    attempts: list[dict] = []
    if destination.exists():
        try:
            validate(destination, specification)
            return destination, "verified existing archive", attempts
        except ValueError as error:
            rejected = destination.with_suffix(destination.suffix + ".rejected")
            destination.replace(rejected)
            attempts.append({"source": str(destination), "error": str(error)})

    if local_archive is not None:
        try:
            validate(local_archive, specification)
            shutil.copy2(local_archive, destination)
            return destination, str(local_archive), attempts
        except (OSError, ValueError) as error:
            attempts.append({"source": str(local_archive), "error": str(error)})

    urls = [*mirror_urls(specification["archive"], mirrors), *specification["primary_urls"]]
    for url in dict.fromkeys(urls):
        try:
            _download(url, destination)
            validate(destination, specification)
            return destination, url, attempts
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
            attempts.append({"source": url, "error": str(error)})
            if destination.exists():
                rejected = destination.with_suffix(destination.suffix + ".rejected")
                destination.replace(rejected)
    detail = "\n".join(f"  {item['source']}: {item['error']}" for item in attempts)
    raise RuntimeError(f"all sources failed for {name}:\n{detail}")


def _inside(root: Path, member: str) -> None:
    candidate = (root / member).resolve()
    if root.resolve() not in candidate.parents and candidate != root.resolve():
        raise RuntimeError(f"archive member escapes extraction root: {member}")


def extract(archive: Path, specification: dict, destination: Path) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    if specification["format"] == "zip":
        with zipfile.ZipFile(archive) as source:
            members = source.infolist()
            for member in members:
                _inside(destination, member.filename)
            source.extractall(destination)
            return len(members)
    if specification["format"] == "tar.gz":
        with tarfile.open(archive, "r:gz") as source:
            members = source.getmembers()
            for member in members:
                _inside(destination, member.name)
            source.extractall(destination, filter="data")
            return len(members)
    raise ValueError(f"unsupported archive format {specification['format']}")


def local_archives(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError("local archives must have the form PACKAGE=PATH")
        name, path = value.split("=", 1)
        result[name] = Path(path)
    return result


def main() -> None:
    catalog = json.loads(CATALOG_PATH.read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "packages",
        nargs="*",
        choices=sorted(catalog["packages"]),
        help="packages to fetch; omit to fetch every package",
    )
    parser.add_argument(
        "--mirror",
        action="append",
        default=[],
        help="mirror base address; may be repeated and is tried before the primary source",
    )
    parser.add_argument(
        "--local-archive",
        action="append",
        default=[],
        metavar="PACKAGE=PATH",
        help="verified local fallback; may be repeated",
    )
    parser.add_argument("--no-extract", action="store_true")
    arguments = parser.parse_args()
    selected = arguments.packages or list(catalog["packages"])
    local = local_archives(arguments.local_archive)
    records = []
    for name in selected:
        specification = catalog["packages"][name]
        archive, source, attempts = acquire(
            name,
            specification,
            arguments.output,
            arguments.mirror,
            local.get(name),
        )
        member_count = None
        if not arguments.no_extract:
            member_count = extract(
                archive,
                specification,
                arguments.output / "extracted" / name,
            )
        records.append(
            {
                "package": name,
                "archive": str(archive),
                "source_used": source,
                "failed_sources": attempts,
                "bytes": archive.stat().st_size,
                "sha256": sha256(archive),
                "extracted_members": member_count,
                "source_page": specification["source_page"],
                "ground_truth": specification["ground_truth"],
                "redistribution": specification["redistribution"],
            }
        )
    provenance = {
        "catalog": str(CATALOG_PATH.relative_to(ROOT)),
        "catalog_sha256": sha256(CATALOG_PATH),
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "records": records,
    }
    arguments.output.mkdir(parents=True, exist_ok=True)
    provenance_path = arguments.output / "acquisition.json"
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()

