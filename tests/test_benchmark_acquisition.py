from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tarfile
import zipfile

import pytest

from benchmarks.fetch_benchmarks import CATALOG_PATH, _inside, extract, mirror_urls


def test_catalog_has_large_multiclass_data_and_exact_digests() -> None:
    catalog = json.loads(CATALOG_PATH.read_text())
    broad = catalog["packages"]["surface-correspondence"]
    assert broad["bytes"] > 100_000_000
    assert broad["contents"]["SCAPE human poses"] == 71
    assert broad["contents"]["TOSCA people and animals"] == 80
    assert len(bytes.fromhex(broad["sha256"])) == hashlib.sha256().digest_size
    assert catalog["packages"]["stanford-dragon"]["ground_truth"].startswith("none")


def test_mirror_order_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REYA_BENCHMARK_MIRRORS", "https://first.example/data,https://second.example")
    assert mirror_urls("archive.zip", ["https://third.example/root"]) == [
        "https://first.example/data/archive.zip",
        "https://second.example/archive.zip",
        "https://third.example/root/archive.zip",
    ]


def test_safe_extraction_rejects_parent_escape(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="escapes"):
        _inside(tmp_path, "../outside")


def test_zip_and_tar_extraction(tmp_path: Path) -> None:
    zip_path = tmp_path / "sample.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("root/value.txt", "zip")
    assert extract(zip_path, {"format": "zip"}, tmp_path / "zip") == 1
    assert (tmp_path / "zip" / "root" / "value.txt").read_text() == "zip"

    source = tmp_path / "value.txt"
    source.write_text("tar")
    tar_path = tmp_path / "sample.tar.gz"
    with tarfile.open(tar_path, "w:gz") as archive:
        archive.add(source, arcname="root/value.txt")
    assert extract(tar_path, {"format": "tar.gz"}, tmp_path / "tar") == 1
    assert (tmp_path / "tar" / "root" / "value.txt").read_text() == "tar"
