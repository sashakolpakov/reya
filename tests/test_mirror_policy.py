import hashlib
import json
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from prepare_hf_mirror import prepare_bundle  # noqa: E402


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_bundle_copies_only_explicitly_mirrorable_archives(tmp_path: Path) -> None:
    allowed_data = b"allowed archive"
    restricted_data = b"restricted archive"
    allowed = tmp_path / "allowed.bin"
    restricted = tmp_path / "restricted.bin"
    allowed.write_bytes(allowed_data)
    restricted.write_bytes(restricted_data)
    catalog = {
        "packages": {
            "allowed": {
                "archive": "allowed.bin",
                "bytes": len(allowed_data),
                "sha256": _digest(allowed_data),
                "source_page": "https://example.test/allowed",
                "primary_urls": ["https://example.test/allowed.bin"],
                "ground_truth": "known",
                "redistribution": "permitted",
                "mirror_policy": "archive-with-terms",
            },
            "restricted": {
                "archive": "restricted.bin",
                "bytes": len(restricted_data),
                "sha256": _digest(restricted_data),
                "source_page": "https://example.test/restricted",
                "primary_urls": ["https://example.test/restricted.bin"],
                "ground_truth": "known",
                "redistribution": "prohibited",
                "mirror_policy": "pointer-only",
            },
        }
    }
    acquisition = {
        "records": [
            {"package": "allowed", "archive": str(allowed)},
            {"package": "restricted", "archive": str(restricted)},
        ]
    }
    destination = tmp_path / "bundle"
    observed = prepare_bundle(catalog, acquisition, destination)
    assert (destination / "archives" / "allowed.bin").read_bytes() == allowed_data
    assert not (destination / "archives" / "restricted.bin").exists()
    states = {item["package"]: item["included"] for item in observed["packages"]}
    assert states == {"allowed": True, "restricted": False}
    assert json.loads((destination / "data_manifest.json").read_text())["schema_version"] == 1
