from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from benchmarks.prepare_becos_f2f import _availability, _shape_path
from benchmarks import prepare_becos_reference_geodesics as geodesic_preparation
from benchmarks.prepare_becos_tosca_f2f_slice import (
    FAST_SIMPLIFICATION_ORIGINAL_HEADER_SHA256,
    FAST_SIMPLIFICATION_PATCH,
    FAST_SIMPLIFICATION_PATCH_SHA256,
    FAST_SIMPLIFICATION_SOURCE_SHA256,
    _sha256,
)


def _shape(dataset: str, name: str, path: str) -> dict[str, str]:
    return {"org_dataset": dataset, "name": name, "file_path": path}


def test_deterministic_remesher_patch_is_hash_pinned_and_initialization_only() -> None:
    assert _sha256(FAST_SIMPLIFICATION_PATCH) == FAST_SIMPLIFICATION_PATCH_SHA256
    assert (
        FAST_SIMPLIFICATION_SOURCE_SHA256["fast_simplification/Simplify.h"]
        != FAST_SIMPLIFICATION_ORIGINAL_HEADER_SHA256
    )
    patch = FAST_SIMPLIFICATION_PATCH.read_text()
    assert "struct Triangle" in patch
    assert "struct Vertex" in patch
    assert "struct Ref" in patch
    assert "simplify_mesh(" not in patch


def test_available_pair_audit_preserves_official_ids_and_reports_exact_paths(
    tmp_path: Path,
) -> None:
    present = tmp_path / "tosca" / "victoria0.ply"
    present.parent.mkdir()
    present.write_bytes(b"mesh")
    pairs = [
        (
            _shape("tosca", "victoria0", "data/tosca/victoria0.ply"),
            _shape("faust", "tr_reg_090", "data/faust/tr_reg_090.ply"),
        ),
        (
            _shape("tosca", "victoria0", "data/tosca/victoria0.ply"),
            _shape("tosca", "victoria0", "data/tosca/victoria0.ply"),
        ),
    ]

    available, missing = _availability(pairs, tmp_path, [1, 0])

    assert available == [1]
    assert missing == [
        {
            "pair_id": 0,
            "pair": "tosca:victoria0 -> faust:tr_reg_090",
            "missing": [str(tmp_path / "faust" / "tr_reg_090.ply")],
        }
    ]
    assert _shape_path(tmp_path, pairs[0][0]) == present


def test_reference_consumer_verification_is_hash_pinned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"pinned consumer"
    expected = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(
        geodesic_preparation, "REFERENCE_FILES", {"consumer.py": expected}
    )
    (tmp_path / "consumer.py").write_bytes(payload)

    assert geodesic_preparation.verify_reference_consumer(tmp_path) == {
        "consumer.py": expected
    }

    (tmp_path / "consumer.py").write_bytes(b"changed")
    with pytest.raises(ValueError, match="expected"):
        geodesic_preparation.verify_reference_consumer(tmp_path)


def test_reference_target_discovery_requires_exactly_one_target(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        geodesic_preparation._one_target(tmp_path)
    target = tmp_path / "1_target.off"
    target.write_text("OFF\n")
    assert geodesic_preparation._one_target(tmp_path) == target
    (tmp_path / "1_other.off").write_text("OFF\n")
    with pytest.raises(ValueError, match="found 2"):
        geodesic_preparation._one_target(tmp_path)
