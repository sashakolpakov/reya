import argparse
import json
from pathlib import Path

import pytest

from benchmarks import benchmark_native_rivin_registration as native
from benchmarks.benchmark_native_rivin_shrec import (
    make_failure_cached_uniformizer,
    official_pairs,
    parse_numeric_pair,
    select_official_pairs,
)


def test_official_pairs_parse_class_and_instance(tmp_path: Path):
    query = tmp_path / "query"
    query.write_text("SHREC\n1\n2\nSHREC\n1\n19\nSHREC\n20\n1\nSHREC\n20\n13\n")
    assert official_pairs(query) == (("2", "19"), ("381", "393"))


def test_official_pairs_reject_cross_class(tmp_path: Path):
    query = tmp_path / "query"
    query.write_text("SHREC\n1\n2\nSHREC\n2\n2\n")
    with pytest.raises(ValueError, match="different classes"):
        official_pairs(query)


def test_numeric_pair_parser_rejects_cross_class():
    assert parse_numeric_pair("381:393") == ("381", "393")
    with pytest.raises(argparse.ArgumentTypeError, match="share a class"):
        parse_numeric_pair("1:21")


def test_pair_selection_is_an_ordered_official_subset():
    official = (("5", "6"), ("2", "19"), ("5", "7"))

    assert select_official_pairs(official, None) == official
    assert select_official_pairs(official, [("5", "7"), ("5", "6")]) == (
        ("5", "7"),
        ("5", "6"),
    )
    with pytest.raises(ValueError, match="absent from the pinned official query"):
        select_official_pairs(official, [("5", "8")])
    with pytest.raises(ValueError, match="duplicate directed pair"):
        select_official_pairs(official, [("5", "6"), ("5", "6")])


def test_failure_cache_forwards_fast_options_and_keys_them(tmp_path: Path):
    executable = tmp_path / "uniformizer"
    executable.write_bytes(b"executable")
    mesh = tmp_path / "5.off"
    mesh.write_text("OFF\n0 0 0\n")
    calls = []

    def failing(
        executable_path,
        mesh_path,
        scratch,
        label,
        timeout_seconds,
        fast_uncertified,
        uniformizer_tolerance,
    ):
        calls.append((fast_uncertified, uniformizer_tolerance))
        raise native.UniformizationError(
            "rejected",
            {"failure_stage": "test", "message": "rejected"},
        )

    cached = make_failure_cached_uniformizer(failing)
    with pytest.raises(native.UniformizationError, match="rejected"):
        cached(executable, mesh, tmp_path, "5", 10.0, True, 1e-6)
    with pytest.raises(native.UniformizationError, match="cached native uniformization"):
        cached(executable, mesh, tmp_path, "5", 10.0, True, 1e-6)
    with pytest.raises(native.UniformizationError, match="rejected"):
        cached(executable, mesh, tmp_path, "5", 10.0, True, 1e-5)

    assert calls == [(True, 1e-6), (True, 1e-5)]
    receipts = sorted(tmp_path.glob("5-*-failure.json"))
    assert len(receipts) == 2
    assert all(json.loads(path.read_text())["failure_stage"] == "test" for path in receipts)


def test_adapter_provenance_does_not_replace_base_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    adapter = tmp_path / "adapter.py"
    adapter.write_text("# pinned protocol\n")
    monkeypatch.setattr(native, "PROTOCOL_ADAPTER_PATH", adapter)

    hashes = native.runner_source_hashes()

    assert hashes["registration_runner"] == native.sha256(native.RUNNER_PATH)
    assert hashes["protocol_adapter"] == native.sha256(adapter)
    assert hashes["registration_runner"] != hashes["protocol_adapter"]
    assert {"alignment", "parameterization", "validation", "metrics_and_pair_loader"} <= set(
        hashes
    )
