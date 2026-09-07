from pathlib import Path
import sys

import numpy as np
import pytest

from benchmarks.benchmark_native_rivin_registration import (
    UniformizationError,
    resolve_coarse_fine_conflict,
    run_uniformizer,
    uniformization_cache_key,
)


def test_credible_edge_map_resolves_a_charge_sampling_conflict():
    selected, margin, mode = resolve_coarse_fine_conflict(
        np.array([0.63, 0.80, 0.75, 0.60]),
        fine_candidate=0,
        coarse_candidate=3,
        margin_tolerance=0.005,
        reliability_ceiling=np.log(2.0),
    )

    assert selected == 3
    assert margin == pytest.approx(0.03)
    assert mode.startswith("intrinsic edge-distortion")


def test_unreliable_vertex_edge_map_cannot_overrule_fine_charge_integral():
    selected, margin, mode = resolve_coarse_fine_conflict(
        np.array([1.35, 1.17, 1.19, 1.37]),
        fine_candidate=3,
        coarse_candidate=0,
        margin_tolerance=0.005,
        reliability_ceiling=np.log(2.0),
    )

    assert selected == 3
    assert margin is None
    assert "reliability ceiling" in mode


def test_stable_coarse_integral_wins_when_credible_edges_are_indistinguishable():
    selected, margin, mode = resolve_coarse_fine_conflict(
        np.array([0.79, 0.663, 0.660, 0.77]),
        fine_candidate=2,
        coarse_candidate=1,
        margin_tolerance=0.005,
        reliability_ceiling=np.log(2.0),
    )

    assert selected == 1
    assert margin is None
    assert mode.startswith("coarse charge coverage")


def test_uniformization_cache_key_includes_fast_tolerance(tmp_path: Path):
    executable = tmp_path / "uniformizer"
    executable.write_bytes(b"executable")
    mesh = tmp_path / "mesh.off"
    mesh.write_text("OFF\n0 0 0\n")

    certified = uniformization_cache_key(executable, mesh, False, None)
    fast_1e6 = uniformization_cache_key(executable, mesh, True, 1e-6)
    fast_1e5 = uniformization_cache_key(executable, mesh, True, 1e-5)

    assert len({certified, fast_1e6, fast_1e5}) == 3


def test_missing_native_certificate_is_a_structured_failure(tmp_path: Path):
    mesh = tmp_path / "invalid.py"
    mesh.write_text("raise SystemExit(7)\n")

    with pytest.raises(UniformizationError) as caught:
        run_uniformizer(
            Path(sys.executable),
            mesh,
            tmp_path,
            "invalid",
            10.0,
            False,
            None,
        )

    assert caught.value.receipt["failure_stage"] == "native certificate output"
    assert caught.value.receipt["process_return_code"] == 7
