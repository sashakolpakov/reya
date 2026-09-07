from pathlib import Path
import json
import sys

import numpy as np
import pytest

from benchmarks.benchmark_native_rivin_registration import (
    EVALUATION_SAMPLES_FORMAT,
    UniformizationError,
    native_triangle_charge,
    read_evaluation_samples,
    resolve_coarse_fine_conflict,
    run_uniformizer,
    uniformization_cache_key,
)


def _evaluation_payload() -> dict:
    triangle = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    return {
        "format": EVALUATION_SAMPLES_FORMAT,
        "factorized_map_format_version": 8,
        "carrier_hash_algorithm": "fnv1a64",
        "carrier_payload_hash": "0123456789abcdef",
        "vertex_count": 3,
        "face_count": 1,
        "common_refinement_cells": 1,
        "triangle_rule": "triangle-3",
        "triangle_barycentric": [
            [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
            [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
            [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
        ],
        "input_face_charge_mass": [0.5],
        "vertex_points": triangle,
        "triangle_points": [triangle],
    }


def _certified_receipt() -> dict:
    return {
        "optimizer_converged": True,
        "factorized_map_available": True,
        "intrinsic_map_injective": True,
        "spherical_coordinates_usable": True,
        "common_refinement_available": True,
        "common_refinement_target_carrier_certified": True,
        "universal_projective_carrier_certified": True,
        "universal_carrier_blob_certified": True,
        "wide_common_refinement_roundtrip_certified": True,
        "continuous_charge_certified": True,
        "experimental_fast_uncertified": False,
        "failure_stage": "",
        "universal_carrier_blob_hash": "0123456789abcdef",
        "common_refinement_triangles": 1,
    }


def test_native_evaluation_samples_are_hash_bound_and_mass_checked(tmp_path: Path):
    path = tmp_path / "samples.json"
    path.write_text(json.dumps(_evaluation_payload()))
    sphere = np.eye(3)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    certificate = _certified_receipt()

    samples = read_evaluation_samples(path, certificate, sphere, faces)
    points, weights = native_triangle_charge(samples, 1, np.array([0.5]))

    assert points.shape == (3, 3)
    assert np.array_equal(weights, np.full(3, 1.0 / 6.0))
    assert samples["receipt"]["maximum_unit_error"] == 0.0


def test_native_evaluation_samples_reject_a_different_carrier(tmp_path: Path):
    path = tmp_path / "samples.json"
    path.write_text(json.dumps(_evaluation_payload()))

    with pytest.raises(ValueError, match="do not match the certified carrier"):
        read_evaluation_samples(
            path,
            {
                **_certified_receipt(),
                "universal_carrier_blob_hash": "ffffffffffffffff",
            },
            np.eye(3),
            np.array([[0, 1, 2]], dtype=np.int64),
        )


def test_native_evaluation_samples_reject_an_incomplete_certificate(tmp_path: Path):
    path = tmp_path / "samples.json"
    path.write_text(json.dumps(_evaluation_payload()))
    certificate = _certified_receipt()
    certificate["continuous_charge_certified"] = False

    with pytest.raises(ValueError, match="complete certified receipt"):
        read_evaluation_samples(
            path,
            certificate,
            np.eye(3),
            np.array([[0, 1, 2]], dtype=np.int64),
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
