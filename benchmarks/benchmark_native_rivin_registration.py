#!/usr/bin/env python3
"""End-to-end registered-surface benchmark using the native Rivin uniformizer.

Alignment is driven by positive three-point quadrature over triangle interiors.
In certified mode, both those samples and all vertex queries are evaluated by
the native common-refinement map; straight endpoint chords never substitute
for the factorized surface map.  The explicit fast experiment has no such map
and remains uncertified.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.spatial import cKDTree

RUNNER_PATH = Path(__file__).resolve()
ROOT = RUNNER_PATH.parents[1]
PROTOCOL_ADAPTER_PATH: Path | None = None
EVALUATION_SAMPLES_FORMAT = "REYA native common-refinement samples version 1"

sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_tosca_wolf import (
    add_edge_geodesic_metrics,
    evaluate_points,
    load_pair,
    parse_pair,
)
from reya import register_weighted_sphere
from reya._validation import triangle_areas
from reya.parameterization import _continuous_area_charge, _signed_spherical_areas


class UniformizationError(RuntimeError):
    """A native failure together with its machine-readable receipt."""

    def __init__(self, message: str, receipt: dict):
        super().__init__(message)
        self.receipt = receipt


def resolve_coarse_fine_conflict(
    edge_scores: np.ndarray,
    fine_candidate: int,
    coarse_candidate: int,
    *,
    margin_tolerance: float,
    reliability_ceiling: float,
) -> tuple[int, float | None, str]:
    """Resolve a quadrature conflict only with a credible vertex-edge map.

    Edge distortion is downstream of vertex lookup, so it may adjudicate two
    continuous-charge estimates only while at least one estimate preserves a
    typical source edge within the declared multiplicative ceiling.
    """
    fine_edge = float(edge_scores[fine_candidate])
    coarse_edge = float(edge_scores[coarse_candidate])
    edge_margin = abs(fine_edge - coarse_edge)
    reliable = min(fine_edge, coarse_edge) <= reliability_ceiling
    if np.isfinite(edge_margin) and reliable and edge_margin >= margin_tolerance:
        selected = fine_candidate if fine_edge < coarse_edge else coarse_candidate
        return (
            selected,
            edge_margin,
            "intrinsic edge-distortion resolution of a coarse-fine charge conflict",
        )
    if reliable:
        return (
            coarse_candidate,
            None,
            "coarse charge coverage retained after an edge-ambiguous resolution conflict",
        )
    return (
        fine_candidate,
        None,
        "fine continuous-charge coverage retained because the vertex-edge "
        "diagnostic exceeded its reliability ceiling",
    )


def density_coordinates(
    original_vertices: np.ndarray,
    faces: np.ndarray,
    sphere_vertices: np.ndarray,
    final_log_scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return centered face and vertex log area-density coordinates."""
    original_face_area = triangle_areas(original_vertices, faces)
    spherical_face_area = _signed_spherical_areas(sphere_vertices, faces)
    if np.median(spherical_face_area) < 0.0:
        spherical_face_area = -spherical_face_area
    if np.any(spherical_face_area <= 0.0):
        # Straight endpoint chords are not the factorized projective map after
        # intrinsic flips.  In that case use the certified conformal scale
        # coordinate itself; do not manufacture positive chord areas.
        vertex_log_density = -2.0 * np.asarray(final_log_scale[: len(original_vertices)])
        finite = np.isfinite(vertex_log_density)
        if not np.any(finite):
            raise RuntimeError("factorized map contains no finite conformal scales")
        vertex_log_density[~finite] = np.median(vertex_log_density[finite])
        original_vertex_area = np.zeros(len(original_vertices))
        np.add.at(
            original_vertex_area,
            faces.ravel(),
            np.repeat(original_face_area / 3.0, 3),
        )
        vertex_log_density -= np.average(
            vertex_log_density, weights=original_vertex_area
        )
        return np.mean(vertex_log_density[faces], axis=1), vertex_log_density
    face_log_density = np.log(original_face_area) - np.log(spherical_face_area)
    face_log_density -= np.average(face_log_density, weights=original_face_area)
    original_vertex_area = np.zeros(len(original_vertices))
    spherical_vertex_area = np.zeros(len(sphere_vertices))
    np.add.at(original_vertex_area, faces.ravel(), np.repeat(original_face_area / 3.0, 3))
    np.add.at(
        spherical_vertex_area,
        faces.ravel(),
        np.repeat(spherical_face_area / 3.0, 3),
    )
    vertex_log_density = np.log(original_vertex_area) - np.log(spherical_vertex_area)
    vertex_log_density -= np.average(vertex_log_density, weights=original_vertex_area)
    return face_log_density, vertex_log_density


def scale_density_coordinates(
    original_vertices: np.ndarray,
    faces: np.ndarray,
    final_log_scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return density coordinates without constructing endpoint-chord faces."""

    vertex_log_density = -2.0 * np.asarray(
        final_log_scale[: len(original_vertices)], dtype=float
    ).copy()
    finite = np.isfinite(vertex_log_density)
    if not np.any(finite):
        raise RuntimeError("factorized map contains no finite conformal scales")
    vertex_log_density[~finite] = np.median(vertex_log_density[finite])
    original_face_area = triangle_areas(original_vertices, faces)
    original_vertex_area = np.zeros(len(original_vertices))
    np.add.at(
        original_vertex_area,
        faces.ravel(),
        np.repeat(original_face_area / 3.0, 3),
    )
    vertex_log_density -= np.average(
        vertex_log_density, weights=original_vertex_area
    )
    return np.mean(vertex_log_density[faces], axis=1), vertex_log_density


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def runner_source_hashes() -> dict[str, str]:
    """Hash every local source that can change a checkpointed result."""
    paths = {
        "registration_runner": RUNNER_PATH,
        "alignment": ROOT / "reya" / "inertia.py",
        "parameterization": ROOT / "reya" / "parameterization.py",
        "validation": ROOT / "reya" / "_validation.py",
        "metrics_and_pair_loader": ROOT / "benchmarks" / "benchmark_tosca_wolf.py",
    }
    if PROTOCOL_ADAPTER_PATH is not None:
        paths["protocol_adapter"] = PROTOCOL_ADAPTER_PATH
    return {name: sha256(path) for name, path in paths.items()}


def read_off(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open() as stream:
        if stream.readline().strip() != "OFF":
            raise ValueError(f"{path} is not an ASCII OFF mesh")
        vertex_count, face_count, _ = map(int, stream.readline().split())
        vertices = np.loadtxt(stream, max_rows=vertex_count)
        rows = np.loadtxt(stream, dtype=np.int64, max_rows=face_count)
    if rows.ndim != 2 or rows.shape[1] != 4 or np.any(rows[:, 0] != 3):
        raise ValueError(f"{path} does not contain only triangles")
    return vertices, rows[:, 1:]


def read_evaluation_samples(
    path: Path,
    certificate: dict,
    sphere_vertices: np.ndarray,
    sphere_faces: np.ndarray,
) -> dict:
    """Load and fail-closed validate native common-refinement samples."""

    payload = json.loads(path.read_text())
    required_certificate_flags = (
        "optimizer_converged",
        "factorized_map_available",
        "intrinsic_map_injective",
        "spherical_coordinates_usable",
        "common_refinement_available",
        "common_refinement_target_carrier_certified",
        "universal_projective_carrier_certified",
        "universal_carrier_blob_certified",
        "wide_common_refinement_roundtrip_certified",
        "continuous_charge_certified",
    )
    missing_flags = [
        name for name in required_certificate_flags if certificate.get(name) is not True
    ]
    if (
        missing_flags
        or certificate.get("experimental_fast_uncertified") is True
        or certificate.get("failure_stage") not in {None, ""}
    ):
        detail = ", ".join(missing_flags) if missing_flags else "mode or failure stage"
        raise ValueError(
            f"native evaluation samples lack a complete certified receipt: {detail}"
        )
    if not isinstance(payload, dict) or payload.get("format") != EVALUATION_SAMPLES_FORMAT:
        raise ValueError("unknown native evaluation-sample format")
    if payload.get("factorized_map_format_version") != 8:
        raise ValueError("native evaluation samples are not bound to map version 8")
    if payload.get("carrier_hash_algorithm") != "fnv1a64":
        raise ValueError("native evaluation samples use an unknown carrier hash")
    if payload.get("carrier_payload_hash") != certificate.get(
        "universal_carrier_blob_hash"
    ):
        raise ValueError("native evaluation samples do not match the certified carrier")
    if payload.get("common_refinement_cells") != certificate.get(
        "common_refinement_triangles"
    ):
        raise ValueError("native evaluation samples have the wrong refinement size")
    if payload.get("vertex_count") != len(sphere_vertices):
        raise ValueError("native evaluation samples have the wrong vertex count")
    if payload.get("face_count") != len(sphere_faces):
        raise ValueError("native evaluation samples have the wrong face count")
    if payload.get("triangle_rule") != "triangle-3":
        raise ValueError("native evaluation samples use the wrong quadrature rule")

    expected_barycentric = np.array(
        [
            [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
            [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
            [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
        ]
    )
    barycentric = np.asarray(payload.get("triangle_barycentric"), dtype=float)
    vertex_points = np.asarray(payload.get("vertex_points"), dtype=float)
    triangle_points = np.asarray(payload.get("triangle_points"), dtype=float)
    face_charge_mass = np.asarray(payload.get("input_face_charge_mass"), dtype=float)
    if barycentric.shape != (3, 3) or not np.array_equal(
        barycentric, expected_barycentric
    ):
        raise ValueError("native evaluation samples changed triangle-3 barycentrics")
    if vertex_points.shape != sphere_vertices.shape:
        raise ValueError("native evaluation samples have malformed vertex points")
    if triangle_points.shape != (len(sphere_faces), 3, 3):
        raise ValueError("native evaluation samples have malformed triangle points")
    if face_charge_mass.shape != (len(sphere_faces),):
        raise ValueError("native evaluation samples have malformed charge masses")
    if not (
        np.all(np.isfinite(vertex_points))
        and np.all(np.isfinite(triangle_points))
        and np.all(np.isfinite(face_charge_mass))
        and np.all(face_charge_mass >= 0.0)
    ):
        raise ValueError("native evaluation samples contain non-finite or negative data")
    maximum_unit_error = float(
        max(
            np.max(np.abs(np.linalg.norm(vertex_points, axis=1) - 1.0)),
            np.max(
                np.abs(
                    np.linalg.norm(triangle_points.reshape(-1, 3), axis=1) - 1.0
                )
            ),
        )
    )
    maximum_vertex_disagreement = float(
        np.max(np.linalg.norm(vertex_points - sphere_vertices, axis=1))
    )
    if maximum_unit_error > 1e-10:
        raise ValueError("native evaluation samples left the unit sphere")
    if maximum_vertex_disagreement > 1e-9:
        raise ValueError("native vertex evaluation disagrees with the sphere output")
    return {
        "vertex_points": vertex_points,
        "triangle_points": triangle_points,
        "input_face_charge_mass": face_charge_mass,
        "receipt": {
            "format": payload["format"],
            "factorized_map_format_version": payload["factorized_map_format_version"],
            "carrier_hash_algorithm": payload["carrier_hash_algorithm"],
            "carrier_payload_hash": payload["carrier_payload_hash"],
            "vertex_count": payload["vertex_count"],
            "face_count": payload["face_count"],
            "common_refinement_cells": payload["common_refinement_cells"],
            "triangle_rule": payload["triangle_rule"],
            "maximum_unit_error": maximum_unit_error,
            "maximum_vertex_disagreement": maximum_vertex_disagreement,
        },
    }


def native_triangle_charge(
    samples: dict,
    face_count: int,
    independently_measured_area: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract measured triangle-3 charge from a validated native sample set."""

    points = samples["triangle_points"][:face_count]
    masses = samples["input_face_charge_mass"][:face_count]
    if points.shape != (face_count, 3, 3) or masses.shape != (face_count,):
        raise RuntimeError("native evaluation samples do not cover the measured faces")
    absolute_tolerance = 128.0 * np.finfo(float).eps * max(
        1.0, float(np.max(independently_measured_area))
    )
    if not np.allclose(
        masses,
        independently_measured_area,
        rtol=1e-12,
        atol=absolute_tolerance,
    ):
        raise RuntimeError(
            "native face-charge masses disagree with independently measured areas"
        )
    return points.reshape(-1, 3), np.repeat(masses / 3.0, 3)


def reference_pairs(data: Path, families: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    """Pair the lowest-numbered pose in each requested family with every other pose."""
    grouped: dict[str, list[tuple[int, str]]] = {}
    for path in sorted(data.glob("*.off")):
        match = re.fullmatch(r"(.+?)(\d+)", path.stem)
        if match is None:
            continue
        family, index_text = match.groups()
        if families and family not in families:
            continue
        grouped.setdefault(family, []).append((int(index_text), path.stem))
    missing = sorted(set(families) - grouped.keys())
    if missing:
        raise ValueError(f"no numbered OFF poses for families: {', '.join(missing)}")
    pairs = []
    for family in sorted(grouped):
        poses = sorted(grouped[family])
        reference = poses[0][1]
        pairs.extend((reference, pose) for _, pose in poses[1:])
    if not pairs:
        raise ValueError("--reference-all found no family with at least two poses")
    return tuple(pairs)


def uniformization_cache_key(
    executable: Path,
    mesh: Path,
    fast_uncertified: bool,
    uniformizer_tolerance: float | None,
) -> str:
    """Bind a native map or failure receipt to every uniformizer input."""
    option_key = (
        f" --fast-uncertified --uniformizer-tolerance "
        f"{uniformizer_tolerance:.17g}"
        if fast_uncertified
        else ""
    )
    key_material = (
        sha256(executable)
        + sha256(mesh)
        + "--normalize-vertex-links --cap-boundaries --compress-handles"
        + option_key
    ).encode()
    return hashlib.sha256(key_material).hexdigest()[:16]


def run_uniformizer(
    executable: Path,
    mesh: Path,
    scratch: Path,
    label: str,
    timeout_seconds: float,
    fast_uncertified: bool,
    uniformizer_tolerance: float | None,
) -> tuple[np.ndarray, dict, np.ndarray, dict | None]:
    key = uniformization_cache_key(
        executable,
        mesh,
        fast_uncertified,
        uniformizer_tolerance,
    )
    sphere = scratch / f"{label}-{key}-sphere.off"
    certificate = scratch / f"{label}-{key}-certificate.json"
    scale_factors = scratch / f"{label}-{key}-scale-factors.json"
    scale_corrections = scratch / f"{label}-{key}-scale-corrections.json"
    evaluation_samples = scratch / f"{label}-{key}-evaluation-samples.json"
    cached_paths_exist = (
        sphere.is_file()
        and certificate.is_file()
        and scale_factors.is_file()
        and scale_corrections.is_file()
        and (fast_uncertified or evaluation_samples.is_file())
    )
    if cached_paths_exist:
        try:
            vertices, faces = read_off(sphere)
            record = json.loads(certificate.read_text())
            if fast_uncertified and (
                record.get("experimental_fast_uncertified") is not True
                or record.get("experimental_fast_output_usable") is not True
                or record.get("experimental_fast_development_calls") != 1
                or not np.isclose(
                    record.get("experimental_fast_uniformizer_tolerance", np.nan),
                    uniformizer_tolerance,
                    rtol=0.0,
                    atol=0.0,
                )
            ):
                raise ValueError("cache entry is not the requested fast experiment")
            scale_receipt = json.loads(scale_factors.read_text())
            correction_receipt = json.loads(scale_corrections.read_text())
            scales = np.array(
                [np.nan if value is None else value for value in scale_receipt],
                dtype=float,
            )
            corrections = np.array(
                [np.nan if value is None else value for value in correction_receipt],
                dtype=float,
            )
            if scales.shape != corrections.shape:
                raise ValueError("scale and correction receipts have different shapes")
            if scales.shape != (len(vertices),):
                raise ValueError("scale receipts have the wrong vertex count")
            finite = np.isfinite(scales)
            if np.any(finite & ~np.isfinite(corrections)):
                raise ValueError("a finite scale has a non-finite correction")
            scales[finite] += corrections[finite]
            samples = (
                None
                if fast_uncertified
                else read_evaluation_samples(
                    evaluation_samples, record, vertices, faces
                )
            )
            if samples is not None:
                record["evaluation_samples"] = samples["receipt"]
            record["cache_hit"] = True
            return vertices, record, scales, samples
        except (OSError, ValueError, json.JSONDecodeError):
            # A killed producer can leave all three pathnames present.  Such a
            # tuple is a cache miss, never a partially trusted result.
            pass
    with tempfile.TemporaryDirectory(prefix=f".{label}-", dir=scratch) as temporary:
        staging = Path(temporary)
        staged_sphere = staging / "sphere.off"
        staged_certificate = staging / "certificate.json"
        staged_scales = staging / "scale-factors.json"
        staged_corrections = staging / "scale-corrections.json"
        staged_samples = staging / "evaluation-samples.json"
        command = [
            str(executable),
            str(mesh),
            "--normalize-vertex-links",
            "--cap-boundaries",
            "--compress-handles",
            "--output",
            str(staged_sphere),
            "--certificate",
            str(staged_certificate),
            "--scale-factors",
            str(staged_scales),
            "--scale-factor-corrections",
            str(staged_corrections),
        ]
        if fast_uncertified:
            command.extend(
                [
                    "--fast-uncertified",
                    "--uniformizer-tolerance",
                    f"{uniformizer_tolerance:.17g}",
                ]
            )
        else:
            command.extend(["--evaluation-samples", str(staged_samples)])
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as error:
            receipt = {
                "failure_stage": "process timeout",
                "message": f"exceeded {timeout_seconds:g} seconds",
                "process_return_code": None,
            }
            raise UniformizationError(
                f"native uniformization timed out for {label} after "
                f"{timeout_seconds:g} seconds",
                receipt,
            ) from error
        except OSError as error:
            receipt = {
                "failure_stage": "process launch",
                "message": str(error),
                "process_return_code": None,
            }
            raise UniformizationError(
                f"could not launch native uniformization for {label}: {error}",
                receipt,
            ) from error
        elapsed = time.perf_counter() - started
        process_receipt = {
            "process_return_code": completed.returncode,
            "process_wall_seconds": elapsed,
            "stdout_tail": completed.stdout[-2000:],
            "stderr_tail": completed.stderr[-2000:],
        }
        try:
            record = json.loads(staged_certificate.read_text())
        except (OSError, json.JSONDecodeError) as error:
            receipt = {
                "failure_stage": "native certificate output",
                "message": (
                    "native uniformizer did not write a readable JSON certificate: "
                    f"{error}"
                ),
                **process_receipt,
            }
            raise UniformizationError(
                f"native uniformization returned no usable certificate for {label}",
                receipt,
            ) from error
        if not isinstance(record, dict):
            receipt = {
                "failure_stage": "native certificate output",
                "message": "native uniformizer certificate is not a JSON object",
                **process_receipt,
            }
            raise UniformizationError(
                f"native uniformization returned an invalid certificate for {label}",
                receipt,
            )
        record["cache_hit"] = False
        record.update(process_receipt)
        if fast_uncertified and (
            record.get("experimental_fast_uncertified") is not True
            or record.get("experimental_fast_output_usable") is not True
            or record.get("experimental_fast_development_calls") != 1
            or not np.isclose(
                record.get("experimental_fast_uniformizer_tolerance", np.nan),
                uniformizer_tolerance,
                rtol=0.0,
                atol=0.0,
            )
        ):
            raise UniformizationError(
                f"native uniformization did not return the requested explicit "
                f"fast experiment for {label}",
                record,
            )
        if completed.returncode != 0:
            raise UniformizationError(
                f"native uniformization rejected {label} at "
                f"{record.get('failure_stage')}: {record.get('message')}",
                record,
            )
        try:
            vertices, faces = read_off(staged_sphere)
            scale_receipt = json.loads(staged_scales.read_text())
            correction_receipt = json.loads(staged_corrections.read_text())
            if not isinstance(scale_receipt, list):
                raise ValueError("scale-factor receipt is not a JSON array")
            if not isinstance(correction_receipt, list):
                raise ValueError("scale-correction receipt is not a JSON array")
            scales = np.array(
                [np.nan if value is None else value for value in scale_receipt],
                dtype=float,
            )
            corrections = np.array(
                [np.nan if value is None else value for value in correction_receipt],
                dtype=float,
            )
            if scales.shape != corrections.shape:
                raise ValueError("scale and correction receipts have different shapes")
            if scales.shape != (len(vertices),):
                raise ValueError("scale receipts have the wrong vertex count")
            finite = np.isfinite(scales)
            if np.any(finite & ~np.isfinite(corrections)):
                raise ValueError("a finite scale has a non-finite correction")
            scales[finite] += corrections[finite]
            samples = (
                None
                if fast_uncertified
                else read_evaluation_samples(
                    staged_samples, record, vertices, faces
                )
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            record["failure_stage"] = "native map output"
            record["message"] = f"native uniformizer wrote unusable map output: {error}"
            raise UniformizationError(
                f"native uniformization returned unusable map output for {label}",
                record,
            ) from error
        staged_sphere.replace(sphere)
        staged_certificate.replace(certificate)
        staged_scales.replace(scale_factors)
        staged_corrections.replace(scale_corrections)
        if samples is not None:
            staged_samples.replace(evaluation_samples)
            record["evaluation_samples"] = samples["receipt"]
        return vertices, record, scales, samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--pair", action="append", type=parse_pair)
    parser.add_argument(
        "--reference-all",
        action="store_true",
        help="pair the lowest-numbered pose in each family with every other OFF pose",
    )
    parser.add_argument("--family", action="append", default=[])
    parser.add_argument("--geodesic-samples", type=int, default=512)
    parser.add_argument(
        "--fast-uncertified",
        action="store_true",
        help="run the explicit optimizer-plus-development experiment",
    )
    parser.add_argument(
        "--uniformizer-tolerance",
        type=float,
        help="positive optimizer tolerance required by --fast-uncertified",
    )
    parser.add_argument("--skip-geodesic", action="store_true")
    parser.add_argument(
        "--score-mode",
        choices=("moments", "nearest", "hybrid", "adaptive", "coverage", "field", "kernel"),
        default="coverage",
        help="choose among the inertia-frame rotation candidates",
    )
    parser.add_argument(
        "--experimental-axis-permutation-candidates",
        action="store_true",
        help=(
            "score all 24 proper signed axis permutations instead of the "
            "default four sign-only candidates"
        ),
    )
    parser.add_argument("--feature-weight", type=float, default=0.25)
    parser.add_argument("--correspondence-feature-weight", type=float, default=0.25)
    parser.add_argument("--selector-feature-weight", type=float, default=1.0)
    parser.add_argument("--trim-fraction", type=float, default=1.0)
    parser.add_argument("--nearest-score-samples", type=int, default=16384)
    parser.add_argument("--coverage-coarse-samples", type=int, default=8192)
    parser.add_argument("--adaptive-margin-tolerance", type=float, default=0.1)
    parser.add_argument("--coverage-margin-tolerance", type=float, default=0.04)
    parser.add_argument("--moment-fallback-margin-tolerance", type=float, default=0.009)
    parser.add_argument("--kernel-score-samples", type=int, default=1024)
    parser.add_argument("--kernel-concentration", type=float, default=32.0)
    parser.add_argument("--edge-distortion-margin-tolerance", type=float, default=0.01)
    parser.add_argument(
        "--edge-distortion-reliability-ceiling",
        type=float,
        default=float(np.log(2.0)),
        help=(
            "permit an edge-distortion tie-break only when at least one candidate "
            "has median absolute log edge-length distortion no greater than this "
            "value; the default log(2) rejects maps whose median edge changes by "
            "more than a factor of two"
        ),
    )
    parser.add_argument("--uniformization-timeout-seconds", type=float, default=600.0)
    parser.add_argument(
        "--uniformization-workers",
        type=int,
        default=1,
        help="number of native uniformizations to run concurrently",
    )
    parser.add_argument(
        "--uniformization-cache",
        type=Path,
        help="persistent content-addressed cache for native sphere maps",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="append one content-keyed JSON record per completed pair and resume safely",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quiet", action="store_true", help="write JSON without echoing it")
    arguments = parser.parse_args()
    if arguments.uniformization_workers < 1:
        parser.error("--uniformization-workers must be positive")
    if arguments.fast_uncertified and (
        arguments.uniformizer_tolerance is None
        or not np.isfinite(arguments.uniformizer_tolerance)
        or arguments.uniformizer_tolerance <= 0.0
    ):
        parser.error(
            "--fast-uncertified requires a finite positive "
            "--uniformizer-tolerance"
        )
    if not arguments.fast_uncertified and arguments.uniformizer_tolerance is not None:
        parser.error("--uniformizer-tolerance requires --fast-uncertified")
    if arguments.edge_distortion_margin_tolerance < 0:
        parser.error("--edge-distortion-margin-tolerance must be non-negative")
    if arguments.edge_distortion_reliability_ceiling < 0:
        parser.error("--edge-distortion-reliability-ceiling must be non-negative")
    if arguments.correspondence_feature_weight < 0:
        parser.error("--correspondence-feature-weight must be non-negative")
    if arguments.selector_feature_weight < 0:
        parser.error("--selector-feature-weight must be non-negative")
    if arguments.reference_all and arguments.pair is not None:
        parser.error("--reference-all and --pair are mutually exclusive")
    if arguments.reference_all:
        pairs = reference_pairs(arguments.data, tuple(arguments.family))
    else:
        pairs = (("wolf0", "wolf2"),) if arguments.pair is None else tuple(arguments.pair)

    mesh_names = tuple(sorted({name for pair in pairs for name in pair}))
    source_hashes = runner_source_hashes()
    run_contract = {
        "dataset": str(arguments.data.resolve()),
        "mesh_sha256": {
            name: sha256(arguments.data / f"{name}.off") for name in mesh_names
        },
        "executable_sha256": sha256(arguments.executable),
        "runner_sha256": source_hashes["registration_runner"],
        "protocol_adapter_sha256": source_hashes.get("protocol_adapter"),
        "dependency_sha256": {
            name: digest
            for name, digest in source_hashes.items()
            if name not in {"registration_runner", "protocol_adapter"}
        },
        "alignment_sha256": source_hashes["alignment"],
        "score_mode": arguments.score_mode,
        "experimental_axis_permutation_candidates": (
            arguments.experimental_axis_permutation_candidates
        ),
        "feature_weight": arguments.feature_weight,
        "correspondence_feature_weight": arguments.correspondence_feature_weight,
        "selector_feature_weight": arguments.selector_feature_weight,
        "trim_fraction": arguments.trim_fraction,
        "nearest_score_samples": arguments.nearest_score_samples,
        "coverage_coarse_samples": arguments.coverage_coarse_samples,
        "adaptive_margin_tolerance": arguments.adaptive_margin_tolerance,
        "coverage_margin_tolerance": arguments.coverage_margin_tolerance,
        "moment_fallback_margin_tolerance": arguments.moment_fallback_margin_tolerance,
        "kernel_score_samples": arguments.kernel_score_samples,
        "kernel_concentration": arguments.kernel_concentration,
        "edge_distortion_margin_tolerance": arguments.edge_distortion_margin_tolerance,
        "edge_distortion_reliability_ceiling": (
            arguments.edge_distortion_reliability_ceiling
        ),
        "skip_geodesic": arguments.skip_geodesic,
        "geodesic_samples": arguments.geodesic_samples,
        "fast_uncertified": arguments.fast_uncertified,
        "uniformizer_tolerance": arguments.uniformizer_tolerance,
        "surface_evaluation": (
            "exported endpoint chords (uncertified fast experiment)"
            if arguments.fast_uncertified
            else EVALUATION_SAMPLES_FORMAT
        ),
    }
    run_key = hashlib.sha256(
        json.dumps(run_contract, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    restored_records: dict[str, dict] = {}
    if arguments.checkpoint is not None and arguments.checkpoint.exists():
        with arguments.checkpoint.open() as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as error:
                    raise RuntimeError(
                        f"invalid checkpoint line {line_number}: {error}"
                    ) from error
                if item.get("run_key") == run_key:
                    restored_records[item["record"]["pair"]] = item["record"]

    records = []

    def append_record(record: dict) -> None:
        records.append(record)
        if arguments.checkpoint is not None:
            arguments.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            with arguments.checkpoint.open("a") as stream:
                stream.write(json.dumps({"run_key": run_key, "record": record}) + "\n")
                stream.flush()

    uniformization_cache: dict[
        str, tuple[np.ndarray, dict, np.ndarray, dict | None]
    ] = {}
    uniformization_failures: dict[str, dict] = {}
    temporary = None
    if arguments.uniformization_cache is None:
        temporary = tempfile.TemporaryDirectory(prefix="reya-native-registration-")
        scratch = Path(temporary.name)
    else:
        scratch = arguments.uniformization_cache
        scratch.mkdir(parents=True, exist_ok=True)
    pending_pairs = tuple(
        pair for pair in pairs if f"{pair[0]}-{pair[1]}" not in restored_records
    )
    pending_mesh_names = tuple(
        sorted({name for pair in pending_pairs for name in pair})
    )
    with ThreadPoolExecutor(max_workers=arguments.uniformization_workers) as executor:
        futures = {
            executor.submit(
                run_uniformizer,
                arguments.executable,
                arguments.data / f"{name}.off",
                scratch,
                name,
                arguments.uniformization_timeout_seconds,
                arguments.fast_uncertified,
                arguments.uniformizer_tolerance,
            ): name
            for name in pending_mesh_names
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                uniformization_cache[name] = future.result()
                print(f"uniformized {name}", file=sys.stderr, flush=True)
            except UniformizationError as error:
                uniformization_failures[name] = error.receipt
                print(f"uniformization failed for {name}: {error}", file=sys.stderr, flush=True)
    for source_name, target_name in pairs:
        pair_name = f"{source_name}-{target_name}"
        if pair_name in restored_records:
            records.append(restored_records[pair_name])
            print(f"restored {pair_name} from checkpoint", file=sys.stderr, flush=True)
            continue
        failed_names = [
            name for name in (source_name, target_name) if name in uniformization_failures
        ]
        if failed_names:
            append_record(
                {
                    "pair": f"{source_name}-{target_name}",
                    "pipeline_status": "uniformization failed",
                    "failed_meshes": {
                        name: uniformization_failures[name] for name in failed_names
                    },
                }
            )
            continue
        (
            source_faces,
            target_faces,
            source,
            target,
            evaluation_source,
            evaluation_truth,
            ground_truth,
        ) = load_pair(arguments.data, source_name, target_name)
        (
            source_sphere,
            source_certificate,
            source_scale,
            source_samples,
        ) = uniformization_cache[source_name]
        (
            target_sphere,
            target_certificate,
            target_scale,
            target_samples,
        ) = uniformization_cache[target_name]

        # Boundary caps and split-link copies are appended, preserving every
        # original vertex index.  Artificial caps are absent from this charge.
        source_area = triangle_areas(source, source_faces)
        target_area = triangle_areas(target, target_faces)
        if arguments.fast_uncertified:
            source_sphere = source_sphere[: len(source)]
            target_sphere = target_sphere[: len(target)]
            source_charge, source_weights = _continuous_area_charge(
                source_sphere, source_faces, source_area, "triangle-3"
            )
            target_charge, target_weights = _continuous_area_charge(
                target_sphere, target_faces, target_area, "triangle-3"
            )
            source_face_density, source_vertex_density = density_coordinates(
                source, source_faces, source_sphere, source_scale
            )
            target_face_density, target_vertex_density = density_coordinates(
                target, target_faces, target_sphere, target_scale
            )
            surface_evaluation = "uncertified exported endpoint chords"
            density_evaluation = "exported chord area or scale fallback"
        else:
            if source_samples is None or target_samples is None:
                raise RuntimeError(
                    "certified registration omitted native evaluation samples"
                )
            source_sphere = source_samples["vertex_points"][: len(source)]
            target_sphere = target_samples["vertex_points"][: len(target)]
            source_charge, source_weights = native_triangle_charge(
                source_samples, len(source_faces), source_area
            )
            target_charge, target_weights = native_triangle_charge(
                target_samples, len(target_faces), target_area
            )
            source_face_density, source_vertex_density = scale_density_coordinates(
                source, source_faces, source_scale
            )
            target_face_density, target_vertex_density = scale_density_coordinates(
                target, target_faces, target_scale
            )
            surface_evaluation = EVALUATION_SAMPLES_FORMAT
            density_evaluation = "corrected native discrete conformal scales"
        started = time.perf_counter()
        alignment = register_weighted_sphere(
            source_charge,
            target_charge,
            source_weights,
            target_weights,
            source_features=np.repeat(source_face_density, 3)[:, None],
            target_features=np.repeat(target_face_density, 3)[:, None],
            feature_weight=arguments.feature_weight,
            trim_fraction=arguments.trim_fraction,
            score_mode=arguments.score_mode,
            nearest_score_samples=arguments.nearest_score_samples,
            adaptive_margin_tolerance=arguments.adaptive_margin_tolerance,
            coverage_margin_tolerance=arguments.coverage_margin_tolerance,
            moment_fallback_margin_tolerance=arguments.moment_fallback_margin_tolerance,
            kernel_score_samples=arguments.kernel_score_samples,
            kernel_concentration=arguments.kernel_concentration,
            coverage_coarse_samples=arguments.coverage_coarse_samples,
            experimental_axis_permutation_candidates=(
                arguments.experimental_axis_permutation_candidates
            ),
        )
        density_scale = float(
            np.std(np.concatenate((source_vertex_density, target_vertex_density)))
        )
        if density_scale < 1e-12:
            density_scale = 1.0
        target_query = np.column_stack(
            (
                target_sphere,
                arguments.correspondence_feature_weight
                * target_vertex_density
                / density_scale,
            )
        )
        target_tree = cKDTree(target_query)
        selector_target_query = np.column_stack(
            (
                target_sphere,
                arguments.selector_feature_weight
                * target_vertex_density
                / density_scale,
            )
        )
        selector_target_tree = cKDTree(selector_target_query)
        area_scale = float(np.sqrt(target_area.sum()))
        source_area_scale = float(np.sqrt(source_area.sum()))
        source_edges = np.sort(
            np.vstack(
                (
                    source_faces[:, [0, 1]],
                    source_faces[:, [1, 2]],
                    source_faces[:, [2, 0]],
                )
            ),
            axis=1,
        )
        source_edges = np.unique(source_edges, axis=0)
        source_edge_length = np.linalg.norm(
            source[source_edges[:, 0]] - source[source_edges[:, 1]], axis=1
        ) / source_area_scale
        candidate_correspondence = []
        for candidate_rotation in alignment.candidate_rotations:
            candidate_aligned = source_sphere @ candidate_rotation.T
            candidate_query = np.column_stack(
                (
                    candidate_aligned,
                    arguments.correspondence_feature_weight
                    * source_vertex_density
                    / density_scale,
                )
            )
            candidate_prediction = target_tree.query(candidate_query)[1]
            selector_candidate_query = np.column_stack(
                (
                    candidate_aligned,
                    arguments.selector_feature_weight
                    * source_vertex_density
                    / density_scale,
                )
            )
            forward_distance, selector_prediction = selector_target_tree.query(
                selector_candidate_query
            )
            candidate_tree = cKDTree(selector_candidate_query)
            reverse_distance, reverse_prediction = candidate_tree.query(
                selector_target_query
            )
            candidate_prediction = candidate_prediction.astype(np.int64)
            selector_prediction = selector_prediction.astype(np.int64)
            reverse_prediction = reverse_prediction.astype(np.int64)
            round_trip = reverse_prediction[selector_prediction]
            mutual_mask = round_trip == np.arange(len(selector_candidate_query))
            target_coverage = len(np.unique(selector_prediction)) / len(selector_target_query)
            source_coverage = len(np.unique(reverse_prediction)) / len(selector_candidate_query)
            symmetric_coverage = 2.0 * source_coverage * target_coverage / (
                source_coverage + target_coverage
            )
            mapped_edge_length = np.linalg.norm(
                target[selector_prediction[source_edges[:, 0]]]
                - target[selector_prediction[source_edges[:, 1]]],
                axis=1,
            ) / area_scale
            positive_edge = mapped_edge_length > np.finfo(float).tiny
            positive_edge_distortion = np.abs(
                np.log(
                    mapped_edge_length[positive_edge]
                    / source_edge_length[positive_edge]
                )
            )
            all_edge_distortion = np.full(len(source_edges), np.inf)
            all_edge_distortion[positive_edge] = positive_edge_distortion
            median_edge_distortion = float(np.median(all_edge_distortion))
            candidate_correspondence.append(
                {
                    "aligned": candidate_aligned,
                    "prediction": candidate_prediction,
                    "selector_prediction": selector_prediction,
                    "mutual_mask": mutual_mask,
                    "target_coverage": target_coverage,
                    "source_coverage": source_coverage,
                    "symmetric_coverage": symmetric_coverage,
                    "forward_distance": forward_distance,
                    "reverse_distance": reverse_distance,
                    "positive_edge": positive_edge,
                    "positive_edge_distortion": positive_edge_distortion,
                    "median_edge_distortion": median_edge_distortion,
                }
            )
        selected_candidate = int(np.argmin(alignment.candidate_scores))
        candidate_margin = alignment.candidate_margin
        score_mode_used = alignment.score_mode_used
        edge_scores = np.asarray(
            [item["median_edge_distortion"] for item in candidate_correspondence]
        )
        if (
            arguments.score_mode == "coverage"
            and alignment.fine_coverage_candidate is not None
            and alignment.coarse_coverage_candidate is not None
            and alignment.fine_coverage_candidate != alignment.coarse_coverage_candidate
        ):
            fine_candidate = alignment.fine_coverage_candidate
            coarse_candidate = alignment.coarse_coverage_candidate
            selected_candidate, edge_margin, score_mode_used = (
                resolve_coarse_fine_conflict(
                    edge_scores,
                    fine_candidate,
                    coarse_candidate,
                    margin_tolerance=arguments.edge_distortion_margin_tolerance,
                    reliability_ceiling=arguments.edge_distortion_reliability_ceiling,
                )
            )
            candidate_margin = (
                alignment.pre_fallback_candidate_margin
                if edge_margin is None
                else edge_margin
            )
        elif (
            arguments.score_mode == "coverage"
            and alignment.moment_fallback_candidate is not None
            and selected_candidate == alignment.moment_fallback_candidate
            and alignment.fine_coverage_candidate is not None
            and np.isfinite(edge_scores[selected_candidate])
            and np.isfinite(edge_scores[alignment.fine_coverage_candidate])
            and edge_scores[alignment.fine_coverage_candidate]
            - edge_scores[selected_candidate]
            < arguments.edge_distortion_margin_tolerance
        ):
            selected_candidate = alignment.fine_coverage_candidate
            candidate_margin = alignment.pre_fallback_candidate_margin
            score_mode_used = (
                "fine charge coverage retained after edge-ambiguous moment fallback"
            )
        selected = candidate_correspondence[selected_candidate]
        aligned = selected["aligned"]
        prediction = selected["prediction"]
        geometric_prediction = cKDTree(target_sphere).query(aligned)[1].astype(np.int64)
        registration_seconds = time.perf_counter() - started

        method = {
            "normalized_euclidean": evaluate_points(
                target[prediction],
                evaluation_source,
                target[evaluation_truth],
                area_scale,
            ),
            "exact_vertex_fraction": float(
                np.mean(prediction[evaluation_source] == evaluation_truth)
            ),
        }
        candidate_diagnostics = []
        for candidate_index, (candidate_rotation, candidate_score) in enumerate(
            zip(
                alignment.candidate_rotations,
                alignment.candidate_scores,
                strict=True,
            )
        ):
            correspondence = candidate_correspondence[candidate_index]
            candidate_prediction = correspondence["prediction"]
            selector_prediction = correspondence["selector_prediction"]
            mutual_mask = correspondence["mutual_mask"]
            target_coverage = correspondence["target_coverage"]
            source_coverage = correspondence["source_coverage"]
            symmetric_coverage = correspondence["symmetric_coverage"]
            forward_distance = correspondence["forward_distance"]
            reverse_distance = correspondence["reverse_distance"]
            positive_edge = correspondence["positive_edge"]
            positive_edge_distortion = correspondence["positive_edge_distortion"]
            candidate_diagnostics.append(
                {
                    "candidate_index": candidate_index,
                    "rotation": candidate_rotation.tolist(),
                    "charge_score": float(candidate_score),
                    "selection_score": float(candidate_score),
                    "selected": candidate_index == selected_candidate,
                    "mutual_nearest_fraction": float(np.mean(mutual_mask)),
                    "target_coverage_fraction": float(target_coverage),
                    "source_coverage_fraction": float(source_coverage),
                    "symmetric_coverage_fraction": float(symmetric_coverage),
                    "mean_forward_feature_distance": float(np.mean(forward_distance)),
                    "mean_reverse_feature_distance": float(np.mean(reverse_distance)),
                    "mean_mutual_round_trip_feature_distance": float(
                        np.mean(
                            forward_distance[mutual_mask]
                            + reverse_distance[selector_prediction[mutual_mask]]
                        )
                        if np.any(mutual_mask)
                        else np.inf
                    ),
                    "mapped_edge_positive_fraction": float(np.mean(positive_edge)),
                    "median_absolute_log_edge_length_distortion": float(
                        correspondence["median_edge_distortion"]
                    ),
                    "p90_positive_absolute_log_edge_length_distortion": float(
                        np.quantile(positive_edge_distortion, 0.9)
                    ),
                    "posthoc_normalized_euclidean": evaluate_points(
                        target[candidate_prediction],
                        evaluation_source,
                        target[evaluation_truth],
                        area_scale,
                    ),
                    "posthoc_exact_vertex_fraction": float(
                        np.mean(
                            candidate_prediction[evaluation_source]
                            == evaluation_truth
                        )
                    ),
                }
            )
        geometric_method = {
            "normalized_euclidean": evaluate_points(
                target[geometric_prediction],
                evaluation_source,
                target[evaluation_truth],
                area_scale,
            ),
            "exact_vertex_fraction": float(
                np.mean(geometric_prediction[evaluation_source] == evaluation_truth)
            ),
        }
        if arguments.skip_geodesic:
            geodesic_seconds = 0.0
            geodesic_evaluation = {
                "policy": "skipped by --skip-geodesic",
                "sample_count": 0,
                "population_count": len(evaluation_source),
            }
        else:
            geodesic_seconds, geodesic_evaluation = add_edge_geodesic_metrics(
                {
                    "reya_native_rivin_density": method,
                    "reya_native_rivin_sphere": geometric_method,
                },
                {
                    "reya_native_rivin_density": prediction,
                    "reya_native_rivin_sphere": geometric_prediction,
                },
                target,
                target_faces,
                evaluation_source,
                evaluation_truth,
                area_scale,
                arguments.geodesic_samples,
            )
        append_record(
            {
                "pair": f"{source_name}-{target_name}",
                "pipeline_status": "completed",
                "source_vertices": len(source),
                "target_vertices": len(target),
                "ground_truth_evaluation": ground_truth,
                "normalization": "square root of target surface area",
                "source_uniformization": source_certificate,
                "target_uniformization": target_certificate,
                "registration_seconds": registration_seconds,
                "geodesic_matrix_seconds": geodesic_seconds,
                "geodesic_evaluation": geodesic_evaluation,
                "alignment": {
                    "experimental_axis_permutation_candidates": (
                        arguments.experimental_axis_permutation_candidates
                    ),
                    "candidate_count": len(alignment.candidate_rotations),
                    "source_relative_inertia_eigengap": alignment.source_eigengap,
                    "target_relative_inertia_eigengap": alignment.target_eigengap,
                    "candidate_score_margin": candidate_margin,
                    "pre_fallback_candidate_margin": (
                        alignment.pre_fallback_candidate_margin
                    ),
                    "fine_coverage_candidate": alignment.fine_coverage_candidate,
                    "coarse_coverage_candidate": alignment.coarse_coverage_candidate,
                    "moment_fallback_candidate": alignment.moment_fallback_candidate,
                    "moment_fallback_margin": alignment.moment_fallback_margin,
                    "score_mode_used": score_mode_used,
                    "candidate_diagnostics": candidate_diagnostics,
                    "source_charge_centroid_residual": float(
                        np.linalg.norm(np.average(source_charge, axis=0, weights=source_weights))
                    ),
                    "target_charge_centroid_residual": float(
                        np.linalg.norm(np.average(target_charge, axis=0, weights=target_weights))
                    ),
                },
                "method": method,
                "sphere_only_ablation": geometric_method,
                "dense_surface_map_certified": not arguments.fast_uncertified,
                "surface_evaluation": surface_evaluation,
                "density_evaluation": density_evaluation,
                "dense_surface_map_limitation": (
                    "the explicit fast experiment has no factorized map or "
                    "common-refinement evaluator"
                    if arguments.fast_uncertified
                    else None
                ),
            }
        )
        print(
            f"completed {source_name}-{target_name}: "
            f"median normalized Euclidean="
            f"{method['normalized_euclidean']['median']:.6g}",
            file=sys.stderr,
            flush=True,
        )

    if temporary is not None:
        temporary.cleanup()
    completed_records = [
        record for record in records if record["pipeline_status"] == "completed"
    ]
    median_errors = [
        record["method"]["normalized_euclidean"]["median"]
        for record in completed_records
    ]
    payload = {
        "benchmark": "native Rivin continuous-density vertex registration",
        "dataset": str(arguments.data),
        "executable": str(arguments.executable),
        "executable_sha256": sha256(arguments.executable),
        "python": sys.version,
        "platform": platform.platform(),
        "alignment_measure": "positive three-point quadrature over triangle interiors",
        "candidate_score_mode": arguments.score_mode,
        "experimental_axis_permutation_candidates": (
            arguments.experimental_axis_permutation_candidates
        ),
        "candidate_feature_weight": arguments.feature_weight,
        "correspondence_feature_weight": arguments.correspondence_feature_weight,
        "selector_feature_weight": arguments.selector_feature_weight,
        "candidate_trim_fraction": arguments.trim_fraction,
        "candidate_nearest_score_samples": arguments.nearest_score_samples,
        "candidate_coverage_coarse_samples": arguments.coverage_coarse_samples,
        "candidate_adaptive_margin_tolerance": arguments.adaptive_margin_tolerance,
        "candidate_coverage_margin_tolerance": arguments.coverage_margin_tolerance,
        "candidate_moment_fallback_margin_tolerance": (
            arguments.moment_fallback_margin_tolerance
        ),
        "candidate_kernel_score_samples": arguments.kernel_score_samples,
        "candidate_kernel_concentration": arguments.kernel_concentration,
        "candidate_edge_distortion_margin_tolerance": (
            arguments.edge_distortion_margin_tolerance
        ),
        "candidate_edge_distortion_reliability_ceiling": (
            arguments.edge_distortion_reliability_ceiling
        ),
        "run_contract": run_contract,
        "run_key": run_key,
        "summary": {
            "pair_count": len(records),
            "pipeline_completed": len(completed_records),
            "pipeline_success_fraction": len(completed_records) / len(records),
            "median_normalized_euclidean_at_most_0.05": sum(
                value <= 0.05 for value in median_errors
            ),
            "median_normalized_euclidean_at_most_0.10": sum(
                value <= 0.10 for value in median_errors
            ),
            "quality_at_most_0.10_fraction_of_all_pairs": sum(
                value <= 0.10 for value in median_errors
            ) / len(records),
            "maximum_pair_median_normalized_euclidean": (
                max(median_errors) if median_errors else None
            ),
        },
        "uniformization_cache": (
            str(arguments.uniformization_cache)
            if arguments.uniformization_cache is not None
            else None
        ),
        "correspondence_policy": (
            "one global proper rotation selected by symmetric mass coverage on positive "
            "triangle-interior charge, then nearest target in standardized sphere-plus-"
            "vertex-log-area-density coordinates"
        ),
        "records": records,
    }
    output = json.dumps(payload, indent=2) + "\n"
    if arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(output)
    if not arguments.quiet:
        print(output, end="")


if __name__ == "__main__":
    main()
