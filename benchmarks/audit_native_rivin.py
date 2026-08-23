#!/usr/bin/env python3
"""Audit the REYA native Rivin--Penner uniformizer on every local benchmark.

Every mesh is isolated in its own process.  A rejected certificate is data, not
an exception and not a correspondence score.  The JSON-lines checkpoint makes
the full audit resumable and is keyed by both solver and input hashes.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile
import time


CERTIFICATE_FIELDS = (
    "topology_valid",
    "optimizer_attempted",
    "topology_warning",
    "split_nonmanifold_vertices",
    "added_vertex_copies",
    "capped_boundary_loops",
    "added_cap_vertices",
    "added_cap_faces",
    "compressed_handles",
    "compression_cut_edges",
    "compression_vertex_copies",
    "compression_cap_faces",
    "optimizer_converged",
    "planar_layout_valid",
    "orientation_valid",
    "convexity_valid",
    "intrinsic_map_injective",
    "factorized_map_available",
    "precenter_intrinsic_orientation_valid",
    "spherical_coordinates_usable",
    "common_refinement_available",
    "common_refinement_triangles",
    "reversed_common_refinement_triangles",
    "collapsed_common_refinement_triangles",
    "maximum_common_refinement_coverage_error",
    "maximum_common_refinement_barycentric_correction",
    "minimum_common_refinement_source_area",
    "minimum_common_refinement_target_area",
    "pole_limit_paths_checked",
    "maximum_pole_limit_coordinate_change",
    "maximum_pole_limit_log_scale_change",
    "pole_limit_stable",
    "projective_scale_certified",
    "projective_conditioning_precision_bits",
    "maximum_projective_scale_disagreement",
    "maximum_projective_edge_log_relation_residual",
    "maximum_projective_scale_cast_error",
    "projective_radialization_certified",
    "projective_conditioning_applied",
    "minimum_projective_radialization_margin",
    "minimum_projective_edge_ulp_separation",
    "minimum_projective_face_sine",
    "projective_conditioning_lobe_a",
    "projective_conditioning_lobe_b",
    "projective_conditioning_phase_vertex",
    "projective_conditioning_bias_exponent",
    "projective_conditioning_interior_blend_exponent",
    "projective_conditioning_candidates_tested",
    "projective_conditioning_wall_seconds",
    "projective_rotation_orthogonality_residual",
    "projective_rotation_determinant",
    "common_refinement_target_carrier_certified",
    "minimum_common_refinement_target_ray_margin",
    "minimum_common_refinement_target_ray_sine",
    "minimum_common_refinement_target_centroid_norm",
    "duplicate_common_refinement_target_edges",
    "collapsed_common_refinement_target_triangles",
    "reversed_common_refinement_target_triangles",
    "universal_projective_carrier_certified",
    "universal_projective_carrier_precision_bits",
    "minimum_universal_projective_support",
    "maximum_universal_projective_ray_norm_error",
    "maximum_universal_projective_ray_roundtrip_error",
    "maximum_universal_projective_scale_roundtrip_error",
    "universal_carrier_blob_certified",
    "universal_carrier_blob_encoding_version",
    "universal_carrier_blob_precision_bits",
    "universal_carrier_blob_value_count",
    "universal_carrier_blob_byte_count",
    "universal_carrier_blob_hash",
    "maximum_universal_carrier_blob_remainder",
    "maximum_universal_carrier_blob_roundtrip_error",
    "wide_common_refinement_roundtrip_certified",
    "wide_common_refinement_cells",
    "wide_common_refinement_target_crossings",
    "wide_common_refinement_target_log_scale_span",
    "minimum_wide_common_refinement_source_sigma",
    "maximum_wide_common_refinement_source_roundtrip_error",
    "maximum_wide_common_refinement_source_cast_residual",
    "minimum_wide_common_refinement_gamma",
    "maximum_wide_common_refinement_gamma_roundtrip_error",
    "maximum_wide_common_refinement_shadow_residual",
    "maximum_wide_common_refinement_shadow_twofold_error_bound",
    "maximum_wide_common_refinement_shadow_roundtrip_error",
    "minimum_wide_common_refinement_shadow_w",
    "degenerate_delta_faces",
    "certified_flip_transitions",
    "invalid_flip_transitions",
    "maximum_flip_relation_residual",
    "planar_boundary_edges",
    "minimum_signed_planar_area",
    "reversed_planar_faces",
    "collapsed_planar_faces",
    "planar_boundary_simple",
    "chord_surrogate_orientation_valid",
    "chord_surrogate_convexity_valid",
    "pole",
    "pole_trials",
    "attempted_poles",
    "newton_steps",
    "initial_delaunay_flips",
    "bound_construction_flips",
    "optimization_flips",
    "active_bounds",
    "optimizer_tolerance",
    "maximum_kkt_residual",
    "pre_polish_kkt_residual",
    "post_polish_kkt_residual",
    "fixed_cell_polish_iterations",
    "mixed_precision_polish_iterations",
    "conditioned_ring_polish_iterations",
    "conditioned_ring_vertices",
    "maximum_conditioned_ring_residual",
    "binary113_pre_curvature_residual",
    "binary113_post_curvature_residual",
    "binary512_curvature_polish_iterations",
    "binary512_pre_curvature_residual",
    "binary512_post_curvature_residual",
    "binary512_pre_development_seam",
    "pre_conditioning_seam",
    "pre_conditioning_seam_measured",
    "post_conditioning_seam",
    "final_scale_representation",
    "reconstruction_method",
    "development_attempted",
    "development_orientation_valid",
    "reconstruction_edge_residual",
    "maximum_elementary_holonomy",
    "maximum_global_holonomy",
    "reconstruction_gate_kind",
    "reconstruction_gate_face_a",
    "reconstruction_gate_face_b",
    "reconstruction_gate_vertex",
    "development_non_tree_gates_checked",
    "development_repeated_occurrences_checked",
    "development_elementary_rings_checked",
    "conditioning_region_valid",
    "conditioning_region_components",
    "conditioning_barrier_edges",
    "worst_fundamental_cycle_faces",
    "worst_fundamental_cycle_vertices",
    "continuous_charge_centroid_residual",
    "continuous_charge_certified",
    "continuous_charge_primary_centroid_residual",
    "continuous_charge_input_mass",
    "continuous_charge_quadrature_mass",
    "continuous_charge_relative_mass_defect",
    "continuous_charge_first_moment_discrepancy",
    "continuous_charge_second_moment_discrepancy",
    "continuous_charge_raw_first_moment_discrepancy",
    "continuous_charge_raw_second_moment_discrepancy",
    "continuous_charge_first_action_error_allowance",
    "continuous_charge_second_action_error_allowance",
    "continuous_charge_quadrature_mass_upper_bound",
    "continuous_charge_primary_points",
    "continuous_charge_audit_points",
    "continuous_charge_refined_cells",
    "continuous_charge_maximum_depth",
    "continuous_charge_zero_mass_faces",
    "continuous_charge_wall_seconds",
    "continuous_charge_original_translation_moves",
    "continuous_charge_translation_collapse_applied",
    "continuous_charge_translation_center_correction_magnitude",
    "continuous_charge_translation_center_cast_error",
    "continuous_charge_translation_action_cast_error",
    "continuous_charge_translation_hi_only_action_defect",
    "continuous_charge_translation_hi_only_action_usable",
    "continuous_charge_translation_center_serialization_action_error",
    "continuous_charge_translation_evaluator_arithmetic_error",
    "continuous_charge_translation_origin_residual",
    "continuous_charge_translation_inverse_origin_ball_margin",
    "continuous_charge_translation_composition_precision_bits",
    "continuous_charge_translation_estimated_conditioning_bits",
    "continuous_charge_translation_available_precision_bits",
    "continuous_charge_translation_collapse_stages",
    "continuous_charge_maximum_action_condition",
    "continuous_charge_maximum_action_error_bound",
    "continuous_charge_binary64_points",
    "continuous_charge_binary64_identity_points",
    "continuous_charge_binary106_points",
    "continuous_charge_binary113_fallback_points",
    "continuous_charge_binary512_fallback_points",
    "continuous_charge_decomposition_residual",
    "continuous_charge_decomposition_rotation_orthogonality_error",
    "continuous_charge_decomposition_rotation_determinant",
    "continuous_charge_decomposition_replay_error",
    "minimum_signed_spherical_area",
    "signed_spherical_area",
    "absolute_sphere_area_error",
    "minimum_convexity_margin",
    "wall_seconds",
    "failure_stage",
    "message",
)

DIRECT_RECONSTRUCTION = "deterministic intrinsic flat development"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            value.update(block)
    return value.hexdigest()


def status(certificate: dict) -> str:
    if not certificate.get("optimizer_attempted"):
        return "input_construction_failed"
    if not certificate.get("optimizer_converged"):
        message = certificate.get("message", "")
        if "Delaunay flip" in message:
            return "delaunay_queue_failed"
        if "horocycle-distance" in message:
            return "metric_construction_failed"
        return "scale_optimization_failed"
    if certificate.get("reconstruction_method") != DIRECT_RECONSTRUCTION:
        return "inadmissible_reconstruction"
    if not certificate.get("development_attempted"):
        return "intrinsic_flat_development_failed"
    if certificate.get("failure_stage") == "intrinsic flat development":
        return "intrinsic_flat_development_failed"
    if certificate.get("failure_stage") == "common-refinement construction":
        return "common_refinement_construction_failed"
    if certificate.get("failure_stage") == "continuous charge centering":
        return "continuous_centering_failed"
    if certificate.get("failure_stage") == "projective radialization":
        return "projective_radialization_failed"
    if certificate.get("failure_stage") == "projective radialization certificate":
        return "projective_radialization_failed"
    if certificate.get("failure_stage") == "continuous charge certificate":
        return "continuous_charge_certificate_failed"
    if certificate.get("failure_stage") == "uniformization":
        return "uniformization_postprocess_failed"
    if certificate.get("failure_stage") == "flip-transition certificate":
        return "flip_transition_certificate_failed"
    if certificate.get("failure_stage") == "common-refinement certificate":
        return "common_refinement_certificate_failed"
    if certificate.get("failure_stage") == "spherical coordinate reconstruction":
        return "spherical_reconstruction_failed"
    if not certificate.get("factorized_map_available"):
        return "flip_transition_certificate_failed"
    if not certificate.get("common_refinement_available"):
        return "common_refinement_certificate_failed"
    if not certificate.get("projective_radialization_certified"):
        return "projective_radialization_failed"
    if not certificate.get("projective_scale_certified"):
        return "projective_scale_certificate_failed"
    if certificate.get("projective_conditioning_precision_bits") != 512:
        return "projective_scale_certificate_failed"
    if certificate.get("maximum_projective_scale_disagreement", float("inf")) > 1e-9:
        return "projective_scale_certificate_failed"
    if certificate.get(
        "maximum_projective_edge_log_relation_residual", float("inf")
    ) > 1e-9:
        return "projective_scale_certificate_failed"
    if certificate.get("maximum_projective_scale_cast_error", float("inf")) > 1e-12:
        return "projective_scale_certificate_failed"
    if certificate.get("minimum_projective_edge_ulp_separation", 0.0) < 64.0:
        return "projective_radialization_failed"
    if certificate.get("minimum_projective_face_sine", 0.0) <= 1e-10:
        return "projective_radialization_failed"
    if certificate.get("minimum_projective_radialization_margin", 0.0) <= 1e-12:
        return "projective_radialization_failed"
    if certificate.get("projective_rotation_orthogonality_residual", float("inf")) > 1e-12:
        return "projective_radialization_failed"
    if abs(certificate.get("projective_rotation_determinant", 0.0)-1.0) > 1e-12:
        return "projective_radialization_failed"
    if not certificate.get("common_refinement_target_carrier_certified"):
        return "common_refinement_target_carrier_failed"
    if certificate.get("minimum_common_refinement_target_ray_margin", 0.0) <= 1e-12:
        return "common_refinement_target_carrier_failed"
    if certificate.get("minimum_common_refinement_target_ray_sine", 0.0) <= 1e-14:
        return "common_refinement_target_carrier_failed"
    if certificate.get("minimum_common_refinement_target_centroid_norm", 0.0) <= 1e-12:
        return "common_refinement_target_carrier_failed"
    if any(certificate.get(field, 1) != 0 for field in (
        "duplicate_common_refinement_target_edges",
        "collapsed_common_refinement_target_triangles",
        "reversed_common_refinement_target_triangles",
    )):
        return "common_refinement_target_carrier_failed"
    if not certificate.get("universal_projective_carrier_certified"):
        return "common_refinement_target_carrier_failed"
    if certificate.get("universal_projective_carrier_precision_bits") != 512:
        return "common_refinement_target_carrier_failed"
    if certificate.get("minimum_universal_projective_support", 0.0) <= math.ldexp(1.0, -200):
        return "common_refinement_target_carrier_failed"
    if certificate.get("maximum_universal_projective_ray_norm_error", math.inf) > math.ldexp(1.0, -400):
        return "common_refinement_target_carrier_failed"
    if certificate.get("maximum_universal_projective_ray_roundtrip_error", math.inf) != 0.0:
        return "common_refinement_target_carrier_failed"
    if certificate.get("maximum_universal_projective_scale_roundtrip_error", math.inf) != 0.0:
        return "common_refinement_target_carrier_failed"
    if not certificate.get("universal_carrier_blob_certified"):
        return "common_refinement_target_carrier_failed"
    if certificate.get("universal_carrier_blob_encoding_version") != 2:
        return "common_refinement_target_carrier_failed"
    if certificate.get("universal_carrier_blob_precision_bits") != 512:
        return "common_refinement_target_carrier_failed"
    if certificate.get("universal_carrier_blob_value_count", 0) <= 0:
        return "common_refinement_target_carrier_failed"
    if certificate.get("universal_carrier_blob_byte_count", 0) <= 0:
        return "common_refinement_target_carrier_failed"
    if not re.fullmatch(
        r"[0-9a-f]{16}", certificate.get("universal_carrier_blob_hash", "")
    ):
        return "common_refinement_target_carrier_failed"
    if certificate.get("maximum_universal_carrier_blob_remainder", math.inf) != 0.0:
        return "common_refinement_target_carrier_failed"
    if certificate.get("maximum_universal_carrier_blob_roundtrip_error", math.inf) != 0.0:
        return "common_refinement_target_carrier_failed"
    if not certificate.get("wide_common_refinement_roundtrip_certified"):
        return "common_refinement_target_carrier_failed"
    if certificate.get("wide_common_refinement_cells", 0) != certificate.get(
        "common_refinement_triangles", -1
    ) or certificate.get("wide_common_refinement_cells", 0) <= 0:
        return "common_refinement_target_carrier_failed"
    if certificate.get("minimum_wide_common_refinement_source_sigma", 0.0) <= 0.0:
        return "common_refinement_target_carrier_failed"
    if certificate.get("maximum_wide_common_refinement_source_roundtrip_error", math.inf) != 0.0:
        return "common_refinement_target_carrier_failed"
    if certificate.get("maximum_wide_common_refinement_source_cast_residual", math.inf) > 1e-15:
        return "common_refinement_target_carrier_failed"
    if certificate.get("minimum_wide_common_refinement_gamma", 0.0) <= 0.0:
        return "common_refinement_target_carrier_failed"
    if certificate.get("maximum_wide_common_refinement_gamma_roundtrip_error", math.inf) != 0.0:
        return "common_refinement_target_carrier_failed"
    shadow_residual = certificate.get(
        "maximum_wide_common_refinement_shadow_residual", math.inf
    )
    shadow_error = certificate.get(
        "maximum_wide_common_refinement_shadow_twofold_error_bound", math.inf
    )
    if (
        not math.isfinite(shadow_residual)
        or not math.isfinite(shadow_error)
        or shadow_residual < 0.0
        or shadow_error < shadow_residual
        or shadow_error > 2.5e-11 / 1024.0
    ):
        return "common_refinement_target_carrier_failed"
    if certificate.get("maximum_wide_common_refinement_shadow_roundtrip_error", math.inf) != 0.0:
        return "common_refinement_target_carrier_failed"
    if certificate.get("minimum_wide_common_refinement_shadow_w", 0.0) <= 0.0:
        return "common_refinement_target_carrier_failed"
    if not certificate.get("continuous_charge_certified"):
        return "continuous_charge_certificate_failed"
    if certificate.get("continuous_charge_binary64_points", 0) <= 0:
        return "continuous_charge_certificate_failed"
    if certificate.get("continuous_charge_binary64_identity_points", 0) <= 0:
        return "continuous_charge_certificate_failed"
    translation_moves = certificate.get(
        "continuous_charge_original_translation_moves", -1
    )
    if translation_moves < 0:
        return "continuous_charge_certificate_failed"
    if (
        translation_moves > 1
        and not certificate.get("continuous_charge_translation_collapse_applied")
    ):
        return "continuous_charge_certificate_failed"
    if certificate.get("continuous_charge_primary_centroid_residual", float("inf")) > 1e-10:
        return "continuous_charge_certificate_failed"
    if certificate.get("continuous_charge_centroid_residual", float("inf")) > 1e-10:
        return "continuous_charge_certificate_failed"
    if certificate.get("continuous_charge_first_moment_discrepancy", float("inf")) > 2.5e-11:
        return "continuous_charge_certificate_failed"
    if certificate.get("continuous_charge_second_moment_discrepancy", float("inf")) > 2.5e-11:
        return "continuous_charge_certificate_failed"
    if certificate.get("continuous_charge_relative_mass_defect", float("inf")) > max(
        1e-10, certificate.get("maximum_common_refinement_coverage_error", float("inf"))
    ):
        return "continuous_charge_certificate_failed"
    if certificate.get("continuous_charge_quadrature_mass_upper_bound", 0.0) < certificate.get(
        "continuous_charge_quadrature_mass", float("inf")
    ):
        return "continuous_charge_certificate_failed"
    if certificate.get(
        "continuous_charge_translation_center_cast_error", float("inf")
    ) > 1e-30:
        return "continuous_charge_certificate_failed"
    if certificate.get(
        "continuous_charge_translation_action_cast_error", float("inf")
    ) > 1e-13:
        return "continuous_charge_certificate_failed"
    if certificate.get(
        "continuous_charge_translation_center_serialization_action_error",
        float("inf"),
    ) > 1e-13:
        return "continuous_charge_certificate_failed"
    if certificate.get(
        "continuous_charge_translation_inverse_origin_ball_margin", 0.0
    ) <= 0.0:
        return "continuous_charge_certificate_failed"
    composition_bits = certificate.get(
        "continuous_charge_translation_composition_precision_bits", 0
    )
    collapse_stages = certificate.get(
        "continuous_charge_translation_collapse_stages", 0
    )
    if translation_moves == 0:
        if composition_bits != 0 or collapse_stages != 0:
            return "continuous_charge_certificate_failed"
    else:
        if composition_bits != 512 or collapse_stages < 1:
            return "continuous_charge_certificate_failed"
        if certificate.get(
            "continuous_charge_translation_available_precision_bits", 0
        ) < 122:
            return "continuous_charge_certificate_failed"
    if certificate.get(
        "continuous_charge_maximum_action_error_bound", float("inf")
    ) > 2.5e-11 / 1024.0:
        return "continuous_charge_certificate_failed"
    action_error = certificate.get(
        "continuous_charge_maximum_action_error_bound", float("inf")
    )
    first_allowance = certificate.get(
        "continuous_charge_first_action_error_allowance", -1.0
    )
    second_allowance = certificate.get(
        "continuous_charge_second_action_error_allowance", -1.0
    )
    receipt_slack = 32.0 * math.ulp(2.5e-11)
    if first_allowance + receipt_slack < 2.0 * action_error:
        return "continuous_charge_certificate_failed"
    if second_allowance + receipt_slack < 4.0 * action_error + 2.0 * action_error**2:
        return "continuous_charge_certificate_failed"
    if certificate.get(
        "continuous_charge_first_moment_discrepancy", float("inf")
    ) + receipt_slack < certificate.get(
        "continuous_charge_raw_first_moment_discrepancy", float("inf")
    ) + first_allowance:
        return "continuous_charge_certificate_failed"
    if certificate.get(
        "continuous_charge_second_moment_discrepancy", float("inf")
    ) + receipt_slack < certificate.get(
        "continuous_charge_raw_second_moment_discrepancy", float("inf")
    ) + second_allowance:
        return "continuous_charge_certificate_failed"
    if certificate.get(
        "continuous_charge_translation_origin_residual", float("inf")
    ) >= 2.0**-90:
        return "continuous_charge_certificate_failed"
    if certificate.get(
        "continuous_charge_decomposition_residual", float("inf")
    ) >= 2.0**-85:
        return "continuous_charge_certificate_failed"
    if certificate.get(
        "continuous_charge_decomposition_rotation_orthogonality_error", float("inf")
    ) >= 2.0**-80:
        return "continuous_charge_certificate_failed"
    if abs(certificate.get(
        "continuous_charge_decomposition_rotation_determinant", 0.0
    )-1.0) >= 2.0**-80:
        return "continuous_charge_certificate_failed"
    if certificate.get(
        "continuous_charge_decomposition_replay_error", float("inf")
    ) >= 2.0**-75:
        return "continuous_charge_certificate_failed"
    if not certificate.get("intrinsic_map_injective"):
        return "factorized_map_certificate_failed"
    if not certificate.get("spherical_coordinates_usable"):
        return "spherical_reconstruction_failed"
    return "certified"


def convert_ascii_ply_to_off(source: Path, destination: Path) -> dict:
    """Convert Stanford's ASCII PLY files, triangulating polygon faces by fans."""
    with source.open() as stream:
        if stream.readline().strip() != "ply":
            raise ValueError("not a PLY file")
        if stream.readline().strip() != "format ascii 1.0":
            raise ValueError("only ASCII PLY version 1.0 is supported")
        vertices = faces = None
        while True:
            line = stream.readline()
            if not line:
                raise ValueError("unterminated PLY header")
            fields = line.split()
            if fields[:2] == ["element", "vertex"]:
                vertices = int(fields[2])
            elif fields[:2] == ["element", "face"]:
                faces = int(fields[2])
            elif fields and fields[0] == "end_header":
                break
        if vertices is None or faces is None:
            raise ValueError("PLY header lacks vertex or face counts")
        vertex_lines = [stream.readline() for _ in range(vertices)]
        if any(not line for line in vertex_lines):
            raise ValueError("truncated PLY vertex block")
        triangles: list[tuple[int, int, int]] = []
        polygon_histogram: Counter[int] = Counter()
        for _ in range(faces):
            fields = stream.readline().split()
            if not fields:
                raise ValueError("truncated PLY face block")
            count = int(fields[0])
            indices = [int(value) for value in fields[1:]]
            if len(indices) != count or count < 3:
                raise ValueError("invalid PLY polygon")
            polygon_histogram[count] += 1
            triangles.extend(
                (indices[0], indices[index], indices[index + 1])
                for index in range(1, count - 1)
            )
    with destination.open("w") as stream:
        stream.write(f"OFF\n{vertices} {len(triangles)} 0\n")
        stream.writelines(vertex_lines)
        stream.writelines(f"3 {a} {b} {c}\n" for a, b, c in triangles)
    return {
        "source_vertices": vertices,
        "source_polygons": faces,
        "triangles": len(triangles),
        "polygon_size_histogram": {
            str(size): count for size, count in sorted(polygon_histogram.items())
        },
    }


def run_one(
    source: dict,
    executable: str,
    timeout_seconds: float,
    solver_arguments: tuple[str, ...] = (),
) -> dict:
    path = Path(source["absolute_path"])
    record = {key: value for key, value in source.items() if key != "absolute_path"}
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="reya-native-audit-") as temporary_text:
        temporary = Path(temporary_text)
        solver_input = path
        if path.suffix.lower() == ".ply":
            solver_input = temporary / f"{path.stem}.off"
            try:
                record["conversion"] = convert_ascii_ply_to_off(path, solver_input)
            except (OSError, ValueError) as error:
                record["status"] = "conversion_rejected"
                record["error"] = str(error)
                record["audit_wall_seconds"] = time.perf_counter() - started
                return record
        certificate_path = temporary / "certificate.json"
        command = [
            executable,
            str(solver_input),
            *solver_arguments,
            "--certificate",
            str(certificate_path),
        ]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as error:
            record.update(
                status="timeout",
                return_code=None,
                stdout_tail=(error.stdout or "")[-2000:],
                stderr_tail=(error.stderr or "")[-2000:],
                audit_wall_seconds=time.perf_counter() - started,
            )
            return record
        record["return_code"] = completed.returncode
        record["stdout_tail"] = completed.stdout[-2000:]
        record["stderr_tail"] = completed.stderr[-2000:]
        try:
            certificate = json.loads(
                certificate_path.read_text() if certificate_path.exists() else completed.stdout
            )
        except (OSError, json.JSONDecodeError) as error:
            record["status"] = "process_failed"
            record["error"] = f"missing or malformed certificate: {error}"
            record["audit_wall_seconds"] = time.perf_counter() - started
            return record
        missing = sorted(set(CERTIFICATE_FIELDS) - certificate.keys())
        if missing:
            record["status"] = "certificate_schema_rejected"
            record["missing_certificate_fields"] = missing
        else:
            record["status"] = status(certificate)
        record["certificate"] = certificate
        record["audit_wall_seconds"] = time.perf_counter() - started
        return record


def correspondence_sources(topology_audit: Path) -> tuple[list[dict], Path]:
    payload = json.loads(topology_audit.read_text())
    root = Path(payload["data_root"])
    sources = []
    for item in payload["records"]:
        sources.append(
            {
                "collection": item["collection"],
                "family": item["family"],
                "shape": item["shape"],
                "path": item["path"],
                "absolute_path": str(root / item["path"]),
                "bytes": item["bytes"],
                "sha256": item["sha256"],
                "known_topology": item["topology"],
                "ground_truth": item["ground_truth"],
            }
        )
    return sources, root


def stanford_sources(stanford_directory: Path) -> list[dict]:
    sources = []
    for path in sorted(stanford_directory.glob("*.ply")):
        sources.append(
            {
                "collection": "Stanford",
                "family": "dragon",
                "shape": path.stem,
                "path": str(path),
                "absolute_path": str(path),
                "bytes": path.stat().st_size,
                "sha256": digest(path),
                "known_topology": None,
                "ground_truth": {
                    "type": "none; topology and high-resolution stress test only",
                    "dense": False,
                },
            }
        )
    return sources


def summarize(records: list[dict]) -> dict:
    by_collection = {}
    for collection in sorted({record["collection"] for record in records}):
        chosen = [record for record in records if record["collection"] == collection]
        by_collection[collection] = {
            "meshes": len(chosen),
            "status": dict(sorted(Counter(record["status"] for record in chosen).items())),
            "optimizer_converged": sum(
                bool(record.get("certificate", {}).get("optimizer_converged"))
                for record in chosen
            ),
            "certified": sum(record["status"] == "certified" for record in chosen),
        }
    certificates = [record["certificate"] for record in records if "certificate" in record]
    return {
        "mesh_count": len(records),
        "status": dict(sorted(Counter(record["status"] for record in records).items())),
        "optimizer_converged": sum(certificate["optimizer_converged"] for certificate in certificates),
        "fully_certified": sum(record["status"] == "certified" for record in records),
        "by_collection": by_collection,
        "total_native_wall_seconds": sum(certificate["wall_seconds"] for certificate in certificates),
        "total_audit_wall_seconds": sum(record["audit_wall_seconds"] for record in records),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("topology_audit", type=Path)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--stanford-directory", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=float, default=180.0)
    parser.add_argument("--collection", action="append")
    parser.add_argument("--shape", action="append")
    parser.add_argument(
        "--solver-argument",
        action="append",
        default=[],
        help="repeatable argument passed to every native solver invocation",
    )
    arguments = parser.parse_args()
    if arguments.workers < 1:
        parser.error("--workers must be positive")
    if not arguments.executable.is_file():
        parser.error(f"missing executable: {arguments.executable}")

    sources, data_root = correspondence_sources(arguments.topology_audit)
    if arguments.stanford_directory:
        sources.extend(stanford_sources(arguments.stanford_directory))
    if arguments.collection:
        sources = [source for source in sources if source["collection"] in arguments.collection]
    if arguments.shape:
        expressions = [re.compile(value) for value in arguments.shape]
        sources = [
            source for source in sources
            if any(expression.search(source["shape"]) for expression in expressions)
        ]

    solver_hash = digest(arguments.executable)
    policy = {
        "solver_sha256": solver_hash,
        "timeout_seconds": arguments.timeout_seconds,
        "solver_arguments": arguments.solver_argument,
        "certificate_fields": CERTIFICATE_FIELDS,
    }
    run_key = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()
    checkpoint = arguments.checkpoint or arguments.output.with_suffix(".jsonl")
    source_hashes = {source["path"]: source["sha256"] for source in sources}
    recovered = {}
    if checkpoint.exists():
        for line in checkpoint.read_text().splitlines():
            item = json.loads(line)
            record = item["record"]
            if (
                item.get("run_key") == run_key
                and source_hashes.get(record["path"]) == record.get("sha256")
            ):
                if "certificate" in record:
                    record["status"] = status(record["certificate"])
                recovered[record["path"]] = record
    pending = [source for source in sources if source["path"] not in recovered]
    records = list(recovered.values())
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    def save(record: dict, completed: int) -> None:
        records.append(record)
        with checkpoint.open("a") as stream:
            stream.write(json.dumps({"run_key": run_key, "record": record}) + "\n")
        print(
            f"[{completed}/{len(sources)}] {record['collection']}/{record['shape']}: "
            f"{record['status']}",
            flush=True,
        )

    completed = len(records)
    if arguments.workers == 1:
        for source in pending:
            completed += 1
            save(
                run_one(
                    source,
                    str(arguments.executable),
                    arguments.timeout_seconds,
                    tuple(arguments.solver_argument),
                ),
                completed,
            )
    else:
        # Each task launches the native solver in its own subprocess already.
        # Threads avoid platform semaphore limits while retaining process-level
        # crash and timeout isolation for every mesh.
        with ThreadPoolExecutor(max_workers=arguments.workers) as executor:
            futures = {
                executor.submit(
                    run_one,
                    source,
                    str(arguments.executable),
                    arguments.timeout_seconds,
                    tuple(arguments.solver_argument),
                ): source
                for source in pending
            }
            for future in as_completed(futures):
                completed += 1
                save(future.result(), completed)

    records.sort(key=lambda record: (record["collection"], record["family"], record["shape"]))
    payload = {
        "audit": "REYA native Rivin--Penner uniformizer, all local benchmarks",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(data_root),
        "topology_audit": str(arguments.topology_audit),
        "stanford_directory": str(arguments.stanford_directory) if arguments.stanford_directory else None,
        "solver": {"executable": str(arguments.executable), "sha256": solver_hash},
        "policy": policy,
        "summary": summarize(records),
        "records": records,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
