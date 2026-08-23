#!/usr/bin/env python3
"""Run the hash-pinned, five-pair Full REYA correspondence smoke panel."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any

import numpy as np
import scipy
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.audit_surface_collection import stratified_topology
from benchmarks.benchmark_protocol import (
    MANIFEST_PATH,
    asset_path,
    load_ground_truth,
    load_manifest,
    sha256,
    verify_dataset,
)
from benchmarks.benchmark_tosca_wolf import (
    _off,
    add_edge_geodesic_metrics,
    evaluate_points,
)
from reya import (
    cap_boundary_loops,
    compress_handles,
    normalize_vertex_links,
    register_parameterizations,
    spherical_parameterize,
)
from reya._validation import triangle_areas, validate_closed_genus_zero


ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTED_REPAIRS = {
    "cap_boundaries",
    "compress_handles",
    "normalize_vertex_links",
}


class UnsupportedRepairError(RuntimeError):
    def __init__(self, operation: str) -> None:
        super().__init__(
            f"Full REYA main does not yet implement required repair operation {operation!r}"
        )
        self.operation = operation


def _git_sha() -> str | None:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def _source_tree_sha256() -> str:
    """Bind the runner to all Python algorithm sources, including dirty edits."""
    paths = sorted((ROOT / "reya").glob("*.py"))
    paths.extend(
        [
            ROOT / "benchmarks" / "audit_surface_collection.py",
            ROOT / "benchmarks" / "audit_tosca_off.py",
            ROOT / "benchmarks" / "benchmark_protocol.py",
            ROOT / "benchmarks" / "benchmark_tosca_wolf.py",
            Path(__file__).resolve(),
        ]
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _process_peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def _write_json(path: Path | None, payload: dict) -> str:
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_text(text)
        temporary.replace(path)
    return text


def _canonical_digest(payload: dict) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def build_run_contract(
    manifest: dict,
    manifest_path: Path,
    pair_ids: list[str],
    solver_options: dict,
    metric_options: dict,
    run_mode: str = "stage3_gate",
) -> dict:
    selected = {pair["source"] for pair in manifest["pairs"] if pair["id"] in pair_ids}
    selected.update(
        pair["target"] for pair in manifest["pairs"] if pair["id"] in pair_ids
    )
    return {
        "method": "Full REYA production Python correspondence pipeline",
        "experimental_fast": False,
        "certification_experiment": False,
        "git_sha": _git_sha(),
        "source_tree_sha256": _source_tree_sha256(),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "python_executable": sys.executable,
        "python_executable_sha256": sha256(Path(sys.executable).resolve()),
        "declared_dataset_archive_sha256": manifest["dataset"]["sha256"],
        "input_mesh_sha256": {
            mesh_id: manifest["meshes"][mesh_id]["sha256"]
            for mesh_id in sorted(selected)
        },
        "protocol_asset_sha256": {
            asset_id: asset["sha256"]
            for asset_id, asset in sorted(manifest["protocol_assets"].items())
        },
        "pair_ids": pair_ids,
        "run_mode": run_mode,
        "solver_options": solver_options,
        "metric_options": metric_options,
        "runtime_environment": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "python": platform.python_version(),
            "python_compiler": platform.python_compiler(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }


def _finite_json(value: Any) -> bool:
    if isinstance(value, float):
        return bool(np.isfinite(value))
    if isinstance(value, dict):
        return all(_finite_json(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite_json(item) for item in value)
    return True


def _validate_checkpoint_record(record: Any, pair_id: str) -> None:
    if not isinstance(record, dict) or record.get("pair_id") != pair_id:
        raise ValueError(f"checkpoint record identity does not match pair {pair_id}")
    if record.get("status") not in {"completed", "rejected"}:
        raise ValueError(f"checkpoint record {pair_id} has an invalid status")
    for field in ("failure_stage", "timing", "peak_memory"):
        if field not in record:
            raise ValueError(f"checkpoint record {pair_id} omitted {field}")
    if record["status"] == "completed":
        for field in ("methods", "diagnostics", "quality_gates"):
            if field not in record:
                raise ValueError(f"completed checkpoint record {pair_id} omitted {field}")
    elif not isinstance(record.get("failure"), dict):
        raise ValueError(f"rejected checkpoint record {pair_id} omitted its failure")
    if not _finite_json(record):
        raise ValueError(f"checkpoint record {pair_id} contains a nonfinite value")


def _checkpoint_records(
    path: Path | None,
    run_key: str,
    expected_pair_ids: set[str] | None = None,
) -> dict[str, dict]:
    if path is None or not path.exists():
        return {}
    records: dict[str, dict] = {}
    lines = path.read_text().splitlines()
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            if line_number == len(lines):
                break
            raise ValueError(
                f"checkpoint {path} line {line_number} is not valid JSON"
            ) from None
        if payload.get("run_key") != run_key:
            raise ValueError(
                f"checkpoint {path} line {line_number} has a different run key"
            )
        pair_id = payload.get("pair_id")
        if expected_pair_ids is not None and pair_id not in expected_pair_ids:
            raise ValueError(f"checkpoint {path} contains unselected pair {pair_id}")
        if pair_id in records:
            raise ValueError(f"checkpoint {path} repeats pair {pair_id}")
        record = payload.get("record")
        _validate_checkpoint_record(record, pair_id)
        observed_checksum = payload.get("record_sha256")
        expected_checksum = _canonical_digest(record)
        if observed_checksum != expected_checksum:
            raise ValueError(f"checkpoint record {pair_id} has an invalid checksum")
        records[pair_id] = record
    return records


def _append_checkpoint(path: Path | None, run_key: str, record: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(
        {
            "run_key": run_key,
            "pair_id": record["pair_id"],
            "record_sha256": _canonical_digest(record),
            "record": record,
        },
        sort_keys=True,
        allow_nan=False,
    )
    with path.open("a") as stream:
        stream.write(line + "\n")


def _topology_receipt(vertices: np.ndarray, faces: np.ndarray) -> dict:
    receipt = stratified_topology(vertices, faces)
    receipt.pop("topology_error", None)
    return receipt


def repair_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    operations: list[str],
    repair_policy: dict,
) -> tuple[np.ndarray, np.ndarray, list[dict], dict]:
    """Apply only declared repairs, retaining a raw/repaired audit boundary."""
    original_vertices = np.asarray(vertices, dtype=float)
    current_vertices = original_vertices.copy()
    current_faces = np.asarray(faces, dtype=np.int64).copy()
    receipts: list[dict] = []
    for operation in operations:
        before = _topology_receipt(current_vertices, current_faces)
        started = time.perf_counter()
        if operation not in IMPLEMENTED_REPAIRS:
            raise UnsupportedRepairError(operation)
        if operation == "cap_boundaries":
            limits = repair_policy[operation]
            completion = cap_boundary_loops(
                current_vertices,
                current_faces,
                max_boundary_length_fraction=limits[
                    "max_boundary_length_fraction"
                ],
                max_boundary_edges=limits["max_boundary_edges"],
            )
            current_vertices = completion.vertices
            current_faces = completion.faces
            details = {
                "algorithm": "centroid-boundary-fans-v1",
                "counts": {
                    "boundary_edges": completion.boundary_edges,
                    "boundary_loops": completion.boundary_loops,
                    "added_vertices": completion.added_vertices,
                    "added_faces": completion.added_faces,
                },
                "geometry": {
                    "boundary_length_fraction": completion.boundary_length_fraction,
                    "max_loop_length": completion.max_loop_length,
                },
            }
        elif operation == "normalize_vertex_links":
            limits = repair_policy[operation]
            normalization = normalize_vertex_links(
                current_vertices,
                current_faces,
                max_split_vertices=limits["max_split_vertices"],
                max_link_components=limits["max_link_components"],
            )
            current_vertices = normalization.vertices
            current_faces = normalization.faces
            details = {
                "algorithm": "split-disconnected-link-components-v1",
                "counts": {
                    "affected_original_vertices": len(
                        {split.original_vertex for split in normalization.splits}
                    ),
                    "added_vertices": len(normalization.splits),
                    "reassigned_face_corners": sum(
                        len(split.incident_faces) for split in normalization.splits
                    ),
                    "added_faces": 0,
                    "removed_faces": 0,
                },
                "splits": [
                    {
                        "original_vertex": split.original_vertex,
                        "repaired_vertex": split.repaired_vertex,
                        "incident_faces": list(split.incident_faces),
                        "link_neighbors": list(split.link_neighbors),
                    }
                    for split in normalization.splits
                ],
            }
        elif operation == "compress_handles":
            limits = repair_policy[operation]
            compression = compress_handles(
                current_vertices,
                current_faces,
                max_handles=limits["max_handles"],
                max_generator_cycle_edges=limits[
                    "max_generator_cycle_edges"
                ],
                max_cut_boundary_length_fraction=limits[
                    "max_cut_boundary_length_fraction"
                ],
            )
            current_vertices = compression.vertices
            current_faces = compression.faces
            details = {
                "algorithm": "tree-cotree-cut-and-cap-v1",
                "tree_root_vertex": 0,
                "generator_candidates": [
                    {
                        "generator_edge": list(candidate.generator_edge),
                        "cycle_vertices": list(candidate.vertices),
                        "cycle_edges": len(candidate.vertices),
                        "cycle_length": candidate.length,
                    }
                    for candidate in compression.generator_candidates
                ],
                "selected_cycle": {
                    "generator_edge": list(
                        compression.selected_cycle.generator_edge
                    ),
                    "vertices": list(compression.selected_cycle.vertices),
                    "edges": len(compression.selected_cycle.vertices),
                    "length": compression.selected_cycle.length,
                    "duplicated_vertices": list(
                        compression.duplicated_cycle_vertices
                    ),
                },
                "counts": {
                    "cut_boundary_edges": compression.cut_boundary_edges,
                    "cut_boundary_loops": compression.cut_boundary_loops,
                    "added_vertices": compression.added_vertices,
                    "added_faces": compression.added_faces,
                },
                "geometry": {
                    "cut_boundary_length_fraction": (
                        compression.cut_boundary_length_fraction
                    )
                },
            }
        else:  # IMPLEMENTED_REPAIRS and manifest validation make this unreachable.
            raise UnsupportedRepairError(operation)
        original_indices_preserved = np.array_equal(
            current_vertices[: len(original_vertices)], original_vertices
        )
        if not original_indices_preserved:
            raise RuntimeError("boundary completion changed an original vertex index")
        after = _topology_receipt(current_vertices, current_faces)
        receipts.append(
            {
                "operation": operation,
                "seconds": time.perf_counter() - started,
                "original_indices_preserved": True,
                "before": before,
                "after": after,
                **details,
            }
        )
    validate_closed_genus_zero(current_vertices, current_faces)
    return current_vertices, current_faces, receipts, _topology_receipt(
        current_vertices, current_faces
    )


def _parameterization_diagnostics(parameterization: Any) -> dict:
    coverage_error = abs(parameterization.sphere_area - 4.0 * np.pi)
    return {
        "method": parameterization.method,
        "centering_measure": parameterization.centering_measure,
        "centering_samples": parameterization.centering_samples,
        "centering_converged": parameterization.centering.converged,
        "centering_residual": parameterization.centering.residual,
        "centering_min_jacobian_eigenvalue": (
            parameterization.centering.min_jacobian_eigenvalue
        ),
        "minimum_spherical_face_area": parameterization.min_spherical_face_area,
        "locally_injective": parameterization.min_spherical_face_area > 0.0,
        "sphere_area": parameterization.sphere_area,
        "absolute_coverage_error": coverage_error,
        "covers_sphere_once": coverage_error <= 2e-3 * 4.0 * np.pi,
        "anchor_attempts": parameterization.anchor_attempts,
        "flash_initializer": parameterization.flash_initializer,
        "flash_fixed_fraction": parameterization.flash_fixed_fraction,
    }


def _quality_gates(pair: dict, euclidean: dict) -> dict:
    results = []
    for name, threshold in pair.get("quality_gates", {}).items():
        if name == "normalized_euclidean_median_max":
            observed = euclidean["median"]
            passed = observed <= threshold
            relation = "<="
        elif name == "pck_0.10_min":
            observed = euclidean["pck_0.10"]
            passed = observed >= threshold
            relation = ">="
        else:  # validate_manifest prevents this path.
            raise ValueError(f"unknown quality gate {name}")
        results.append(
            {
                "metric": name,
                "observed": observed,
                "relation": relation,
                "threshold": threshold,
                "passed": bool(passed),
            }
        )
    return {"passed": all(result["passed"] for result in results), "checks": results}


def _evaluate_registration(
    result: Any,
    raw_target: np.ndarray,
    raw_target_faces: np.ndarray,
    repaired_target: np.ndarray,
    source_indices: np.ndarray,
    target_indices: np.ndarray,
    geodesic_samples: int,
    skip_geodesic: bool,
) -> tuple[dict, float | None, dict | None]:
    target_truth = raw_target[target_indices]
    area_scale = float(np.sqrt(triangle_areas(raw_target, raw_target_faces).sum()))
    primary_points = repaired_target[result.src_to_dst]
    geometric_points = repaired_target[result.geometric_src_to_dst]
    smooth_points = result.surface_transfer.surface_points
    if smooth_points is None:
        raise RuntimeError("surface transfer omitted target surface points")
    methods = {
        "full_reya_density_vertex": {
            "normalized_euclidean": evaluate_points(
                primary_points, source_indices, target_truth, area_scale
            ),
            "exact_vertex_fraction": float(
                np.mean(result.src_to_dst[source_indices] == target_indices)
            ),
        },
        "sphere_nearest_vertex_ablation": {
            "normalized_euclidean": evaluate_points(
                geometric_points, source_indices, target_truth, area_scale
            ),
            "exact_vertex_fraction": float(
                np.mean(result.geometric_src_to_dst[source_indices] == target_indices)
            ),
        },
        "continuous_surface_transfer_ablation": {
            "normalized_euclidean": evaluate_points(
                smooth_points, source_indices, target_truth, area_scale
            )
        },
    }
    geodesic_seconds = None
    geodesic_policy = None
    if not skip_geodesic:
        raw_tree = cKDTree(raw_target)

        def raw_discrete_indices(prediction: np.ndarray) -> np.ndarray:
            mapped = np.asarray(prediction, dtype=np.int64).copy()
            added = mapped >= len(raw_target)
            if np.any(added):
                mapped[added] = raw_tree.query(repaired_target[mapped[added]])[1]
            return mapped

        index_maps = {
            "full_reya_density_vertex": raw_discrete_indices(result.src_to_dst),
            "sphere_nearest_vertex_ablation": raw_discrete_indices(
                result.geometric_src_to_dst
            ),
            "continuous_surface_transfer_ablation": raw_tree.query(smooth_points)[1].astype(np.int64),
        }
        geodesic_seconds, geodesic_policy = add_edge_geodesic_metrics(
            methods,
            index_maps,
            raw_target,
            raw_target_faces,
            source_indices,
            target_indices,
            area_scale,
            geodesic_samples,
        )
    return methods, geodesic_seconds, geodesic_policy


def _load_pinned_mesh(benchmark_root: Path, mesh_id: str, specification: dict):
    path = asset_path(benchmark_root, specification["path"])
    if path.stat().st_size != specification["bytes"] or sha256(path) != specification["sha256"]:
        raise ValueError(f"pinned mesh {mesh_id} changed after dataset verification")
    return _off(path)


def run_pair(
    benchmark_root: Path,
    manifest: dict,
    pair: dict,
    solver_options: dict,
    metric_options: dict,
) -> dict:
    source_spec = manifest["meshes"][pair["source"]]
    target_spec = manifest["meshes"][pair["target"]]
    record: dict[str, Any] = {
        "pair_id": pair["id"],
        "panel_stratum": pair["panel_stratum"],
        "source": pair["source"],
        "target": pair["target"],
        "source_sha256": source_spec["sha256"],
        "target_sha256": target_spec["sha256"],
        "status": "rejected",
        "failure_stage": None,
    }
    stage = "mesh_loading"
    started = time.perf_counter()
    try:
        raw_source, raw_source_faces = _load_pinned_mesh(
            benchmark_root, pair["source"], source_spec
        )
        raw_target, raw_target_faces = _load_pinned_mesh(
            benchmark_root, pair["target"], target_spec
        )
        record["topology"] = {
            "source": {"raw": _topology_receipt(raw_source, raw_source_faces)},
            "target": {"raw": _topology_receipt(raw_target, raw_target_faces)},
        }

        stage = "ground_truth_loading"
        source_indices, target_indices, ground_truth = load_ground_truth(
            benchmark_root,
            manifest,
            pair,
            raw_source,
            raw_target,
        )
        record["ground_truth"] = ground_truth

        stage = "source_topology_repair"
        source, source_faces, source_repairs, source_repaired_topology = repair_mesh(
            raw_source,
            raw_source_faces,
            source_spec["repair_operations"],
            manifest["repair_policy"],
        )
        record["topology"]["source"].update(
            {"repairs": source_repairs, "repaired": source_repaired_topology}
        )

        stage = "target_topology_repair"
        target, target_faces, target_repairs, target_repaired_topology = repair_mesh(
            raw_target,
            raw_target_faces,
            target_spec["repair_operations"],
            manifest["repair_policy"],
        )
        record["topology"]["target"].update(
            {"repairs": target_repairs, "repaired": target_repaired_topology}
        )

        parameterization_options = {
            "flow_iterations": solver_options["flow_iterations"],
            "step_size": solver_options["step_size"],
            "method": solver_options["parameterization_method"],
            "flash_anchor_trials": solver_options["flash_anchor_trials"],
            "centering_measure": solver_options["centering_measure"],
        }
        stage = "source_uniformization"
        uniformization_started = time.perf_counter()
        source_parameterization = spherical_parameterize(
            source, source_faces, **parameterization_options
        )
        source_uniformization_seconds = time.perf_counter() - uniformization_started
        record.setdefault("timing", {})[
            "source_uniformization_seconds"
        ] = source_uniformization_seconds
        record.setdefault("diagnostics", {})[
            "source_parameterization"
        ] = _parameterization_diagnostics(source_parameterization)

        stage = "target_uniformization"
        uniformization_started = time.perf_counter()
        target_parameterization = spherical_parameterize(
            target, target_faces, **parameterization_options
        )
        target_uniformization_seconds = time.perf_counter() - uniformization_started
        record["timing"][
            "target_uniformization_seconds"
        ] = target_uniformization_seconds
        record["diagnostics"][
            "target_parameterization"
        ] = _parameterization_diagnostics(target_parameterization)

        stage = "registration"
        registration_started = time.perf_counter()
        result = register_parameterizations(
            source_parameterization,
            target_parameterization,
            target,
            feature_weight=solver_options["feature_weight"],
            correspondence_feature_weight=solver_options[
                "correspondence_feature_weight"
            ],
            trim_fraction=solver_options["trim_fraction"],
        )
        registration_seconds = time.perf_counter() - registration_started

        stage = "evaluation"
        methods, geodesic_seconds, geodesic_policy = _evaluate_registration(
            result,
            raw_target,
            raw_target_faces,
            target,
            source_indices,
            target_indices,
            metric_options["geodesic_samples"],
            metric_options["skip_geodesic"],
        )
        alignment = result.alignment
        if alignment is None:
            raise RuntimeError("registration omitted global alignment diagnostics")
        candidate_scores = alignment.candidate_scores
        record["timing"].update(
            {
                "registration_seconds": registration_seconds,
                "edge_geodesic_seconds": geodesic_seconds,
                "pair_elapsed_seconds": time.perf_counter() - started,
            }
        )
        record["diagnostics"].update(
            {
                "alignment": {
                    "orientation_preserving": bool(np.linalg.det(result.rotation) > 0.0),
                    "rotation_determinant": float(np.linalg.det(result.rotation)),
                    "selected_candidate_index": int(np.argmin(candidate_scores)),
                    "candidate_scores": candidate_scores.tolist(),
                    "candidate_margin": alignment.candidate_margin,
                    "source_eigengap": alignment.source_eigengap,
                    "target_eigengap": alignment.target_eigengap,
                },
                "surface_transfer": {
                    "queries_located": len(result.surface_transfer.face_indices),
                    "minimum_barycentric_coordinate": float(
                        np.min(result.surface_transfer.barycentric)
                    ),
                    "maximum_barycentric_sum_error": float(
                        np.max(
                            np.abs(
                                result.surface_transfer.barycentric.sum(axis=1) - 1.0
                            )
                        )
                    ),
                },
            }
        )
        record.update(
            {
                "status": "completed",
                "peak_memory": {
                    "process_peak_rss_bytes": _process_peak_rss_bytes(),
                    "scope": "runner process cumulative maximum through this pair",
                },
                "normalization": "sqrt(raw target surface area)",
                "geodesic_evaluation": geodesic_policy,
                "methods": methods,
                "quality_gates": _quality_gates(
                    pair,
                    methods["full_reya_density_vertex"]["normalized_euclidean"],
                ),
            }
        )
    except Exception as error:
        record["failure_stage"] = stage
        record["failure"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
        if isinstance(error, UnsupportedRepairError):
            record["failure"]["unsupported_repair"] = error.operation
        timing = record.setdefault("timing", {})
        if stage in {"source_uniformization", "target_uniformization"}:
            timing[f"{stage}_seconds"] = time.perf_counter() - uniformization_started
        timing["pair_elapsed_seconds"] = time.perf_counter() - started
        record["peak_memory"] = {
            "process_peak_rss_bytes": _process_peak_rss_bytes(),
            "scope": "runner process cumulative maximum through this pair",
        }
    return record


def main() -> None:
    run_started = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "benchmark_root",
        type=Path,
        help="CorrsBenchmark directory containing Data/ and Results/",
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--pair", action="append", dest="pair_ids")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--geodesic-samples", type=int, default=512)
    parser.add_argument("--skip-geodesic", action="store_true")
    parser.add_argument("--flow-iterations", type=int, default=80)
    parser.add_argument("--step-size", type=float, default=0.1)
    parser.add_argument("--feature-weight", type=float, default=0.25)
    parser.add_argument("--correspondence-feature-weight", type=float, default=1.0)
    parser.add_argument("--trim-fraction", type=float, default=1.0)
    parser.add_argument(
        "--parameterization-method", choices=("flash", "cmcf"), default="flash"
    )
    parser.add_argument("--flash-anchor-trials", type=int, default=8)
    parser.add_argument(
        "--centering-measure",
        choices=("vertex-lumped", "triangle-3", "triangle-7"),
        default="triangle-3",
    )
    arguments = parser.parse_args()
    if arguments.geodesic_samples < 0:
        parser.error("--geodesic-samples must be non-negative")
    if arguments.verify_only and arguments.pair_ids:
        parser.error("--pair cannot be combined with --verify-only")
    if (
        arguments.output is not None
        and arguments.checkpoint is not None
        and arguments.output.resolve() == arguments.checkpoint.resolve()
    ):
        parser.error("--output and --checkpoint must be different files")

    manifest_path = arguments.manifest.resolve()
    preflight_stage = "manifest_validation"
    try:
        manifest = load_manifest(manifest_path)
        available_ids = [pair["id"] for pair in manifest["pairs"]]
        pair_ids = arguments.pair_ids or available_ids
        if len(pair_ids) != len(set(pair_ids)):
            parser.error("--pair cannot repeat a pair ID")
        unknown = sorted(set(pair_ids) - set(available_ids))
        if unknown:
            parser.error(f"unknown pair IDs: {', '.join(unknown)}")
        preflight_stage = "dataset_verification"
        verification_started = time.perf_counter()
        verification = verify_dataset(arguments.benchmark_root, manifest)
        verification_seconds = time.perf_counter() - verification_started
    except Exception as error:
        payload = {
            "benchmark": "full-reya-five-pair-smoke-v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "run_mode": "preflight",
            "summary": {"passed": False},
            "failure_stage": preflight_stage,
            "failure": {"type": type(error).__name__, "message": str(error)},
            "timing": {"total_elapsed_seconds": time.perf_counter() - run_started},
        }
        print(_write_json(arguments.output, payload), end="")
        raise SystemExit(1) from None
    if arguments.verify_only:
        payload = {
            "benchmark": manifest["panel_id"],
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "run_mode": "dataset_verification",
            "manifest_sha256": sha256(manifest_path),
            "dataset_verification": verification,
            "timing": {
                "dataset_verification_seconds": verification_seconds,
                "total_elapsed_seconds": time.perf_counter() - run_started,
            },
        }
        print(_write_json(arguments.output, payload), end="")
        return

    gating_run = pair_ids == available_ids and not arguments.skip_geodesic
    run_mode = "stage3_gate" if gating_run else "diagnostic"
    solver_options = {
        "flow_iterations": arguments.flow_iterations,
        "step_size": arguments.step_size,
        "feature_weight": arguments.feature_weight,
        "correspondence_feature_weight": arguments.correspondence_feature_weight,
        "trim_fraction": arguments.trim_fraction,
        "parameterization_method": arguments.parameterization_method,
        "flash_anchor_trials": arguments.flash_anchor_trials,
        "centering_measure": arguments.centering_measure,
    }
    metric_options = {
        "geodesic_samples": arguments.geodesic_samples,
        "skip_geodesic": arguments.skip_geodesic,
        "normalization": manifest["metric_policy"]["normalization"],
        "edge_geodesic": manifest["metric_policy"]["edge_geodesic"],
    }
    run_contract = build_run_contract(
        manifest,
        manifest_path,
        pair_ids,
        solver_options,
        metric_options,
        run_mode,
    )
    run_key = _canonical_digest(run_contract)
    recovered = _checkpoint_records(arguments.checkpoint, run_key, set(pair_ids))
    pair_by_id = {pair["id"]: pair for pair in manifest["pairs"]}
    records = []
    for pair_id in pair_ids:
        if pair_id in recovered:
            record = dict(recovered[pair_id])
            record["checkpoint_recovered"] = True
        else:
            record = run_pair(
                arguments.benchmark_root,
                manifest,
                pair_by_id[pair_id],
                solver_options,
                metric_options,
            )
            record["checkpoint_recovered"] = False
            _append_checkpoint(arguments.checkpoint, run_key, record)
        records.append(record)

    completed = [record for record in records if record["status"] == "completed"]
    rejected = [record for record in records if record["status"] != "completed"]
    gate_failures = [
        record
        for record in completed
        if not record.get("quality_gates", {}).get("passed", False)
    ]
    selected_checks_passed = not rejected and not gate_failures
    payload = {
        "benchmark": manifest["panel_id"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_mode": run_mode,
        "run_key": run_key,
        "run_contract": run_contract,
        "environment": run_contract["runtime_environment"],
        "dataset_verification": verification,
        "summary": {
            "panel_pairs_declared": len(available_ids),
            "pairs_selected": len(pair_ids),
            "pairs_completed": len(completed),
            "pairs_rejected": len(rejected),
            "quality_gate_failures": len(gate_failures),
            "selected_checks_passed": selected_checks_passed,
            "passed": selected_checks_passed if gating_run else None,
        },
        "timing": {
            "dataset_verification_seconds": verification_seconds,
            "total_elapsed_seconds": time.perf_counter() - run_started,
        },
        "peak_memory": {
            "process_peak_rss_bytes": _process_peak_rss_bytes(),
            "scope": "complete runner process",
        },
        "records": records,
    }
    print(_write_json(arguments.output, payload), end="")
    if rejected or gate_failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
