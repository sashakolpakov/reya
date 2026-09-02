#!/usr/bin/env python3
"""Evaluate REYA on generated BeCoS full-to-full pair folders.

This runner consumes BeCoS output; it does not silently regenerate a different
split.  The official ``corres_01.npy`` convention maps mesh 0 vertices to mesh
1 vertices.  BeCoS partial meshes remain outside REYA's closed-sphere domain
and are rejected with their topology receipt rather than capped implicitly.
Distance evaluation can consume the public evaluator's robust heat matrix or
use an explicitly labelled bounded-memory unique-edge proxy.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.audit_surface_collection import stratified_topology
from benchmarks.benchmark_tosca_wolf import _off, edge_graph
from reya import (
    cap_boundary_loops,
    normalize_canceling_face_pairs,
    normalize_vertex_links,
    register_parameterizations,
    spherical_parameterize,
)
from reya._validation import triangle_areas


THRESHOLDS = np.linspace(0.0, 1.0, 100)
REFERENCE_CONSUMER_COMMIT = "6a86eb09af8805e030fcd77d46e1788daf0b5e43"
REFERENCE_CONSUMER_ROOT = (
    "https://github.com/TWeissberg/chirality/blob/"
    f"{REFERENCE_CONSUMER_COMMIT}"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _one_file(pair_directory: Path, pattern: str) -> Path:
    matches = sorted(pair_directory.glob(pattern))
    if len(matches) != 1:
        raise ValueError(
            f"{pair_directory} must contain exactly one {pattern} file; "
            f"found {len(matches)}"
        )
    return matches[0]


def discover_pairs(
    dataset_root: Path, split: str, requested: list[str] | None = None
) -> list[Path]:
    split_root = dataset_root / split
    if not split_root.is_dir():
        raise FileNotFoundError(f"BeCoS split directory does not exist: {split_root}")
    pairs = [path for path in split_root.iterdir() if path.is_dir()]
    pairs.sort(
        key=lambda path: (
            not path.name.isdigit(),
            int(path.name) if path.name.isdigit() else path.name,
        )
    )
    if requested is None:
        return pairs
    if len(requested) != len(set(requested)):
        raise ValueError("--pair cannot repeat a pair ID")
    by_id = {path.name: path for path in pairs}
    missing = sorted(set(requested) - set(by_id))
    if missing:
        raise ValueError(f"unknown BeCoS {split} pair IDs: {', '.join(missing)}")
    return [by_id[pair_id] for pair_id in requested]


def _load_ground_truth(path: Path, source_count: int, target_count: int) -> np.ndarray:
    ground_truth = np.asarray(np.load(path, allow_pickle=False))
    if ground_truth.ndim != 1:
        raise ValueError(
            "corres_01.npy is barycentric; this runner requires the official "
            "remesh=true full-to-full vertex map"
        )
    if ground_truth.shape != (source_count,):
        raise ValueError(
            f"corres_01.npy has shape {ground_truth.shape}, expected ({source_count},)"
        )
    if not np.issubdtype(ground_truth.dtype, np.integer):
        if not np.all(np.isfinite(ground_truth)) or not np.all(
            ground_truth == np.floor(ground_truth)
        ):
            raise ValueError("corres_01.npy must contain integer target indices")
    ground_truth = ground_truth.astype(np.int64, copy=False)
    if np.any(ground_truth < -1) or np.any(ground_truth >= target_count):
        raise ValueError("corres_01.npy contains an out-of-range target index")
    if not np.any(ground_truth >= 0):
        raise ValueError("corres_01.npy contains no matched source vertices")
    return ground_truth


def _pointwise_edge_geodesics(
    vertices: np.ndarray,
    faces: np.ndarray,
    predicted: np.ndarray,
    truth: np.ndarray,
    *,
    batch_size: int,
) -> np.ndarray:
    """Extract requested edge-geodesics without retaining an n-by-n matrix."""
    if batch_size < 1:
        raise ValueError("geodesic_batch_size must be positive")
    graph = edge_graph(vertices, faces)
    unique_truth, truth_inverse = np.unique(truth, return_inverse=True)
    values = np.empty(len(truth), dtype=float)
    for start in range(0, len(unique_truth), batch_size):
        stop = min(start + batch_size, len(unique_truth))
        distances = np.atleast_2d(
            dijkstra(graph, directed=False, indices=unique_truth[start:stop])
        )
        selected = (truth_inverse >= start) & (truth_inverse < stop)
        rows = truth_inverse[selected] - start
        values[selected] = distances[rows, predicted[selected]]
    if not np.all(np.isfinite(values)):
        raise RuntimeError("target edge graph is disconnected")
    area_scale = float(np.sqrt(triangle_areas(vertices, faces).sum()))
    return values / area_scale


def _pointwise_reference_geodesics(
    path: Path,
    predicted: np.ndarray,
    truth: np.ndarray,
    *,
    target_count: int,
    area_scale: float,
) -> np.ndarray:
    """Read only the requested entries from the public consumer's matrix."""
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            "reference-matrix mode requires PyTorch to read 1_geodesics.pt"
        ) from error
    try:
        matrix = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError as error:
        raise RuntimeError(
            "reference-matrix mode requires torch.load(..., weights_only=True) support"
        ) from error
    if not isinstance(matrix, torch.Tensor) or tuple(matrix.shape) != (
        target_count,
        target_count,
    ):
        raise ValueError(
            "1_geodesics.pt must contain one square target-vertex distance tensor"
        )
    rows = torch.as_tensor(predicted, dtype=torch.long)
    columns = torch.as_tensor(truth, dtype=torch.long)
    values = matrix[rows, columns].detach().cpu().numpy().astype(float, copy=True)
    if np.any(values < 0.0) or not np.all(np.isfinite(values)):
        raise ValueError("1_geodesics.pt contains invalid requested distances")
    return values / area_scale


def becos_metrics(errors: np.ndarray) -> dict[str, Any]:
    values = np.asarray(errors, dtype=float)
    if values.ndim != 1 or len(values) == 0 or not np.all(np.isfinite(values)):
        raise ValueError("BeCoS errors must be a non-empty finite vector")
    curve = np.mean(values[None, :] <= THRESHOLDS[:, None], axis=1)
    # The public BeCoS consumer calls the arithmetic mean over 100 evenly
    # spaced matching-accuracy thresholds its AUC. Retain the mathematical
    # trapezoidal integral separately so the two conventions cannot be mixed.
    auc = float(100.0 * np.mean(curve))
    trapezoidal = float(
        50.0 * np.sum((curve[:-1] + curve[1:]) * np.diff(THRESHOLDS))
    )
    return {
        "normalization": "sqrt(target surface area)",
        "threshold_interval": [0.0, 1.0],
        "threshold_count": len(THRESHOLDS),
        "auc_x100": auc,
        "auc_convention": "mean matching accuracy at 100 linspace thresholds",
        "trapezoidal_auc_x100": trapezoidal,
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "pck_0.01": float(np.mean(values <= 0.01)),
        "pck_0.05": float(np.mean(values <= 0.05)),
        "pck_0.10": float(np.mean(values <= 0.10)),
        "pck_curve": curve.tolist(),
    }


def _refinement_receipt(result: Any) -> dict[str, Any] | None:
    refinement = result.rotation_refinement
    if refinement is None:
        return None
    return {
        "fraction": refinement.fraction,
        "correspondence_count": refinement.correspondence_count,
        "retained_count": refinement.retained_count,
        "descriptor_residual_threshold": refinement.descriptor_residual_threshold,
        "angular_update": refinement.angular_update,
        "initial_candidate_index": refinement.initial_candidate_index,
        "selected_candidate_index": refinement.selected_candidate_index,
        "candidate_scores": (
            None
            if refinement.candidate_scores is None
            else refinement.candidate_scores.tolist()
        ),
        "candidate_refined_rotations": (
            None
            if refinement.candidate_refined_rotations is None
            else refinement.candidate_refined_rotations.tolist()
        ),
        "candidate_margin": refinement.candidate_margin,
        "candidate_angular_updates": (
            None
            if refinement.candidate_angular_updates is None
            else refinement.candidate_angular_updates.tolist()
        ),
        "candidate_angular_medians": (
            None
            if refinement.candidate_angular_medians is None
            else refinement.candidate_angular_medians.tolist()
        ),
        "candidate_forward_unique_fractions": (
            None
            if refinement.candidate_forward_unique_fractions is None
            else refinement.candidate_forward_unique_fractions.tolist()
        ),
        "candidate_reverse_unique_fractions": (
            None
            if refinement.candidate_reverse_unique_fractions is None
            else refinement.candidate_reverse_unique_fractions.tolist()
        ),
        "candidate_mutual_fractions": (
            None
            if refinement.candidate_mutual_fractions is None
            else refinement.candidate_mutual_fractions.tolist()
        ),
        "candidate_cycle_scores": (
            None
            if refinement.candidate_cycle_scores is None
            else refinement.candidate_cycle_scores.tolist()
        ),
        "candidate_cycle_margin": refinement.candidate_cycle_margin,
        "score_measure": refinement.score_measure,
        "selection_policy": refinement.selection_policy,
        "candidate_rescore_margin_threshold": (
            refinement.candidate_rescore_margin_threshold
        ),
        "candidate_recovery_margin_threshold": (
            refinement.candidate_recovery_margin_threshold
        ),
        "candidate_recovery_ratio_threshold": (
            refinement.candidate_recovery_ratio_threshold
        ),
        "candidate_recovery_ratio": refinement.candidate_recovery_ratio,
        "symmetric_cycle_retry_unique_fraction_threshold": (
            refinement.symmetric_cycle_retry_unique_fraction_threshold
        ),
        "pre_retry_selected_candidate_index": (
            refinement.pre_retry_selected_candidate_index
        ),
        "observed_unique_target_fraction": (
            refinement.observed_unique_target_fraction
        ),
        "symmetric_cycle_retry_shared_sampling_eligible": (
            refinement.symmetric_cycle_retry_shared_sampling_eligible
        ),
        "symmetric_cycle_retry_activated": (
            refinement.symmetric_cycle_retry_activated
        ),
        "candidate_surface_edge_scores": (
            None
            if refinement.candidate_surface_edge_scores is None
            else refinement.candidate_surface_edge_scores.tolist()
        ),
        "candidate_surface_procrustes_scores": (
            None
            if refinement.candidate_surface_procrustes_scores is None
            else refinement.candidate_surface_procrustes_scores.tolist()
        ),
        "candidate_surface_sparse_procrustes_scores": (
            None
            if refinement.candidate_surface_sparse_procrustes_scores is None
            else refinement.candidate_surface_sparse_procrustes_scores.tolist()
        ),
        "candidate_surface_area_scores": (
            None
            if refinement.candidate_surface_area_scores is None
            else refinement.candidate_surface_area_scores.tolist()
        ),
        "surface_geometry_guard_edge_tolerance": (
            refinement.surface_geometry_guard_edge_tolerance
        ),
        "surface_geometry_guard_cycle_ratio": (
            refinement.surface_geometry_guard_cycle_ratio
        ),
        "surface_geometry_guard_procrustes_ratio": (
            refinement.surface_geometry_guard_procrustes_ratio
        ),
        "surface_geometry_guard_area_ratio": (
            refinement.surface_geometry_guard_area_ratio
        ),
        "pre_geometry_guard_selected_candidate_index": (
            refinement.pre_geometry_guard_selected_candidate_index
        ),
        "surface_geometry_guard_proposed_candidate_index": (
            refinement.surface_geometry_guard_proposed_candidate_index
        ),
        "surface_geometry_guard_evaluated": (
            refinement.surface_geometry_guard_evaluated
        ),
        "surface_geometry_guard_switched": (
            refinement.surface_geometry_guard_switched
        ),
        "surface_sampling_area_ratio": refinement.surface_sampling_area_ratio,
        "surface_sampling_sparse_procrustes_ratio": (
            refinement.surface_sampling_sparse_procrustes_ratio
        ),
        "surface_sampling_dense_procrustes_ratio": (
            refinement.surface_sampling_dense_procrustes_ratio
        ),
        "surface_sampling_edge_ratio": refinement.surface_sampling_edge_ratio,
        "surface_sampling_cycle_ratio": refinement.surface_sampling_cycle_ratio,
        "pre_surface_sampling_guard_selected_candidate_index": (
            refinement.pre_surface_sampling_guard_selected_candidate_index
        ),
        "surface_sampling_guard_proposed_candidate_index": (
            refinement.surface_sampling_guard_proposed_candidate_index
        ),
        "surface_sampling_guard_evaluated": (
            refinement.surface_sampling_guard_evaluated
        ),
        "surface_sampling_guard_switched": (
            refinement.surface_sampling_guard_switched
        ),
        "surface_collapse_paired_selector_version": (
            refinement.surface_collapse_paired_selector_version
        ),
        "surface_collapse_paired_edge_ratio": (
            refinement.surface_collapse_paired_edge_ratio
        ),
        "surface_collapse_paired_sparse_procrustes_ratio": (
            refinement.surface_collapse_paired_sparse_procrustes_ratio
        ),
        "surface_collapse_paired_dense_procrustes_ratio": (
            refinement.surface_collapse_paired_dense_procrustes_ratio
        ),
        "surface_collapse_paired_area_ratio": (
            refinement.surface_collapse_paired_area_ratio
        ),
        "surface_collapse_paired_cycle_ratio": (
            refinement.surface_collapse_paired_cycle_ratio
        ),
        "pre_surface_collapse_paired_selected_candidate_index": (
            refinement.pre_surface_collapse_paired_selected_candidate_index
        ),
        "surface_collapse_paired_proposed_candidate_index": (
            refinement.surface_collapse_paired_proposed_candidate_index
        ),
        "surface_collapse_paired_evaluated": (
            refinement.surface_collapse_paired_evaluated
        ),
        "surface_collapse_paired_switched": (
            refinement.surface_collapse_paired_switched
        ),
        "surface_collapse_charge_area_selector_version": (
            refinement.surface_collapse_charge_area_selector_version
        ),
        "surface_collapse_charge_area_charge_ratio": (
            refinement.surface_collapse_charge_area_charge_ratio
        ),
        "surface_collapse_charge_area_edge_ratio": (
            refinement.surface_collapse_charge_area_edge_ratio
        ),
        "surface_collapse_charge_area_area_ratio": (
            refinement.surface_collapse_charge_area_area_ratio
        ),
        "surface_collapse_charge_area_cycle_ratio": (
            refinement.surface_collapse_charge_area_cycle_ratio
        ),
        "pre_surface_collapse_charge_area_selected_candidate_index": (
            refinement.pre_surface_collapse_charge_area_selected_candidate_index
        ),
        "surface_collapse_charge_area_proposed_candidate_index": (
            refinement.surface_collapse_charge_area_proposed_candidate_index
        ),
        "surface_collapse_charge_area_evaluated": (
            refinement.surface_collapse_charge_area_evaluated
        ),
        "surface_collapse_charge_area_switched": (
            refinement.surface_collapse_charge_area_switched
        ),
        "surface_conflict_rescue_minimum_unique_fraction_threshold": (
            refinement.surface_conflict_rescue_minimum_unique_fraction_threshold
        ),
        "surface_conflict_rescue_unique_fraction_threshold": (
            refinement.surface_conflict_rescue_unique_fraction_threshold
        ),
        "surface_conflict_rescue_shared_sampling_eligible": (
            refinement.surface_conflict_rescue_shared_sampling_eligible
        ),
        "surface_conflict_rescue_observed_unique_target_fraction": (
            refinement.surface_conflict_rescue_observed_unique_target_fraction
        ),
        "candidate_surface_intrinsic_edge_scores": (
            None
            if refinement.candidate_surface_intrinsic_edge_scores is None
            else refinement.candidate_surface_intrinsic_edge_scores.tolist()
        ),
        "candidate_surface_one_ring_metric_scores": (
            None
            if refinement.candidate_surface_one_ring_metric_scores is None
            else refinement.candidate_surface_one_ring_metric_scores.tolist()
        ),
        "candidate_symmetric_descriptor_residual_scores": (
            None
            if refinement.candidate_symmetric_descriptor_residual_scores is None
            else refinement.candidate_symmetric_descriptor_residual_scores.tolist()
        ),
        "candidate_conflict_surface_edge_scores": (
            None
            if refinement.candidate_conflict_surface_edge_scores is None
            else refinement.candidate_conflict_surface_edge_scores.tolist()
        ),
        "candidate_conflict_surface_procrustes_scores": (
            None
            if refinement.candidate_conflict_surface_procrustes_scores is None
            else refinement.candidate_conflict_surface_procrustes_scores.tolist()
        ),
        "candidate_conflict_surface_sparse_procrustes_scores": (
            None
            if refinement.candidate_conflict_surface_sparse_procrustes_scores
            is None
            else refinement.candidate_conflict_surface_sparse_procrustes_scores.tolist()
        ),
        "candidate_surface_conflict_unique_target_fractions": (
            None
            if refinement.candidate_surface_conflict_unique_target_fractions
            is None
            else refinement.candidate_surface_conflict_unique_target_fractions.tolist()
        ),
        "surface_conflict_intrinsic_edge_ratio": (
            refinement.surface_conflict_intrinsic_edge_ratio
        ),
        "surface_conflict_descriptor_disagreement_ratio": (
            refinement.surface_conflict_descriptor_disagreement_ratio
        ),
        "surface_conflict_angular_ratio": refinement.surface_conflict_angular_ratio,
        "surface_conflict_surface_edge_ratio": (
            refinement.surface_conflict_surface_edge_ratio
        ),
        "surface_consensus_intrinsic_edge_ratio": (
            refinement.surface_consensus_intrinsic_edge_ratio
        ),
        "surface_consensus_descriptor_ratio": (
            refinement.surface_consensus_descriptor_ratio
        ),
        "surface_consensus_angular_ratio": (
            refinement.surface_consensus_angular_ratio
        ),
        "surface_consensus_surface_edge_ratio": (
            refinement.surface_consensus_surface_edge_ratio
        ),
        "surface_consensus_sparse_procrustes_ratio": (
            refinement.surface_consensus_sparse_procrustes_ratio
        ),
        "surface_consensus_dense_procrustes_ratio": (
            refinement.surface_consensus_dense_procrustes_ratio
        ),
        "surface_conflict_selector_version": (
            refinement.surface_conflict_selector_version
        ),
        "surface_conflict_v1_path": refinement.surface_conflict_v1_path,
        "surface_conflict_v1_raw_paths": list(
            refinement.surface_conflict_v1_raw_paths
        ),
        "surface_conflict_v2_path": refinement.surface_conflict_v2_path,
        "surface_conflict_v2_raw_paths": list(
            refinement.surface_conflict_v2_raw_paths
        ),
        "surface_conflict_balanced_descriptor_ratio": (
            refinement.surface_conflict_balanced_descriptor_ratio
        ),
        "surface_conflict_balanced_sparse_procrustes_ratio": (
            refinement.surface_conflict_balanced_sparse_procrustes_ratio
        ),
        "surface_conflict_balanced_dense_procrustes_ratio": (
            refinement.surface_conflict_balanced_dense_procrustes_ratio
        ),
        "surface_conflict_strong_dense_one_ring_ratio": (
            refinement.surface_conflict_strong_dense_one_ring_ratio
        ),
        "surface_conflict_strong_dense_descriptor_ratio": (
            refinement.surface_conflict_strong_dense_descriptor_ratio
        ),
        "surface_conflict_strong_dense_procrustes_ratio": (
            refinement.surface_conflict_strong_dense_procrustes_ratio
        ),
        "surface_conflict_minimum_unique_target_ratio": (
            refinement.surface_conflict_minimum_unique_target_ratio
        ),
        "surface_conflict_observed_unique_target_ratio": (
            refinement.surface_conflict_observed_unique_target_ratio
        ),
        "pre_surface_conflict_rescue_selected_candidate_index": (
            refinement.pre_surface_conflict_rescue_selected_candidate_index
        ),
        "surface_conflict_rescue_proposed_candidate_index": (
            refinement.surface_conflict_rescue_proposed_candidate_index
        ),
        "surface_conflict_rescue_path": refinement.surface_conflict_rescue_path,
        "surface_conflict_rescue_evaluated": (
            refinement.surface_conflict_rescue_evaluated
        ),
        "surface_conflict_rescue_switched": (
            refinement.surface_conflict_rescue_switched
        ),
        "pre_collection_sign_selected_candidate_index": (
            refinement.pre_collection_sign_selected_candidate_index
        ),
        "collection_sign_selected_candidate_index": (
            refinement.collection_sign_selected_candidate_index
        ),
        "collection_sign_selection_reason": (
            refinement.collection_sign_selection_reason
        ),
        "collection_sign_switched": refinement.collection_sign_switched,
    }


def _prepare_full_shape(
    vertices: np.ndarray,
    faces: np.ndarray,
    raw_topology: dict[str, Any],
    *,
    allow_boundary_caps: bool,
    allow_singularity_repairs: bool,
    max_boundary_length_fraction: float,
    max_boundary_edges: int,
    max_canceling_face_pairs: int,
    max_apex_base_distance_fraction: float,
    max_split_vertices: int,
    max_link_components: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any] | None, dict[str, Any]]:
    if raw_topology["closed_genus_zero"]:
        return vertices, faces, None, raw_topology

    repaired_vertices = vertices
    repaired_faces = faces
    repaired_topology = raw_topology
    repairs: list[dict[str, Any]] = []

    if allow_singularity_repairs and repaired_topology["nonmanifold_edges"] > 0:
        normalization = normalize_canceling_face_pairs(
            repaired_vertices,
            repaired_faces,
            max_face_pairs=max_canceling_face_pairs,
            max_apex_base_distance_fraction=max_apex_base_distance_fraction,
        )
        repaired_vertices = normalization.vertices
        repaired_faces = normalization.faces
        if not np.array_equal(repaired_vertices[: len(vertices)], vertices):
            raise RuntimeError("canceling-face repair changed original BeCoS vertex indices")
        repairs.append(
            {
                "operation": "normalize_canceling_face_pairs",
                "algorithm": (
                    "remove each isolated opposite-winding triangle pair and reuse "
                    "its apex to split the two legitimate base-edge faces"
                ),
                "original_indices_preserved": True,
                "vertex_count_preserved": True,
                "face_count_preserved": True,
                "repairs": [
                    {
                        "removed_faces": list(repair.removed_faces),
                        "apex_vertex": repair.apex_vertex,
                        "base_edge": list(repair.base_edge),
                        "split_faces": list(repair.split_faces),
                        "apex_base_distance_fraction": (
                            repair.apex_base_distance_fraction
                        ),
                    }
                    for repair in normalization.repairs
                ],
                "limits": {
                    "max_canceling_face_pairs": max_canceling_face_pairs,
                    "max_apex_base_distance_fraction": (
                        max_apex_base_distance_fraction
                    ),
                },
            }
        )
        repaired_topology = stratified_topology(repaired_vertices, repaired_faces)

    can_split_links = (
        allow_singularity_repairs
        and repaired_topology["nonmanifold_edges"] == 0
        and repaired_topology["boundary_edges"] == 0
        and repaired_topology["disconnected_vertex_links"] > 0
    )
    if can_split_links:
        normalization = normalize_vertex_links(
            repaired_vertices,
            repaired_faces,
            max_split_vertices=max_split_vertices,
            max_link_components=max_link_components,
        )
        repaired_vertices = normalization.vertices
        repaired_faces = normalization.faces
        if not np.array_equal(repaired_vertices[: len(vertices)], vertices):
            raise RuntimeError("vertex-link repair changed original BeCoS vertex indices")
        repairs.append(
            {
                "operation": "normalize_vertex_links",
                "algorithm": (
                    "duplicate a singular vertex for each smaller disconnected "
                    "cyclic link component"
                ),
                "original_indices_preserved": True,
                "face_count_preserved": True,
                "added_vertices": len(normalization.vertices) - len(vertices),
                "splits": [
                    {
                        "original_vertex": split.original_vertex,
                        "repaired_vertex": split.repaired_vertex,
                        "incident_faces": list(split.incident_faces),
                        "link_neighbors": list(split.link_neighbors),
                    }
                    for split in normalization.splits
                ],
                "limits": {
                    "max_split_vertices": max_split_vertices,
                    "max_link_components": max_link_components,
                },
            }
        )
        repaired_topology = stratified_topology(repaired_vertices, repaired_faces)

    if repaired_topology["closed_genus_zero"]:
        receipt = repairs[0] if len(repairs) == 1 else {
            "operation": "bounded_remesh_defect_pipeline",
            "original_indices_preserved": True,
            "steps": repairs,
        }
        return repaired_vertices, repaired_faces, receipt, repaired_topology

    requirements = repaired_topology["repair_requirements"]
    boundary_only = (
        requirements["boundary_surgery"]
        and not requirements["vertex_surgery"]
        and requirements["compression_disc_surgery"] is False
    )
    if not allow_boundary_caps or not boundary_only:
        raise ValueError(
            "shape is outside Full REYA's declared closed-sphere domain and has "
            "no enabled bounded full-shape adapter"
        )
    completion = cap_boundary_loops(
        repaired_vertices,
        repaired_faces,
        max_boundary_length_fraction=max_boundary_length_fraction,
        max_boundary_edges=max_boundary_edges,
    )
    repaired_topology = stratified_topology(completion.vertices, completion.faces)
    if not repaired_topology["closed_genus_zero"]:
        raise RuntimeError("bounded boundary completion did not produce a closed sphere")
    if not np.array_equal(completion.vertices[: len(vertices)], vertices):
        raise RuntimeError("boundary completion changed original BeCoS vertex indices")
    repairs.append(
        {
            "operation": "cap_boundaries",
            "algorithm": "one centroid fan per oriented boundary loop",
            "original_indices_preserved": True,
            "boundary_edges": completion.boundary_edges,
            "boundary_loops": completion.boundary_loops,
            "added_vertices": completion.added_vertices,
            "added_faces": completion.added_faces,
            "boundary_length_fraction": completion.boundary_length_fraction,
            "max_loop_length": completion.max_loop_length,
            "limits": {
                "max_boundary_length_fraction": max_boundary_length_fraction,
                "max_boundary_edges": max_boundary_edges,
            },
        }
    )
    receipt = repairs[0] if len(repairs) == 1 else {
        "operation": "bounded_remesh_defect_pipeline",
        "original_indices_preserved": True,
        "steps": repairs,
    }
    return completion.vertices, completion.faces, receipt, repaired_topology


def run_pair(
    pair_directory: Path,
    *,
    parameterization_options: dict[str, Any],
    registration_options: dict[str, Any],
    skip_geodesic: bool = False,
    geodesic_mode: str = "edge-graph",
    geodesic_batch_size: int = 128,
    allow_boundary_caps: bool = True,
    allow_singularity_repairs: bool = True,
    max_boundary_length_fraction: float = 0.25,
    max_boundary_edges: int = 512,
    max_canceling_face_pairs: int = 8,
    max_apex_base_distance_fraction: float = 0.01,
    max_split_vertices: int = 8,
    max_link_components: int = 4,
) -> dict[str, Any]:
    if geodesic_mode not in {"edge-graph", "reference-matrix"}:
        raise ValueError("geodesic_mode must be 'edge-graph' or 'reference-matrix'")
    started = time.perf_counter()
    stage = "pair_discovery"
    record: dict[str, Any] = {"pair_id": pair_directory.name}
    try:
        source_path = _one_file(pair_directory, "0_*.off")
        target_path = _one_file(pair_directory, "1_*.off")
        truth_path = _one_file(pair_directory, "corres_01.npy")
        record["assets"] = {
            "source": {"file": source_path.name, "sha256": _sha256(source_path)},
            "target": {"file": target_path.name, "sha256": _sha256(target_path)},
            "ground_truth": {"file": truth_path.name, "sha256": _sha256(truth_path)},
        }
        reference_geodesic_path = pair_directory / "1_geodesics.pt"
        if not skip_geodesic and geodesic_mode == "reference-matrix":
            if not reference_geodesic_path.is_file():
                raise FileNotFoundError(
                    f"reference geodesic matrix does not exist: {reference_geodesic_path}"
                )
            record["assets"]["target_geodesic_matrix"] = {
                "file": reference_geodesic_path.name,
                "sha256": _sha256(reference_geodesic_path),
            }

        stage = "mesh_loading"
        source_vertices, source_faces = _off(source_path)
        target_vertices, target_faces = _off(target_path)
        ground_truth = _load_ground_truth(
            truth_path, len(source_vertices), len(target_vertices)
        )

        stage = "topology_audit"
        source_topology = stratified_topology(source_vertices, source_faces)
        target_topology = stratified_topology(target_vertices, target_faces)
        record["topology"] = {
            "source": {"raw": source_topology},
            "target": {"raw": target_topology},
        }
        (
            parameterization_source_vertices,
            parameterization_source_faces,
            source_repair,
            repaired_source_topology,
        ) = _prepare_full_shape(
            source_vertices,
            source_faces,
            source_topology,
            allow_boundary_caps=allow_boundary_caps,
            allow_singularity_repairs=allow_singularity_repairs,
            max_boundary_length_fraction=max_boundary_length_fraction,
            max_boundary_edges=max_boundary_edges,
            max_canceling_face_pairs=max_canceling_face_pairs,
            max_apex_base_distance_fraction=max_apex_base_distance_fraction,
            max_split_vertices=max_split_vertices,
            max_link_components=max_link_components,
        )
        (
            parameterization_target_vertices,
            parameterization_target_faces,
            target_repair,
            repaired_target_topology,
        ) = _prepare_full_shape(
            target_vertices,
            target_faces,
            target_topology,
            allow_boundary_caps=allow_boundary_caps,
            allow_singularity_repairs=allow_singularity_repairs,
            max_boundary_length_fraction=max_boundary_length_fraction,
            max_boundary_edges=max_boundary_edges,
            max_canceling_face_pairs=max_canceling_face_pairs,
            max_apex_base_distance_fraction=max_apex_base_distance_fraction,
            max_split_vertices=max_split_vertices,
            max_link_components=max_link_components,
        )
        record["topology"] = {
            "source": {
                "raw": source_topology,
                "repair": source_repair,
                "repaired": repaired_source_topology,
            },
            "target": {
                "raw": target_topology,
                "repair": target_repair,
                "repaired": repaired_target_topology,
            },
        }

        stage = "source_uniformization"
        clock = time.perf_counter()
        source = spherical_parameterize(
            parameterization_source_vertices,
            parameterization_source_faces,
            **parameterization_options,
        )
        record.setdefault("timing", {})["source_uniformization_seconds"] = (
            time.perf_counter() - clock
        )

        stage = "target_uniformization"
        clock = time.perf_counter()
        target = spherical_parameterize(
            parameterization_target_vertices,
            parameterization_target_faces,
            **parameterization_options,
        )
        record["timing"]["target_uniformization_seconds"] = time.perf_counter() - clock

        stage = "registration"
        clock = time.perf_counter()
        result = register_parameterizations(
            source,
            target,
            parameterization_target_vertices,
            src_vertices=parameterization_source_vertices,
            compute_surface_transfer=False,
            **registration_options,
        )
        record["timing"]["registration_seconds"] = time.perf_counter() - clock

        valid = ground_truth >= 0
        truth = ground_truth[valid]
        predicted_repaired = result.src_to_dst[: len(source_vertices)][valid]
        repaired_to_raw_target = np.arange(
            len(parameterization_target_vertices), dtype=np.int64
        )
        if len(parameterization_target_vertices) > len(target_vertices):
            repaired_to_raw_target[len(target_vertices) :] = cKDTree(
                target_vertices
            ).query(parameterization_target_vertices[len(target_vertices) :])[1]
        predicted = repaired_to_raw_target[predicted_repaired]
        area_scale = float(np.sqrt(triangle_areas(target_vertices, target_faces).sum()))
        euclidean = (
            np.linalg.norm(target_vertices[predicted] - target_vertices[truth], axis=1)
            / area_scale
        )
        record["evaluation"] = {
            "direction": "mesh 0 to mesh 1 (corres_01.npy)",
            "source_vertices": len(source_vertices),
            "target_vertices": len(target_vertices),
            "matched_queries": int(np.count_nonzero(valid)),
            "unmatched_queries": int(np.count_nonzero(~valid)),
            "unique_predicted_target_vertices": int(len(np.unique(predicted))),
            "unique_predicted_target_fraction": float(
                len(np.unique(predicted)) / len(predicted)
            ),
            "exact_vertex_fraction": float(np.mean(predicted == truth)),
            "normalized_euclidean": {
                "mean": float(np.mean(euclidean)),
                "median": float(np.median(euclidean)),
                "pck_0.10": float(np.mean(euclidean <= 0.10)),
            },
        }

        if not skip_geodesic:
            stage = "target_geodesics"
            clock = time.perf_counter()
            if geodesic_mode == "reference-matrix":
                errors = _pointwise_reference_geodesics(
                    reference_geodesic_path,
                    predicted,
                    truth,
                    target_count=len(target_vertices),
                    area_scale=area_scale,
                )
            else:
                errors = _pointwise_edge_geodesics(
                    target_vertices,
                    target_faces,
                    predicted,
                    truth,
                    batch_size=geodesic_batch_size,
                )
            record["timing"]["geodesic_seconds"] = time.perf_counter() - clock
            record["evaluation"]["normalized_geodesic"] = becos_metrics(errors)
            record["evaluation"]["normalized_geodesic"]["distance_mode"] = (
                geodesic_mode
            )

        alignment = result.alignment
        if alignment is None:
            raise RuntimeError("registration omitted alignment diagnostics")
        record["diagnostics"] = {
            "alignment_candidate": alignment.selected_candidate_index,
            "alignment_candidate_margin": alignment.candidate_margin,
            "alignment_candidate_signs": alignment.candidate_signs.tolist(),
            "rotation_refinement": _refinement_receipt(result),
            "surface_transfer_computed": result.surface_transfer is not None,
            "source_minimum_spherical_face_area": source.min_spherical_face_area,
            "target_minimum_spherical_face_area": target.min_spherical_face_area,
            "source_flash_initializer": source.flash_initializer,
            "target_flash_initializer": target.flash_initializer,
            "source_flash_fixed_fraction": source.flash_fixed_fraction,
            "target_flash_fixed_fraction": target.flash_fixed_fraction,
            "source_flash_anchor_attempts": source.anchor_attempts,
            "target_flash_anchor_attempts": target.anchor_attempts,
            "repaired_source_vertices": len(parameterization_source_vertices),
            "repaired_target_vertices": len(parameterization_target_vertices),
        }
        record["status"] = "completed"
    except Exception as error:
        record["status"] = "rejected"
        record["failure_stage"] = stage
        record["failure"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
    record.setdefault("timing", {})["pair_elapsed_seconds"] = time.perf_counter() - started
    return record


def summarize(records: list[dict[str, Any]], *, geodesic_requested: bool) -> dict[str, Any]:
    completed = [record for record in records if record["status"] == "completed"]
    rejected = [record for record in records if record["status"] == "rejected"]
    summary: dict[str, Any] = {
        "requested_pairs": len(records),
        "completed_pairs": len(completed),
        "rejected_pairs": len(rejected),
        "passed": len(records) > 0 and not rejected,
    }
    if geodesic_requested and completed:
        metrics = [
            record["evaluation"]["normalized_geodesic"] for record in completed
        ]
        summary["macro_pair_auc_x100"] = float(
            np.mean([metric["auc_x100"] for metric in metrics])
        )
        counts = np.asarray(
            [record["evaluation"]["matched_queries"] for record in completed], dtype=float
        )
        curves = np.asarray([metric["pck_curve"] for metric in metrics])
        pooled_curve = np.average(curves, axis=0, weights=counts)
        summary["query_weighted_auc_x100"] = float(
            100.0 * np.mean(pooled_curve)
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", type=Path, help="generated BeCoS output root")
    parser.add_argument("--split", choices=("train", "test", "val"), default="test")
    parser.add_argument("--pair", action="append", dest="pair_ids")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-geodesic", action="store_true")
    parser.add_argument(
        "--geodesic-mode",
        choices=("edge-graph", "reference-matrix"),
        default="edge-graph",
        help=(
            "use the bounded-memory edge proxy or consume the public evaluator's "
            "precomputed 1_geodesics.pt robust heat matrix"
        ),
    )
    parser.add_argument("--geodesic-batch-size", type=int, default=128)
    parser.add_argument(
        "--no-cap-full-shape-boundaries",
        action="store_true",
        help="reject even bounded boundary-only defects in full-to-full meshes",
    )
    parser.add_argument(
        "--no-repair-full-shape-remesh-singularities",
        action="store_true",
        help=(
            "reject exact canceling-face and disconnected-link artifacts in "
            "full-to-full remeshes"
        ),
    )
    parser.add_argument("--max-boundary-length-fraction", type=float, default=0.25)
    parser.add_argument("--max-boundary-edges", type=int, default=512)
    parser.add_argument("--max-canceling-face-pairs", type=int, default=8)
    parser.add_argument(
        "--max-apex-base-distance-fraction", type=float, default=0.01
    )
    parser.add_argument("--max-split-vertices", type=int, default=8)
    parser.add_argument("--max-link-components", type=int, default=4)
    parser.add_argument("--flow-iterations", type=int, default=80)
    parser.add_argument("--step-size", type=float, default=0.1)
    parser.add_argument("--feature-weight", type=float, default=0.25)
    parser.add_argument("--correspondence-feature-weight", type=float, default=1.0)
    parser.add_argument("--trim-fraction", type=float, default=1.0)
    parser.add_argument("--rotation-refinement-fraction", type=float, default=0.7)
    parser.add_argument(
        "--rotation-candidate-rescore-margin", type=float, default=1e-3
    )
    parser.add_argument(
        "--rotation-candidate-rescore-policy",
        choices=("charge", "shared-sampling-cycle"),
        default="charge",
    )
    parser.add_argument(
        "--rotation-candidate-recovery-margin", type=float, default=5e-3
    )
    parser.add_argument(
        "--rotation-candidate-recovery-ratio", type=float, default=0.75
    )
    parser.add_argument(
        "--rotation-symmetric-cycle-retry-unique-fraction",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--rotation-surface-conflict-rescue-unique-fraction",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--alignment-score-mode",
        choices=("nearest", "moments", "hybrid"),
        default="nearest",
    )
    parser.add_argument(
        "--parameterization-method", choices=("flash", "cmcf"), default="flash"
    )
    parser.add_argument("--flash-anchor-trials", type=int, default=8)
    parser.add_argument("--flash-fallback-anchor-trials", type=int, default=8)
    parser.add_argument(
        "--centering-measure",
        choices=("vertex-lumped", "triangle-3", "triangle-7"),
        default="triangle-3",
    )
    arguments = parser.parse_args()
    if arguments.geodesic_batch_size < 1:
        parser.error("--geodesic-batch-size must be positive")
    if arguments.flash_anchor_trials < 1:
        parser.error("--flash-anchor-trials must be positive")
    if arguments.flash_fallback_anchor_trials < 1:
        parser.error("--flash-fallback-anchor-trials must be positive")
    if arguments.max_boundary_edges < 1 or arguments.max_boundary_length_fraction <= 0:
        parser.error("boundary-repair limits must be positive")
    if (
        arguments.max_canceling_face_pairs < 1
        or arguments.max_apex_base_distance_fraction <= 0
        or arguments.max_split_vertices < 1
        or arguments.max_link_components < 2
    ):
        parser.error("remesh-singularity repair limits are invalid")
    if not (
        arguments.rotation_refinement_fraction == 0.0
        or 0.0 < arguments.rotation_refinement_fraction <= 1.0
    ):
        parser.error("--rotation-refinement-fraction must be zero or in (0, 1]")
    if arguments.rotation_candidate_rescore_margin < 0.0:
        parser.error("--rotation-candidate-rescore-margin must be non-negative")
    if arguments.rotation_candidate_recovery_margin < 0.0:
        parser.error("--rotation-candidate-recovery-margin must be non-negative")
    if not 0.0 < arguments.rotation_candidate_recovery_ratio <= 1.0:
        parser.error("--rotation-candidate-recovery-ratio must be in (0, 1]")
    if not (
        0.0
        <= arguments.rotation_symmetric_cycle_retry_unique_fraction
        <= 1.0
    ):
        parser.error(
            "--rotation-symmetric-cycle-retry-unique-fraction must be in [0, 1]"
        )
    if not (
        0.0
        <= arguments.rotation_surface_conflict_rescue_unique_fraction
        <= 1.0
    ):
        parser.error(
            "--rotation-surface-conflict-rescue-unique-fraction must be in [0, 1]"
        )
    if (
        arguments.rotation_surface_conflict_rescue_unique_fraction > 0.0
        and arguments.rotation_surface_conflict_rescue_unique_fraction
        < arguments.rotation_symmetric_cycle_retry_unique_fraction
    ):
        parser.error(
            "surface conflict rescue coverage must not be below symmetric retry "
            "coverage"
        )

    started = time.perf_counter()
    try:
        pairs = discover_pairs(arguments.dataset_root, arguments.split, arguments.pair_ids)
    except Exception as error:
        parser.error(str(error))
    parameterization_options = {
        "flow_iterations": arguments.flow_iterations,
        "step_size": arguments.step_size,
        "method": arguments.parameterization_method,
        "flash_anchor_trials": arguments.flash_anchor_trials,
        "flash_fallback_anchor_trials": arguments.flash_fallback_anchor_trials,
        "centering_measure": arguments.centering_measure,
    }
    registration_options = {
        "feature_weight": arguments.feature_weight,
        "correspondence_feature_weight": arguments.correspondence_feature_weight,
        "trim_fraction": arguments.trim_fraction,
        "alignment_score_mode": arguments.alignment_score_mode,
        "rotation_refinement_fraction": arguments.rotation_refinement_fraction,
        "rotation_candidate_rescore_margin": (
            arguments.rotation_candidate_rescore_margin
        ),
        "rotation_candidate_rescore_policy": (
            arguments.rotation_candidate_rescore_policy
        ),
        "rotation_candidate_recovery_margin": (
            arguments.rotation_candidate_recovery_margin
        ),
        "rotation_candidate_recovery_ratio": (
            arguments.rotation_candidate_recovery_ratio
        ),
        "rotation_symmetric_cycle_retry_unique_fraction": (
            arguments.rotation_symmetric_cycle_retry_unique_fraction
        ),
        "rotation_surface_conflict_rescue_unique_fraction": (
            arguments.rotation_surface_conflict_rescue_unique_fraction
        ),
    }
    records = []
    for completed, pair in enumerate(pairs, start=1):
        record = run_pair(
            pair,
            parameterization_options=parameterization_options,
            registration_options=registration_options,
            skip_geodesic=arguments.skip_geodesic,
            geodesic_mode=arguments.geodesic_mode,
            geodesic_batch_size=arguments.geodesic_batch_size,
            allow_boundary_caps=not arguments.no_cap_full_shape_boundaries,
            allow_singularity_repairs=(
                not arguments.no_repair_full_shape_remesh_singularities
            ),
            max_boundary_length_fraction=arguments.max_boundary_length_fraction,
            max_boundary_edges=arguments.max_boundary_edges,
            max_canceling_face_pairs=arguments.max_canceling_face_pairs,
            max_apex_base_distance_fraction=(
                arguments.max_apex_base_distance_fraction
            ),
            max_split_vertices=arguments.max_split_vertices,
            max_link_components=arguments.max_link_components,
        )
        records.append(record)
        print(
            f"[{completed}/{len(pairs)}] {arguments.split}/{pair.name}: "
            f"{record['status']}",
            file=sys.stderr,
        )

    payload = {
        "benchmark": "BeCoS generated full-to-full consumer",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(arguments.dataset_root.resolve()),
        "split": arguments.split,
        "scope": (
            "full-to-full meshes; bounded remesh singularities and boundary-only "
            "defects are adapted explicitly, while partial settings remain out "
            "of scope"
        ),
        "metric_policy": {
            "ground_truth": "official corres_01.npy, mesh 0 to mesh 1",
            "distance": (
                "precomputed robust heat matrix generated by the public consumer"
                if arguments.geodesic_mode == "reference-matrix"
                else "bounded-memory shortest path on unique target mesh edges; "
                "proxy for, not identical to, the reference robust heat matrix"
            ),
            "normalization": "sqrt(target surface area)",
            "auc": (
                "mean matching accuracy at 100 linspace thresholds over [0, 1], "
                "reported x100; trapezoidal integral retained separately"
            ),
            "reference_consumer_repository": (
                "https://github.com/TWeissberg/chirality"
            ),
            "reference_consumer_commit": REFERENCE_CONSUMER_COMMIT,
            "reference_consumer": f"{REFERENCE_CONSUMER_ROOT}/chi_3dv.py",
            "reference_geodesic_generator": (
                f"{REFERENCE_CONSUMER_ROOT}/generate_geodesic.py"
            ),
            "geodesic_skipped": arguments.skip_geodesic,
        },
        "options": {
            "parameterization": parameterization_options,
            "registration": registration_options,
            "geodesic_mode": arguments.geodesic_mode,
            "geodesic_batch_size": arguments.geodesic_batch_size,
            "full_shape_boundary_adapter": {
                "enabled": not arguments.no_cap_full_shape_boundaries,
                "max_boundary_length_fraction": arguments.max_boundary_length_fraction,
                "max_boundary_edges": arguments.max_boundary_edges,
            },
            "full_shape_remesh_singularity_adapter": {
                "enabled": (
                    not arguments.no_repair_full_shape_remesh_singularities
                ),
                "max_canceling_face_pairs": arguments.max_canceling_face_pairs,
                "max_apex_base_distance_fraction": (
                    arguments.max_apex_base_distance_fraction
                ),
                "max_split_vertices": arguments.max_split_vertices,
                "max_link_components": arguments.max_link_components,
            },
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "summary": summarize(records, geodesic_requested=not arguments.skip_geodesic),
        "timing": {"total_elapsed_seconds": time.perf_counter() - started},
        "records": records,
    }
    rendered = json.dumps(payload, indent=2) + "\n"
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(rendered)
    print(rendered, end="")
    if not payload["summary"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
