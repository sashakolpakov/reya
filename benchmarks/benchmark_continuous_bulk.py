#!/usr/bin/env python3
"""Run the fixed five-pair experimental continuous-bulk smoke panel.

This runner deliberately has no algorithm switches.  It consumes the exact
production-v2 data protocol, but its receipt and sidecars live in a separate
experimental namespace and are never production evidence.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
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
from typing import Any, Callable

import numpy as np
import scipy
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.audit_surface_collection import stratified_topology
from benchmarks.benchmark_full_reya import (
    _canonical_detail_arrays,
    _query_details_array_metadata,
    _quality_gates,
    _write_deterministic_npz,
    _write_json,
)
from benchmarks.benchmark_protocol import (
    MANIFEST_PATH,
    PANEL_ID,
    asset_path,
    load_ground_truth,
    load_manifest,
    sha256,
    verify_dataset,
)
from benchmarks.benchmark_tosca_wolf import (
    _off,
    add_edge_geodesic_metrics,
    summary,
)
from reya import (
    BULK_CHARGE_SIZE,
    HierarchicalBulkRegistration,
    cap_boundary_loops,
    compress_handles,
    build_bulk_hierarchy,
    normalize_vertex_links,
    sheeted_surface_from_repair,
    uniformize_bulk_hierarchy,
)
from reya import _rivin as _native_rivin
from reya._validation import triangle_areas, validate_closed_genus_zero
from reya.bulk import align_bulk
from reya.bulk_hierarchy import (
    _deduplicated_raw_sheet_locations,
    _gather_transfer,
    _sphere_points_from_original_locations,
    _transfer_hierarchical_points,
)


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ID = "continuous-bulk-intrinsic-five-pair-smoke-v1"
METHOD_ID = "continuous_bulk_surface_transfer"
SIDECAR_SCHEMA_VERSION = 1
FIXED_FACE_BUDGET = 8192
FIXED_GEODESIC_SAMPLES = 512
IMPLEMENTED_REPAIRS = frozenset(
    {"cap_boundaries", "compress_handles", "normalize_vertex_links"}
)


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
    """Bind the receipt to algorithm and protocol sources, including dirty edits."""

    paths = sorted((ROOT / "reya").glob("*.py"))
    paths.extend(
        [
            ROOT / "benchmarks" / "audit_surface_collection.py",
            ROOT / "benchmarks" / "audit_tosca_off.py",
            ROOT / "benchmarks" / "benchmark_full_reya.py",
            ROOT / "benchmarks" / "benchmark_protocol.py",
            ROOT / "benchmarks" / "benchmark_tosca_wolf.py",
            ROOT / "native" / "include" / "reya" / "rivin.hpp",
            ROOT / "native" / "src" / "rivin.cpp",
            ROOT / "native" / "src" / "pybind.cpp",
            ROOT / "native" / "CMakeLists.txt",
            ROOT / "pyproject.toml",
            Path(__file__).resolve(),
        ]
    )
    digest = hashlib.sha256()
    for path in sorted(set(paths)):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _canonical_digest(payload: dict) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _process_peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def _topology_receipt(vertices: np.ndarray, faces: np.ndarray) -> dict:
    receipt = stratified_topology(vertices, faces)
    receipt.pop("topology_error", None)
    return receipt


def _compose_repaired_to_raw(
    current_to_raw: np.ndarray, next_to_current: np.ndarray
) -> np.ndarray:
    """Compose one registered repair map without assigning IDs to closure data."""

    current = np.asarray(current_to_raw, dtype=np.int64)
    local = np.asarray(next_to_current, dtype=np.int64)
    if current.ndim != 1 or local.ndim != 1:
        raise ValueError("repair provenance maps must be one-dimensional")
    if np.any(local < -1) or np.any(local >= len(current)):
        raise ValueError("registered repair returned an invalid local provenance map")
    result = np.full(len(local), -1, dtype=np.int64)
    bound = local >= 0
    result[bound] = current[local[bound]]
    return result


def _repair_sheeted_surface(
    raw_vertices: np.ndarray,
    raw_faces: np.ndarray,
    operations: list[str],
    policy: dict,
) -> tuple[Any, list[dict], dict]:
    """Apply exactly the declared repairs and retain every repaired-to-raw ID."""

    raw_v = np.asarray(raw_vertices, dtype=float)
    raw_f = np.asarray(raw_faces, dtype=np.int64)
    current_v = raw_v.copy()
    current_f = raw_f.copy()
    current_to_raw = np.arange(len(raw_v), dtype=np.int64)
    receipts: list[dict] = []

    for operation in operations:
        if operation not in IMPLEMENTED_REPAIRS:
            raise ValueError(f"continuous-bulk smoke has no registered repair {operation!r}")
        before = _topology_receipt(current_v, current_f)
        started = time.perf_counter()
        if operation == "cap_boundaries":
            limits = policy[operation]
            result = cap_boundary_loops(
                current_v,
                current_f,
                max_boundary_length_fraction=limits[
                    "max_boundary_length_fraction"
                ],
                max_boundary_edges=limits["max_boundary_edges"],
            )
            next_to_current = np.full(len(result.vertices), -1, dtype=np.int64)
            next_to_current[: len(current_v)] = np.arange(len(current_v))
            details = {
                "algorithm": "centroid-boundary-fans-v1",
                "counts": {
                    "boundary_edges": result.boundary_edges,
                    "boundary_loops": result.boundary_loops,
                    "added_vertices": result.added_vertices,
                    "added_faces": result.added_faces,
                },
                "geometry": {
                    "boundary_length_fraction": result.boundary_length_fraction,
                    "max_loop_length": result.max_loop_length,
                },
            }
        elif operation == "normalize_vertex_links":
            limits = policy[operation]
            result = normalize_vertex_links(
                current_v,
                current_f,
                max_split_vertices=limits["max_split_vertices"],
                max_link_components=limits["max_link_components"],
            )
            next_to_current = result.repaired_to_original
            details = {
                "algorithm": "split-disconnected-link-components-v1",
                "counts": {
                    "affected_original_vertices": len(
                        {split.original_vertex for split in result.splits}
                    ),
                    "added_vertices": len(result.splits),
                    "reassigned_face_corners": sum(
                        len(split.incident_faces) for split in result.splits
                    ),
                    "added_faces": 0,
                },
                "splits": [
                    {
                        "original_vertex": split.original_vertex,
                        "repaired_vertex": split.repaired_vertex,
                        "incident_faces": list(split.incident_faces),
                        "link_neighbors": list(split.link_neighbors),
                    }
                    for split in result.splits
                ],
            }
        else:
            limits = policy[operation]
            result = compress_handles(
                current_v,
                current_f,
                max_handles=limits["max_handles"],
                max_generator_cycle_edges=limits["max_generator_cycle_edges"],
                max_cut_boundary_length_fraction=limits[
                    "max_cut_boundary_length_fraction"
                ],
            )
            next_to_current = result.repaired_to_original
            details = {
                "algorithm": "tree-cotree-cut-and-cap-v1",
                "selected_cycle": {
                    "generator_edge": list(result.selected_cycle.generator_edge),
                    "vertices": list(result.selected_cycle.vertices),
                    "edges": len(result.selected_cycle.vertices),
                    "length": result.selected_cycle.length,
                    "duplicated_vertices": list(result.duplicated_cycle_vertices),
                },
                "counts": {
                    "cut_boundary_edges": result.cut_boundary_edges,
                    "cut_boundary_loops": result.cut_boundary_loops,
                    "added_vertices": result.added_vertices,
                    "added_faces": result.added_faces,
                },
                "geometry": {
                    "cut_boundary_length_fraction": (
                        result.cut_boundary_length_fraction
                    )
                },
            }

        next_v = np.asarray(result.vertices, dtype=float)
        next_f = np.asarray(result.faces, dtype=np.int64)
        current_to_raw = _compose_repaired_to_raw(current_to_raw, next_to_current)
        if not np.array_equal(next_v[: len(raw_v)], raw_v):
            raise RuntimeError("registered repair changed the raw vertex prefix")
        current_v, current_f = next_v, next_f
        receipts.append(
            {
                "operation": operation,
                "seconds": time.perf_counter() - started,
                "original_indices_preserved": True,
                "before": before,
                "after": _topology_receipt(current_v, current_f),
                **details,
            }
        )

    validate_closed_genus_zero(current_v, current_f)
    surface = sheeted_surface_from_repair(
        raw_v,
        raw_f,
        current_v,
        current_f,
        repaired_to_raw_vertex=current_to_raw,
    )
    return surface, receipts, _topology_receipt(current_v, current_f)


def _load_pinned_mesh(
    benchmark_root: Path, mesh_id: str, specification: dict
) -> tuple[np.ndarray, np.ndarray]:
    path = asset_path(benchmark_root, specification["path"])
    if (
        path.stat().st_size != specification["bytes"]
        or sha256(path) != specification["sha256"]
    ):
        raise ValueError(f"pinned mesh {mesh_id} changed after dataset verification")
    return _off(path)


def _hierarchy_receipt(mapping: Any) -> dict:
    hierarchy = mapping.hierarchy
    certificate = hierarchy.sample_certificate
    if (
        hierarchy.face_budget != FIXED_FACE_BUDGET
        or BULK_CHARGE_SIZE != FIXED_FACE_BUDGET
        or len(mapping.charge.points) != BULK_CHARGE_SIZE
    ):
        raise RuntimeError("continuous-bulk smoke did not use its fixed 8192 contract")
    if certificate is None:
        raise RuntimeError("continuous-bulk hierarchy omitted its sample certificate")
    surface = hierarchy.original_surface
    return {
        "algorithm": mapping.algorithm,
        "face_budget": hierarchy.face_budget,
        "charge_size": len(mapping.charge.points),
        "round_count": len(hierarchy.rounds),
        "rounds": [asdict(round_receipt) for round_receipt in hierarchy.rounds],
        "final_vertices": len(hierarchy.final_mesh.vertices),
        "final_faces": len(hierarchy.final_mesh.faces),
        "zero_mass_sheet_faces": len(hierarchy.zero_mass_sheet_face_indices),
        "sheet_accounting": {
            "raw_vertices": len(surface.raw_vertices),
            "raw_faces": len(surface.raw_faces),
            "sheet_vertices": len(surface.vertices),
            "sheet_faces": len(surface.faces),
            "raw_face_corners": int(surface.raw_faces.size),
            "stored_raw_corner_sheets": int(surface.raw_corner_to_sheet_vertex.size),
            "raw_bound_sheet_vertices": int(
                np.count_nonzero(surface.sheet_vertex_to_raw_vertex >= 0)
            ),
            "closure_vertices": int(
                np.count_nonzero(surface.sheet_vertex_to_raw_vertex < 0)
            ),
            "raw_vertices_with_multiple_sheets": int(
                np.count_nonzero(np.diff(surface.raw_vertex_sheet_offsets) > 1)
            ),
            "maximum_sheets_per_raw_vertex": int(
                np.max(np.diff(surface.raw_vertex_sheet_offsets))
            ),
        },
        "sample_certificate": asdict(certificate),
        "uniformization": {
            "intrinsic": asdict(mapping.uniformization),
            "centering_converged": mapping.centering.converged,
            "centering_iterations": mapping.centering.iterations,
            "centering_residual": mapping.centering.residual,
            "centering_min_jacobian_eigenvalue": (
                mapping.centering.min_jacobian_eigenvalue
            ),
        },
    }


def _lift_registration(
    source: Any, target: Any, source_map: Any, target_map: Any, alignment: Any
) -> HierarchicalBulkRegistration:
    """Complete the sole map lift after separately timed alignment."""

    source_location, source_primary_gather, source_corner_gather = (
        _deduplicated_raw_sheet_locations(source)
    )
    target_location, target_primary_gather, target_corner_gather = (
        _deduplicated_raw_sheet_locations(target)
    )
    source_sheet_sphere, source_forward_receipt = _sphere_points_from_original_locations(
        source_map, source_location
    )
    target_sheet_sphere, target_forward_receipt = _sphere_points_from_original_locations(
        target_map, target_location
    )
    sheet_transfer, inverse_receipt = _transfer_hierarchical_points(
        target_map, source_sheet_sphere @ alignment.rotation.T
    )
    return HierarchicalBulkRegistration(
        source_map=source_map,
        target_map=target_map,
        alignment=alignment,
        source_raw_sphere=source_sheet_sphere[source_primary_gather],
        target_raw_sphere=target_sheet_sphere[target_primary_gather],
        source_raw_corner_sphere=source_sheet_sphere[source_corner_gather].reshape(
            len(source.raw_faces), 3, 3
        ),
        target_raw_corner_sphere=target_sheet_sphere[target_corner_gather].reshape(
            len(target.raw_faces), 3, 3
        ),
        primary_vertex_transfer=_gather_transfer(
            sheet_transfer, source_primary_gather
        ),
        raw_corner_transfer=_gather_transfer(sheet_transfer, source_corner_gather),
        source_raw_corner_forward_evaluation=source_forward_receipt,
        target_raw_corner_forward_evaluation=target_forward_receipt,
        target_transfer_inverse_evaluation=inverse_receipt,
    )


def _sidecar_semantic_sha256(arrays: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256(b"reya-continuous-bulk-query-details-v1\0")
    for name, array in sorted(arrays.items()):
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(array.dtype.str.encode())
        digest.update(b"\0")
        digest.update(np.asarray((array.ndim, *array.shape), dtype="<u8").tobytes())
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


_SIDECAR_ARRAY_NAMES = frozenset(
    {
        "meta_schema_version",
        "meta_run_key_utf8",
        "meta_pair_id_utf8",
        "normalization_sqrt_raw_target_area",
        "raw_source_vertex_count",
        "raw_source_face_count",
        "source_sheet_vertex_count",
        "raw_target_vertex_count",
        "target_sheet_face_count",
        "q_source_raw_id",
        "q_truth_target_raw_id",
        "q_target_surface_point",
        "q_target_sheet_face_id",
        "q_target_sheet_barycentric",
        "q_nearest_target_raw_id",
        "q_normalized_euclidean",
        "transfer_source_raw_id",
        "transfer_target_sheet_face_id",
        "transfer_target_sheet_barycentric",
        "transfer_target_surface_point",
        "corner_source_raw_face_id",
        "corner_source_raw_corner",
        "corner_source_sheet_vertex_id",
        "corner_target_sheet_face_id",
        "corner_target_sheet_barycentric",
        "corner_target_surface_point",
        "source_raw_sphere",
        "target_raw_sphere",
        "g_query_position",
        "g_target_raw_id",
        "g_normalized_edge_geodesic",
    }
)
_SIDECAR_METADATA_NAMES = frozenset(
    {
        "schema_version",
        "relative_path",
        "bytes",
        "sha256",
        "semantic_sha256",
        "query_count",
        "transfer_count",
        "corner_count",
        "geodesic_count",
        "arrays",
    }
)


def _require_sidecar_identity(run_key: str, pair_id: str) -> None:
    if len(run_key) != 64 or any(
        character not in "0123456789abcdef" for character in run_key
    ):
        raise ValueError("continuous-bulk sidecar run key must be lowercase SHA-256")
    if not pair_id or any(
        not (character.isalnum() or character in "-_") for character in pair_id
    ):
        raise ValueError("continuous-bulk sidecar pair ID is unsafe")


def _sidecar_schema(
    *,
    query_count: int,
    transfer_count: int,
    corner_count: int,
    geodesic_count: int,
    raw_source_face_count: int,
    source_sheet_vertex_count: int,
    raw_target_vertex_count: int,
    run_key_bytes: int,
    pair_id_bytes: int,
) -> dict[str, tuple[str, tuple[int, ...]]]:
    return {
        "meta_schema_version": ("<u2", ()),
        "meta_run_key_utf8": ("|u1", (run_key_bytes,)),
        "meta_pair_id_utf8": ("|u1", (pair_id_bytes,)),
        "normalization_sqrt_raw_target_area": ("<f8", ()),
        "raw_source_vertex_count": ("<i8", ()),
        "raw_source_face_count": ("<i8", ()),
        "source_sheet_vertex_count": ("<i8", ()),
        "raw_target_vertex_count": ("<i8", ()),
        "target_sheet_face_count": ("<i8", ()),
        "q_source_raw_id": ("<i8", (query_count,)),
        "q_truth_target_raw_id": ("<i8", (query_count,)),
        "q_target_surface_point": ("<f8", (query_count, 3)),
        "q_target_sheet_face_id": ("<i8", (query_count,)),
        "q_target_sheet_barycentric": ("<f8", (query_count, 3)),
        "q_nearest_target_raw_id": ("<i8", (query_count,)),
        "q_normalized_euclidean": ("<f8", (query_count,)),
        "transfer_source_raw_id": ("<i8", (transfer_count,)),
        "transfer_target_sheet_face_id": ("<i8", (transfer_count,)),
        "transfer_target_sheet_barycentric": ("<f8", (transfer_count, 3)),
        "transfer_target_surface_point": ("<f8", (transfer_count, 3)),
        "corner_source_raw_face_id": ("<i8", (corner_count,)),
        "corner_source_raw_corner": ("<i8", (corner_count,)),
        "corner_source_sheet_vertex_id": ("<i8", (corner_count,)),
        "corner_target_sheet_face_id": ("<i8", (corner_count,)),
        "corner_target_sheet_barycentric": ("<f8", (corner_count, 3)),
        "corner_target_surface_point": ("<f8", (corner_count, 3)),
        "source_raw_sphere": ("<f8", (transfer_count, 3)),
        "target_raw_sphere": ("<f8", (raw_target_vertex_count, 3)),
        "g_query_position": ("<i8", (geodesic_count,)),
        "g_target_raw_id": ("<i8", (geodesic_count,)),
        "g_normalized_edge_geodesic": ("<f8", (geodesic_count,)),
    }


def _validate_sidecar_contents(
    arrays: dict[str, np.ndarray],
    metadata: dict,
    run_key: str,
    pair_id: str,
    record: dict,
) -> None:
    _require_sidecar_identity(run_key, pair_id)
    if set(arrays) != _SIDECAR_ARRAY_NAMES:
        raise ValueError(f"continuous-bulk sidecar for {pair_id} has the wrong array set")
    scalar_counts = (
        "raw_source_vertex_count",
        "raw_source_face_count",
        "source_sheet_vertex_count",
        "raw_target_vertex_count",
        "target_sheet_face_count",
    )
    if any(arrays[name].shape != () for name in scalar_counts):
        raise ValueError(f"continuous-bulk sidecar for {pair_id} has nonscalar counts")
    source_count, source_face_count, source_sheet_count, target_count, target_face_count = (
        int(arrays[name].item()) for name in scalar_counts
    )
    query_count = len(arrays["q_source_raw_id"])
    transfer_count = len(arrays["transfer_source_raw_id"])
    corner_count = len(arrays["corner_source_raw_face_id"])
    geodesic_count = len(arrays["g_query_position"])
    if (
        min(
            source_count,
            source_face_count,
            source_sheet_count,
            target_count,
            target_face_count,
            query_count,
            transfer_count,
            corner_count,
        )
        <= 0
        or geodesic_count < 0
        or transfer_count != source_count
        or corner_count != 3 * source_face_count
    ):
        raise ValueError(f"continuous-bulk sidecar for {pair_id} has invalid cross-counts")
    expected_counts = {
        "query_count": query_count,
        "transfer_count": transfer_count,
        "corner_count": corner_count,
        "geodesic_count": geodesic_count,
    }
    if any(metadata.get(name) != value for name, value in expected_counts.items()):
        raise ValueError(f"continuous-bulk sidecar for {pair_id} metadata counts disagree")
    schema = _sidecar_schema(
        query_count=query_count,
        transfer_count=transfer_count,
        corner_count=corner_count,
        geodesic_count=geodesic_count,
        raw_source_face_count=source_face_count,
        source_sheet_vertex_count=source_sheet_count,
        raw_target_vertex_count=target_count,
        run_key_bytes=len(run_key.encode()),
        pair_id_bytes=len(pair_id.encode()),
    )
    for name, (dtype, shape) in schema.items():
        array = arrays[name]
        if array.dtype.str != dtype or array.shape != shape or not array.flags.c_contiguous:
            raise ValueError(
                f"continuous-bulk sidecar for {pair_id} has invalid {name} encoding"
            )
    if int(arrays["meta_schema_version"].item()) != SIDECAR_SCHEMA_VERSION:
        raise ValueError(f"continuous-bulk sidecar for {pair_id} has the wrong schema")
    try:
        stored_key = bytes(arrays["meta_run_key_utf8"]).decode("utf-8")
        stored_pair = bytes(arrays["meta_pair_id_utf8"]).decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(
            f"continuous-bulk sidecar for {pair_id} has invalid identity bytes"
        ) from error
    if stored_key != run_key or stored_pair != pair_id:
        raise ValueError(f"continuous-bulk sidecar for {pair_id} has the wrong identity")

    normalization = float(arrays["normalization_sqrt_raw_target_area"].item())
    if not np.isfinite(normalization) or normalization <= 0.0:
        raise ValueError(f"continuous-bulk sidecar for {pair_id} has invalid normalization")
    source_ids = arrays["q_source_raw_id"]
    truth_ids = arrays["q_truth_target_raw_id"]
    nearest_ids = arrays["q_nearest_target_raw_id"]
    if (
        np.any(source_ids < 0)
        or np.any(source_ids >= source_count)
        or len(np.unique(source_ids)) != query_count
        or np.any(truth_ids < 0)
        or np.any(truth_ids >= target_count)
        or len(np.unique(truth_ids)) != query_count
        or np.any(nearest_ids < 0)
        or np.any(nearest_ids >= target_count)
    ):
        raise ValueError(f"continuous-bulk sidecar for {pair_id} has invalid query IDs")
    if not np.array_equal(arrays["transfer_source_raw_id"], np.arange(source_count)):
        raise ValueError(f"continuous-bulk sidecar for {pair_id} reordered raw transfers")
    face_arrays = (
        "q_target_sheet_face_id",
        "transfer_target_sheet_face_id",
        "corner_target_sheet_face_id",
    )
    if any(
        np.any(arrays[name] < 0) or np.any(arrays[name] >= target_face_count)
        for name in face_arrays
    ):
        raise ValueError(f"continuous-bulk sidecar for {pair_id} has invalid sheet faces")
    barycentric_arrays = (
        "q_target_sheet_barycentric",
        "transfer_target_sheet_barycentric",
        "corner_target_sheet_barycentric",
    )
    if any(
        np.any(arrays[name] < 0.0)
        or not np.allclose(arrays[name].sum(axis=1), 1.0, rtol=0.0, atol=1e-12)
        for name in barycentric_arrays
    ):
        raise ValueError(f"continuous-bulk sidecar for {pair_id} has invalid barycentrics")
    if (
        not np.array_equal(
            arrays["corner_source_raw_face_id"], np.repeat(np.arange(source_face_count), 3)
        )
        or not np.array_equal(
            arrays["corner_source_raw_corner"], np.tile(np.arange(3), source_face_count)
        )
        or np.any(arrays["corner_source_sheet_vertex_id"] < 0)
        or np.any(arrays["corner_source_sheet_vertex_id"] >= source_sheet_count)
    ):
        raise ValueError(f"continuous-bulk sidecar for {pair_id} has invalid corner IDs")
    if (
        not np.array_equal(
            arrays["q_target_sheet_face_id"],
            arrays["transfer_target_sheet_face_id"][source_ids],
        )
        or not np.array_equal(
            arrays["q_target_sheet_barycentric"],
            arrays["transfer_target_sheet_barycentric"][source_ids],
        )
        or not np.array_equal(
            arrays["q_target_surface_point"],
            arrays["transfer_target_surface_point"][source_ids],
        )
    ):
        raise ValueError(f"continuous-bulk sidecar for {pair_id} query lifts disagree")
    for sphere_name in ("source_raw_sphere", "target_raw_sphere"):
        norms = np.linalg.norm(arrays[sphere_name], axis=1)
        if not np.allclose(norms, 1.0, rtol=0.0, atol=1e-10):
            raise ValueError(f"continuous-bulk sidecar for {pair_id} has nonunit sphere data")
    if np.any(arrays["q_normalized_euclidean"] < 0.0) or np.any(
        arrays["g_normalized_edge_geodesic"] < 0.0
    ):
        raise ValueError(f"continuous-bulk sidecar for {pair_id} has negative errors")
    sample = arrays["g_query_position"]
    if (
        np.any(sample < 0)
        or np.any(sample >= query_count)
        or (geodesic_count > 1 and np.any(np.diff(sample) <= 0))
        or np.any(arrays["g_target_raw_id"] < 0)
        or np.any(arrays["g_target_raw_id"] >= target_count)
    ):
        raise ValueError(f"continuous-bulk sidecar for {pair_id} has invalid geodesic IDs")

    if record.get("ground_truth", {}).get("expected_population") != query_count:
        raise ValueError(f"continuous-bulk sidecar for {pair_id} disagrees with ground truth")
    method = record.get("methods", {}).get(METHOD_ID, {})
    if summary(arrays["q_normalized_euclidean"]) != method.get(
        "normalized_euclidean"
    ):
        raise ValueError(f"continuous-bulk sidecar for {pair_id} disagrees on E/PCK")
    exact = float(np.mean(nearest_ids == truth_ids))
    if exact != method.get("exact_raw_vertex_fraction"):
        raise ValueError(f"continuous-bulk sidecar for {pair_id} disagrees on exact matches")
    if summary(arrays["g_normalized_edge_geodesic"]) != method.get(
        "normalized_edge_geodesic"
    ):
        raise ValueError(f"continuous-bulk sidecar for {pair_id} disagrees on G")
    geodesic = record.get("geodesic_evaluation", {})
    if (
        geodesic.get("sample_count") != geodesic_count
        or geodesic.get("population_count") != query_count
        or geodesic.get("sample_pair_index_sha256")
        != hashlib.sha256(sample.tobytes()).hexdigest()
    ):
        raise ValueError(
            f"continuous-bulk sidecar for {pair_id} disagrees with geodesic metadata"
        )


def _validate_sidecar(
    root: Path, metadata: dict, run_key: str, pair_id: str, record: dict
) -> dict[str, np.ndarray]:
    _require_sidecar_identity(run_key, pair_id)
    if not isinstance(metadata, dict) or set(metadata) != _SIDECAR_METADATA_NAMES:
        raise ValueError(f"continuous-bulk sidecar for {pair_id} has invalid metadata")
    expected_relative = f"{run_key}/{pair_id}.continuous-bulk-query-details-v1.npz"
    if metadata.get("schema_version") != SIDECAR_SCHEMA_VERSION or metadata.get(
        "relative_path"
    ) != expected_relative:
        raise ValueError(f"continuous-bulk sidecar for {pair_id} has invalid metadata")
    lexical_path = root.resolve() / expected_relative
    if lexical_path.is_symlink():
        raise ValueError(f"continuous-bulk sidecar for {pair_id} has an unsafe path")
    path = lexical_path.resolve()
    expected_parent = root.resolve() / run_key
    if path != lexical_path or path.parent != expected_parent or not path.is_file():
        raise ValueError(f"continuous-bulk sidecar for {pair_id} has an unsafe path")
    if path.stat().st_size != metadata["bytes"] or sha256(path) != metadata["sha256"]:
        raise ValueError(f"continuous-bulk sidecar for {pair_id} failed file integrity")
    with np.load(path, allow_pickle=False) as archive:
        raw_arrays = {name: archive[name] for name in archive.files}
    arrays = _canonical_detail_arrays(raw_arrays)
    if any(
        raw_arrays[name].dtype.str != arrays[name].dtype.str
        or not raw_arrays[name].flags.c_contiguous
        for name in raw_arrays
    ):
        raise ValueError(f"continuous-bulk sidecar for {pair_id} is not canonical")
    if _query_details_array_metadata(arrays) != metadata["arrays"]:
        raise ValueError(f"continuous-bulk sidecar for {pair_id} failed array integrity")
    if _sidecar_semantic_sha256(arrays) != metadata["semantic_sha256"]:
        raise ValueError(f"continuous-bulk sidecar for {pair_id} failed semantic integrity")
    _validate_sidecar_contents(arrays, metadata, run_key, pair_id, record)
    return arrays


def _write_sidecar(
    root: Path,
    run_key: str,
    pair_id: str,
    values: dict[str, np.ndarray],
    record: dict,
) -> dict:
    _require_sidecar_identity(run_key, pair_id)
    arrays = _canonical_detail_arrays(
        {
            **values,
            "meta_schema_version": np.asarray(SIDECAR_SCHEMA_VERSION, dtype="<u2"),
            "meta_run_key_utf8": np.frombuffer(run_key.encode(), dtype=np.uint8),
            "meta_pair_id_utf8": np.frombuffer(pair_id.encode(), dtype=np.uint8),
        }
    )
    metadata = {
        "schema_version": SIDECAR_SCHEMA_VERSION,
        "relative_path": f"{run_key}/{pair_id}.continuous-bulk-query-details-v1.npz",
        "bytes": 0,
        "sha256": "",
        "semantic_sha256": _sidecar_semantic_sha256(arrays),
        "query_count": len(arrays.get("q_source_raw_id", np.empty(0))),
        "transfer_count": len(arrays.get("transfer_source_raw_id", np.empty(0))),
        "corner_count": len(arrays.get("corner_source_raw_face_id", np.empty(0))),
        "geodesic_count": len(arrays.get("g_query_position", np.empty(0))),
        "arrays": _query_details_array_metadata(arrays),
    }
    _validate_sidecar_contents(arrays, metadata, run_key, pair_id, record)
    root.mkdir(parents=True, exist_ok=True)
    resolved_root = root.resolve()
    run_directory = resolved_root / run_key
    run_directory.mkdir(exist_ok=True)
    if run_directory.is_symlink() or run_directory.resolve() != run_directory:
        raise ValueError("continuous-bulk sidecar run directory is unsafe")
    path = run_directory / f"{pair_id}.continuous-bulk-query-details-v1.npz"
    try:
        _write_deterministic_npz(path, arrays)
        metadata.update({"bytes": path.stat().st_size, "sha256": sha256(path)})
        _validate_sidecar(resolved_root, metadata, run_key, pair_id, record)
        return metadata
    except Exception:
        if path.is_file() and not path.is_symlink():
            path.unlink()
        raise


def _evaluate(
    result: HierarchicalBulkRegistration,
    source: Any,
    target: Any,
    raw_target: np.ndarray,
    raw_target_faces: np.ndarray,
    source_indices: np.ndarray,
    target_indices: np.ndarray,
) -> tuple[dict, dict, dict[str, np.ndarray], float]:
    transfer = result.primary_vertex_transfer
    if len(transfer.target_surface_points) != len(source.raw_vertices):
        raise RuntimeError("primary lift did not preserve every raw source vertex")
    if len(result.raw_corner_transfer.target_surface_points) != source.raw_faces.size:
        raise RuntimeError("corner lift did not preserve every raw source face corner")
    area_scale = float(np.sqrt(triangle_areas(raw_target, raw_target_faces).sum()))
    query_points = transfer.target_surface_points[source_indices]
    errors = np.linalg.norm(query_points - raw_target[target_indices], axis=1) / area_scale
    raw_prediction = cKDTree(raw_target).query(transfer.target_surface_points)[1].astype(
        np.int64
    )
    methods = {
        METHOD_ID: {
            "normalized_euclidean": summary(errors),
            "exact_raw_vertex_fraction": float(
                np.mean(raw_prediction[source_indices] == target_indices)
            ),
            "prediction": "continuous target surface point",
            "discrete_projection": "nearest raw target vertex",
        }
    }
    detail_arrays: dict[str, np.ndarray] = {
        "normalization_sqrt_raw_target_area": np.asarray(area_scale),
        "raw_source_vertex_count": np.asarray(len(source.raw_vertices), dtype="<i8"),
        "raw_source_face_count": np.asarray(len(source.raw_faces), dtype="<i8"),
        "source_sheet_vertex_count": np.asarray(len(source.vertices), dtype="<i8"),
        "raw_target_vertex_count": np.asarray(len(raw_target), dtype="<i8"),
        "target_sheet_face_count": np.asarray(len(target.faces), dtype="<i8"),
        "q_source_raw_id": np.asarray(source_indices, dtype="<i8"),
        "q_truth_target_raw_id": np.asarray(target_indices, dtype="<i8"),
        "q_target_surface_point": np.asarray(query_points, dtype="<f8"),
        "q_target_sheet_face_id": np.asarray(
            transfer.target_sheet_face_indices[source_indices], dtype="<i8"
        ),
        "q_target_sheet_barycentric": np.asarray(
            transfer.target_sheet_barycentric[source_indices], dtype="<f8"
        ),
        "q_nearest_target_raw_id": np.asarray(
            raw_prediction[source_indices], dtype="<i8"
        ),
        "q_normalized_euclidean": np.asarray(errors, dtype="<f8"),
        "transfer_source_raw_id": np.arange(len(source.raw_vertices), dtype="<i8"),
        "transfer_target_sheet_face_id": np.asarray(
            transfer.target_sheet_face_indices, dtype="<i8"
        ),
        "transfer_target_sheet_barycentric": np.asarray(
            transfer.target_sheet_barycentric, dtype="<f8"
        ),
        "transfer_target_surface_point": np.asarray(
            transfer.target_surface_points, dtype="<f8"
        ),
        "corner_source_raw_face_id": np.repeat(
            np.arange(len(source.raw_faces), dtype="<i8"), 3
        ),
        "corner_source_raw_corner": np.tile(np.arange(3, dtype="<i8"), len(source.raw_faces)),
        "corner_source_sheet_vertex_id": np.asarray(
            source.raw_corner_to_sheet_vertex.ravel(), dtype="<i8"
        ),
        "corner_target_sheet_face_id": np.asarray(
            result.raw_corner_transfer.target_sheet_face_indices, dtype="<i8"
        ),
        "corner_target_sheet_barycentric": np.asarray(
            result.raw_corner_transfer.target_sheet_barycentric, dtype="<f8"
        ),
        "corner_target_surface_point": np.asarray(
            result.raw_corner_transfer.target_surface_points, dtype="<f8"
        ),
        "source_raw_sphere": np.asarray(result.source_raw_sphere, dtype="<f8"),
        "target_raw_sphere": np.asarray(result.target_raw_sphere, dtype="<f8"),
    }
    geodesic_seconds, geodesic = add_edge_geodesic_metrics(
        methods,
        {METHOD_ID: raw_prediction},
        raw_target,
        raw_target_faces,
        source_indices,
        target_indices,
        area_scale,
        FIXED_GEODESIC_SAMPLES,
        detail_arrays=detail_arrays,
    )
    detail_arrays["g_target_raw_id"] = detail_arrays.pop(
        f"g_{METHOD_ID}_target_raw_id"
    )
    detail_arrays["g_normalized_edge_geodesic"] = detail_arrays.pop(
        f"g_{METHOD_ID}_normalized_edge_geodesic"
    )
    detail_arrays["g_query_position"] = np.asarray(
        detail_arrays["g_query_position"], dtype="<i8"
    )
    geodesic["sample_pair_index_sha256"] = hashlib.sha256(
        detail_arrays["g_query_position"].tobytes()
    ).hexdigest()
    geodesic.update(
        {
            "target_graph": "unique undirected raw-target mesh edges",
            "prediction_projection": "nearest raw target vertex",
        }
    )
    return methods, geodesic, detail_arrays, geodesic_seconds


def run_pair(
    benchmark_root: Path,
    manifest: dict,
    pair: dict,
    sidecar_root: Path,
    run_key: str,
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
        "timing": {},
    }
    pair_started = time.perf_counter()
    stage_started = pair_started
    stage = "mesh_loading"
    try:
        raw_source, raw_source_faces = _load_pinned_mesh(
            benchmark_root, pair["source"], source_spec
        )
        raw_target, raw_target_faces = _load_pinned_mesh(
            benchmark_root, pair["target"], target_spec
        )
        record["timing"]["mesh_loading_seconds"] = time.perf_counter() - stage_started

        stage = "ground_truth_loading"
        stage_started = time.perf_counter()
        source_indices, target_indices, ground_truth = load_ground_truth(
            benchmark_root, manifest, pair, raw_source, raw_target
        )
        record["ground_truth"] = ground_truth
        record["timing"]["ground_truth_loading_seconds"] = (
            time.perf_counter() - stage_started
        )

        stage = "source_registered_repair_and_sheet_construction"
        stage_started = time.perf_counter()
        source, source_repairs, source_topology = _repair_sheeted_surface(
            raw_source,
            raw_source_faces,
            source_spec["repair_operations"],
            manifest["repair_policy"],
        )
        record["timing"]["source_repair_and_sheet_seconds"] = (
            time.perf_counter() - stage_started
        )

        stage = "target_registered_repair_and_sheet_construction"
        stage_started = time.perf_counter()
        target, target_repairs, target_topology = _repair_sheeted_surface(
            raw_target,
            raw_target_faces,
            target_spec["repair_operations"],
            manifest["repair_policy"],
        )
        record["timing"]["target_repair_and_sheet_seconds"] = (
            time.perf_counter() - stage_started
        )
        record["topology"] = {
            "source": {
                "raw": _topology_receipt(raw_source, raw_source_faces),
                "repairs": source_repairs,
                "repaired": source_topology,
            },
            "target": {
                "raw": _topology_receipt(raw_target, raw_target_faces),
                "repairs": target_repairs,
                "repaired": target_topology,
            },
        }

        stage = "source_hierarchy_build"
        stage_started = time.perf_counter()
        source_hierarchy = build_bulk_hierarchy(source)
        record["timing"]["source_hierarchy_build_seconds"] = (
            time.perf_counter() - stage_started
        )

        stage = "source_uniformization"
        stage_started = time.perf_counter()
        source_map = uniformize_bulk_hierarchy(source_hierarchy)
        record["timing"]["source_uniformization_seconds"] = (
            time.perf_counter() - stage_started
        )
        record.setdefault("diagnostics", {})["source"] = _hierarchy_receipt(
            source_map
        )

        stage = "target_hierarchy_build"
        stage_started = time.perf_counter()
        target_hierarchy = build_bulk_hierarchy(target)
        record["timing"]["target_hierarchy_build_seconds"] = (
            time.perf_counter() - stage_started
        )

        stage = "target_uniformization"
        stage_started = time.perf_counter()
        target_map = uniformize_bulk_hierarchy(target_hierarchy)
        record["timing"]["target_uniformization_seconds"] = (
            time.perf_counter() - stage_started
        )
        record["diagnostics"]["target"] = _hierarchy_receipt(target_map)

        stage = "fixed_alignment"
        stage_started = time.perf_counter()
        alignment = align_bulk(source_map, target_map)  # type: ignore[arg-type]
        record["timing"]["fixed_alignment_seconds"] = time.perf_counter() - stage_started

        stage = "backward_carrier_lift"
        stage_started = time.perf_counter()
        result = _lift_registration(source, target, source_map, target_map, alignment)
        record["timing"]["backward_carrier_lift_seconds"] = (
            time.perf_counter() - stage_started
        )
        record["diagnostics"]["alignment"] = {
            "algorithm": alignment.algorithm,
            "charge_size": alignment.charge_size,
            "orientation_preserving": bool(np.linalg.det(alignment.rotation) > 0.0),
            "rotation_determinant": float(np.linalg.det(alignment.rotation)),
            "selected_candidate_index": alignment.selected_candidate_index,
            "candidate_scores": alignment.candidate_scores.tolist(),
            "candidate_margin": alignment.candidate_margin,
            "relative_candidate_margin": alignment.relative_candidate_margin,
            "source_eigengap": alignment.source_eigengap,
            "target_eigengap": alignment.target_eigengap,
        }
        record["diagnostics"]["lift"] = {
            "primary_raw_vertices": len(result.primary_vertex_transfer.target_surface_points),
            "raw_face_corners": len(result.raw_corner_transfer.target_surface_points),
            "primary_barycentric_minimum": float(
                np.min(result.primary_vertex_transfer.target_sheet_barycentric)
            ),
            "corner_barycentric_minimum": float(
                np.min(result.raw_corner_transfer.target_sheet_barycentric)
            ),
            "source_raw_corner_forward_evaluation": asdict(
                result.source_raw_corner_forward_evaluation
            ),
            "target_raw_corner_forward_evaluation": asdict(
                result.target_raw_corner_forward_evaluation
            ),
            "target_transfer_inverse_evaluation": asdict(
                result.target_transfer_inverse_evaluation
            ),
        }

        stage = "metric_evaluation"
        stage_started = time.perf_counter()
        methods, geodesic, detail_arrays, geodesic_seconds = _evaluate(
            result,
            source,
            target,
            raw_target,
            raw_target_faces,
            source_indices,
            target_indices,
        )
        record["timing"]["metric_evaluation_seconds"] = (
            time.perf_counter() - stage_started
        )
        record["timing"]["unique_edge_geodesic_seconds"] = geodesic_seconds
        gates = _quality_gates(
            pair, methods[METHOD_ID]["normalized_euclidean"]
        )
        gates["threshold_origin"] = PANEL_ID
        gates["evidence_scope"] = (
            "experimental compatibility check; never production evidence"
        )

        stage = "sidecar_serialization"
        stage_started = time.perf_counter()
        sidecar = _write_sidecar(
            sidecar_root,
            run_key,
            pair["id"],
            detail_arrays,
            {
                "ground_truth": ground_truth,
                "methods": methods,
                "geodesic_evaluation": geodesic,
            },
        )
        record["timing"]["sidecar_serialization_seconds"] = (
            time.perf_counter() - stage_started
        )
        record.update(
            {
                "status": "completed",
                "methods": methods,
                "geodesic_evaluation": geodesic,
                "quality_gates": gates,
                "query_details": sidecar,
                "normalization": "sqrt(raw target surface area)",
            }
        )
    except Exception as error:
        record["failure_stage"] = stage
        record["failure"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
        record["timing"]["failed_stage_elapsed_seconds"] = (
            time.perf_counter() - stage_started
        )
    record["timing"]["pair_elapsed_seconds"] = time.perf_counter() - pair_started
    record["peak_memory"] = {
        "process_peak_rss_bytes": _process_peak_rss_bytes(),
        "scope": "runner process cumulative maximum through this pair",
    }
    return record


def _run_fixed_pairs(
    pairs: list[dict], run_one: Callable[[dict], dict]
) -> list[dict]:
    """Run every independent row once; one rejection never hides later rows."""

    return [run_one(pair) for pair in pairs]


def _summary(records: list[dict]) -> dict:
    completed = [record for record in records if record["status"] == "completed"]
    rejected = [record for record in records if record["status"] != "completed"]
    gate_failures = [
        record
        for record in completed
        if not record.get("quality_gates", {}).get("passed", False)
    ]
    first_rejection = None
    if rejected:
        first = rejected[0]
        first_rejection = {
            "pair_id": first["pair_id"],
            "failure_stage": first["failure_stage"],
            "failure": first["failure"],
        }
    return {
        "pairs_declared": len(records),
        "pairs_completed": len(completed),
        "pairs_rejected": len(rejected),
        "quality_gate_failures": len(gate_failures),
        "first_rejection": first_rejection,
        "passed": not rejected and not gate_failures and len(records) == 5,
    }


def _run_contract(manifest: dict) -> dict:
    pair_ids = [pair["id"] for pair in manifest["pairs"]]
    selected = {
        endpoint
        for pair in manifest["pairs"]
        for endpoint in (pair["source"], pair["target"])
    }
    native_extension = Path(_native_rivin.__file__).resolve()
    if not native_extension.is_file():
        raise RuntimeError("loaded Rivin extension is not a regular file")
    return {
        "method": "experimental continuous-bulk ordered-carrier hierarchy",
        "experimental": True,
        "production_evidence": False,
        "reference_data_protocol": PANEL_ID,
        "git_sha": _git_sha(),
        "source_tree_sha256": _source_tree_sha256(),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "manifest_path": MANIFEST_PATH.relative_to(ROOT).as_posix(),
        "manifest_sha256": sha256(MANIFEST_PATH),
        "dataset_archive_sha256": manifest["dataset"]["sha256"],
        "input_mesh_sha256": {
            mesh_id: manifest["meshes"][mesh_id]["sha256"]
            for mesh_id in sorted(selected)
        },
        "protocol_asset_sha256": {
            asset_id: asset["sha256"]
            for asset_id, asset in sorted(manifest["protocol_assets"].items())
        },
        "pair_ids": pair_ids,
        "fixed_pipeline": [
            "declared registered topology repair with repaired-to-raw provenance",
            "sheeted continuous surface construction",
            "ordered certified reduction to at most 8192 faces",
            "one explicit physical-quadrature-mass pole and one certified Rivin v8 factorized carrier per endpoint",
            "one fixed 8192-sample physical charge Mobius centering and alignment",
            "backward carrier lift to every raw vertex and raw face corner",
            "continuous E/PCK and unique-edge G evaluation",
        ],
        "fixed_face_budget": FIXED_FACE_BUDGET,
        "fixed_charge_size": BULK_CHARGE_SIZE,
        "fixed_geodesic_samples": FIXED_GEODESIC_SAMPLES,
        "pair_retry_policy": "none",
        "intrinsic_uniformizer_retry_policy": "none",
        "intrinsic_uniformizer_fallback_policy": "none",
        "alignment_gauge_policy": (
            "four determinant-positive E-Init sign gauges scored once by the "
            "fixed symmetric nearest-charge objective"
        ),
        "handle_cut_policy": (
            "registered tree-cotree generator order; certify the first "
            "admissible cut among the two genus-one generators"
        ),
        "metric_policy": {
            "normalization": "sqrt(raw target surface area)",
            "euclidean_prediction": "continuous target surface point",
            "pck_thresholds": [0.05, 0.10],
            "geodesic_prediction": "nearest raw vertex to continuous transfer",
            "geodesic_graph": "unique undirected raw-target mesh edges",
            "gate_thresholds_copied_exactly_from": PANEL_ID,
        },
        "python_executable": sys.executable,
        "python_executable_sha256": sha256(Path(sys.executable).resolve()),
        "native_extension": native_extension.name,
        "native_extension_sha256": sha256(native_extension),
        "runtime_environment": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "python": platform.python_version(),
            "python_compiler": platform.python_compiler(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }


def main() -> None:
    run_started = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "benchmark_root",
        type=Path,
        help="CorrsBenchmark directory containing Data/ and Results/",
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    sidecar_root = output.parent / f"{output.stem}.continuous-bulk-sidecars"

    preflight_stage = "manifest_validation"
    try:
        manifest = load_manifest(MANIFEST_PATH)
        if [pair["id"] for pair in manifest["pairs"]] != list(
            dict.fromkeys(pair["id"] for pair in manifest["pairs"])
        ):
            raise ValueError("continuous-bulk smoke pair order is not unique")
        contract = _run_contract(manifest)
        run_key = _canonical_digest(contract)
        preflight_stage = "dataset_verification"
        verification_started = time.perf_counter()
        verification = verify_dataset(arguments.benchmark_root, manifest)
        verification_seconds = time.perf_counter() - verification_started
    except Exception as error:
        payload = {
            "schema_version": 1,
            "benchmark": BENCHMARK_ID,
            "experimental": True,
            "production_evidence": False,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "rejected",
            "summary": {"passed": False},
            "failure_stage": preflight_stage,
            "failure": {"type": type(error).__name__, "message": str(error)},
            "timing": {"total_elapsed_seconds": time.perf_counter() - run_started},
        }
        print(_write_json(output, payload), end="")
        raise SystemExit(1) from None

    records: list[dict] = []
    for pair in manifest["pairs"]:
        record = run_pair(
            arguments.benchmark_root,
            manifest,
            pair,
            sidecar_root,
            run_key,
        )
        records.append(record)
        partial = {
            "schema_version": 1,
            "benchmark": BENCHMARK_ID,
            "experimental": True,
            "production_evidence": False,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "running",
            "run_key": run_key,
            "run_contract": contract,
            "dataset_verification": verification,
            "summary": _summary(records),
            "records": records,
            "timing": {
                "dataset_verification_seconds": verification_seconds,
                "total_elapsed_seconds": time.perf_counter() - run_started,
            },
        }
        _write_json(output, partial)

    aggregate = _summary(records)
    payload = {
        "schema_version": 1,
        "benchmark": BENCHMARK_ID,
        "experimental": True,
        "production_evidence": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed" if aggregate["passed"] else "failed",
        "run_key": run_key,
        "run_contract": contract,
        "dataset_verification": verification,
        "sidecar_root": str(sidecar_root),
        "summary": aggregate,
        "records": records,
        "timing": {
            "dataset_verification_seconds": verification_seconds,
            "total_elapsed_seconds": time.perf_counter() - run_started,
        },
        "peak_memory": {
            "process_peak_rss_bytes": _process_peak_rss_bytes(),
            "scope": "complete runner process",
        },
    }
    print(_write_json(output, payload), end="")
    if not aggregate["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
