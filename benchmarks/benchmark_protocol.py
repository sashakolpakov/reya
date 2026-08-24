#!/usr/bin/env python3
"""Shared, fail-closed protocol helpers for REYA correspondence benchmarks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any

import numpy as np

from benchmarks.audit_surface_collection import stratified_topology
from benchmarks.benchmark_tosca_wolf import _off


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "benchmarks" / "manifests" / "full_reya_smoke_v2.json"
PANEL_ID = "full-reya-five-pair-smoke-v2"
SOFTWARE_NO_REGRESSION_GATE_SCOPE = "software_no_regression"
SOFTWARE_NO_REGRESSION_PAIR_IDS = frozenset(
    {
        "shrec07-5-to-6",
        "scape-mesh000-to-mesh001",
        "tosca-cat0-to-cat1",
    }
)

COLLECTION_DIRECTORIES = {
    "TOSCA": "Data/TOSCA/Meshes",
    "SCAPE": "Data/SCAPE/Meshes",
    "SHREC07": "Data/watertight_shrec07/Meshes",
}
REPAIR_OPERATIONS = (
    "normalize_vertex_links",
    "cap_boundaries",
    "compress_handles",
)
GROUND_TRUTH_POLICIES = {
    "dense_compatible_vertex_numbering",
    "ordered_sparse_official_landmarks",
}
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
EXPECTED_DATASET = {
    "package": "surface-correspondence",
    "archive": "SurfCorr2.0.benchmarks.bins.zip",
    "bytes": 184438709,
    "sha256": "ee007e8bae590f3aef226fd44178714481dd6233f2b1988c86af892d2ad0bbc5",
    "benchmark_root": "CorrsBenchmark",
}
EXPECTED_METRIC_POLICY = {
    "normalization": "sqrt(raw target surface area)",
    "euclidean_prediction": "Full REYA density-aware target vertex",
    "edge_geodesic": (
        "shortest paths on raw target mesh edges after assigning repaired-only "
        "predictions to their nearest raw target vertex"
    ),
    "pck_thresholds": [0.05, 0.1],
}
EXPECTED_REPAIR_POLICY = {
    "operation_order": list(REPAIR_OPERATIONS),
    "re_audit_after_each_operation": True,
    "original_vertex_index_policy": (
        "preserve the prefix [0, original_vertex_count) exactly; append repair "
        "vertices only"
    ),
    "cap_boundaries": {
        "max_boundary_length_fraction": 0.25,
        "max_boundary_edges": 512,
    },
    "normalize_vertex_links": {
        "max_split_vertices": 1,
        "max_link_components": 2,
    },
    "compress_handles": {
        "max_handles": 1,
        "max_generator_cycle_edges": 16,
        "max_cut_boundary_length_fraction": 0.1,
    },
}
EXPECTED_PAIR_PROTOCOL = {
    "tosca-wolf0-to-wolf1": {
        "panel_stratum": "clean_closed_genus_zero",
        "source": "tosca-wolf0",
        "target": "tosca-wolf1",
        "ground_truth": {
            "policy": "dense_compatible_vertex_numbering",
            "expected_population": 4344,
        },
        "quality_gates": {
            "normalized_euclidean_median_max": 0.025,
            "pck_0.10_min": 0.95,
        },
    },
    "tosca-wolf0-to-wolf2": {
        "panel_stratum": "clean_closed_genus_zero_hard_alignment",
        "source": "tosca-wolf0",
        "target": "tosca-wolf2",
        "ground_truth": {
            "policy": "dense_compatible_vertex_numbering",
            "expected_population": 4344,
        },
        "quality_gates": {
            "normalized_euclidean_median_max": 0.04,
            "pck_0.10_min": 0.88,
        },
    },
    "shrec07-5-to-6": {
        "panel_stratum": "positive_genus_compression_disc_surgery",
        "source": "shrec07-5",
        "target": "shrec07-6",
        "ground_truth": {
            "policy": "ordered_sparse_official_landmarks",
            "expected_population": 36,
            "symmetry_correction": "none",
            "query_asset": "shrec-official-query",
            "query_record_one_based": 5,
            "source_landmarks_asset": "shrec07-5-landmarks",
            "target_landmarks_asset": "shrec07-6-landmarks",
        },
        # Fixed smoke-observation checks only, not scientific validation gates.
        "quality_gate_scope": SOFTWARE_NO_REGRESSION_GATE_SCOPE,
        "quality_gates": {
            "normalized_euclidean_median_max": 0.10,
            "pck_0.10_min": 0.60,
        },
    },
    "scape-mesh000-to-mesh001": {
        "panel_stratum": "vertex_link_or_nonmanifold_surgery",
        "source": "scape-mesh000",
        "target": "scape-mesh001",
        "ground_truth": {
            "policy": "dense_compatible_vertex_numbering",
            "expected_population": 12500,
        },
        "quality_gate_scope": SOFTWARE_NO_REGRESSION_GATE_SCOPE,
        "quality_gates": {
            "normalized_euclidean_median_max": 0.05,
            "pck_0.10_min": 0.90,
        },
    },
    "tosca-cat0-to-cat1": {
        "panel_stratum": "boundary_surgery",
        "source": "tosca-cat0",
        "target": "tosca-cat1",
        "ground_truth": {
            "policy": "dense_compatible_vertex_numbering",
            "expected_population": 27894,
        },
        "quality_gate_scope": SOFTWARE_NO_REGRESSION_GATE_SCOPE,
        "quality_gates": {
            "normalized_euclidean_median_max": 0.12,
            "pck_0.10_min": 0.45,
        },
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"invalid smoke manifest: {message}")


def _validate_digest(value: Any, label: str) -> None:
    _require(isinstance(value, str) and SHA256_PATTERN.fullmatch(value) is not None,
             f"{label} must be a lowercase SHA256 digest")


def _validate_relative_path(value: Any, label: str) -> None:
    _require(isinstance(value, str) and value != "", f"{label} must be a path")
    path = PurePosixPath(value)
    _require(not path.is_absolute(), f"{label} must be relative")
    _require(".." not in path.parts and "." not in path.parts,
             f"{label} cannot contain '.' or '..'")
    _require("\\" not in value, f"{label} must use POSIX separators")


def _expected_repairs(topology: dict) -> list[str]:
    requirements = topology.get("repair_requirements", {})
    expected: list[str] = []
    if requirements.get("vertex_surgery") is True:
        expected.append("normalize_vertex_links")
    if requirements.get("boundary_surgery") is True:
        expected.append("cap_boundaries")
    if requirements.get("compression_disc_surgery") is True:
        expected.append("compress_handles")
    return expected


def validate_manifest(manifest: dict) -> None:
    """Validate the committed v2 five-pair protocol without dataset access."""
    _require(isinstance(manifest, dict), "document must be an object")
    _require(manifest.get("schema_version") == 1, "schema_version must be 1")
    _require(manifest.get("panel_id") == PANEL_ID,
             "unexpected panel_id")

    dataset = manifest.get("dataset")
    _require(dataset == EXPECTED_DATASET,
             "dataset identity changed without a new panel_id")
    _require(manifest.get("metric_policy") == EXPECTED_METRIC_POLICY,
             "metric policy changed without a new panel_id")

    policy = manifest.get("repair_policy")
    _require(
        policy == EXPECTED_REPAIR_POLICY,
        "repair policy changed without a new panel_id",
    )

    meshes = manifest.get("meshes")
    _require(isinstance(meshes, dict) and len(meshes) == 9,
             "the panel must reference exactly nine unique meshes")
    for mesh_id, mesh in meshes.items():
        _require(isinstance(mesh_id, str) and mesh_id, "mesh IDs must be non-empty")
        _require(isinstance(mesh, dict), f"mesh {mesh_id} must be an object")
        collection = mesh.get("collection")
        _require(collection in COLLECTION_DIRECTORIES,
                 f"mesh {mesh_id} has an unknown collection")
        _validate_relative_path(mesh.get("path"), f"mesh {mesh_id} path")
        expected_prefix = COLLECTION_DIRECTORIES[collection] + "/"
        _require(mesh["path"].startswith(expected_prefix),
                 f"mesh {mesh_id} path does not match its collection")
        _require(isinstance(mesh.get("bytes"), int) and mesh["bytes"] > 0,
                 f"mesh {mesh_id} bytes must be positive")
        _validate_digest(mesh.get("sha256"), f"mesh {mesh_id} sha256")
        topology = mesh.get("raw_topology")
        _require(isinstance(topology, dict), f"mesh {mesh_id} lacks raw topology")
        for field in ("vertices", "faces", "edges", "euler_characteristic"):
            _require(isinstance(topology.get(field), int),
                     f"mesh {mesh_id} topology {field} must be an integer")
        requirements = topology.get("repair_requirements")
        _require(isinstance(requirements, dict),
                 f"mesh {mesh_id} lacks repair requirements")
        operations = mesh.get("repair_operations")
        _require(isinstance(operations, list) and len(operations) == len(set(operations)),
                 f"mesh {mesh_id} repair operations must be a unique list")
        _require(all(operation in REPAIR_OPERATIONS for operation in operations),
                 f"mesh {mesh_id} has an unknown repair operation")
        _require(operations == _expected_repairs(topology),
                 f"mesh {mesh_id} repairs disagree with its raw topology")

    assets = manifest.get("protocol_assets")
    _require(isinstance(assets, dict), "protocol_assets must be an object")
    for asset_id, asset in assets.items():
        _require(isinstance(asset, dict), f"protocol asset {asset_id} must be an object")
        _validate_relative_path(asset.get("path"), f"protocol asset {asset_id} path")
        _require(isinstance(asset.get("bytes"), int) and asset["bytes"] > 0,
                 f"protocol asset {asset_id} bytes must be positive")
        _validate_digest(asset.get("sha256"), f"protocol asset {asset_id} sha256")

    pairs = manifest.get("pairs")
    _require(isinstance(pairs, list) and len(pairs) == 5,
             "the smoke panel must contain exactly five pairs")
    pair_ids = [pair.get("id") for pair in pairs if isinstance(pair, dict)]
    _require(
        len(pair_ids) == 5
        and len(set(pair_ids)) == 5
        and set(pair_ids) == set(EXPECTED_PAIR_PROTOCOL),
        "pair IDs must be the exact version-2 panel",
    )
    software_gate_ids = {
        pair["id"]
        for pair in pairs
        if pair.get("quality_gate_scope") == SOFTWARE_NO_REGRESSION_GATE_SCOPE
    }
    _require(
        software_gate_ids == SOFTWARE_NO_REGRESSION_PAIR_IDS,
        "software no-regression gate scope changed without a new panel_id",
    )
    endpoints: set[tuple[str, str]] = set()
    for pair in pairs:
        pair_id = pair["id"]
        expected_pair = EXPECTED_PAIR_PROTOCOL[pair_id]
        _require(
            set(pair) == {"id", *expected_pair},
            f"pair {pair_id} has fields outside the version-2 protocol",
        )
        for field in (
            "panel_stratum",
            "source",
            "target",
            "ground_truth",
            "quality_gate_scope",
        ):
            if field not in expected_pair:
                continue
            _require(pair.get(field) == expected_pair[field],
                     f"pair {pair_id} {field} changed without a new panel_id")
        _require(pair.get("quality_gates", {}) == expected_pair["quality_gates"],
                 f"pair {pair_id} quality gates changed without a new panel_id")
        source_id, target_id = pair.get("source"), pair.get("target")
        _require(source_id in meshes and target_id in meshes,
                 f"pair {pair_id} references an unknown mesh")
        _require(meshes[source_id]["collection"] == meshes[target_id]["collection"],
                 f"pair {pair_id} crosses collections")
        endpoint = (source_id, target_id)
        _require(endpoint not in endpoints, f"pair {pair_id} duplicates an endpoint pair")
        endpoints.add(endpoint)
        ground_truth = pair.get("ground_truth")
        _require(isinstance(ground_truth, dict), f"pair {pair_id} lacks ground truth")
        gt_policy = ground_truth.get("policy")
        _require(gt_policy in GROUND_TRUTH_POLICIES,
                 f"pair {pair_id} has an unknown ground-truth policy")
        population = ground_truth.get("expected_population")
        _require(isinstance(population, int) and population > 0,
                 f"pair {pair_id} expected population must be positive")
        if gt_policy == "dense_compatible_vertex_numbering":
            _require(meshes[source_id]["collection"] in {"TOSCA", "SCAPE"},
                     f"pair {pair_id} cannot use dense identity ground truth")
            _require(population == meshes[source_id]["raw_topology"]["vertices"]
                     == meshes[target_id]["raw_topology"]["vertices"],
                     f"pair {pair_id} dense population disagrees with its meshes")
        else:
            _require(meshes[source_id]["collection"] == "SHREC07",
                     f"pair {pair_id} sparse landmarks must be SHREC07")
            for field in ("query_asset", "source_landmarks_asset", "target_landmarks_asset"):
                _require(ground_truth.get(field) in assets,
                         f"pair {pair_id} references an unknown {field}")
            _require(ground_truth.get("symmetry_correction") == "none",
                     f"pair {pair_id} must not apply an implicit symmetry correction")
        for gate, value in pair.get("quality_gates", {}).items():
            _require(gate in {"normalized_euclidean_median_max", "pck_0.10_min"},
                     f"pair {pair_id} has an unknown quality gate")
            _require(isinstance(value, (int, float)) and np.isfinite(value),
                     f"pair {pair_id} quality gate {gate} must be finite")


def load_manifest(path: Path = MANIFEST_PATH) -> dict:
    manifest = json.loads(path.read_text())
    validate_manifest(manifest)
    return manifest


def asset_path(benchmark_root: Path, relative: str) -> Path:
    """Resolve a manifest path and reject traversal, including through symlinks."""
    _validate_relative_path(relative, "asset path")
    root = benchmark_root.resolve()
    candidate = (root / relative).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError(f"asset path escapes benchmark root: {relative}")
    return candidate


def _verify_asset(benchmark_root: Path, asset_id: str, asset: dict) -> Path:
    path = asset_path(benchmark_root, asset["path"])
    if not path.is_file():
        raise ValueError(f"missing pinned asset {asset_id}: {asset['path']}")
    observed_bytes = path.stat().st_size
    if observed_bytes != asset["bytes"]:
        raise ValueError(
            f"pinned asset {asset_id} has {observed_bytes} bytes; expected {asset['bytes']}"
        )
    observed_digest = sha256(path)
    if observed_digest != asset["sha256"]:
        raise ValueError(
            f"pinned asset {asset_id} has SHA256 {observed_digest}; expected {asset['sha256']}"
        )
    return path


def official_shrec_pairs(path: Path) -> tuple[tuple[str, str], ...]:
    """Parse official six-line query records into global SHREC mesh numbers."""
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if len(lines) % 6:
        raise ValueError("official SHREC query has an incomplete six-line record")
    pairs: list[tuple[str, str]] = []
    for offset in range(0, len(lines), 6):
        source_dataset, source_class_text, source_instance_text = lines[offset:offset + 3]
        target_dataset, target_class_text, target_instance_text = lines[offset + 3:offset + 6]
        if source_dataset != "SHREC" or target_dataset != "SHREC":
            raise ValueError("official SHREC query contains a non-SHREC endpoint")
        try:
            source_class, target_class = int(source_class_text), int(target_class_text)
            source_instance, target_instance = int(source_instance_text), int(target_instance_text)
        except ValueError as error:
            raise ValueError("official SHREC query contains a non-integer endpoint") from error
        if source_class != target_class:
            raise ValueError("official SHREC query pairs different classes")
        if not 1 <= source_class <= 20:
            raise ValueError("official SHREC query class lies outside 1 through 20")
        if not 1 <= source_instance <= 20 or not 1 <= target_instance <= 20:
            raise ValueError("official SHREC query instance lies outside 1 through 20")
        pairs.append(
            (
                str((source_class - 1) * 20 + source_instance),
                str((target_class - 1) * 20 + target_instance),
            )
        )
    if len(pairs) != len(set(pairs)):
        raise ValueError("official SHREC query contains duplicate directed pairs")
    return tuple(pairs)


def landmark_indices(path: Path, vertices: np.ndarray) -> np.ndarray:
    """Read zero-based ordered landmarks and verify their stored coordinates."""
    rows = np.atleast_2d(np.asarray(np.loadtxt(path), dtype=float))
    if rows.ndim != 2 or rows.shape[1] != 4:
        raise ValueError(f"{path.name} is not a four-column landmark file")
    indices = rows[:, 0].astype(np.int64)
    if not np.array_equal(rows[:, 0], indices):
        raise ValueError(f"{path.name} contains non-integral vertex indices")
    if np.any(indices < 0) or np.any(indices >= len(vertices)):
        raise ValueError(f"{path.name} contains an out-of-range vertex index")
    if len(np.unique(indices)) != len(indices):
        raise ValueError(f"{path.name} contains duplicate landmark vertices")
    coordinate_error = float(
        np.max(np.linalg.norm(vertices[indices] - rows[:, 1:4], axis=1))
    )
    if coordinate_error > 1e-10:
        raise ValueError(
            f"{path.name} landmark coordinates disagree with its mesh by {coordinate_error:g}"
        )
    return indices


def _compare_topology(mesh_id: str, expected: dict, observed: dict) -> None:
    for field, expected_value in expected.items():
        if field not in observed:
            raise ValueError(f"pinned mesh {mesh_id} topology omitted {field}")
        observed_value = observed[field]
        if isinstance(observed_value, np.ndarray):
            observed_value = observed_value.tolist()
        if observed_value != expected_value:
            raise ValueError(
                f"pinned mesh {mesh_id} topology {field} is {observed_value!r}; "
                f"expected {expected_value!r}"
            )


def verify_dataset(benchmark_root: Path, manifest: dict) -> dict:
    """Verify hashes, raw topology, dense numbering, and official SHREC landmarks."""
    validate_manifest(manifest)
    if not benchmark_root.is_dir():
        raise ValueError(f"benchmark root does not exist: {benchmark_root}")
    mesh_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    mesh_receipts: dict[str, dict] = {}
    for mesh_id, mesh in manifest["meshes"].items():
        path = _verify_asset(benchmark_root, mesh_id, mesh)
        vertices, faces = _off(path)
        observed_topology = stratified_topology(vertices, faces)
        _compare_topology(mesh_id, mesh["raw_topology"], observed_topology)
        mesh_data[mesh_id] = (vertices, faces)
        mesh_receipts[mesh_id] = {
            "path": mesh["path"],
            "bytes": mesh["bytes"],
            "sha256": mesh["sha256"],
            "raw_topology_verified": True,
        }

    asset_paths: dict[str, Path] = {}
    for asset_id, asset in manifest["protocol_assets"].items():
        asset_paths[asset_id] = _verify_asset(benchmark_root, asset_id, asset)

    query_id = "shrec-official-query"
    query_pairs = official_shrec_pairs(asset_paths[query_id])
    expected_pair_count = manifest["protocol_assets"][query_id]["expected_directed_pairs"]
    if len(query_pairs) != expected_pair_count:
        raise ValueError(
            f"official SHREC query has {len(query_pairs)} pairs; expected {expected_pair_count}"
        )

    for pair in manifest["pairs"]:
        source_id, target_id = pair["source"], pair["target"]
        source, _ = mesh_data[source_id]
        target, _ = mesh_data[target_id]
        ground_truth = pair["ground_truth"]
        population = ground_truth["expected_population"]
        if ground_truth["policy"] == "dense_compatible_vertex_numbering":
            if len(source) != population or len(target) != population:
                raise ValueError(f"pair {pair['id']} does not have its pinned dense population")
            continue
        expected = (
            manifest["meshes"][source_id]["shape"],
            manifest["meshes"][target_id]["shape"],
        )
        positions = [index for index, candidate in enumerate(query_pairs) if candidate == expected]
        if len(positions) != 1:
            raise ValueError(f"pair {pair['id']} does not occur exactly once in the official query")
        if positions[0] + 1 != ground_truth["query_record_one_based"]:
            raise ValueError(f"pair {pair['id']} official query record changed")
        source_indices = landmark_indices(
            asset_paths[ground_truth["source_landmarks_asset"]], source
        )
        target_indices = landmark_indices(
            asset_paths[ground_truth["target_landmarks_asset"]], target
        )
        if len(source_indices) != population or len(target_indices) != population:
            raise ValueError(f"pair {pair['id']} landmark population changed")

    return {
        "verified": True,
        "mesh_assets": mesh_receipts,
        "protocol_assets": {
            asset_id: {
                "path": asset["path"],
                "bytes": asset["bytes"],
                "sha256": asset["sha256"],
            }
            for asset_id, asset in manifest["protocol_assets"].items()
        },
        "official_shrec_directed_pairs": len(query_pairs),
        "smoke_pairs": len(manifest["pairs"]),
    }


def load_ground_truth(
    benchmark_root: Path,
    manifest: dict,
    pair: dict,
    source_vertices: np.ndarray,
    target_vertices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load a manifest pair's evaluation indices without inventing correspondences."""
    ground_truth = pair["ground_truth"]
    population = ground_truth["expected_population"]
    if ground_truth["policy"] == "dense_compatible_vertex_numbering":
        if len(source_vertices) != population or len(target_vertices) != population:
            raise ValueError(f"pair {pair['id']} dense population changed")
        indices = np.arange(population, dtype=np.int64)
        return indices, indices.copy(), {
            "policy": ground_truth["policy"],
            "expected_population": population,
        }
    assets = manifest["protocol_assets"]
    source_path = asset_path(
        benchmark_root, assets[ground_truth["source_landmarks_asset"]]["path"]
    )
    target_path = asset_path(
        benchmark_root, assets[ground_truth["target_landmarks_asset"]]["path"]
    )
    source_indices = landmark_indices(source_path, source_vertices)
    target_indices = landmark_indices(target_path, target_vertices)
    return source_indices, target_indices, {
        "policy": ground_truth["policy"],
        "expected_population": population,
        "symmetry_correction": ground_truth["symmetry_correction"],
        "query_record_one_based": ground_truth["query_record_one_based"],
        "source_landmarks_sha256": assets[ground_truth["source_landmarks_asset"]]["sha256"],
        "target_landmarks_sha256": assets[ground_truth["target_landmarks_asset"]]["sha256"],
    }
