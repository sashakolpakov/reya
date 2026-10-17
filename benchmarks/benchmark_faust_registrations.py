#!/usr/bin/env python3
"""Run REYA on the 100 registered meshes in the official MPI-FAUST archive.

The registered training meshes share one 6,890-vertex template, so vertex
``i`` on every source has the exact target ``i`` on every other registration.
This runner evaluates REYA itself; FAUST supplies meshes and ground truth.
Raw FAUST scans are deliberately excluded because they are open, non-manifold
scan surfaces and REYA does not yet have a certified point-cloud front end.

Uniformization is cached once per mesh.  Pair registration is independently
checkpointed and may be deterministically sharded for the complete 9,900
directed-pair experiment.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import resource
import sys
import tempfile
import time
from typing import Any, BinaryIO
import zipfile

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reya import (
    CenteringResult,
    ParameterizationResult,
    register_parameterizations,
    spherical_parameterize,
)
from reya._validation import triangle_areas, validate_closed_genus_zero


ROOT = Path(__file__).resolve().parents[1]
FAUST_ARCHIVE_BYTES = 1_352_156_055
FAUST_ARCHIVE_SHA256 = (
    "38bedf32cf50e0e3a7e37e607739ff75d24c118c84b727378a6cdf6986c28929"
)
REGISTRATION_PREFIX = "MPI-FAUST/training/registrations"
REGISTRATION_IDS = tuple(f"{index:03d}" for index in range(100))
CACHE_SCHEMA_VERSION = 1
CHECKPOINT_SCHEMA_VERSION = 1


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _canonical_digest(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _process_peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def _write_json(path: Path | None, payload: dict[str, Any]) -> str:
    rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_text(rendered)
        temporary.replace(path)
    return rendered


def _parameterization_code_sha256() -> str:
    paths = [
        ROOT / "reya" / "_validation.py",
        ROOT / "reya" / "conformal.py",
        ROOT / "reya" / "mobius.py",
        ROOT / "reya" / "parameterization.py",
    ]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _runner_code_sha256() -> str:
    paths = sorted((ROOT / "reya").glob("*.py")) + [Path(__file__).resolve()]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _git_sha() -> str | None:
    # Worktrees store a text pointer rather than a .git directory. Avoid
    # importing subprocess merely for provenance when Git metadata is absent.
    try:
        import subprocess

        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (FileNotFoundError, OSError, subprocess.CalledProcessError):
        return None


def _read_faust_ply(stream: BinaryIO) -> tuple[np.ndarray, np.ndarray]:
    """Read the exact binary-little-endian triangular PLY used by FAUST."""
    header: list[str] = []
    while True:
        raw = stream.readline()
        if not raw:
            raise ValueError("FAUST PLY omitted end_header")
        try:
            line = raw.decode("ascii").strip()
        except UnicodeDecodeError as error:
            raise ValueError("FAUST PLY header is not ASCII") from error
        header.append(line)
        if line == "end_header":
            break
        if len(header) > 128:
            raise ValueError("FAUST PLY header is unexpectedly long")

    if not header or header[0] != "ply":
        raise ValueError("FAUST asset is not a PLY file")
    if "format binary_little_endian 1.0" not in header:
        raise ValueError("FAUST PLY must use binary_little_endian 1.0")
    try:
        vertex_count = int(
            next(line.split()[2] for line in header if line.startswith("element vertex "))
        )
        face_count = int(
            next(line.split()[2] for line in header if line.startswith("element face "))
        )
    except (StopIteration, IndexError, ValueError) as error:
        raise ValueError("FAUST PLY omitted valid vertex or face counts") from error
    if vertex_count < 4 or face_count < 4:
        raise ValueError("FAUST PLY is too small to represent a closed surface")

    vertex_element = header.index(f"element vertex {vertex_count}")
    face_element = header.index(f"element face {face_count}")
    if face_element <= vertex_element:
        raise ValueError("FAUST PLY element order is unsupported")
    vertex_properties = [
        line
        for line in header[vertex_element + 1 : face_element]
        if line.startswith("property ")
    ]
    face_properties = [
        line
        for line in header[face_element + 1 :]
        if line.startswith("property ")
    ]
    if vertex_properties != [
        "property float x",
        "property float y",
        "property float z",
    ]:
        raise ValueError("FAUST PLY has an unsupported vertex property layout")
    if face_properties != ["property list uchar int vertex_indices"]:
        raise ValueError("FAUST PLY has an unsupported face property layout")

    body = stream.read()
    vertex_bytes = 12 * vertex_count
    face_dtype = np.dtype([("size", "u1"), ("vertices", "<i4", (3,))])
    expected_bytes = vertex_bytes + face_dtype.itemsize * face_count
    if len(body) != expected_bytes:
        raise ValueError(
            f"FAUST PLY body has {len(body)} bytes, expected {expected_bytes}"
        )
    vertices = np.frombuffer(
        body, dtype="<f4", count=3 * vertex_count
    ).reshape(vertex_count, 3)
    face_records = np.frombuffer(
        body, dtype=face_dtype, count=face_count, offset=vertex_bytes
    )
    if np.any(face_records["size"] != 3):
        raise ValueError("FAUST PLY contains a non-triangular face")
    return vertices.astype(float), np.asarray(face_records["vertices"], dtype=np.int64)


def registration_member(mesh_id: str) -> str:
    if mesh_id not in REGISTRATION_IDS:
        raise ValueError(f"unknown FAUST training registration ID: {mesh_id}")
    return f"{REGISTRATION_PREFIX}/tr_reg_{mesh_id}.ply"


def load_registration(
    archive: zipfile.ZipFile, mesh_id: str
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    member = registration_member(mesh_id)
    try:
        payload = archive.read(member)
        info = archive.getinfo(member)
    except KeyError as error:
        raise FileNotFoundError(f"FAUST archive omitted {member}") from error
    vertices, faces = _read_faust_ply(io.BytesIO(payload))
    validate_closed_genus_zero(vertices, faces)
    return vertices, faces, {
        "member": member,
        "bytes": len(payload),
        "crc32": f"{info.CRC:08x}",
        "sha256": _sha256_bytes(payload),
        "vertices": len(vertices),
        "faces": len(faces),
    }


def audit_archive(path: Path, *, verify_digest: bool = True) -> dict[str, Any]:
    archive_path = path.resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"MPI-FAUST archive does not exist: {archive_path}")
    size = archive_path.stat().st_size
    if size != FAUST_ARCHIVE_BYTES:
        raise ValueError(
            f"MPI-FAUST archive has {size} bytes, expected {FAUST_ARCHIVE_BYTES}"
        )
    digest = _sha256(archive_path) if verify_digest else None
    if digest is not None and digest != FAUST_ARCHIVE_SHA256:
        raise ValueError(
            f"MPI-FAUST archive has SHA-256 {digest}, expected {FAUST_ARCHIVE_SHA256}"
        )
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        expected_registrations = {registration_member(mesh_id) for mesh_id in REGISTRATION_IDS}
        missing = sorted(expected_registrations - names)
        if missing:
            raise ValueError(
                f"MPI-FAUST archive omitted {len(missing)} training registrations"
            )
        counts = {
            "training_scans": sum(
                name.startswith("MPI-FAUST/training/scans/") and name.endswith(".ply")
                for name in names
            ),
            "training_registrations": sum(
                name.startswith(f"{REGISTRATION_PREFIX}/") and name.endswith(".ply")
                for name in names
            ),
            "training_reliability_masks": sum(
                name.startswith("MPI-FAUST/training/ground_truth_vertices/")
                and name.endswith(".txt")
                for name in names
            ),
            "test_scans": sum(
                name.startswith("MPI-FAUST/test/scans/") and name.endswith(".ply")
                for name in names
            ),
        }
        if counts != {
            "training_scans": 100,
            "training_registrations": 100,
            "training_reliability_masks": 100,
            "test_scans": 200,
        }:
            raise ValueError(f"MPI-FAUST archive member counts changed: {counts}")
    return {
        "path": str(archive_path),
        "bytes": size,
        "sha256": digest,
        "expected_sha256": FAUST_ARCHIVE_SHA256,
        "digest_verified": verify_digest,
        **counts,
        "registered_meshes_directly_supported": 100,
        "raw_scan_meshes_excluded": 300,
        "directed_registration_pairs": 100 * 99,
    }


def parse_pair(value: str) -> tuple[str, str]:
    parts = value.replace("->", ":").split(":")
    if len(parts) != 2 or any(part not in REGISTRATION_IDS for part in parts):
        raise argparse.ArgumentTypeError(
            "FAUST pair must be SOURCE:TARGET with IDs from 000 through 099"
        )
    if parts[0] == parts[1]:
        raise argparse.ArgumentTypeError("FAUST source and target must differ")
    return parts[0], parts[1]


def parse_mesh_id(value: str) -> str:
    if value not in REGISTRATION_IDS:
        raise argparse.ArgumentTypeError(
            "FAUST mesh ID must be from 000 through 099"
        )
    return value


def select_pairs(
    requested: list[tuple[str, str]] | None,
    *,
    all_pairs: bool,
    touching_meshes: list[str] | None = None,
    shard_count: int = 1,
    shard_index: int = 0,
    max_pairs: int | None = None,
) -> list[tuple[str, str]]:
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("shard index must lie in [0, shard count)")
    if max_pairs is not None and max_pairs < 1:
        raise ValueError("max_pairs must be positive")
    if all_pairs:
        pairs = [
            (source, target)
            for source in REGISTRATION_IDS
            for target in REGISTRATION_IDS
            if source != target
        ]
    elif touching_meshes:
        selected = set(touching_meshes)
        if len(selected) != len(touching_meshes):
            raise ValueError("--touching-mesh cannot repeat a mesh ID")
        pairs = [
            (source, target)
            for source in REGISTRATION_IDS
            for target in REGISTRATION_IDS
            if source != target and (source in selected or target in selected)
        ]
    elif requested:
        pairs = list(requested)
        if len(pairs) != len(set(pairs)):
            raise ValueError("--pair cannot repeat a directed pair")
    else:
        raise ValueError(
            "select at least one --pair/--touching-mesh or pass --all-pairs"
        )
    pairs = [pair for index, pair in enumerate(pairs) if index % shard_count == shard_index]
    return pairs if max_pairs is None else pairs[:max_pairs]


def _cache_key(
    mesh_sha256: str, options: dict[str, Any], code_sha256: str
) -> str:
    return _canonical_digest(
        {
            "schema_version": CACHE_SCHEMA_VERSION,
            "mesh_sha256": mesh_sha256,
            "parameterization_options": options,
            "parameterization_code_sha256": code_sha256,
        }
    )


def _required_array(value: np.ndarray | None, name: str) -> np.ndarray:
    if value is None:
        raise RuntimeError(f"parameterization omitted cache field {name}")
    return np.asarray(value)


def save_parameterization_cache(
    path: Path,
    parameterization: ParameterizationResult,
    metadata: dict[str, Any],
) -> None:
    center = parameterization.centering
    optional = {
        "centering_transported_points": center.transported_points,
        "centering_log_area_scale": center.log_area_scale,
        "centering_transported_log_area_scale": center.transported_log_area_scale,
    }
    cache_metadata = {
        **metadata,
        "parameterization": {
            "flow_iterations": parameterization.flow_iterations,
            "radial_deviation": parameterization.radial_deviation,
            "sphere_area": parameterization.sphere_area,
            "min_spherical_face_area": parameterization.min_spherical_face_area,
            "method": parameterization.method,
            "anchor_attempts": parameterization.anchor_attempts,
            "flash_initializer": parameterization.flash_initializer,
            "flash_fixed_fraction": parameterization.flash_fixed_fraction,
            "centering_measure": parameterization.centering_measure,
            "centering_samples": parameterization.centering_samples,
        },
        "centering": {
            "iterations": center.iterations,
            "residual": center.residual,
            "converged": center.converged,
            "min_jacobian_eigenvalue": center.min_jacobian_eigenvalue,
            "optional_arrays": {
                name: value is not None for name, value in optional.items()
            },
        },
    }
    arrays = {
        "metadata": np.asarray(
            json.dumps(cache_metadata, sort_keys=True, allow_nan=False)
        ),
        "sphere_vertices": parameterization.sphere_vertices,
        "faces": parameterization.faces,
        "original_face_areas": parameterization.original_face_areas,
        "original_vertex_weights": parameterization.original_vertex_weights,
        "face_log_scale": parameterization.face_log_scale,
        "vertex_log_scale": parameterization.vertex_log_scale,
        "charge_points": _required_array(parameterization.charge_points, "charge_points"),
        "charge_weights": _required_array(
            parameterization.charge_weights, "charge_weights"
        ),
        "charge_features": _required_array(
            parameterization.charge_features, "charge_features"
        ),
        "precenter_sphere_vertices": _required_array(
            parameterization.precenter_sphere_vertices,
            "precenter_sphere_vertices",
        ),
        "centering_points": center.points,
        "centering_transform_centers": (
            np.stack(center.transform_centers)
            if center.transform_centers
            else np.empty((0, 3), dtype=float)
        ),
    }
    for name, value in optional.items():
        arrays[name] = (
            np.asarray(value) if value is not None else np.empty(0, dtype=float)
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        np.savez(stream, **arrays)
    temporary.replace(path)


def load_parameterization_cache(
    path: Path, expected_key: str
) -> tuple[ParameterizationResult, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as archive:
        expected_arrays = {
            "metadata",
            "sphere_vertices",
            "faces",
            "original_face_areas",
            "original_vertex_weights",
            "face_log_scale",
            "vertex_log_scale",
            "charge_points",
            "charge_weights",
            "charge_features",
            "precenter_sphere_vertices",
            "centering_points",
            "centering_transform_centers",
            "centering_transported_points",
            "centering_log_area_scale",
            "centering_transported_log_area_scale",
        }
        if set(archive.files) != expected_arrays:
            raise ValueError(f"parameterization cache has wrong array set: {path}")
        metadata = json.loads(str(np.asarray(archive["metadata"]).item()))
        if metadata.get("cache_key") != expected_key:
            raise ValueError(f"parameterization cache key changed: {path}")
        values = {
            name: np.asarray(archive[name]).copy()
            for name in expected_arrays - {"metadata"}
        }
    optional_flags = metadata["centering"]["optional_arrays"]

    def optional(name: str) -> np.ndarray | None:
        return values[name] if optional_flags[name] else None

    centers = tuple(
        row.copy() for row in values["centering_transform_centers"]
    )
    centering = CenteringResult(
        points=values["centering_points"],
        iterations=metadata["centering"]["iterations"],
        residual=metadata["centering"]["residual"],
        converged=metadata["centering"]["converged"],
        min_jacobian_eigenvalue=metadata["centering"][
            "min_jacobian_eigenvalue"
        ],
        transported_points=optional("centering_transported_points"),
        transform_centers=centers,
        log_area_scale=optional("centering_log_area_scale"),
        transported_log_area_scale=optional(
            "centering_transported_log_area_scale"
        ),
    )
    fields = metadata["parameterization"]
    result = ParameterizationResult(
        sphere_vertices=values["sphere_vertices"],
        faces=values["faces"].astype(np.int64, copy=False),
        original_face_areas=values["original_face_areas"],
        original_vertex_weights=values["original_vertex_weights"],
        face_log_scale=values["face_log_scale"],
        vertex_log_scale=values["vertex_log_scale"],
        flow_iterations=fields["flow_iterations"],
        radial_deviation=fields["radial_deviation"],
        sphere_area=fields["sphere_area"],
        min_spherical_face_area=fields["min_spherical_face_area"],
        centering=centering,
        method=fields["method"],
        anchor_attempts=fields["anchor_attempts"],
        flash_initializer=fields["flash_initializer"],
        flash_fixed_fraction=fields["flash_fixed_fraction"],
        centering_measure=fields["centering_measure"],
        centering_samples=fields["centering_samples"],
        charge_points=values["charge_points"],
        charge_weights=values["charge_weights"],
        charge_features=values["charge_features"],
        precenter_sphere_vertices=values["precenter_sphere_vertices"],
    )
    return result, metadata


def parameterize_cached(
    mesh_id: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    mesh_receipt: dict[str, Any],
    options: dict[str, Any],
    cache_directory: Path,
    code_sha256: str,
) -> tuple[ParameterizationResult, dict[str, Any]]:
    key = _cache_key(mesh_receipt["sha256"], options, code_sha256)
    path = cache_directory / f"tr_reg_{mesh_id}.{key[:16]}.npz"
    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if path.is_file():
            result, metadata = load_parameterization_cache(path, key)
            cache_hit = True
        else:
            result = spherical_parameterize(vertices, faces, **options)
            metadata = {
                "schema_version": CACHE_SCHEMA_VERSION,
                "cache_key": key,
                "mesh_id": mesh_id,
                "mesh_sha256": mesh_receipt["sha256"],
                "parameterization_options": options,
                "parameterization_code_sha256": code_sha256,
            }
            save_parameterization_cache(path, result, metadata)
            cache_hit = False
    return result, {
        "mesh_id": mesh_id,
        "cache_hit": cache_hit,
        "cache_file": path.name,
        "cache_key": key,
        "cache_bytes": path.stat().st_size,
        "elapsed_seconds": time.perf_counter() - started,
        "method": result.method,
        "flash_initializer": result.flash_initializer,
        "flash_fixed_fraction": result.flash_fixed_fraction,
        "minimum_spherical_face_area": result.min_spherical_face_area,
        "centering_residual": result.centering.residual,
    }


class FaustAssetStore:
    """Load only the parameterizations needed by the current pair.

    Complete FAUST shards touch all 100 registrations.  Retaining every mesh
    and every cached parameterization multiplies that footprint in each shard
    process.  This small LRU keeps the current source hot while targets change
    and bounds each process to a caller-registered number of resident assets.
    """

    def __init__(
        self,
        archive: zipfile.ZipFile,
        mesh_receipts: dict[str, dict[str, Any]],
        cache_receipts: dict[str, dict[str, Any]],
        cache_directory: Path,
        *,
        capacity: int,
    ) -> None:
        if capacity < 2:
            raise ValueError("FAUST asset-cache capacity must be at least two")
        if set(mesh_receipts) != set(cache_receipts):
            raise ValueError("FAUST mesh and parameterization inventories differ")
        self.archive = archive
        self.mesh_receipts = mesh_receipts
        self.cache_receipts = cache_receipts
        self.cache_directory = cache_directory
        self.capacity = capacity
        self.assets: OrderedDict[
            str,
            tuple[
                np.ndarray,
                np.ndarray,
                dict[str, Any],
                ParameterizationResult,
            ],
        ] = OrderedDict()
        self.loads = 0
        self.hits = 0
        self.evictions = 0
        self.maximum_resident_assets = 0

    def load(
        self, mesh_id: str
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        dict[str, Any],
        ParameterizationResult,
    ]:
        if mesh_id in self.assets:
            self.hits += 1
            self.assets.move_to_end(mesh_id)
            return self.assets[mesh_id]
        if mesh_id not in self.mesh_receipts:
            raise ValueError(f"mesh {mesh_id} was not prepared for this FAUST shard")

        vertices, faces, observed_mesh_receipt = load_registration(
            self.archive, mesh_id
        )
        expected_mesh_receipt = self.mesh_receipts[mesh_id]
        if observed_mesh_receipt != expected_mesh_receipt:
            raise ValueError(f"FAUST mesh receipt changed after preparation: {mesh_id}")
        cache_receipt = self.cache_receipts[mesh_id]
        parameterization, metadata = load_parameterization_cache(
            self.cache_directory / cache_receipt["cache_file"],
            cache_receipt["cache_key"],
        )
        if metadata.get("mesh_id") != mesh_id:
            raise ValueError(f"FAUST parameterization cache identity changed: {mesh_id}")

        asset = (vertices, faces, observed_mesh_receipt, parameterization)
        self.assets[mesh_id] = asset
        self.loads += 1
        if len(self.assets) > self.capacity:
            self.assets.popitem(last=False)
            self.evictions += 1
        self.maximum_resident_assets = max(
            self.maximum_resident_assets, len(self.assets)
        )
        return asset

    def receipt(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "policy": "least-recently-used prepared FAUST mesh/parameterization assets",
            "capacity": self.capacity,
            "loads": self.loads,
            "hits": self.hits,
            "evictions": self.evictions,
            "maximum_resident_assets": self.maximum_resident_assets,
            "resident_assets_at_finish": len(self.assets),
        }


def _metric(vertices: np.ndarray, faces: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    truth = np.arange(len(vertices), dtype=np.int64)
    if predicted.shape != truth.shape or np.any(predicted < 0) or np.any(
        predicted >= len(vertices)
    ):
        raise ValueError("REYA prediction has invalid FAUST target indices")
    area_scale = float(np.sqrt(triangle_areas(vertices, faces).sum()))
    errors = np.linalg.norm(vertices[predicted] - vertices, axis=1) / area_scale
    return {
        "normalization": "sqrt(target surface area)",
        "query_count": len(errors),
        "mean": float(np.mean(errors)),
        "median": float(np.median(errors)),
        "p75": float(np.quantile(errors, 0.75)),
        "p90": float(np.quantile(errors, 0.90)),
        "p95": float(np.quantile(errors, 0.95)),
        "p99": float(np.quantile(errors, 0.99)),
        "pck_0.01": float(np.mean(errors <= 0.01)),
        "pck_0.05": float(np.mean(errors <= 0.05)),
        "pck_0.10": float(np.mean(errors <= 0.10)),
        "exact_vertex_fraction": float(np.mean(predicted == truth)),
        "unique_target_vertices": int(len(np.unique(predicted))),
        "unique_target_fraction": float(len(np.unique(predicted)) / len(predicted)),
    }


def _refinement_receipt(refinement: Any) -> dict[str, Any] | None:
    if refinement is None:
        return None

    def listed(value: np.ndarray | None) -> list[float] | None:
        return None if value is None else value.tolist()

    return {
        "fraction": refinement.fraction,
        "retained_count": refinement.retained_count,
        "angular_update": refinement.angular_update,
        "initial_candidate_index": refinement.initial_candidate_index,
        "selected_candidate_index": refinement.selected_candidate_index,
        "candidate_scores": listed(refinement.candidate_scores),
        "candidate_refined_rotations": listed(
            refinement.candidate_refined_rotations
        ),
        "candidate_margin": refinement.candidate_margin,
        "candidate_angular_updates": listed(refinement.candidate_angular_updates),
        "candidate_angular_medians": listed(refinement.candidate_angular_medians),
        "candidate_forward_unique_fractions": listed(
            refinement.candidate_forward_unique_fractions
        ),
        "candidate_reverse_unique_fractions": listed(
            refinement.candidate_reverse_unique_fractions
        ),
        "candidate_mutual_fractions": listed(refinement.candidate_mutual_fractions),
        "candidate_cycle_scores": listed(refinement.candidate_cycle_scores),
        "candidate_cycle_margin": refinement.candidate_cycle_margin,
        "selection_policy": refinement.selection_policy,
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
        "candidate_surface_edge_scores": listed(
            refinement.candidate_surface_edge_scores
        ),
        "candidate_surface_procrustes_scores": listed(
            refinement.candidate_surface_procrustes_scores
        ),
        "candidate_surface_sparse_procrustes_scores": listed(
            refinement.candidate_surface_sparse_procrustes_scores
        ),
        "candidate_surface_area_scores": listed(
            refinement.candidate_surface_area_scores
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
        "candidate_surface_intrinsic_edge_scores": listed(
            refinement.candidate_surface_intrinsic_edge_scores
        ),
        "candidate_surface_one_ring_metric_scores": listed(
            refinement.candidate_surface_one_ring_metric_scores
        ),
        "candidate_symmetric_descriptor_residual_scores": listed(
            refinement.candidate_symmetric_descriptor_residual_scores
        ),
        "candidate_conflict_surface_edge_scores": listed(
            refinement.candidate_conflict_surface_edge_scores
        ),
        "candidate_conflict_surface_procrustes_scores": listed(
            refinement.candidate_conflict_surface_procrustes_scores
        ),
        "candidate_conflict_surface_sparse_procrustes_scores": listed(
            refinement.candidate_conflict_surface_sparse_procrustes_scores
        ),
        "candidate_surface_conflict_unique_target_fractions": listed(
            refinement.candidate_surface_conflict_unique_target_fractions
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


def run_pair(
    source_id: str,
    target_id: str,
    assets: FaustAssetStore,
    registration_options: dict[str, Any],
) -> dict[str, Any]:
    pair_id = f"{source_id}-to-{target_id}"
    started = time.perf_counter()
    stage = "registration"
    record: dict[str, Any] = {"pair_id": pair_id, "source": source_id, "target": target_id}
    try:
        (
            source_vertices,
            source_faces,
            source_receipt,
            source_parameterization,
        ) = assets.load(source_id)
        (
            target_vertices,
            target_faces,
            target_receipt,
            target_parameterization,
        ) = assets.load(target_id)
        if not np.array_equal(source_faces, target_faces):
            raise ValueError("FAUST registrations no longer share template connectivity")
        clock = time.perf_counter()
        result = register_parameterizations(
            source_parameterization,
            target_parameterization,
            target_vertices,
            src_vertices=source_vertices,
            compute_surface_transfer=False,
            **registration_options,
        )
        registration_seconds = time.perf_counter() - clock
        stage = "evaluation"
        record.update(
            {
                "status": "completed",
                "assets": {
                    "source_sha256": source_receipt["sha256"],
                    "target_sha256": target_receipt["sha256"],
                    "shared_template_connectivity": True,
                },
                "ground_truth": "exact common template vertex i maps to vertex i",
                "methods": {
                    "reya_density_vertex": _metric(
                        target_vertices, target_faces, result.src_to_dst
                    ),
                    "sphere_nearest_vertex_ablation": _metric(
                        target_vertices,
                        target_faces,
                        result.geometric_src_to_dst,
                    ),
                },
                "diagnostics": {
                    "mean_angular_error": result.mean_angular_error,
                    "alignment_candidate": result.alignment.selected_candidate_index,
                    "alignment_candidate_margin": result.alignment.candidate_margin,
                    "alignment_candidate_signs": (
                        result.alignment.candidate_signs.tolist()
                    ),
                    "rotation_refinement": _refinement_receipt(
                        result.rotation_refinement
                    ),
                },
                "timing": {"registration_seconds": registration_seconds},
            }
        )
    except Exception as error:
        record.update(
            {
                "status": "rejected",
                "failure_stage": stage,
                "failure": {"type": type(error).__name__, "message": str(error)},
                "timing": {},
            }
        )
    record["timing"]["pair_elapsed_seconds"] = time.perf_counter() - started
    record["peak_memory"] = {
        "process_peak_rss_bytes": _process_peak_rss_bytes(),
        "scope": "complete runner process",
    }
    return record


def _checkpoint_records(
    path: Path | None, run_key: str, selected: set[str]
) -> dict[str, dict[str, Any]]:
    if path is None or not path.exists():
        return {}
    records: dict[str, dict[str, Any]] = {}
    lines = path.read_text().splitlines()
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            if line_number == len(lines):
                break
            raise ValueError(f"checkpoint line {line_number} is not valid JSON") from None
        if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError("checkpoint schema version changed")
        if payload.get("run_key") != run_key:
            raise ValueError("checkpoint belongs to a different FAUST run contract")
        pair_id = payload.get("pair_id")
        record = payload.get("record")
        if pair_id not in selected or pair_id in records:
            raise ValueError(f"checkpoint has an invalid or repeated pair: {pair_id}")
        if not isinstance(record, dict) or record.get("pair_id") != pair_id:
            raise ValueError(f"checkpoint record identity changed: {pair_id}")
        if payload.get("record_sha256") != _canonical_digest(record):
            raise ValueError(f"checkpoint record checksum changed: {pair_id}")
        records[pair_id] = record
    return records


def _append_checkpoint(path: Path | None, run_key: str, record: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "run_key": run_key,
        "pair_id": record["pair_id"],
        "record_sha256": _canonical_digest(record),
        "record": record,
    }
    with path.open("a") as stream:
        stream.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [record for record in records if record["status"] == "completed"]
    rejected = [record for record in records if record["status"] == "rejected"]
    summary: dict[str, Any] = {
        "selected_pairs": len(records),
        "completed_pairs": len(completed),
        "rejected_pairs": len(rejected),
        "passed_execution": bool(records) and not rejected,
    }
    if completed:
        medians = np.asarray(
            [
                record["methods"]["reya_density_vertex"]["median"]
                for record in completed
            ]
        )
        pck = np.asarray(
            [
                record["methods"]["reya_density_vertex"]["pck_0.10"]
                for record in completed
            ]
        )
        summary.update(
            {
                "macro_pair_median_normalized_euclidean": float(np.mean(medians)),
                "median_pair_median_normalized_euclidean": float(np.median(medians)),
                "worst_pair_median_normalized_euclidean": float(np.max(medians)),
                "macro_pair_pck_0.10": float(np.mean(pck)),
                "median_pair_pck_0.10": float(np.median(pck)),
                "worst_pair_pck_0.10": float(np.min(pck)),
            }
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all-pairs", action="store_true")
    selection.add_argument("--pair", action="append", type=parse_pair, dest="pairs")
    selection.add_argument(
        "--touching-mesh",
        action="append",
        type=parse_mesh_id,
        dest="touching_meshes",
        help="select every directed pair having this endpoint; repeat for a union",
    )
    parser.add_argument(
        "--cache-directory",
        type=Path,
        default=Path(tempfile.gettempdir()) / "reya-faust-parameterizations",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-archive-digest", action="store_true")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-pairs", type=int)
    parser.add_argument(
        "--asset-cache-size",
        type=int,
        default=2,
        help="maximum prepared mesh/parameterization assets resident during pairs",
    )
    parser.add_argument("--flow-iterations", type=int, default=80)
    parser.add_argument("--step-size", type=float, default=0.1)
    parser.add_argument(
        "--parameterization-method", choices=("flash", "cmcf"), default="flash"
    )
    parser.add_argument("--flash-anchor-trials", type=int, default=8)
    parser.add_argument(
        "--flash-fallback-anchor-trials",
        type=int,
        default=32,
        help=(
            "fallback-only FLASH anchor budget; registered FAUST uses the "
            "externally gated 32-anchor shared-sampling configuration"
        ),
    )
    parser.add_argument(
        "--centering-measure",
        choices=("vertex-lumped", "triangle-3", "triangle-7"),
        default="triangle-3",
    )
    parser.add_argument("--feature-weight", type=float, default=0.25)
    parser.add_argument("--correspondence-feature-weight", type=float, default=1.0)
    parser.add_argument("--trim-fraction", type=float, default=1.0)
    parser.add_argument("--rotation-refinement-fraction", type=float, default=0.7)
    parser.add_argument("--rotation-candidate-rescore-margin", type=float, default=5e-3)
    parser.add_argument(
        "--rotation-candidate-rescore-policy",
        choices=("charge", "shared-sampling-cycle"),
        default="shared-sampling-cycle",
        help=(
            "use general continuous-charge selection or the explicit "
            "equal-sampling cycle selector"
        ),
    )
    parser.add_argument("--rotation-candidate-recovery-margin", type=float, default=5e-3)
    parser.add_argument("--rotation-candidate-recovery-ratio", type=float, default=0.75)
    parser.add_argument(
        "--rotation-symmetric-cycle-retry-unique-fraction",
        type=float,
        default=1.0 / 3.0,
        help=(
            "for exact shared-template sampling, retry all signs symmetrically "
            "when at most one third of provisional target vertices are covered"
        ),
    )
    parser.add_argument(
        "--rotation-surface-conflict-rescue-unique-fraction",
        type=float,
        default=0.48,
        help=(
            "for exact shared-template sampling, audit already-refined signs "
            "with bidirectional one-ring geometry above the severe-collapse "
            "retry band and up to this coverage; zero disables"
        ),
    )
    parser.add_argument(
        "--alignment-score-mode",
        choices=("nearest", "moments", "hybrid"),
        default="nearest",
    )
    arguments = parser.parse_args()

    try:
        pairs = select_pairs(
            arguments.pairs,
            all_pairs=arguments.all_pairs,
            touching_meshes=arguments.touching_meshes,
            shard_count=arguments.shard_count,
            shard_index=arguments.shard_index,
            max_pairs=arguments.max_pairs,
        )
        if arguments.output is not None and arguments.checkpoint is not None:
            if arguments.output.resolve() == arguments.checkpoint.resolve():
                raise ValueError("--output and --checkpoint must differ")
        if arguments.asset_cache_size < 2:
            raise ValueError("--asset-cache-size must be at least two")
        if arguments.flash_anchor_trials < 1:
            raise ValueError("--flash-anchor-trials must be positive")
        if arguments.flash_fallback_anchor_trials < 1:
            raise ValueError("--flash-fallback-anchor-trials must be positive")
        if not (
            0.0
            <= arguments.rotation_symmetric_cycle_retry_unique_fraction
            <= 1.0
        ):
            raise ValueError(
                "--rotation-symmetric-cycle-retry-unique-fraction must be in [0, 1]"
            )
        if not (
            0.0
            <= arguments.rotation_surface_conflict_rescue_unique_fraction
            <= 1.0
        ):
            raise ValueError(
                "--rotation-surface-conflict-rescue-unique-fraction must be in [0, 1]"
            )
        if (
            arguments.rotation_surface_conflict_rescue_unique_fraction > 0.0
            and arguments.rotation_surface_conflict_rescue_unique_fraction
            < arguments.rotation_symmetric_cycle_retry_unique_fraction
        ):
            raise ValueError(
                "surface conflict rescue coverage must not be below symmetric "
                "retry coverage"
            )
        archive_receipt = audit_archive(
            arguments.archive, verify_digest=not arguments.skip_archive_digest
        )
    except (FileNotFoundError, OSError, ValueError, zipfile.BadZipFile) as error:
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
        "rotation_candidate_rescore_margin": arguments.rotation_candidate_rescore_margin,
        "rotation_candidate_rescore_policy": (
            arguments.rotation_candidate_rescore_policy
        ),
        "rotation_candidate_recovery_margin": arguments.rotation_candidate_recovery_margin,
        "rotation_candidate_recovery_ratio": arguments.rotation_candidate_recovery_ratio,
        "rotation_symmetric_cycle_retry_unique_fraction": (
            arguments.rotation_symmetric_cycle_retry_unique_fraction
        ),
        "rotation_surface_conflict_rescue_unique_fraction": (
            arguments.rotation_surface_conflict_rescue_unique_fraction
        ),
    }
    pair_ids = [f"{source}-to-{target}" for source, target in pairs]
    runner_sha256 = _runner_code_sha256()
    parameterization_code_sha256 = _parameterization_code_sha256()
    run_contract = {
        "benchmark": "REYA on MPI-FAUST registered training meshes",
        "git_sha": _git_sha(),
        "runner_code_sha256": runner_sha256,
        "archive_sha256": archive_receipt["sha256"] or FAUST_ARCHIVE_SHA256,
        "pair_ids": pair_ids,
        "all_pairs": arguments.all_pairs,
        "touching_meshes": arguments.touching_meshes,
        "shard_count": arguments.shard_count,
        "shard_index": arguments.shard_index,
        "max_pairs": arguments.max_pairs,
        "asset_cache_size": arguments.asset_cache_size,
        "parameterization_options": parameterization_options,
        "registration_options": registration_options,
        "prepare_only": arguments.prepare_only,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }
    run_key = _canonical_digest(run_contract)
    selected_ids = sorted({mesh_id for pair in pairs for mesh_id in pair})
    started = time.perf_counter()
    mesh_receipts: dict[str, dict[str, Any]] = {}
    cache_receipts: dict[str, dict[str, Any]] = {}
    preparation_receipts = []
    face_digest = None
    with zipfile.ZipFile(arguments.archive.resolve()) as archive:
        for completed, mesh_id in enumerate(selected_ids, start=1):
            vertices, faces, mesh_receipt = load_registration(archive, mesh_id)
            observed_face_digest = hashlib.sha256(
                faces.astype("<i8", copy=False).tobytes()
            ).hexdigest()
            if face_digest is None:
                face_digest = observed_face_digest
            elif observed_face_digest != face_digest:
                raise RuntimeError("FAUST registration connectivity changed")
            parameterization, cache_receipt = parameterize_cached(
                mesh_id,
                vertices,
                faces,
                mesh_receipt,
                parameterization_options,
                arguments.cache_directory.resolve(),
                parameterization_code_sha256,
            )
            mesh_receipts[mesh_id] = mesh_receipt
            cache_receipts[mesh_id] = cache_receipt
            preparation_receipts.append({"mesh": mesh_receipt, "cache": cache_receipt})
            print(
                f"[mesh {completed}/{len(selected_ids)}] {mesh_id}: "
                f"{'cache' if cache_receipt['cache_hit'] else 'computed'} "
                f"in {cache_receipt['elapsed_seconds']:.3f}s",
                file=sys.stderr,
                flush=True,
            )
            del vertices, faces, parameterization

    recovered = _checkpoint_records(arguments.checkpoint, run_key, set(pair_ids))
    records: list[dict[str, Any]] = []
    asset_cache_receipt = {
        "enabled": False,
        "policy": "pair execution skipped by --prepare-only",
        "capacity": arguments.asset_cache_size,
        "loads": 0,
        "hits": 0,
        "evictions": 0,
        "maximum_resident_assets": 0,
        "resident_assets_at_finish": 0,
    }
    if not arguments.prepare_only:
        with zipfile.ZipFile(arguments.archive.resolve()) as archive:
            assets = FaustAssetStore(
                archive,
                mesh_receipts,
                cache_receipts,
                arguments.cache_directory.resolve(),
                capacity=arguments.asset_cache_size,
            )
            for completed, (source_id, target_id) in enumerate(pairs, start=1):
                pair_id = f"{source_id}-to-{target_id}"
                if pair_id in recovered:
                    record = recovered[pair_id]
                    record["checkpoint_recovered"] = True
                else:
                    record = run_pair(
                        source_id,
                        target_id,
                        assets,
                        registration_options,
                    )
                    record["checkpoint_recovered"] = False
                    _append_checkpoint(arguments.checkpoint, run_key, record)
                records.append(record)
                metric = (
                    record.get("methods", {})
                    .get("reya_density_vertex", {})
                    .get("median")
                )
                suffix = "" if metric is None else f", median E={metric:.6f}"
                print(
                    f"[pair {completed}/{len(pairs)}] {pair_id}: "
                    f"{record['status']}{suffix}",
                    file=sys.stderr,
                    flush=True,
                )
            asset_cache_receipt = assets.receipt()

    payload = {
        "benchmark": "REYA on MPI-FAUST registered training meshes",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "closed common-template training registrations only; raw FAUST scans "
            "are not silently reconstructed or capped"
        ),
        "run_key": run_key,
        "run_contract": run_contract,
        "archive": archive_receipt,
        "ground_truth": {
            "policy": "all registrations share the exact template indexing i -> i",
            "queries_per_pair": 6890,
            "supervision_used_by_reya": False,
        },
        "pair_space": {
            "registered_meshes": 100,
            "complete_directed_pairs": 9900,
            "selected_pairs": len(pairs),
            "selected_meshes": len(selected_ids),
            "shard_count": arguments.shard_count,
            "shard_index": arguments.shard_index,
        },
        "topology": {
            "shared_face_connectivity_sha256": face_digest,
            "closed_genus_zero_validated_per_selected_mesh": True,
        },
        "parameterizations": preparation_receipts,
        "execution_asset_cache": asset_cache_receipt,
        "summary": (
            {
                "selected_pairs": len(pairs),
                "completed_pairs": 0,
                "rejected_pairs": 0,
                "prepare_only": True,
            }
            if arguments.prepare_only
            else summarize(records)
        ),
        "timing": {"total_elapsed_seconds": time.perf_counter() - started},
        "peak_memory": {
            "process_peak_rss_bytes": _process_peak_rss_bytes(),
            "scope": "complete runner process",
        },
        "records": records,
    }
    rendered = _write_json(arguments.output, payload)
    if arguments.output is None:
        print(rendered, end="")
    else:
        print(f"wrote {arguments.output}", file=sys.stderr)
    if records and any(record["status"] == "rejected" for record in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
