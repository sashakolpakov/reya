#!/usr/bin/env python3
"""Run the hash-pinned, five-pair Full REYA correspondence smoke panel."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
import platform
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from typing import Any
import zipfile

import numpy as np
import scipy
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.audit_surface_collection import stratified_topology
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
QUERY_DETAILS_SCHEMA_VERSION = 1
QUERY_DETAIL_METHODS = (
    "full_reya_density_vertex",
    "sphere_nearest_vertex_ablation",
    "continuous_surface_transfer_ablation",
)
QUERY_DETAIL_COUNT_ARRAYS = (
    "raw_source_vertex_count",
    "repaired_source_vertex_count",
    "raw_target_vertex_count",
    "raw_target_face_count",
    "repaired_target_vertex_count",
    "repaired_target_face_count",
)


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


def _paths_overlap(first: Path, second: Path) -> bool:
    first_resolved = first.resolve()
    second_resolved = second.resolve()
    return (
        first_resolved == second_resolved
        or first_resolved in second_resolved.parents
        or second_resolved in first_resolved.parents
    )


def _canonical_detail_arrays(values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for name, value in sorted(values.items()):
        if not name or not all(character.isalnum() or character == "_" for character in name):
            raise ValueError(f"query-detail array name is invalid: {name!r}")
        array = np.asarray(value)
        if array.dtype.kind not in "biuf":
            raise ValueError(f"query-detail array {name} must be numeric")
        if array.dtype.kind == "b":
            array = array.astype(np.uint8)
        else:
            array = array.astype(array.dtype.newbyteorder("<"), copy=False)
        if array.ndim:
            array = np.ascontiguousarray(array)
        if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
            raise ValueError(f"query-detail array {name} contains a nonfinite value")
        arrays[name] = array
    return arrays


def _query_details_semantic_sha256(arrays: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256(b"reya-query-details-v1\0")
    for name, array in sorted(arrays.items()):
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(array.dtype.str.encode())
        digest.update(b"\0")
        digest.update(np.asarray((array.ndim, *array.shape), dtype="<u8").tobytes())
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _write_deterministic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
                for name, array in sorted(arrays.items()):
                    payload = io.BytesIO()
                    np.save(payload, array, allow_pickle=False)
                    info = zipfile.ZipInfo(f"{name}.npy", (1980, 1, 1, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_STORED
                    info.create_system = 3
                    info.external_attr = 0o600 << 16
                    archive.writestr(info, payload.getvalue())
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        directory_descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        if temporary.exists():
            temporary.unlink()


def _query_details_array_metadata(arrays: dict[str, np.ndarray]) -> dict:
    return {
        name: {
            "dtype": array.dtype.str,
            "shape": list(array.shape),
            "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
        }
        for name, array in sorted(arrays.items())
    }


def _query_detail_array_schema(
    query_count: int,
    transfer_count: int,
    geodesic_count: int,
    run_key_bytes: int,
    pair_id_bytes: int,
) -> dict[str, tuple[str, tuple[int, ...]]]:
    schema: dict[str, tuple[str, tuple[int, ...]]] = {
        "meta_schema_version": ("<u2", ()),
        "meta_run_key_utf8": ("|u1", (run_key_bytes,)),
        "meta_pair_id_utf8": ("|u1", (pair_id_bytes,)),
        "normalization_sqrt_raw_target_area": ("<f8", ()),
        "q_source_raw_id": ("<i8", (query_count,)),
        "q_truth_target_raw_id": ("<i8", (query_count,)),
        "transfer_source_repaired_id": ("<i8", (transfer_count,)),
        "transfer_target_repaired_face_id": ("<i8", (transfer_count,)),
        "transfer_target_repaired_face_vertices": ("<i8", (transfer_count, 3)),
        "transfer_barycentric": ("<f8", (transfer_count, 3)),
        "transfer_locator_used_global_fallback": ("|u1", (transfer_count,)),
        "transfer_preclip_min_barycentric": ("<f8", (transfer_count,)),
        "transfer_selected_face_chord_cross_norm": ("<f8", (transfer_count,)),
        "transfer_selected_face_gram_condition_number": (
            "<f8",
            (transfer_count,),
        ),
        "transfer_ray_plane_abs_cosine": ("<f8", (transfer_count,)),
        "transfer_minimum_oriented_edge_margin": ("<f8", (transfer_count,)),
        "g_query_position": ("<i8", (geodesic_count,)),
    }
    for name in QUERY_DETAIL_COUNT_ARRAYS:
        schema[name] = ("<i8", ())
    for method in QUERY_DETAIL_METHODS:
        schema[f"q_{method}_normalized_euclidean"] = ("<f8", (query_count,))
        schema[f"g_{method}_target_raw_id"] = ("<i8", (geodesic_count,))
        schema[f"g_{method}_normalized_edge_geodesic"] = (
            "<f8",
            (geodesic_count,),
        )
    for method in QUERY_DETAIL_METHODS[:2]:
        schema[f"q_{method}_target_repaired_id"] = ("<i8", (query_count,))
    return schema


def _validate_query_detail_contents(
    arrays: dict[str, np.ndarray],
    metadata: dict,
    run_key: str,
    pair_id: str,
    record: dict | None,
) -> None:
    for name in ("query_count", "transfer_query_count", "geodesic_sample_count"):
        value = metadata.get(name)
        if type(value) is not int or value < 0:
            raise ValueError(f"query details for {pair_id} have an invalid {name}")
    query_count = metadata["query_count"]
    transfer_count = metadata["transfer_query_count"]
    geodesic_count = metadata["geodesic_sample_count"]
    schema = _query_detail_array_schema(
        query_count,
        transfer_count,
        geodesic_count,
        len(run_key.encode()),
        len(pair_id.encode()),
    )
    if set(arrays) != set(schema):
        raise ValueError(f"query details for {pair_id} have the wrong array set")
    for name, (dtype, shape) in schema.items():
        array = arrays[name]
        if array.dtype.str != dtype or array.shape != shape or not array.flags.c_contiguous:
            raise ValueError(
                f"query details for {pair_id} have invalid {name} encoding"
            )

    if int(arrays["meta_schema_version"]) != QUERY_DETAILS_SCHEMA_VERSION:
        raise ValueError(f"query details for {pair_id} have the wrong embedded schema")
    try:
        stored_run_key = bytes(arrays["meta_run_key_utf8"]).decode("utf-8")
        stored_pair_id = bytes(arrays["meta_pair_id_utf8"]).decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"query details for {pair_id} have invalid identity bytes") from error
    if stored_run_key != run_key or stored_pair_id != pair_id:
        raise ValueError(f"query details for {pair_id} have the wrong identity")

    counts = {name: int(arrays[name]) for name in QUERY_DETAIL_COUNT_ARRAYS}
    if any(value <= 0 for value in counts.values()):
        raise ValueError(f"query details for {pair_id} have nonpositive mesh counts")
    if counts["repaired_source_vertex_count"] < counts["raw_source_vertex_count"]:
        raise ValueError(f"query details for {pair_id} shrink the source vertex prefix")
    if counts["repaired_target_vertex_count"] < counts["raw_target_vertex_count"]:
        raise ValueError(f"query details for {pair_id} shrink the target vertex prefix")
    if transfer_count != counts["repaired_source_vertex_count"]:
        raise ValueError(f"query details for {pair_id} have the wrong transfer population")

    source_ids = arrays["q_source_raw_id"]
    truth_ids = arrays["q_truth_target_raw_id"]
    if query_count == 0:
        raise ValueError(f"query details for {pair_id} have no evaluation queries")
    if (
        np.any(source_ids < 0)
        or np.any(source_ids >= counts["raw_source_vertex_count"])
        or len(np.unique(source_ids)) != query_count
    ):
        raise ValueError(f"query details for {pair_id} have invalid source query IDs")
    if (
        np.any(truth_ids < 0)
        or np.any(truth_ids >= counts["raw_target_vertex_count"])
        or len(np.unique(truth_ids)) != query_count
    ):
        raise ValueError(f"query details for {pair_id} have invalid truth IDs")

    for method in QUERY_DETAIL_METHODS[:2]:
        predictions = arrays[f"q_{method}_target_repaired_id"]
        if np.any(predictions < 0) or np.any(
            predictions >= counts["repaired_target_vertex_count"]
        ):
            raise ValueError(
                f"query details for {pair_id} have invalid repaired predictions"
            )
    for method in QUERY_DETAIL_METHODS:
        if np.any(arrays[f"q_{method}_normalized_euclidean"] < 0.0):
            raise ValueError(f"query details for {pair_id} have negative errors")

    transfer_source = arrays["transfer_source_repaired_id"]
    if not np.array_equal(transfer_source, np.arange(transfer_count)):
        raise ValueError(f"query details for {pair_id} reorder transfer queries")
    face_ids = arrays["transfer_target_repaired_face_id"]
    face_vertices = arrays["transfer_target_repaired_face_vertices"]
    if np.any(face_ids < 0) or np.any(face_ids >= counts["repaired_target_face_count"]):
        raise ValueError(f"query details for {pair_id} have invalid target face IDs")
    if np.any(face_vertices < 0) or np.any(
        face_vertices >= counts["repaired_target_vertex_count"]
    ):
        raise ValueError(f"query details for {pair_id} have invalid face vertices")
    if np.any(
        (face_vertices[:, 0] == face_vertices[:, 1])
        | (face_vertices[:, 1] == face_vertices[:, 2])
        | (face_vertices[:, 2] == face_vertices[:, 0])
    ):
        raise ValueError(f"query details for {pair_id} contain collapsed faces")
    barycentric = arrays["transfer_barycentric"]
    if np.any(barycentric < 0.0) or not np.allclose(
        barycentric.sum(axis=1), 1.0, rtol=0.0, atol=1e-12
    ):
        raise ValueError(f"query details for {pair_id} have invalid barycentrics")
    fallback = arrays["transfer_locator_used_global_fallback"]
    if np.any((fallback != 0) & (fallback != 1)):
        raise ValueError(f"query details for {pair_id} have invalid fallback flags")
    if np.any(arrays["transfer_selected_face_chord_cross_norm"] <= 0.0):
        raise ValueError(f"query details for {pair_id} have collapsed selected faces")
    if np.any(arrays["transfer_selected_face_gram_condition_number"] < 1.0):
        raise ValueError(f"query details for {pair_id} have invalid Gram conditioning")
    ray_cosine = arrays["transfer_ray_plane_abs_cosine"]
    if np.any(ray_cosine <= 0.0) or np.any(ray_cosine > 1.0 + 1e-12):
        raise ValueError(f"query details for {pair_id} have invalid ray incidence")

    sample = arrays["g_query_position"]
    if geodesic_count and (
        np.any(sample < 0)
        or np.any(sample >= query_count)
        or np.any(np.diff(sample) <= 0)
    ):
        raise ValueError(f"query details for {pair_id} have invalid geodesic rows")
    for method in QUERY_DETAIL_METHODS:
        prediction = arrays[f"g_{method}_target_raw_id"]
        errors = arrays[f"g_{method}_normalized_edge_geodesic"]
        if np.any(prediction < 0) or np.any(
            prediction >= counts["raw_target_vertex_count"]
        ):
            raise ValueError(
                f"query details for {pair_id} have invalid geodesic predictions"
            )
        if np.any(errors < 0.0):
            raise ValueError(f"query details for {pair_id} have negative geodesics")

    normalization = float(arrays["normalization_sqrt_raw_target_area"])
    if not np.isfinite(normalization) or normalization <= 0.0:
        raise ValueError(f"query details for {pair_id} have invalid normalization")
    if record is None:
        return
    if record.get("ground_truth", {}).get("expected_population") != query_count:
        raise ValueError(f"query details for {pair_id} disagree with ground truth")
    methods = record.get("methods", {})
    for method in QUERY_DETAIL_METHODS:
        observed = summary(arrays[f"q_{method}_normalized_euclidean"])
        if observed != methods.get(method, {}).get("normalized_euclidean"):
            raise ValueError(f"query details for {pair_id} disagree on Euclidean metrics")
    for method in QUERY_DETAIL_METHODS[:2]:
        exact = float(
            np.mean(arrays[f"q_{method}_target_repaired_id"] == truth_ids)
        )
        if exact != methods[method].get("exact_vertex_fraction"):
            raise ValueError(f"query details for {pair_id} disagree on exact matches")
    geodesic = record.get("geodesic_evaluation")
    if geodesic_count == 0:
        if geodesic is not None:
            raise ValueError(f"query details for {pair_id} omit declared geodesics")
        return
    if not isinstance(geodesic, dict):
        raise ValueError(f"query details for {pair_id} lack geodesic metadata")
    if (
        geodesic.get("sample_count") != geodesic_count
        or geodesic.get("population_count") != query_count
        or geodesic.get("sample_pair_index_sha256")
        != hashlib.sha256(sample.tobytes()).hexdigest()
    ):
        raise ValueError(f"query details for {pair_id} disagree on geodesic sampling")
    for method in QUERY_DETAIL_METHODS:
        observed = summary(arrays[f"g_{method}_normalized_edge_geodesic"])
        if observed != methods[method].get("normalized_edge_geodesic"):
            raise ValueError(f"query details for {pair_id} disagree on geodesic metrics")


def _write_query_details(
    root: Path,
    run_key: str,
    pair_id: str,
    values: dict[str, np.ndarray],
    record: dict | None = None,
) -> dict:
    if len(run_key) != 64 or any(character not in "0123456789abcdef" for character in run_key):
        raise ValueError("query-detail run key must be a lowercase SHA-256 digest")
    if not pair_id or any(
        not (character.isalnum() or character in "-_") for character in pair_id
    ):
        raise ValueError("query-detail pair ID is unsafe")
    arrays = _canonical_detail_arrays(
        {
            **values,
            "meta_schema_version": np.asarray(
                QUERY_DETAILS_SCHEMA_VERSION, dtype="<u2"
            ),
            "meta_run_key_utf8": np.frombuffer(run_key.encode(), dtype=np.uint8),
            "meta_pair_id_utf8": np.frombuffer(pair_id.encode(), dtype=np.uint8),
        }
    )
    root.mkdir(parents=True, exist_ok=True)
    resolved_root = root.resolve()
    run_directory = resolved_root / run_key
    try:
        run_directory.mkdir()
    except FileExistsError:
        pass
    if (
        run_directory.is_symlink()
        or not run_directory.is_dir()
        or run_directory.resolve() != run_directory
    ):
        raise ValueError("query-detail run directory is unsafe")
    path = run_directory / f"{pair_id}.query-details-v1.npz"
    _write_deterministic_npz(path, arrays)
    metadata = {
        "schema_version": QUERY_DETAILS_SCHEMA_VERSION,
        "relative_path": path.relative_to(resolved_root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "semantic_sha256": _query_details_semantic_sha256(arrays),
        "query_count": len(arrays["q_source_raw_id"]),
        "transfer_query_count": len(arrays["transfer_source_repaired_id"]),
        "geodesic_sample_count": len(arrays["g_query_position"]),
        "arrays": _query_details_array_metadata(arrays),
    }
    _validate_query_details_artifact(
        resolved_root,
        metadata,
        run_key,
        pair_id,
        record,
    )
    return metadata


def _validate_query_details_artifact(
    root: Path,
    metadata: dict,
    run_key: str,
    pair_id: str,
    record: dict | None = None,
) -> None:
    expected_metadata = {
        "schema_version",
        "relative_path",
        "bytes",
        "sha256",
        "semantic_sha256",
        "query_count",
        "transfer_query_count",
        "geodesic_sample_count",
        "arrays",
    }
    if not isinstance(metadata, dict) or set(metadata) != expected_metadata:
        raise ValueError(f"query details for {pair_id} have invalid metadata")
    if metadata.get("schema_version") != QUERY_DETAILS_SCHEMA_VERSION:
        raise ValueError(f"query details for {pair_id} use an unknown schema")
    relative = Path(metadata.get("relative_path", ""))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"query details for {pair_id} contain an unsafe path")
    resolved_root = root.resolve()
    expected_relative = Path(run_key) / f"{pair_id}.query-details-v1.npz"
    if relative != expected_relative:
        raise ValueError(f"query details for {pair_id} have the wrong filename")
    path = (root / relative).resolve()
    if path.parent.parent != resolved_root or path.parent.name != run_key:
        raise ValueError(f"query details for {pair_id} do not match their run directory")
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"query details for {pair_id} are missing: {relative}")
    if (
        type(metadata.get("bytes")) is not int
        or metadata["bytes"] <= 0
        or path.stat().st_size != metadata["bytes"]
        or sha256(path) != metadata.get("sha256")
    ):
        raise ValueError(f"query details for {pair_id} failed file integrity")
    try:
        with zipfile.ZipFile(path) as raw_archive:
            members = raw_archive.infolist()
            member_names = [member.filename for member in members]
            if (
                len(member_names) != len(set(member_names))
                or any(
                    not name.endswith(".npy") or "/" in name or "\\" in name
                    for name in member_names
                )
                or any(member.compress_type != zipfile.ZIP_STORED for member in members)
            ):
                raise ValueError("invalid deterministic NPZ members")
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise ValueError(f"query details for {pair_id} are unreadable: {error}") from error
    expected = metadata.get("arrays")
    if set(arrays) != set(expected or {}):
        raise ValueError(f"query details for {pair_id} have the wrong array set")
    canonical = _canonical_detail_arrays(arrays)
    if any(
        arrays[name].dtype.str != canonical[name].dtype.str
        or not arrays[name].flags.c_contiguous
        for name in arrays
    ):
        raise ValueError(f"query details for {pair_id} are not canonically encoded")
    arrays = canonical
    if _query_details_array_metadata(arrays) != expected:
        raise ValueError(f"query details for {pair_id} failed array integrity")
    if _query_details_semantic_sha256(arrays) != metadata.get("semantic_sha256"):
        raise ValueError(f"query details for {pair_id} failed semantic integrity")
    _validate_query_detail_contents(arrays, metadata, run_key, pair_id, record)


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
    if results:
        scope = pair.get("quality_gate_scope", "registered_accuracy")
    else:
        scope = "none"
    return {
        "scope": scope,
        "passed": all(result["passed"] for result in results),
        "checks": results,
    }


def _evaluate_registration(
    result: Any,
    raw_source_vertex_count: int,
    repaired_source_vertex_count: int,
    raw_target: np.ndarray,
    raw_target_faces: np.ndarray,
    repaired_target: np.ndarray,
    repaired_target_faces: np.ndarray,
    source_indices: np.ndarray,
    target_indices: np.ndarray,
    geodesic_samples: int,
    skip_geodesic: bool,
    collect_query_details: bool = False,
) -> tuple[dict, float | None, dict | None, dict[str, np.ndarray] | None]:
    target_truth = raw_target[target_indices]
    area_scale = float(np.sqrt(triangle_areas(raw_target, raw_target_faces).sum()))
    primary_points = repaired_target[result.src_to_dst]
    geometric_points = repaired_target[result.geometric_src_to_dst]
    transfer = result.surface_transfer
    if transfer is None:
        raise RuntimeError("registration omitted surface transfer")
    smooth_points = transfer.surface_points
    if smooth_points is None:
        raise RuntimeError("surface transfer omitted target surface points")
    euclidean_values = {
        "full_reya_density_vertex": (
            np.linalg.norm(primary_points[source_indices] - target_truth, axis=1)
            / area_scale
        ),
        "sphere_nearest_vertex_ablation": (
            np.linalg.norm(geometric_points[source_indices] - target_truth, axis=1)
            / area_scale
        ),
        "continuous_surface_transfer_ablation": (
            np.linalg.norm(smooth_points[source_indices] - target_truth, axis=1)
            / area_scale
        ),
    }
    methods = {
        "full_reya_density_vertex": {
            "normalized_euclidean": summary(
                euclidean_values["full_reya_density_vertex"]
            ),
            "exact_vertex_fraction": float(
                np.mean(result.src_to_dst[source_indices] == target_indices)
            ),
        },
        "sphere_nearest_vertex_ablation": {
            "normalized_euclidean": summary(
                euclidean_values["sphere_nearest_vertex_ablation"]
            ),
            "exact_vertex_fraction": float(
                np.mean(result.geometric_src_to_dst[source_indices] == target_indices)
            ),
        },
        "continuous_surface_transfer_ablation": {
            "normalized_euclidean": summary(
                euclidean_values["continuous_surface_transfer_ablation"]
            )
        },
    }
    detail_arrays: dict[str, np.ndarray] | None = None
    if collect_query_details:
        diagnostic_names = (
            "locator_used_global_fallback",
            "preclip_min_barycentric",
            "selected_face_chord_cross_norm",
            "selected_face_gram_condition_number",
            "ray_plane_abs_cosine",
            "minimum_oriented_edge_margin",
        )
        if any(getattr(transfer, name) is None for name in diagnostic_names):
            raise RuntimeError("surface transfer omitted query-detail diagnostics")
        transfer_face_ids = np.asarray(transfer.face_indices, dtype=np.int64)
        detail_arrays = {
            "normalization_sqrt_raw_target_area": np.asarray(area_scale),
            "raw_source_vertex_count": np.asarray(
                raw_source_vertex_count, dtype="<i8"
            ),
            "repaired_source_vertex_count": np.asarray(
                repaired_source_vertex_count, dtype="<i8"
            ),
            "raw_target_vertex_count": np.asarray(len(raw_target), dtype="<i8"),
            "raw_target_face_count": np.asarray(len(raw_target_faces), dtype="<i8"),
            "repaired_target_vertex_count": np.asarray(
                len(repaired_target), dtype="<i8"
            ),
            "repaired_target_face_count": np.asarray(
                len(repaired_target_faces), dtype="<i8"
            ),
            "q_source_raw_id": np.asarray(source_indices, dtype=np.int64),
            "q_truth_target_raw_id": np.asarray(target_indices, dtype=np.int64),
            "q_full_reya_density_vertex_target_repaired_id": np.asarray(
                result.src_to_dst[source_indices], dtype=np.int64
            ),
            "q_sphere_nearest_vertex_ablation_target_repaired_id": np.asarray(
                result.geometric_src_to_dst[source_indices], dtype=np.int64
            ),
            "q_full_reya_density_vertex_normalized_euclidean": euclidean_values[
                "full_reya_density_vertex"
            ],
            "q_sphere_nearest_vertex_ablation_normalized_euclidean": euclidean_values[
                "sphere_nearest_vertex_ablation"
            ],
            "q_continuous_surface_transfer_ablation_normalized_euclidean": euclidean_values[
                "continuous_surface_transfer_ablation"
            ],
            "transfer_source_repaired_id": np.arange(
                len(transfer_face_ids), dtype=np.int64
            ),
            "transfer_target_repaired_face_id": transfer_face_ids,
            "transfer_target_repaired_face_vertices": np.asarray(
                repaired_target_faces[transfer_face_ids], dtype=np.int64
            ),
            "transfer_barycentric": np.asarray(transfer.barycentric, dtype=float),
        }
        for name in diagnostic_names:
            detail_arrays[f"transfer_{name}"] = np.asarray(getattr(transfer, name))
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
            detail_arrays=detail_arrays,
        )
        geodesic_policy.update(
            {
                "target_index_space": "raw target mesh vertex IDs",
                "repair_only_prediction_policy": "nearest raw target vertex",
            }
        )
    elif detail_arrays is not None:
        detail_arrays["g_query_position"] = np.empty(0, dtype=np.int64)
        for name in methods:
            detail_arrays[f"g_{name}_target_raw_id"] = np.empty(0, dtype=np.int64)
            detail_arrays[f"g_{name}_normalized_edge_geodesic"] = np.empty(
                0, dtype=float
            )
    return methods, geodesic_seconds, geodesic_policy, detail_arrays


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
    query_details_root: Path | None = None,
    run_key: str | None = None,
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
            "flash_fallback_anchor_trials": solver_options[
                "flash_fallback_anchor_trials"
            ],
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
            src_vertices=source,
            feature_weight=solver_options["feature_weight"],
            correspondence_feature_weight=solver_options[
                "correspondence_feature_weight"
            ],
            trim_fraction=solver_options["trim_fraction"],
            alignment_score_mode=solver_options["alignment_score_mode"],
            rotation_refinement_fraction=solver_options[
                "rotation_refinement_fraction"
            ],
            rotation_candidate_rescore_margin=solver_options[
                "rotation_candidate_rescore_margin"
            ],
            rotation_candidate_rescore_policy=solver_options[
                "rotation_candidate_rescore_policy"
            ],
            rotation_candidate_recovery_margin=solver_options[
                "rotation_candidate_recovery_margin"
            ],
            rotation_candidate_recovery_ratio=solver_options[
                "rotation_candidate_recovery_ratio"
            ],
            rotation_symmetric_cycle_retry_unique_fraction=solver_options[
                "rotation_symmetric_cycle_retry_unique_fraction"
            ],
            rotation_surface_conflict_rescue_unique_fraction=solver_options[
                "rotation_surface_conflict_rescue_unique_fraction"
            ],
        )
        registration_seconds = time.perf_counter() - registration_started

        stage = "evaluation"
        (
            methods,
            geodesic_seconds,
            geodesic_policy,
            query_detail_arrays,
        ) = _evaluate_registration(
            result,
            len(raw_source),
            len(source),
            raw_target,
            raw_target_faces,
            target,
            target_faces,
            source_indices,
            target_indices,
            metric_options["geodesic_samples"],
            metric_options["skip_geodesic"],
            collect_query_details=query_details_root is not None,
        )
        alignment = result.alignment
        if alignment is None:
            raise RuntimeError("registration omitted global alignment diagnostics")
        candidate_scores = alignment.candidate_scores
        query_details = None
        if query_details_root is not None:
            if run_key is None or query_detail_arrays is None:
                raise RuntimeError("query-detail output omitted its run identity")
            stage = "query_detail_serialization"
            query_details = _write_query_details(
                query_details_root,
                run_key,
                pair["id"],
                query_detail_arrays,
                {
                    "ground_truth": ground_truth,
                    "geodesic_evaluation": geodesic_policy,
                    "methods": methods,
                },
            )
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
                    "score_mode": alignment.score_mode,
                    "selected_candidate_index": alignment.selected_candidate_index,
                    "candidate_scores": candidate_scores.tolist(),
                    "moment_candidate_scores": (
                        alignment.moment_candidate_scores.tolist()
                    ),
                    "nearest_candidate_scores": (
                        None
                        if alignment.nearest_candidate_scores is None
                        else alignment.nearest_candidate_scores.tolist()
                    ),
                    "candidate_margin": alignment.candidate_margin,
                    "candidate_signs": alignment.candidate_signs.tolist(),
                    "source_eigengap": alignment.source_eigengap,
                    "target_eigengap": alignment.target_eigengap,
                },
                "rotation_refinement": (
                    None
                    if result.rotation_refinement is None
                    else {
                        "fraction": result.rotation_refinement.fraction,
                        "correspondence_count": (
                            result.rotation_refinement.correspondence_count
                        ),
                        "retained_count": result.rotation_refinement.retained_count,
                        "descriptor_residual_threshold": (
                            result.rotation_refinement.descriptor_residual_threshold
                        ),
                        "angular_update": result.rotation_refinement.angular_update,
                        "initial_candidate_index": (
                            result.rotation_refinement.initial_candidate_index
                        ),
                        "selected_candidate_index": (
                            result.rotation_refinement.selected_candidate_index
                        ),
                        "candidate_scores": (
                            None
                            if result.rotation_refinement.candidate_scores is None
                            else result.rotation_refinement.candidate_scores.tolist()
                        ),
                        "candidate_refined_rotations": (
                            None
                            if result.rotation_refinement.candidate_refined_rotations
                            is None
                            else result.rotation_refinement.candidate_refined_rotations.tolist()
                        ),
                        "candidate_margin": (
                            result.rotation_refinement.candidate_margin
                        ),
                        "candidate_angular_updates": (
                            None
                            if result.rotation_refinement.candidate_angular_updates
                            is None
                            else result.rotation_refinement.candidate_angular_updates.tolist()
                        ),
                        "candidate_angular_medians": (
                            None
                            if result.rotation_refinement.candidate_angular_medians
                            is None
                            else result.rotation_refinement.candidate_angular_medians.tolist()
                        ),
                        "candidate_forward_unique_fractions": (
                            None
                            if result.rotation_refinement.candidate_forward_unique_fractions
                            is None
                            else result.rotation_refinement.candidate_forward_unique_fractions.tolist()
                        ),
                        "candidate_reverse_unique_fractions": (
                            None
                            if result.rotation_refinement.candidate_reverse_unique_fractions
                            is None
                            else result.rotation_refinement.candidate_reverse_unique_fractions.tolist()
                        ),
                        "candidate_mutual_fractions": (
                            None
                            if result.rotation_refinement.candidate_mutual_fractions
                            is None
                            else result.rotation_refinement.candidate_mutual_fractions.tolist()
                        ),
                        "candidate_cycle_scores": (
                            None
                            if result.rotation_refinement.candidate_cycle_scores is None
                            else result.rotation_refinement.candidate_cycle_scores.tolist()
                        ),
                        "candidate_cycle_margin": (
                            result.rotation_refinement.candidate_cycle_margin
                        ),
                        "score_measure": result.rotation_refinement.score_measure,
                        "selection_policy": (
                            result.rotation_refinement.selection_policy
                        ),
                        "candidate_rescore_margin_threshold": (
                            result.rotation_refinement.candidate_rescore_margin_threshold
                        ),
                        "candidate_recovery_margin_threshold": (
                            result.rotation_refinement.candidate_recovery_margin_threshold
                        ),
                        "candidate_recovery_ratio_threshold": (
                            result.rotation_refinement.candidate_recovery_ratio_threshold
                        ),
                        "candidate_recovery_ratio": (
                            result.rotation_refinement.candidate_recovery_ratio
                        ),
                        "symmetric_cycle_retry_unique_fraction_threshold": (
                            result.rotation_refinement.symmetric_cycle_retry_unique_fraction_threshold
                        ),
                        "pre_retry_selected_candidate_index": (
                            result.rotation_refinement.pre_retry_selected_candidate_index
                        ),
                        "observed_unique_target_fraction": (
                            result.rotation_refinement.observed_unique_target_fraction
                        ),
                        "symmetric_cycle_retry_shared_sampling_eligible": (
                            result.rotation_refinement.symmetric_cycle_retry_shared_sampling_eligible
                        ),
                        "symmetric_cycle_retry_activated": (
                            result.rotation_refinement.symmetric_cycle_retry_activated
                        ),
                        "candidate_surface_edge_scores": (
                            None
                            if result.rotation_refinement.candidate_surface_edge_scores
                            is None
                            else result.rotation_refinement.candidate_surface_edge_scores.tolist()
                        ),
                        "candidate_surface_procrustes_scores": (
                            None
                            if result.rotation_refinement.candidate_surface_procrustes_scores
                            is None
                            else result.rotation_refinement.candidate_surface_procrustes_scores.tolist()
                        ),
                        "candidate_surface_sparse_procrustes_scores": (
                            None
                            if result.rotation_refinement.candidate_surface_sparse_procrustes_scores
                            is None
                            else result.rotation_refinement.candidate_surface_sparse_procrustes_scores.tolist()
                        ),
                        "candidate_surface_area_scores": (
                            None
                            if result.rotation_refinement.candidate_surface_area_scores
                            is None
                            else result.rotation_refinement.candidate_surface_area_scores.tolist()
                        ),
                        "surface_geometry_guard_edge_tolerance": (
                            result.rotation_refinement.surface_geometry_guard_edge_tolerance
                        ),
                        "surface_geometry_guard_cycle_ratio": (
                            result.rotation_refinement.surface_geometry_guard_cycle_ratio
                        ),
                        "surface_geometry_guard_procrustes_ratio": (
                            result.rotation_refinement.surface_geometry_guard_procrustes_ratio
                        ),
                        "surface_geometry_guard_area_ratio": (
                            result.rotation_refinement.surface_geometry_guard_area_ratio
                        ),
                        "pre_geometry_guard_selected_candidate_index": (
                            result.rotation_refinement.pre_geometry_guard_selected_candidate_index
                        ),
                        "surface_geometry_guard_proposed_candidate_index": (
                            result.rotation_refinement.surface_geometry_guard_proposed_candidate_index
                        ),
                        "surface_geometry_guard_evaluated": (
                            result.rotation_refinement.surface_geometry_guard_evaluated
                        ),
                        "surface_geometry_guard_switched": (
                            result.rotation_refinement.surface_geometry_guard_switched
                        ),
                        "surface_sampling_area_ratio": (
                            result.rotation_refinement.surface_sampling_area_ratio
                        ),
                        "surface_sampling_sparse_procrustes_ratio": (
                            result.rotation_refinement.surface_sampling_sparse_procrustes_ratio
                        ),
                        "surface_sampling_dense_procrustes_ratio": (
                            result.rotation_refinement.surface_sampling_dense_procrustes_ratio
                        ),
                        "surface_sampling_edge_ratio": (
                            result.rotation_refinement.surface_sampling_edge_ratio
                        ),
                        "surface_sampling_cycle_ratio": (
                            result.rotation_refinement.surface_sampling_cycle_ratio
                        ),
                        "pre_surface_sampling_guard_selected_candidate_index": (
                            result.rotation_refinement.pre_surface_sampling_guard_selected_candidate_index
                        ),
                        "surface_sampling_guard_proposed_candidate_index": (
                            result.rotation_refinement.surface_sampling_guard_proposed_candidate_index
                        ),
                        "surface_sampling_guard_evaluated": (
                            result.rotation_refinement.surface_sampling_guard_evaluated
                        ),
                        "surface_sampling_guard_switched": (
                            result.rotation_refinement.surface_sampling_guard_switched
                        ),
                        "surface_collapse_paired_selector_version": (
                            result.rotation_refinement.surface_collapse_paired_selector_version
                        ),
                        "surface_collapse_paired_edge_ratio": (
                            result.rotation_refinement.surface_collapse_paired_edge_ratio
                        ),
                        "surface_collapse_paired_sparse_procrustes_ratio": (
                            result.rotation_refinement.surface_collapse_paired_sparse_procrustes_ratio
                        ),
                        "surface_collapse_paired_dense_procrustes_ratio": (
                            result.rotation_refinement.surface_collapse_paired_dense_procrustes_ratio
                        ),
                        "surface_collapse_paired_area_ratio": (
                            result.rotation_refinement.surface_collapse_paired_area_ratio
                        ),
                        "surface_collapse_paired_cycle_ratio": (
                            result.rotation_refinement.surface_collapse_paired_cycle_ratio
                        ),
                        "pre_surface_collapse_paired_selected_candidate_index": (
                            result.rotation_refinement.pre_surface_collapse_paired_selected_candidate_index
                        ),
                        "surface_collapse_paired_proposed_candidate_index": (
                            result.rotation_refinement.surface_collapse_paired_proposed_candidate_index
                        ),
                        "surface_collapse_paired_evaluated": (
                            result.rotation_refinement.surface_collapse_paired_evaluated
                        ),
                        "surface_collapse_paired_switched": (
                            result.rotation_refinement.surface_collapse_paired_switched
                        ),
                        "surface_collapse_charge_area_selector_version": (
                            result.rotation_refinement.surface_collapse_charge_area_selector_version
                        ),
                        "surface_collapse_charge_area_charge_ratio": (
                            result.rotation_refinement.surface_collapse_charge_area_charge_ratio
                        ),
                        "surface_collapse_charge_area_edge_ratio": (
                            result.rotation_refinement.surface_collapse_charge_area_edge_ratio
                        ),
                        "surface_collapse_charge_area_area_ratio": (
                            result.rotation_refinement.surface_collapse_charge_area_area_ratio
                        ),
                        "surface_collapse_charge_area_cycle_ratio": (
                            result.rotation_refinement.surface_collapse_charge_area_cycle_ratio
                        ),
                        "pre_surface_collapse_charge_area_selected_candidate_index": (
                            result.rotation_refinement.pre_surface_collapse_charge_area_selected_candidate_index
                        ),
                        "surface_collapse_charge_area_proposed_candidate_index": (
                            result.rotation_refinement.surface_collapse_charge_area_proposed_candidate_index
                        ),
                        "surface_collapse_charge_area_evaluated": (
                            result.rotation_refinement.surface_collapse_charge_area_evaluated
                        ),
                        "surface_collapse_charge_area_switched": (
                            result.rotation_refinement.surface_collapse_charge_area_switched
                        ),
                        "surface_conflict_rescue_minimum_unique_fraction_threshold": (
                            result.rotation_refinement.surface_conflict_rescue_minimum_unique_fraction_threshold
                        ),
                        "surface_conflict_rescue_unique_fraction_threshold": (
                            result.rotation_refinement.surface_conflict_rescue_unique_fraction_threshold
                        ),
                        "surface_conflict_rescue_shared_sampling_eligible": (
                            result.rotation_refinement.surface_conflict_rescue_shared_sampling_eligible
                        ),
                        "surface_conflict_rescue_observed_unique_target_fraction": (
                            result.rotation_refinement.surface_conflict_rescue_observed_unique_target_fraction
                        ),
                        "candidate_surface_intrinsic_edge_scores": (
                            None
                            if result.rotation_refinement.candidate_surface_intrinsic_edge_scores
                            is None
                            else result.rotation_refinement.candidate_surface_intrinsic_edge_scores.tolist()
                        ),
                        "candidate_surface_one_ring_metric_scores": (
                            None
                            if result.rotation_refinement.candidate_surface_one_ring_metric_scores
                            is None
                            else result.rotation_refinement.candidate_surface_one_ring_metric_scores.tolist()
                        ),
                        "candidate_symmetric_descriptor_residual_scores": (
                            None
                            if result.rotation_refinement.candidate_symmetric_descriptor_residual_scores
                            is None
                            else result.rotation_refinement.candidate_symmetric_descriptor_residual_scores.tolist()
                        ),
                        "candidate_conflict_surface_edge_scores": (
                            None
                            if result.rotation_refinement.candidate_conflict_surface_edge_scores
                            is None
                            else result.rotation_refinement.candidate_conflict_surface_edge_scores.tolist()
                        ),
                        "candidate_conflict_surface_procrustes_scores": (
                            None
                            if result.rotation_refinement.candidate_conflict_surface_procrustes_scores
                            is None
                            else result.rotation_refinement.candidate_conflict_surface_procrustes_scores.tolist()
                        ),
                        "candidate_conflict_surface_sparse_procrustes_scores": (
                            None
                            if result.rotation_refinement.candidate_conflict_surface_sparse_procrustes_scores
                            is None
                            else result.rotation_refinement.candidate_conflict_surface_sparse_procrustes_scores.tolist()
                        ),
                        "candidate_surface_conflict_unique_target_fractions": (
                            None
                            if result.rotation_refinement.candidate_surface_conflict_unique_target_fractions
                            is None
                            else result.rotation_refinement.candidate_surface_conflict_unique_target_fractions.tolist()
                        ),
                        "surface_conflict_intrinsic_edge_ratio": (
                            result.rotation_refinement.surface_conflict_intrinsic_edge_ratio
                        ),
                        "surface_conflict_descriptor_disagreement_ratio": (
                            result.rotation_refinement.surface_conflict_descriptor_disagreement_ratio
                        ),
                        "surface_conflict_angular_ratio": (
                            result.rotation_refinement.surface_conflict_angular_ratio
                        ),
                        "surface_conflict_surface_edge_ratio": (
                            result.rotation_refinement.surface_conflict_surface_edge_ratio
                        ),
                        "surface_consensus_intrinsic_edge_ratio": (
                            result.rotation_refinement.surface_consensus_intrinsic_edge_ratio
                        ),
                        "surface_consensus_descriptor_ratio": (
                            result.rotation_refinement.surface_consensus_descriptor_ratio
                        ),
                        "surface_consensus_angular_ratio": (
                            result.rotation_refinement.surface_consensus_angular_ratio
                        ),
                        "surface_consensus_surface_edge_ratio": (
                            result.rotation_refinement.surface_consensus_surface_edge_ratio
                        ),
                        "surface_consensus_sparse_procrustes_ratio": (
                            result.rotation_refinement.surface_consensus_sparse_procrustes_ratio
                        ),
                        "surface_consensus_dense_procrustes_ratio": (
                            result.rotation_refinement.surface_consensus_dense_procrustes_ratio
                        ),
                        "surface_conflict_selector_version": (
                            result.rotation_refinement.surface_conflict_selector_version
                        ),
                        "surface_conflict_v1_path": (
                            result.rotation_refinement.surface_conflict_v1_path
                        ),
                        "surface_conflict_v1_raw_paths": list(
                            result.rotation_refinement.surface_conflict_v1_raw_paths
                        ),
                        "surface_conflict_v2_path": (
                            result.rotation_refinement.surface_conflict_v2_path
                        ),
                        "surface_conflict_v2_raw_paths": list(
                            result.rotation_refinement.surface_conflict_v2_raw_paths
                        ),
                        "surface_conflict_balanced_descriptor_ratio": (
                            result.rotation_refinement.surface_conflict_balanced_descriptor_ratio
                        ),
                        "surface_conflict_balanced_sparse_procrustes_ratio": (
                            result.rotation_refinement.surface_conflict_balanced_sparse_procrustes_ratio
                        ),
                        "surface_conflict_balanced_dense_procrustes_ratio": (
                            result.rotation_refinement.surface_conflict_balanced_dense_procrustes_ratio
                        ),
                        "surface_conflict_strong_dense_one_ring_ratio": (
                            result.rotation_refinement.surface_conflict_strong_dense_one_ring_ratio
                        ),
                        "surface_conflict_strong_dense_descriptor_ratio": (
                            result.rotation_refinement.surface_conflict_strong_dense_descriptor_ratio
                        ),
                        "surface_conflict_strong_dense_procrustes_ratio": (
                            result.rotation_refinement.surface_conflict_strong_dense_procrustes_ratio
                        ),
                        "surface_conflict_minimum_unique_target_ratio": (
                            result.rotation_refinement.surface_conflict_minimum_unique_target_ratio
                        ),
                        "surface_conflict_observed_unique_target_ratio": (
                            result.rotation_refinement.surface_conflict_observed_unique_target_ratio
                        ),
                        "pre_surface_conflict_rescue_selected_candidate_index": (
                            result.rotation_refinement.pre_surface_conflict_rescue_selected_candidate_index
                        ),
                        "surface_conflict_rescue_proposed_candidate_index": (
                            result.rotation_refinement.surface_conflict_rescue_proposed_candidate_index
                        ),
                        "surface_conflict_rescue_path": (
                            result.rotation_refinement.surface_conflict_rescue_path
                        ),
                        "surface_conflict_rescue_evaluated": (
                            result.rotation_refinement.surface_conflict_rescue_evaluated
                        ),
                        "surface_conflict_rescue_switched": (
                            result.rotation_refinement.surface_conflict_rescue_switched
                        ),
                        "pre_collection_sign_selected_candidate_index": (
                            result.rotation_refinement.pre_collection_sign_selected_candidate_index
                        ),
                        "collection_sign_selected_candidate_index": (
                            result.rotation_refinement.collection_sign_selected_candidate_index
                        ),
                        "collection_sign_selection_reason": (
                            result.rotation_refinement.collection_sign_selection_reason
                        ),
                        "collection_sign_switched": (
                            result.rotation_refinement.collection_sign_switched
                        ),
                    }
                ),
                "discrete_correspondence": {
                    "query_count": len(raw_source),
                    "unique_repaired_target_vertices": int(
                        len(np.unique(result.src_to_dst[: len(raw_source)]))
                    ),
                    "unique_repaired_target_fraction": float(
                        len(np.unique(result.src_to_dst[: len(raw_source)]))
                        / len(raw_source)
                    ),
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
                "query_details": query_details,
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
    parser.add_argument(
        "--query-details-directory",
        type=Path,
        help="write checksummed per-query NPZ sidecars under the run key",
    )
    parser.add_argument("--geodesic-samples", type=int, default=512)
    parser.add_argument("--skip-geodesic", action="store_true")
    parser.add_argument("--flow-iterations", type=int, default=80)
    parser.add_argument("--step-size", type=float, default=0.1)
    parser.add_argument("--feature-weight", type=float, default=0.25)
    parser.add_argument("--correspondence-feature-weight", type=float, default=1.0)
    parser.add_argument("--trim-fraction", type=float, default=1.0)
    parser.add_argument(
        "--rotation-refinement-fraction",
        type=float,
        default=0.7,
        help=(
            "retain this fraction of descriptor-consistent provisional vertex "
            "pairs for one SO(3) refinement pass; zero disables refinement"
        ),
    )
    parser.add_argument(
        "--rotation-candidate-rescore-margin",
        type=float,
        default=1e-3,
        help=(
            "refine and re-score all four sign candidates when the initial "
            "nearest-charge margin is at or below this value; zero disables"
        ),
    )
    parser.add_argument(
        "--rotation-candidate-rescore-policy",
        choices=("charge", "shared-sampling-cycle"),
        default="charge",
        help=(
            "continuous charge is remeshing-safe; shared-sampling cycle is an "
            "explicit equal-population diagnostic"
        ),
    )
    parser.add_argument(
        "--rotation-candidate-recovery-margin",
        type=float,
        default=5e-3,
        help=(
            "audit all four refined signs up to this initial margin; outside "
            "the tighter charge-rescore band, switching remains conservative"
        ),
    )
    parser.add_argument(
        "--rotation-candidate-recovery-ratio",
        type=float,
        default=0.75,
        help=(
            "outside the tighter charge-rescore band, switch signs only when "
            "the best median angular mismatch is at most this fraction of the "
            "initial branch"
        ),
    )
    parser.add_argument(
        "--rotation-symmetric-cycle-retry-unique-fraction",
        type=float,
        default=0.0,
        help=(
            "retry all four signs with symmetric refinement and dense cycle "
            "selection when the provisional unique-target fraction is at or "
            "below this value; zero disables"
        ),
    )
    parser.add_argument(
        "--rotation-surface-conflict-rescue-unique-fraction",
        type=float,
        default=0.0,
        help=(
            "for exact shared connectivity, use bidirectional one-ring geometry "
            "to audit ambiguous directional signs above the severe-collapse "
            "band and up to this coverage; zero disables"
        ),
    )
    parser.add_argument(
        "--alignment-score-mode",
        choices=("nearest", "moments", "hybrid"),
        default="nearest",
        help="score used to select one of the four proper inertia candidates",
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
    if arguments.geodesic_samples < 0:
        parser.error("--geodesic-samples must be non-negative")
    if arguments.flash_anchor_trials < 1:
        parser.error("--flash-anchor-trials must be positive")
    if arguments.flash_fallback_anchor_trials < 1:
        parser.error("--flash-fallback-anchor-trials must be positive")
    if not (
        arguments.rotation_refinement_fraction == 0.0
        or 0.0 < arguments.rotation_refinement_fraction <= 1.0
    ):
        parser.error(
            "--rotation-refinement-fraction must be zero or in (0, 1]"
        )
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
    if arguments.verify_only and arguments.pair_ids:
        parser.error("--pair cannot be combined with --verify-only")
    if arguments.verify_only and arguments.query_details_directory is not None:
        parser.error("--query-details-directory cannot be combined with --verify-only")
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
            "benchmark": PANEL_ID,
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
        "alignment_score_mode": arguments.alignment_score_mode,
        "parameterization_method": arguments.parameterization_method,
        "flash_anchor_trials": arguments.flash_anchor_trials,
        "flash_fallback_anchor_trials": arguments.flash_fallback_anchor_trials,
        "centering_measure": arguments.centering_measure,
    }
    metric_options = {
        "geodesic_samples": arguments.geodesic_samples,
        "skip_geodesic": arguments.skip_geodesic,
        "normalization": manifest["metric_policy"]["normalization"],
        "edge_geodesic": manifest["metric_policy"]["edge_geodesic"],
        "query_details": {
            "enabled": arguments.query_details_directory is not None,
            "schema_version": QUERY_DETAILS_SCHEMA_VERSION,
            "format": "canonical-uncompressed-npz",
        },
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
    query_details_root = (
        arguments.query_details_directory.resolve()
        if arguments.query_details_directory is not None
        else None
    )
    if query_details_root is not None:
        active_details_directory = query_details_root / run_key
        for label, path in (
            ("--output", arguments.output),
            ("--checkpoint", arguments.checkpoint),
        ):
            if path is not None and _paths_overlap(path, active_details_directory):
                parser.error(
                    f"{label} cannot overlap the active query-details directory"
                )
    try:
        recovered = _checkpoint_records(
            arguments.checkpoint, run_key, set(pair_ids)
        )
        if query_details_root is not None:
            for recovered_pair_id, recovered_record in recovered.items():
                if recovered_record["status"] == "completed":
                    details = recovered_record.get("query_details")
                    if not isinstance(details, dict):
                        raise ValueError(
                            f"checkpoint record {recovered_pair_id} omitted query details"
                        )
                    _validate_query_details_artifact(
                        query_details_root,
                        details,
                        run_key,
                        recovered_pair_id,
                        recovered_record,
                    )
    except Exception as error:
        payload = {
            "benchmark": manifest["panel_id"],
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "run_mode": "preflight",
            "run_key": run_key,
            "summary": {"passed": False},
            "failure_stage": "checkpoint_recovery",
            "failure": {"type": type(error).__name__, "message": str(error)},
            "timing": {"total_elapsed_seconds": time.perf_counter() - run_started},
        }
        print(_write_json(arguments.output, payload), end="")
        raise SystemExit(1) from None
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
                query_details_root,
                run_key,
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
