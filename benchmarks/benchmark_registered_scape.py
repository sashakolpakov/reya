#!/usr/bin/env python3
"""Run the frozen v3 sign selector on registered-SCAPE directed pairs.

SCAPE's meshes share raw vertex identities but have pose-specific triangle
connectivity, and each archive mesh has one disconnected vertex link.  To
exercise a selector whose declared domain is shared sampling, the runner
applies mesh000's predeclared triangle index list to every pose's own vertex
coordinates, deterministically splits the disconnected link, keeps the 12,500
raw vertices as an exact prefix, and maps every prediction back to the raw
identity space before evaluation.  This is a registered-index stress test,
not a native-triangulation SCAPE result.

This is deliberately a one-process, two-asset-LRU runner.  Pair checkpoints
are independent atomic files, so resumption never requires retaining all
meshes or rewriting an ever-growing checkpoint.  Pair progress printed to
stdout contains no correspondence error; the separately frozen evaluator is
the first program that exposes holdout metrics.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from benchmarks.benchmark_faust_registrations import (
    _canonical_digest,
    _parameterization_code_sha256,
    _process_peak_rss_bytes,
    _refinement_receipt,
    load_parameterization_cache,
    parameterize_cached,
)
from benchmarks.benchmark_tosca_wolf import _off
from reya import normalize_vertex_links
from reya._validation import triangle_areas, validate_closed_genus_zero
from reya.registration import (
    _SURFACE_CONFLICT_MINIMUM_UNIQUE_TARGET_RATIO,
    _descriptor_consistent_rotation,
    _feature_correspondences,
    register_parameterizations,
)


SCHEMA_VERSION = 1
RAW_VERTEX_COUNT = 12_500
REPAIRED_VERTEX_COUNT = 12_501
FACE_COUNT = 24_998
EXPECTED_MESH_COUNT = 71
EXPECTED_PAIR_COUNT = EXPECTED_MESH_COUNT * (EXPECTED_MESH_COUNT - 1)
KNOWN_ENDPOINTS = frozenset({"mesh000", "mesh001"})
BASELINE = "production_without_surface_conflict_v3"
CANDIDATE = "production_surface_conflict_v3"
THREAD_ENVIRONMENT = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}
PARAMETERIZATION_OPTIONS: dict[str, Any] = {
    "flow_iterations": 80,
    "step_size": 0.1,
    "method": "flash",
    "flash_anchor_trials": 8,
    "flash_fallback_anchor_trials": 32,
    "centering_measure": "triangle-3",
}
REGISTRATION_OPTIONS: dict[str, Any] = {
    "feature_weight": 0.25,
    "correspondence_feature_weight": 1.0,
    "trim_fraction": 1.0,
    "alignment_score_mode": "nearest",
    "rotation_refinement_fraction": 0.7,
    "rotation_candidate_rescore_margin": 0.005,
    "rotation_candidate_recovery_margin": 0.005,
    "rotation_candidate_recovery_ratio": 0.75,
    "rotation_candidate_rescore_policy": "shared-sampling-cycle",
    "rotation_symmetric_cycle_retry_unique_fraction": 1.0 / 3.0,
    "rotation_surface_conflict_rescue_unique_fraction": 0.45,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w") as stream:
            stream.write(rendered)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _canonical_faces(faces: np.ndarray) -> np.ndarray:
    triangles = np.sort(np.asarray(faces, dtype=np.int64), axis=1)
    order = np.lexsort((triangles[:, 2], triangles[:, 1], triangles[:, 0]))
    return np.ascontiguousarray(triangles[order])


def _array_hash_payload(digest: Any, label: str, value: np.ndarray) -> None:
    array = np.ascontiguousarray(value)
    digest.update(label.encode())
    digest.update(b"\0")
    digest.update(array.dtype.str.encode())
    digest.update(b"\0")
    digest.update(json.dumps(array.shape).encode())
    digest.update(b"\0")
    digest.update(array.tobytes())


def _normalization_sha256(
    raw_sha256: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    repaired_to_original: np.ndarray,
    topology_repair_sha256: str,
    template_raw_sha256: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(b"registered-scape-common-template-normalization-v2\0")
    digest.update(raw_sha256.encode())
    digest.update(b"\0")
    digest.update(topology_repair_sha256.encode())
    digest.update(b"\0")
    digest.update(template_raw_sha256.encode())
    digest.update(b"\0")
    _array_hash_payload(digest, "vertices", np.asarray(vertices, dtype="<f8"))
    _array_hash_payload(digest, "faces", np.asarray(faces, dtype="<i8"))
    _array_hash_payload(
        digest,
        "repaired_to_original",
        np.asarray(repaired_to_original, dtype="<i8"),
    )
    return digest.hexdigest()


def _parameterization_dependency_sha256(topology_repair_sha256: str) -> str:
    payload = {
        "base_parameterization_code_sha256": _parameterization_code_sha256(),
        "topology_repair_sha256": topology_repair_sha256,
        "normalization": (
            "mesh000 triangle indices applied to every compatible raw vertex "
            "array, then normalize_vertex_links(max_split_vertices=8,"
            "max_link_components=4)"
        ),
        "raw_prefix_ground_truth": True,
    }
    return _canonical_digest(payload)


def _candidate_pair_ids(mesh_ids: list[str]) -> list[str]:
    return [
        f"{source}-to-{target}"
        for source in mesh_ids
        for target in mesh_ids
        if source != target
    ]


def _shard_pair_ids(
    pair_ids: list[str], shard_count: int, shard_index: int
) -> list[str]:
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("SCAPE shard must satisfy 0 <= index < count")
    return pair_ids[shard_index::shard_count]


def _novel_pair(pair_id: str) -> bool:
    source, target = pair_id.split("-to-", maxsplit=1)
    return source not in KNOWN_ENDPOINTS and target not in KNOWN_ENDPOINTS


def _validate_threads() -> dict[str, str]:
    observed = {key: os.environ.get(key) for key in THREAD_ENVIRONMENT}
    if observed != THREAD_ENVIRONMENT:
        raise ValueError(
            "registered-SCAPE requires one BLAS thread; set "
            + " ".join(f"{key}=1" for key in THREAD_ENVIRONMENT)
        )
    return {key: str(value) for key, value in observed.items()}


def _manifest_contract(manifest_path: Path) -> tuple[dict[str, Any], Path, Path]:
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("schema_version") != 3
        or manifest.get("protocol")
        != "surface-conflict-rule-v3-scape-holdout"
    ):
        raise ValueError("manifest is not the frozen v3 registered-SCAPE protocol")
    implementation = manifest.get("implementation_freeze", {})
    execution = manifest.get("scape_execution", {})
    preprocessing = manifest.get("scape_preprocessing", {})
    sealed = manifest.get("sealed_scape_holdout", {})
    registration_path = REPOSITORY_ROOT / "reya" / "registration.py"
    evaluator_path = REPOSITORY_ROOT / "benchmarks" / "evaluate_registered_scape_v3.py"
    runner_path = Path(__file__).resolve()
    inventory_path = (
        REPOSITORY_ROOT / "docs" / "_data" / str(sealed.get("inventory_receipt_file"))
    )
    expected = {
        "registration": (registration_path, implementation.get("registration_sha256")),
        "runner": (runner_path, execution.get("runner_sha256")),
        "evaluator": (evaluator_path, execution.get("evaluator_sha256")),
        "inventory": (inventory_path, sealed.get("inventory_receipt_sha256")),
    }
    for label, (path, digest) in expected.items():
        if not path.is_file() or _sha256(path) != digest:
            raise ValueError(f"frozen {label} file is missing or changed")
    if (
        sealed.get("registered_meshes") != EXPECTED_MESH_COUNT
        or sealed.get("raw_vertices_per_mesh") != RAW_VERTEX_COUNT
        or sealed.get("repaired_vertices_per_mesh") != REPAIRED_VERTEX_COUNT
        or sealed.get("directed_pairs") != EXPECTED_PAIR_COUNT
        or sealed.get("novel_endpoint_disjoint_directed_pairs") != 4692
        or execution.get("worker_count_per_shard") != 1
        or execution.get("shard_count") != 8
        or execution.get("maximum_concurrent_shards") != 8
        or execution.get("maximum_total_resident_assets") != 16
        or execution.get("asset_lru_capacity") != 2
        or execution.get("thread_environment") != THREAD_ENVIRONMENT
        or execution.get("parameterization_options") != PARAMETERIZATION_OPTIONS
        or execution.get("registration_options") != REGISTRATION_OPTIONS
        or preprocessing.get("template_mesh_id") != "mesh000"
        or preprocessing.get("template_raw_sha256")
        != "3e3c2c920d511465da7ec7878410002ff4e78d041da6b106f402cc5217a14050"
        or preprocessing.get("distinct_native_connectivities")
        != EXPECTED_MESH_COUNT
        or manifest.get("selector_revision", {}).get(
            "minimum_proposal_to_incumbent_unique_target_fraction_ratio"
        )
        != _SURFACE_CONFLICT_MINIMUM_UNIQUE_TARGET_RATIO
    ):
        raise ValueError("manifest execution contract differs from the frozen runner")
    return manifest, inventory_path, evaluator_path


def _inventory(
    data_root: Path, inventory_path: Path
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    receipt = json.loads(inventory_path.read_text())
    inventory = receipt.get("run_contract", {}).get("inventory")
    summary = receipt.get("summary", {})
    if (
        not isinstance(inventory, list)
        or len(inventory) != EXPECTED_MESH_COUNT
        or summary.get("mesh_count") != EXPECTED_MESH_COUNT
        or summary.get("parameterizations_certified") != EXPECTED_MESH_COUNT
        or summary.get("parameterizations_rejected") != 0
    ):
        raise ValueError("registered-SCAPE inventory receipt is incomplete")
    by_id: dict[str, dict[str, Any]] = {}
    for item in inventory:
        relative = Path(str(item.get("path")))
        mesh_id = relative.stem
        path = data_root / relative
        if (
            item.get("collection") != "SCAPE"
            or relative.parent.as_posix() != "SCAPE/Meshes"
            or not path.is_file()
            or path.stat().st_size != item.get("bytes")
            or _sha256(path) != item.get("sha256")
            or mesh_id in by_id
        ):
            raise ValueError(f"registered-SCAPE input changed: {relative}")
        by_id[mesh_id] = {**item, "absolute_path": str(path)}
    mesh_ids = sorted(by_id, key=lambda value: int(value.removeprefix("mesh")))
    pair_ids = _candidate_pair_ids(mesh_ids)
    if (
        len(mesh_ids) != EXPECTED_MESH_COUNT
        or len(pair_ids) != EXPECTED_PAIR_COUNT
        or sum(_novel_pair(pair_id) for pair_id in pair_ids) != 4692
        or "mesh000-to-mesh001" not in pair_ids
    ):
        raise ValueError("registered-SCAPE pair population changed")
    return mesh_ids, by_id


def _normalize(
    path: Path,
    raw_sha256: str,
    topology_repair_sha256: str,
    template_faces: np.ndarray,
    template_raw_sha256: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, int, str]:
    raw_vertices, raw_faces = _off(path)
    if raw_vertices.shape != (RAW_VERTEX_COUNT, 3) or raw_faces.shape != (
        FACE_COUNT,
        3,
    ):
        raise ValueError(f"{path.name} changed its registered-SCAPE dimensions")
    native_connectivity_sha256 = hashlib.sha256(
        _canonical_faces(raw_faces).tobytes()
    ).hexdigest()
    normalized = normalize_vertex_links(
        raw_vertices,
        np.asarray(template_faces, dtype=np.int64).copy(),
        max_split_vertices=8,
        max_link_components=4,
    )
    vertices = np.asarray(normalized.vertices, dtype=float)
    faces = np.asarray(normalized.faces, dtype=np.int64)
    repaired_to_original = np.asarray(
        normalized.repaired_to_original, dtype=np.int64
    )
    if (
        vertices.shape != (REPAIRED_VERTEX_COUNT, 3)
        or faces.shape != (FACE_COUNT, 3)
        or repaired_to_original.shape != (REPAIRED_VERTEX_COUNT,)
        or not np.array_equal(vertices[:RAW_VERTEX_COUNT], raw_vertices)
        or not np.array_equal(
            repaired_to_original[:RAW_VERTEX_COUNT],
            np.arange(RAW_VERTEX_COUNT, dtype=np.int64),
        )
        or len(normalized.splits) != 1
        or repaired_to_original[-1] != normalized.splits[0].original_vertex
    ):
        raise ValueError(f"{path.name} violated the frozen raw-prefix repair")
    validate_closed_genus_zero(vertices, faces)
    digest = _normalization_sha256(
        raw_sha256,
        vertices,
        faces,
        repaired_to_original,
        topology_repair_sha256,
        template_raw_sha256,
    )
    return (
        vertices,
        faces,
        repaired_to_original,
        digest,
        int(normalized.splits[0].original_vertex),
        native_connectivity_sha256,
    )


def _save_repair_cache(
    path: Path,
    *,
    vertices: np.ndarray,
    faces: np.ndarray,
    repaired_to_original: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".npz", dir=path.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                vertices=vertices,
                faces=faces,
                repaired_to_original=repaired_to_original,
                metadata=np.asarray(
                    json.dumps(metadata, sort_keys=True, allow_nan=False)
                ),
            )
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _load_repair_cache(
    path: Path, expected_digest: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as values:
        vertices = np.asarray(values["vertices"], dtype=float)
        faces = np.asarray(values["faces"], dtype=np.int64)
        repaired_to_original = np.asarray(
            values["repaired_to_original"], dtype=np.int64
        )
        metadata = json.loads(str(values["metadata"].item()))
    observed_digest = _normalization_sha256(
        str(metadata.get("raw_sha256")),
        vertices,
        faces,
        repaired_to_original,
        str(metadata.get("topology_repair_sha256")),
        str(metadata.get("template_raw_sha256")),
    )
    if (
        metadata.get("normalization_sha256") != expected_digest
        or observed_digest != expected_digest
        or vertices.shape != (REPAIRED_VERTEX_COUNT, 3)
        or faces.shape != (FACE_COUNT, 3)
        or repaired_to_original.shape != (REPAIRED_VERTEX_COUNT,)
        or not np.array_equal(
            repaired_to_original[:RAW_VERTEX_COUNT],
            np.arange(RAW_VERTEX_COUNT, dtype=np.int64),
        )
    ):
        raise ValueError(f"repaired-SCAPE cache changed: {path.name}")
    return vertices, faces, repaired_to_original, metadata


def _prepare(
    mesh_ids: list[str],
    inventory: dict[str, dict[str, Any]],
    cache_directory: Path,
    topology_repair_sha256: str,
) -> tuple[dict[str, dict[str, Any]], str, str, dict[str, Any]]:
    parameterization_sha256 = _parameterization_dependency_sha256(
        topology_repair_sha256
    )
    receipts: dict[str, dict[str, Any]] = {}
    template_item = inventory.get("mesh000")
    if template_item is None:
        raise ValueError("registered-SCAPE inventory omitted mesh000 template")
    _, template_faces = _off(Path(template_item["absolute_path"]))
    template_connectivity_sha256 = hashlib.sha256(
        _canonical_faces(template_faces).tobytes()
    ).hexdigest()
    template_receipt = {
        "mesh_id": "mesh000",
        "raw_file": template_item["path"],
        "raw_sha256": template_item["sha256"],
        "canonical_native_connectivity_sha256": template_connectivity_sha256,
        "policy": (
            "apply this triangle index list to each pose's compatible raw "
            "vertex array before vertex-link normalization"
        ),
    }
    reference_faces = None
    connectivity_sha256 = None
    for offset, mesh_id in enumerate(mesh_ids, start=1):
        item = inventory[mesh_id]
        path = Path(item["absolute_path"])
        (
            vertices,
            faces,
            mapping,
            digest,
            split_vertex,
            native_connectivity_sha256,
        ) = _normalize(
            path,
            item["sha256"],
            topology_repair_sha256,
            template_faces,
            template_item["sha256"],
        )
        canonical = _canonical_faces(faces)
        observed_connectivity = hashlib.sha256(canonical.tobytes()).hexdigest()
        if reference_faces is None:
            reference_faces = canonical
            connectivity_sha256 = observed_connectivity
        elif not np.array_equal(reference_faces, canonical):
            raise ValueError(f"{mesh_id} changed common repaired connectivity")
        repair_path = cache_directory / f"{mesh_id}.repair.{digest[:16]}.npz"
        repair_metadata = {
            "schema_version": SCHEMA_VERSION,
            "mesh_id": mesh_id,
            "raw_sha256": item["sha256"],
            "normalization_sha256": digest,
            "topology_repair_sha256": topology_repair_sha256,
            "template_raw_sha256": template_item["sha256"],
            "split_original_vertex": split_vertex,
        }
        if repair_path.is_file():
            cached_vertices, cached_faces, cached_mapping, cached_metadata = (
                _load_repair_cache(repair_path, digest)
            )
            if (
                cached_metadata != repair_metadata
                or not np.array_equal(cached_vertices, vertices)
                or not np.array_equal(cached_faces, faces)
                or not np.array_equal(cached_mapping, mapping)
            ):
                raise ValueError(f"{mesh_id} repaired cache differs from fresh repair")
            repair_cache_hit = True
        else:
            _save_repair_cache(
                repair_path,
                vertices=vertices,
                faces=faces,
                repaired_to_original=mapping,
                metadata=repair_metadata,
            )
            repair_cache_hit = False
        synthetic_mesh_receipt = {
            "sha256": digest,
            "raw_sha256": item["sha256"],
        }
        parameterization, parameterization_cache = parameterize_cached(
            mesh_id,
            vertices,
            faces,
            synthetic_mesh_receipt,
            PARAMETERIZATION_OPTIONS,
            cache_directory,
            parameterization_sha256,
        )
        if not np.array_equal(
            _canonical_faces(parameterization.faces), reference_faces
        ):
            raise RuntimeError(f"{mesh_id} parameterization changed connectivity")
        receipts[mesh_id] = {
            "mesh_id": mesh_id,
            "raw_file": item["path"],
            "raw_sha256": item["sha256"],
            "normalization_sha256": digest,
            "native_connectivity_sha256": native_connectivity_sha256,
            "split_original_vertex": split_vertex,
            "canonical_connectivity_sha256": observed_connectivity,
            "repair_cache_file": repair_path.name,
            "repair_cache_bytes": repair_path.stat().st_size,
            "repair_cache_hit": repair_cache_hit,
            "parameterization": parameterization_cache,
        }
        print(
            f"[prepare {offset}/{len(mesh_ids)}] {mesh_id}: "
            f"repair_cache_hit={repair_cache_hit}, "
            f"parameterization_cache_hit={parameterization_cache['cache_hit']}",
            flush=True,
        )
        del vertices, faces, mapping, canonical, parameterization
    assert connectivity_sha256 is not None
    return (
        receipts,
        connectivity_sha256,
        parameterization_sha256,
        template_receipt,
    )


@dataclass(frozen=True)
class ScapeAsset:
    vertices: np.ndarray
    faces: np.ndarray
    repaired_to_original: np.ndarray
    parameterization: Any


class ScapeAssetStore:
    def __init__(
        self,
        receipts: dict[str, dict[str, Any]],
        cache_directory: Path,
        *,
        capacity: int = 2,
    ) -> None:
        if capacity != 2:
            raise ValueError("the frozen registered-SCAPE LRU capacity is two")
        self.receipts = receipts
        self.cache_directory = cache_directory
        self.capacity = capacity
        self.assets: OrderedDict[str, ScapeAsset] = OrderedDict()
        self.loads = 0
        self.hits = 0
        self.evictions = 0
        self.maximum_resident_assets = 0

    def load(self, mesh_id: str) -> ScapeAsset:
        if mesh_id in self.assets:
            self.hits += 1
            self.assets.move_to_end(mesh_id)
            return self.assets[mesh_id]
        receipt = self.receipts.get(mesh_id)
        if receipt is None:
            raise ValueError(f"unprepared registered-SCAPE mesh: {mesh_id}")
        vertices, faces, mapping, metadata = _load_repair_cache(
            self.cache_directory / receipt["repair_cache_file"],
            receipt["normalization_sha256"],
        )
        if metadata.get("mesh_id") != mesh_id:
            raise ValueError(f"repaired-SCAPE cache identity changed: {mesh_id}")
        parameterization_receipt = receipt["parameterization"]
        parameterization, parameterization_metadata = load_parameterization_cache(
            self.cache_directory / parameterization_receipt["cache_file"],
            parameterization_receipt["cache_key"],
        )
        if parameterization_metadata.get("mesh_id") != mesh_id:
            raise ValueError(
                f"SCAPE parameterization cache identity changed: {mesh_id}"
            )
        asset = ScapeAsset(vertices, faces, mapping, parameterization)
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
            "policy": "least-recently-used repaired mesh plus parameterization",
            "capacity": self.capacity,
            "loads": self.loads,
            "hits": self.hits,
            "evictions": self.evictions,
            "maximum_resident_assets": self.maximum_resident_assets,
            "resident_assets_at_finish": len(self.assets),
        }


def _raw_metric(target: ScapeAsset, repaired_prediction: np.ndarray) -> dict[str, Any]:
    prediction = np.asarray(repaired_prediction, dtype=np.int64)
    if (
        prediction.shape != (REPAIRED_VERTEX_COUNT,)
        or np.any(prediction < 0)
        or np.any(prediction >= REPAIRED_VERTEX_COUNT)
    ):
        raise ValueError("REYA prediction has invalid repaired-SCAPE indices")
    raw_prediction = target.repaired_to_original[prediction[:RAW_VERTEX_COUNT]]
    truth = np.arange(RAW_VERTEX_COUNT, dtype=np.int64)
    if np.any(raw_prediction < 0) or np.any(raw_prediction >= RAW_VERTEX_COUNT):
        raise ValueError("repaired prediction did not map back to raw SCAPE")
    area_scale = float(np.sqrt(triangle_areas(target.vertices, target.faces).sum()))
    errors = (
        np.linalg.norm(
            target.vertices[raw_prediction] - target.vertices[:RAW_VERTEX_COUNT],
            axis=1,
        )
        / area_scale
    )
    return {
        "normalization": "sqrt(target surface area)",
        "query_count": RAW_VERTEX_COUNT,
        "mean": float(np.mean(errors)),
        "median": float(np.median(errors)),
        "p75": float(np.quantile(errors, 0.75)),
        "p90": float(np.quantile(errors, 0.90)),
        "p95": float(np.quantile(errors, 0.95)),
        "p99": float(np.quantile(errors, 0.99)),
        "pck_0.01": float(np.mean(errors <= 0.01)),
        "pck_0.05": float(np.mean(errors <= 0.05)),
        "pck_0.10": float(np.mean(errors <= 0.10)),
        "exact_vertex_fraction": float(np.mean(raw_prediction == truth)),
        "unique_target_vertices": int(len(np.unique(raw_prediction))),
        "unique_target_fraction": float(
            len(np.unique(raw_prediction)) / RAW_VERTEX_COUNT
        ),
    }


def _baseline_prediction(result: Any, source: ScapeAsset, target: ScapeAsset) -> tuple[np.ndarray, str]:
    refinement = result.rotation_refinement
    if refinement is None:
        raise RuntimeError("registered-SCAPE registration omitted refinement")
    if not refinement.surface_conflict_rescue_switched:
        return np.asarray(result.src_to_dst, dtype=np.int64), "identical_unswitched_map"
    incumbent = refinement.pre_surface_conflict_rescue_selected_candidate_index
    candidate_rotations = np.asarray(result.alignment.candidate_rotations, dtype=float)
    if incumbent is None or candidate_rotations.shape != (4, 3, 3):
        raise RuntimeError("v3 switch omitted its incumbent sign branch")
    rotation, diagnostic = _descriptor_consistent_rotation(
        source.parameterization.sphere_vertices,
        target.parameterization.sphere_vertices,
        candidate_rotations[int(incumbent)],
        source.parameterization.vertex_log_scale[:, None],
        target.parameterization.vertex_log_scale[:, None],
        REGISTRATION_OPTIONS["correspondence_feature_weight"],
        REGISTRATION_OPTIONS["rotation_refinement_fraction"],
    )
    if diagnostic is None:
        raise RuntimeError("incumbent reconstruction omitted refinement")
    prediction, _, _ = _feature_correspondences(
        source.parameterization.sphere_vertices,
        target.parameterization.sphere_vertices,
        rotation,
        source.parameterization.vertex_log_scale[:, None],
        target.parameterization.vertex_log_scale[:, None],
        REGISTRATION_OPTIONS["correspondence_feature_weight"],
    )
    unique_fraction = len(np.unique(prediction)) / len(prediction)
    expected = refinement.candidate_surface_conflict_unique_target_fractions
    if (
        expected is None
        or abs(unique_fraction - float(expected[int(incumbent)])) > 1e-15
        or unique_fraction
        <= REGISTRATION_OPTIONS["rotation_symmetric_cycle_retry_unique_fraction"]
        or refinement.symmetric_cycle_retry_activated
    ):
        raise RuntimeError("incumbent reconstruction violated coverage-band dispatch")
    return prediction, "recomputed_pre_v3_incumbent_branch"


def _run_pair(
    pair_id: str,
    assets: ScapeAssetStore,
) -> dict[str, Any]:
    source_id, target_id = pair_id.split("-to-", maxsplit=1)
    started = time.perf_counter()
    # Loading the source first on every target iteration touches it in the LRU
    # and therefore retains it while the preceding target is evicted.
    source = assets.load(source_id)
    target = assets.load(target_id)
    result = register_parameterizations(
        source.parameterization,
        target.parameterization,
        target.vertices,
        src_vertices=source.vertices,
        compute_surface_transfer=False,
        **REGISTRATION_OPTIONS,
    )
    if result.rotation_refinement is None:
        raise RuntimeError(f"{pair_id} omitted rotation refinement diagnostics")
    baseline_prediction, reconstruction = _baseline_prediction(result, source, target)
    refinement = _refinement_receipt(result.rotation_refinement)
    assert refinement is not None
    row = {
        "pair_id": pair_id,
        "source": source_id,
        "target": target_id,
        "status": "completed",
        "novel_endpoint_disjoint": _novel_pair(pair_id),
        "methods": {
            BASELINE: _raw_metric(target, baseline_prediction),
            CANDIDATE: _raw_metric(target, result.src_to_dst),
        },
        "diagnostics": {
            "baseline_reconstruction": reconstruction,
            "alignment_candidate_index": result.alignment.selected_candidate_index,
            "alignment_candidate_margin": result.alignment.candidate_margin,
            "alignment_candidate_signs": result.alignment.candidate_signs.tolist(),
            "rotation_refinement": refinement,
        },
        "timing": {"pair_elapsed_seconds": time.perf_counter() - started},
        "peak_memory": {
            "process_peak_rss_bytes": _process_peak_rss_bytes(),
            "scope": "complete one-worker runner process",
        },
    }
    if (
        not result.rotation_refinement.surface_conflict_rescue_switched
        and row["methods"][BASELINE] != row["methods"][CANDIDATE]
    ):
        raise RuntimeError(f"{pair_id} changed without a recorded v3 switch")
    return row


def _checkpoint_name(index: int, pair_id: str) -> str:
    return f"{index:05d}.{pair_id}.json"


def _checkpoint_records(
    directory: Path,
    run_key: str,
    contract: dict[str, Any],
    pair_ids: list[str],
) -> list[dict[str, Any]]:
    directory.mkdir(parents=True, exist_ok=True)
    contract_path = directory / "contract.json"
    contract_receipt = {
        "schema_version": SCHEMA_VERSION,
        "run_key": run_key,
        "contract_sha256": _canonical_digest(contract),
    }
    if contract_path.is_file():
        if json.loads(contract_path.read_text()) != contract_receipt:
            raise ValueError("registered-SCAPE checkpoint contract changed")
    else:
        _atomic_json(contract_path, contract_receipt)
    rows = []
    expected_files = {"contract.json"}
    missing_seen = False
    for index, pair_id in enumerate(pair_ids, start=1):
        name = _checkpoint_name(index, pair_id)
        path = directory / name
        if not path.is_file():
            missing_seen = True
            continue
        expected_files.add(name)
        if missing_seen:
            raise ValueError("registered-SCAPE checkpoint is not a strict prefix")
        payload = json.loads(path.read_text())
        row = payload.get("record")
        if (
            payload.get("schema_version") != SCHEMA_VERSION
            or payload.get("run_key") != run_key
            or payload.get("pair_index") != index
            or payload.get("pair_id") != pair_id
            or not isinstance(row, dict)
            or row.get("pair_id") != pair_id
            or row.get("status") != "completed"
            or payload.get("record_sha256") != _canonical_digest(row)
        ):
            raise ValueError(f"registered-SCAPE checkpoint changed: {pair_id}")
        rows.append(row)
    observed_files = {path.name for path in directory.glob("*.json")}
    if observed_files != expected_files:
        raise ValueError("registered-SCAPE checkpoint has unexpected records")
    return rows


def _save_checkpoint(
    directory: Path,
    run_key: str,
    index: int,
    pair_id: str,
    row: dict[str, Any],
) -> None:
    _atomic_json(
        directory / _checkpoint_name(index, pair_id),
        {
            "schema_version": SCHEMA_VERSION,
            "run_key": run_key,
            "pair_index": index,
            "pair_id": pair_id,
            "record_sha256": _canonical_digest(row),
            "record": row,
        },
    )


def benchmark(
    data_root: Path,
    manifest_path: Path,
    cache_directory: Path,
    checkpoint_directory: Path,
    *,
    shard_count: int,
    shard_index: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    threads = _validate_threads()
    manifest, inventory_path, evaluator_path = _manifest_contract(manifest_path)
    mesh_ids, inventory = _inventory(data_root, inventory_path)
    global_pair_ids = _candidate_pair_ids(mesh_ids)
    pair_ids = _shard_pair_ids(global_pair_ids, shard_count, shard_index)
    topology_repair_path = REPOSITORY_ROOT / "reya" / "topology_repair.py"
    topology_repair_sha256 = _sha256(topology_repair_path)
    (
        preparation,
        connectivity_sha256,
        parameterization_sha256,
        template_receipt,
    ) = _prepare(
        mesh_ids,
        inventory,
        cache_directory,
        topology_repair_sha256,
    )
    preprocessing = manifest["scape_preprocessing"]
    if (
        connectivity_sha256
        != preprocessing.get("common_repaired_connectivity_sha256")
        or parameterization_sha256
        != preprocessing.get("parameterization_dependency_sha256")
        or template_receipt.get("raw_sha256")
        != preprocessing.get("template_raw_sha256")
        or len(
            {
                receipt["native_connectivity_sha256"]
                for receipt in preparation.values()
            }
        )
        != preprocessing.get("distinct_native_connectivities")
    ):
        raise ValueError("registered-SCAPE preprocessing changed after its preflight")
    contract = {
        "schema_version": SCHEMA_VERSION,
        "protocol": manifest["protocol"],
        "manifest_sha256": _sha256(manifest_path),
        "inventory_receipt_sha256": _sha256(inventory_path),
        "runner_sha256": _sha256(Path(__file__).resolve()),
        "evaluator_sha256": _sha256(evaluator_path),
        "registration_sha256": _sha256(
            REPOSITORY_ROOT / "reya" / "registration.py"
        ),
        "topology_repair_sha256": topology_repair_sha256,
        "parameterization_dependency_sha256": parameterization_sha256,
        "mesh_ids": mesh_ids,
        "global_pair_ids_sha256": _canonical_digest(global_pair_ids),
        "global_directed_pair_count": len(global_pair_ids),
        "shard_count": shard_count,
        "shard_index": shard_index,
        "selected_pair_ids_sha256": _canonical_digest(pair_ids),
        "selected_directed_pair_count": len(pair_ids),
        "canonical_repaired_connectivity_sha256": connectivity_sha256,
        "common_template_connectivity": template_receipt,
        "native_connectivity_sha256_by_mesh": {
            mesh_id: preparation[mesh_id]["native_connectivity_sha256"]
            for mesh_id in mesh_ids
        },
        "normalization_receipts": [
            {
                "mesh_id": mesh_id,
                "raw_sha256": preparation[mesh_id]["raw_sha256"],
                "normalization_sha256": preparation[mesh_id][
                    "normalization_sha256"
                ],
                "split_original_vertex": preparation[mesh_id][
                    "split_original_vertex"
                ],
                "parameterization_cache_key": preparation[mesh_id][
                    "parameterization"
                ]["cache_key"],
            }
            for mesh_id in mesh_ids
        ],
        "parameterization_options": PARAMETERIZATION_OPTIONS,
        "registration_options": REGISTRATION_OPTIONS,
        "worker_count_this_shard": 1,
        "asset_lru_capacity": 2,
        "thread_environment": threads,
        "registered_index_compatibility_used_for_common_template_preprocessing": (
            True
        ),
        "correspondence_identity_or_error_used_by_runtime_sign_selection": False,
        "correspondence_errors_used_only_after_each_map_was_frozen": True,
    }
    run_key = _canonical_digest(contract)
    rows = _checkpoint_records(
        checkpoint_directory, run_key, contract, pair_ids
    )
    assets = ScapeAssetStore(preparation, cache_directory, capacity=2)
    for index, pair_id in enumerate(pair_ids[len(rows) :], start=len(rows) + 1):
        row = _run_pair(pair_id, assets)
        _save_checkpoint(checkpoint_directory, run_key, index, pair_id, row)
        rows.append(row)
        print(
            f"[pair {index}/{len(pair_ids)}] {pair_id}: completed; "
            f"peak_rss={row['peak_memory']['process_peak_rss_bytes']}",
            flush=True,
        )
    if [row["pair_id"] for row in rows] != pair_ids:
        raise RuntimeError("registered-SCAPE run did not complete its pair space")
    return {
        "benchmark": "frozen v3 selector on registered SCAPE",
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_status": (
            "sealed geometry-endpoint-disjoint, template-normalized registered-"
            "SCAPE index holdout; metrics intentionally left to the separately "
            "frozen evaluator"
        ),
        "data_root": str(data_root),
        "run_contract": contract,
        "run_key": run_key,
        "shard": {
            "count": shard_count,
            "index": shard_index,
            "selected_pairs": len(pair_ids),
            "global_pairs": len(global_pair_ids),
        },
        "preparation": [preparation[mesh_id] for mesh_id in mesh_ids],
        "records": rows,
        "record_sha256": [_canonical_digest(row) for row in rows],
        "operational_summary": {
            "mesh_count": len(mesh_ids),
            "completed_pairs": len(rows),
            "expected_pairs": len(pair_ids),
            "passed": len(rows) == len(pair_ids),
            "asset_store": assets.receipt(),
            "peak_process_rss_bytes": _process_peak_rss_bytes(),
            "elapsed_seconds": time.perf_counter() - started,
        },
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "thread_environment": threads,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--cache-directory", required=True, type=Path)
    parser.add_argument("--checkpoint-directory", required=True, type=Path)
    parser.add_argument("--shard-count", required=True, type=int)
    parser.add_argument("--shard-index", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    data_root = arguments.data_root.resolve()
    manifest_path = arguments.manifest.resolve()
    cache_directory = arguments.cache_directory.resolve()
    checkpoint_directory = arguments.checkpoint_directory.resolve()
    output_path = arguments.output.resolve()
    if (
        not data_root.is_dir()
        or not manifest_path.is_file()
        or output_path == manifest_path
        or output_path.is_relative_to(data_root)
        or checkpoint_directory.is_relative_to(data_root)
        or cache_directory.is_relative_to(data_root)
        or output_path.is_relative_to(checkpoint_directory)
        or output_path.is_relative_to(cache_directory)
        or arguments.shard_count != 8
        or not 0 <= arguments.shard_index < arguments.shard_count
    ):
        parser.error("inputs, caches, checkpoints, and output must be distinct")
    lock_path = checkpoint_directory.with_name(
        checkpoint_directory.name + ".run.lock"
    )
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with lock_path.open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = benchmark(
                data_root,
                manifest_path,
                cache_directory,
                checkpoint_directory,
                shard_count=arguments.shard_count,
                shard_index=arguments.shard_index,
            )
            _atomic_json(output_path, result)
    except BlockingIOError:
        parser.error("another registered-SCAPE runner already holds the run lock")
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(
        f"sealed runner completed {len(result['records'])} pairs; "
        f"output={output_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
