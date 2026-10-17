#!/usr/bin/env python3
"""Audit every mesh in the broad surface correspondence collection."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.audit_tosca_off import topology
from benchmarks.benchmark_tosca_wolf import _off
from reya import (
    cap_boundary_loops,
    compress_handles,
    normalize_degenerate_faces,
    normalize_vertex_links,
    spherical_parameterize,
)
from reya._validation import triangle_areas


COLLECTIONS = {
    "TOSCA": "TOSCA/Meshes",
    "SCAPE": "SCAPE/Meshes",
    "SHREC07": "watertight_shrec07/Meshes",
}

ROOT = Path(__file__).resolve().parents[1]


DEFECT_STRATA = (
    "clean_closed_genus_zero",
    "vertex_link_or_nonmanifold_surgery",
    "boundary_surgery",
    "positive_genus_compression_disc_surgery",
    "residual_malformed",
)


class _DisjointSet:
    """Small deterministic union-find used only by the topology inventory."""

    def __init__(self, size: int) -> None:
        self.parent = np.arange(size, dtype=np.int64)
        self.rank = np.zeros(size, dtype=np.int8)

    def find(self, item: int) -> int:
        parent = self.parent
        root = item
        while int(parent[root]) != root:
            root = int(parent[root])
        while int(parent[item]) != item:
            successor = int(parent[item])
            parent[item] = root
            item = successor
        return root

    def union(self, first: int, second: int) -> None:
        first_root = self.find(first)
        second_root = self.find(second)
        if first_root == second_root:
            return
        if self.rank[first_root] < self.rank[second_root]:
            first_root, second_root = second_root, first_root
        self.parent[second_root] = first_root
        if self.rank[first_root] == self.rank[second_root]:
            self.rank[first_root] += 1


class _ParityDisjointSet(_DisjointSet):
    """Union-find with xor parity constraints for orientability checks."""

    def __init__(self, size: int) -> None:
        super().__init__(size)
        self.parity = np.zeros(size, dtype=np.int8)

    def find_with_parity(self, item: int) -> tuple[int, int]:
        parent = self.parent
        if int(parent[item]) == item:
            return item, 0
        root, parent_parity = self.find_with_parity(int(parent[item]))
        self.parity[item] ^= parent_parity
        parent[item] = root
        return root, int(self.parity[item])

    def constrain(self, first: int, second: int, parity: int) -> bool:
        first_root, first_parity = self.find_with_parity(first)
        second_root, second_parity = self.find_with_parity(second)
        if first_root == second_root:
            return (first_parity ^ second_parity) == parity
        root_parity = first_parity ^ second_parity ^ parity
        if self.rank[first_root] < self.rank[second_root]:
            first_root, second_root = second_root, first_root
        self.parent[second_root] = first_root
        self.parity[second_root] = root_parity
        if self.rank[first_root] == self.rank[second_root]:
            self.rank[first_root] += 1
        return True


def _vertex_link_inventory(faces: np.ndarray, vertex_count: int) -> dict:
    """Inspect triangle interiors of every vertex link, including pinches.

    The link of an interior manifold vertex is one cycle.  The link of a
    boundary manifold vertex is one path.  Counting edge incidences alone
    misses a union of two cycles at a pinched vertex, which is exactly the
    defect present in the SCAPE meshes.
    """

    centers = np.concatenate((faces[:, 0], faces[:, 1], faces[:, 2]))
    link_first = np.concatenate((faces[:, 1], faces[:, 2], faces[:, 0]))
    link_second = np.concatenate((faces[:, 2], faces[:, 0], faces[:, 1]))
    order = np.argsort(centers, kind="stable")
    centers = centers[order]
    link_first = link_first[order]
    link_second = link_second[order]
    starts = np.searchsorted(centers, np.arange(vertex_count), side="left")
    stops = np.searchsorted(centers, np.arange(vertex_count), side="right")

    disconnected: list[int] = []
    nonmanifold: list[int] = []
    max_components = 0
    for vertex, (start, stop) in enumerate(zip(starts, stops, strict=True)):
        if start == stop:
            continue
        adjacency: dict[int, set[int]] = {}
        degrees: Counter[int] = Counter()
        for first, second in zip(
            link_first[start:stop], link_second[start:stop], strict=True
        ):
            first_index = int(first)
            second_index = int(second)
            adjacency.setdefault(first_index, set()).add(second_index)
            adjacency.setdefault(second_index, set()).add(first_index)
            degrees[first_index] += 1
            degrees[second_index] += 1

        remaining = set(adjacency)
        components = 0
        while remaining:
            components += 1
            stack = [remaining.pop()]
            while stack:
                current = stack.pop()
                newly_reached = adjacency[current] & remaining
                remaining.difference_update(newly_reached)
                stack.extend(newly_reached)
        max_components = max(max_components, components)
        if components > 1:
            disconnected.append(vertex)

        degree_values = list(degrees.values())
        cycle = components == 1 and all(degree == 2 for degree in degree_values)
        path = (
            components == 1
            and sum(degree == 1 for degree in degree_values) == 2
            and all(degree in {1, 2} for degree in degree_values)
        )
        if not (cycle or path):
            nonmanifold.append(vertex)

    return {
        "disconnected_vertex_links": len(disconnected),
        "disconnected_vertex_link_vertices": disconnected,
        "nonmanifold_vertex_links": len(nonmanifold),
        "nonmanifold_vertex_link_vertices": nonmanifold,
        "max_vertex_link_components": max_components,
    }


def _edge_and_surface_inventory(faces: np.ndarray, vertex_count: int) -> dict:
    directed = np.vstack(
        (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])
    ).astype(np.int64, copy=False)
    face_indices = np.tile(np.arange(len(faces), dtype=np.int64), 3)
    directions = directed[:, 0] < directed[:, 1]
    undirected = np.sort(directed, axis=1)
    order = np.lexsort((undirected[:, 1], undirected[:, 0]))
    undirected = undirected[order]
    face_indices = face_indices[order]
    directions = directions[order]
    group_start = np.r_[0, 1 + np.flatnonzero(np.any(np.diff(undirected, axis=0), axis=1))]
    group_stop = np.r_[group_start[1:], len(undirected)]
    edges = undirected[group_start]
    counts = group_stop - group_start

    vertices = _DisjointSet(vertex_count)
    for first, second in edges:
        vertices.union(int(first), int(second))
    used = np.unique(faces)
    connected_components = len({vertices.find(int(vertex)) for vertex in used})

    boundary_mask = counts == 1
    boundary_edges = edges[boundary_mask]
    boundary_vertices = np.unique(boundary_edges) if len(boundary_edges) else np.empty(0)
    boundary_components = 0
    boundary_is_loops = True
    if len(boundary_edges):
        boundary = _DisjointSet(vertex_count)
        boundary_degree: Counter[int] = Counter()
        for first, second in boundary_edges:
            first_index = int(first)
            second_index = int(second)
            boundary.union(first_index, second_index)
            boundary_degree[first_index] += 1
            boundary_degree[second_index] += 1
        boundary_components = len(
            {boundary.find(int(vertex)) for vertex in boundary_vertices}
        )
        boundary_is_loops = all(degree == 2 for degree in boundary_degree.values())

    orientability = _ParityDisjointSet(len(faces))
    orientable = True
    for start, stop in zip(group_start, group_stop, strict=True):
        if stop - start != 2:
            continue
        first_face, second_face = (int(value) for value in face_indices[start:stop])
        same_direction = int(directions[start] == directions[start + 1])
        if not orientability.constrain(first_face, second_face, same_direction):
            orientable = False
            break

    return {
        "edge_count": len(edges),
        "boundary_edges": int(np.count_nonzero(boundary_mask)),
        "nonmanifold_edges": int(np.count_nonzero(counts > 2)),
        "used_vertices": len(used),
        "unused_vertices": vertex_count - len(used),
        "connected_components": connected_components,
        "boundary_components": boundary_components,
        "boundary_is_disjoint_loops": boundary_is_loops,
        "orientable": orientable,
    }


def stratified_topology(vertices: np.ndarray, faces: np.ndarray) -> dict:
    """Return raw topology facts and one ordered, repair-oriented stratum."""

    record = topology(vertices, faces)
    edge_facts = _edge_and_surface_inventory(faces, len(vertices))
    link_facts = _vertex_link_inventory(faces, len(vertices))
    record.update(
        {
            "edges": edge_facts.pop("edge_count"),
            **edge_facts,
            **link_facts,
        }
    )

    manifold_with_boundary = (
        record["nonmanifold_edges"] == 0
        and record["nonmanifold_vertex_links"] == 0
        and record["unused_vertices"] == 0
        and record["connected_components"] == 1
        and record["boundary_is_disjoint_loops"]
        and record["orientable"]
    )
    inferred_genus: int | None = None
    if manifold_with_boundary:
        twice_genus = (
            2 - record["boundary_components"] - record["euler_characteristic"]
        )
        if twice_genus >= 0 and twice_genus % 2 == 0:
            inferred_genus = twice_genus // 2
    record["inferred_orientable_genus"] = inferred_genus

    vertex_surgery = (
        record["nonmanifold_edges"] > 0 or record["nonmanifold_vertex_links"] > 0
    )
    boundary_surgery = record["boundary_edges"] > 0
    compression_surgery = None if inferred_genus is None else inferred_genus > 0
    malformed = (
        record["unused_vertices"] > 0
        or record["connected_components"] != 1
        or not record["orientable"]
        or (manifold_with_boundary and inferred_genus is None)
    )

    # The order is the order in which the raw input must be made into a sphere.
    # Re-auditing after each surgery can move a mesh to a later stratum.
    if vertex_surgery:
        stratum = DEFECT_STRATA[1]
    elif malformed:
        stratum = DEFECT_STRATA[4]
    elif boundary_surgery:
        stratum = DEFECT_STRATA[2]
    elif inferred_genus == 0:
        stratum = DEFECT_STRATA[0]
    elif inferred_genus is not None and inferred_genus > 0:
        stratum = DEFECT_STRATA[3]
    else:
        stratum = DEFECT_STRATA[4]

    record["repair_requirements"] = {
        "vertex_surgery": vertex_surgery,
        "boundary_surgery": boundary_surgery,
        "compression_disc_surgery": compression_surgery,
    }
    record["defect_stratum"] = stratum
    return record


def file_digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            result.update(block)
    return result.hexdigest()


def _canonical_digest(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _source_tree_digest() -> str:
    paths = sorted((ROOT / "reya").glob("*.py"))
    paths.extend(
        [
            ROOT / "benchmarks" / "audit_tosca_off.py",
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


def _record_key(record: dict) -> str:
    return f"{record['collection']}/{record['shape']}"


def _checkpoint_records(
    path: Path | None, run_key: str, expected_keys: set[str]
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
        key = payload.get("record_key")
        if key not in expected_keys:
            raise ValueError(f"checkpoint {path} contains unselected mesh {key}")
        if key in records:
            raise ValueError(f"checkpoint {path} repeats mesh {key}")
        record = payload.get("record")
        if not isinstance(record, dict) or _record_key(record) != key:
            raise ValueError(f"checkpoint {path} has an invalid record for {key}")
        if payload.get("record_sha256") != _canonical_digest(record):
            raise ValueError(f"checkpoint record {key} has an invalid checksum")
        records[key] = record
    return records


def _append_checkpoint(path: Path | None, run_key: str, record: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_key": run_key,
        "record_key": _record_key(record),
        "record_sha256": _canonical_digest(record),
        "record": record,
    }
    with path.open("a") as stream:
        stream.write(
            json.dumps(payload, sort_keys=True, allow_nan=False) + "\n"
        )


def family(collection: str, stem: str) -> str:
    if collection == "TOSCA":
        match = re.match(r"[A-Za-z]+", stem)
        if match is None:
            raise ValueError(f"cannot determine TOSCA family for {stem}")
        return match.group(0).lower()
    if collection == "SCAPE":
        return "registered-human"
    shape_id = int(stem)
    return f"watertight-class-{1 + (shape_id - 1) // 20:02d}"


def ground_truth(collection: str, path: Path, data_root: Path) -> dict:
    if collection in {"TOSCA", "SCAPE"}:
        return {
            "type": "compatible vertex numbering within the family",
            "dense": True,
        }
    correspondence = data_root / "watertight_shrec07" / "Corrs" / f"{path.stem}.vts"
    return {
        "type": "manually selected benchmark vertices",
        "dense": False,
        "file": str(correspondence.relative_to(data_root)) if correspondence.exists() else None,
    }


def audit_one(
    collection: str,
    path_text: str,
    data_root_text: str,
    parameterize: bool,
    parameterization_method: str,
    flash_anchor_trials: int,
    flash_fallback_anchor_trials: int,
    repair_topology: bool,
    max_degenerate_faces: int,
    max_inserted_diagonal_ratio: float,
    max_split_vertices: int,
    max_link_components: int,
    max_generator_cycle_edges: int,
    max_cut_boundary_length_fraction: float,
    max_boundary_length_fraction: float,
    max_boundary_edges: int,
) -> dict:
    path = Path(path_text)
    data_root = Path(data_root_text)
    started = time.perf_counter()
    vertices, faces = _off(path)
    record = {
        "collection": collection,
        "family": family(collection, path.stem),
        "shape": path.stem,
        "path": str(path.relative_to(data_root)),
        "bytes": path.stat().st_size,
        "sha256": file_digest(path),
        "topology": stratified_topology(vertices, faces),
        "ground_truth": ground_truth(collection, path, data_root),
        "read_seconds": time.perf_counter() - started,
    }
    if not parameterize:
        record["parameterization"] = {"attempted": False}
        return record

    repaired_vertices = vertices
    repaired_faces = faces
    repaired_topology = record["topology"]
    repairs: list[dict] = []
    if repair_topology:
        try:
            scale2 = max(
                float(np.ptp(repaired_vertices, axis=0).max()) ** 2,
                1.0,
            )
            minimum_area = 128.0 * np.finfo(float).eps * scale2
            has_degenerate_faces = bool(
                np.any(
                    triangle_areas(repaired_vertices, repaired_faces)
                    <= minimum_area
                )
            )
            if repaired_topology["closed_genus_zero"] and has_degenerate_faces:
                before = repaired_topology
                normalization = normalize_degenerate_faces(
                    repaired_vertices,
                    repaired_faces,
                    max_degenerate_faces=max_degenerate_faces,
                    max_inserted_diagonal_ratio=(
                        max_inserted_diagonal_ratio
                    ),
                )
                repaired_vertices = normalization.vertices
                repaired_faces = normalization.faces
                repairs.append(
                    {
                        "operation": "normalize_degenerate_faces",
                        "original_indices_preserved": bool(
                            np.array_equal(repaired_vertices, vertices)
                        ),
                        "original_face_count_preserved": bool(
                            len(repaired_faces) == len(faces)
                        ),
                        "degenerate_faces_repaired": len(
                            normalization.repairs
                        ),
                        "minimum_area": minimum_area,
                        "limits": {
                            "max_degenerate_faces": max_degenerate_faces,
                            "max_inserted_diagonal_ratio": (
                                max_inserted_diagonal_ratio
                            ),
                        },
                        "flips": [
                            {
                                "replaced_faces": list(repair.replaced_faces),
                                "removed_edge": list(repair.removed_edge),
                                "inserted_edge": list(repair.inserted_edge),
                                "original_area": repair.original_area,
                                "replacement_areas": list(
                                    repair.replacement_areas
                                ),
                                "inserted_diagonal_ratio": (
                                    repair.inserted_diagonal_ratio
                                ),
                            }
                            for repair in normalization.repairs
                        ],
                    }
                )
                repaired_topology = stratified_topology(
                    repaired_vertices, repaired_faces
                )
                repairs[-1]["before"] = before
                repairs[-1]["after"] = repaired_topology
            if (
                repaired_topology["nonmanifold_edges"] == 0
                and repaired_topology["boundary_edges"] == 0
                and repaired_topology["disconnected_vertex_links"] > 0
            ):
                before = repaired_topology
                normalization = normalize_vertex_links(
                    repaired_vertices,
                    repaired_faces,
                    max_split_vertices=max_split_vertices,
                    max_link_components=max_link_components,
                )
                repaired_vertices = normalization.vertices
                repaired_faces = normalization.faces
                repairs.append(
                    {
                        "operation": "normalize_vertex_links",
                        "original_indices_preserved": bool(
                            np.array_equal(repaired_vertices[: len(vertices)], vertices)
                        ),
                        "added_vertices": len(normalization.splits),
                        "affected_original_vertices": len(
                            {split.original_vertex for split in normalization.splits}
                        ),
                        "limits": {
                            "max_split_vertices": max_split_vertices,
                            "max_link_components": max_link_components,
                        },
                    }
                )
                repaired_topology = stratified_topology(
                    repaired_vertices, repaired_faces
                )
                repairs[-1]["before"] = before
                repairs[-1]["after"] = repaired_topology
            if repaired_topology["inferred_orientable_genus"] == 1:
                before = repaired_topology
                compression = compress_handles(
                    repaired_vertices,
                    repaired_faces,
                    max_handles=1,
                    max_generator_cycle_edges=max_generator_cycle_edges,
                    max_cut_boundary_length_fraction=(
                        max_cut_boundary_length_fraction
                    ),
                )
                repaired_vertices = compression.vertices
                repaired_faces = compression.faces
                repairs.append(
                    {
                        "operation": "compress_handles",
                        "original_indices_preserved": bool(
                            np.array_equal(repaired_vertices[: len(vertices)], vertices)
                        ),
                        "selected_cycle_edges": len(
                            compression.selected_cycle.vertices
                        ),
                        "cut_boundary_length_fraction": (
                            compression.cut_boundary_length_fraction
                        ),
                        "added_vertices": compression.added_vertices,
                        "added_faces": compression.added_faces,
                        "limits": {
                            "max_handles": 1,
                            "max_generator_cycle_edges": (
                                max_generator_cycle_edges
                            ),
                            "max_cut_boundary_length_fraction": (
                                max_cut_boundary_length_fraction
                            ),
                        },
                    }
                )
                repaired_topology = stratified_topology(
                    repaired_vertices, repaired_faces
                )
                repairs[-1]["before"] = before
                repairs[-1]["after"] = repaired_topology
        except (RuntimeError, ValueError) as error:
            record["repairs"] = repairs
            record["parameterization"] = {
                "attempted": False,
                "certified": False,
                "failure_stage": "topology repair",
                "error": str(error),
            }
            return record
    record["repairs"] = repairs
    if repairs:
        record["topology_after_repairs"] = repaired_topology

    try:
        completion = cap_boundary_loops(
            repaired_vertices,
            repaired_faces,
            max_boundary_length_fraction=max_boundary_length_fraction,
            max_boundary_edges=max_boundary_edges,
        )
        record["completion"] = {
            "accepted": True,
            "boundary_edges": completion.boundary_edges,
            "boundary_loops": completion.boundary_loops,
            "added_vertices": completion.added_vertices,
            "added_faces": completion.added_faces,
            "boundary_length_fraction": completion.boundary_length_fraction,
        }
    except ValueError as error:
        record["completion"] = {"accepted": False, "error": str(error)}
        record["parameterization"] = {
            "attempted": False,
            "certified": False,
            "failure_stage": "completion",
        }
        return record

    parameterization_started = time.perf_counter()
    try:
        result = spherical_parameterize(
            completion.vertices,
            completion.faces,
            method=parameterization_method,
            flash_anchor_trials=flash_anchor_trials,
            flash_fallback_anchor_trials=flash_fallback_anchor_trials,
        )
        record["parameterization"] = {
            "attempted": True,
            "certified": True,
            "method": result.method,
            "seconds": time.perf_counter() - parameterization_started,
            "anchor_attempts": result.anchor_attempts,
            "flash_fixed_fraction": result.flash_fixed_fraction,
            "minimum_spherical_face_area": result.min_spherical_face_area,
            "sphere_area": result.sphere_area,
            "centering_residual": result.centering.residual,
        }
    except (RuntimeError, ValueError) as error:
        record["parameterization"] = {
            "attempted": True,
            "certified": False,
            "seconds": time.perf_counter() - parameterization_started,
            "failure_stage": "spherical parameterization",
            "error": str(error),
        }
    return record


def discover(data_root: Path, collections: list[str]) -> list[tuple[str, Path]]:
    meshes: list[tuple[str, Path]] = []
    for collection in collections:
        directory = data_root / COLLECTIONS[collection]
        if not directory.is_dir():
            raise ValueError(f"missing collection directory {directory}")
        meshes.extend((collection, path) for path in sorted(directory.glob("*.off")))
    return meshes


def summarize(records: list[dict]) -> dict:
    collections = Counter(record["collection"] for record in records)
    families = Counter(f"{record['collection']}:{record['family']}" for record in records)
    strata = Counter(record["topology"]["defect_stratum"] for record in records)
    attempted = [record for record in records if record["parameterization"]["attempted"]]
    certified = [record for record in attempted if record["parameterization"]["certified"]]
    rejected = [
        record
        for record in records
        if record["parameterization"].get("certified") is False
    ]
    return {
        "mesh_count": len(records),
        "collections": dict(sorted(collections.items())),
        "families": dict(sorted(families.items())),
        "closed_genus_zero": sum(record["topology"]["closed_genus_zero"] for record in records),
        "defect_strata": {
            stratum: strata.get(stratum, 0) for stratum in DEFECT_STRATA
        },
        "repair_requirements": {
            "vertex_surgery": sum(
                record["topology"]["repair_requirements"]["vertex_surgery"]
                for record in records
            ),
            "boundary_surgery": sum(
                record["topology"]["repair_requirements"]["boundary_surgery"]
                for record in records
            ),
            "compression_disc_surgery_known_true": sum(
                record["topology"]["repair_requirements"][
                    "compression_disc_surgery"
                ]
                is True
                for record in records
            ),
            "compression_disc_surgery_unknown_until_prior_repairs": sum(
                record["topology"]["repair_requirements"][
                    "compression_disc_surgery"
                ]
                is None
                for record in records
            ),
        },
        "parameterizations_attempted": len(attempted),
        "parameterizations_certified": len(certified),
        "parameterizations_rejected": len(rejected),
        "rejected_before_parameterization": sum(
            not record["parameterization"]["attempted"] for record in rejected
        ),
    }


def write_stratum_inventories(payload: dict, directory: Path) -> list[Path]:
    """Write native-audit-ready record subsets in the declared repair order."""

    directory.mkdir(parents=True, exist_ok=True)
    outputs = []
    for index, stratum in enumerate(DEFECT_STRATA, start=1):
        records = [
            record
            for record in payload["records"]
            if record["topology"]["defect_stratum"] == stratum
        ]
        stratum_payload = {
            **payload,
            "audit": f"Broad correspondence collection: {stratum}",
            "selected_defect_stratum": stratum,
            "summary": summarize(records),
            "records": records,
        }
        output = directory / f"{index:02d}-{stratum}.json"
        output.write_text(json.dumps(stratum_payload, indent=2) + "\n")
        outputs.append(output)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "data_root",
        type=Path,
        help="CorrsBenchmark/Data directory extracted by fetch_benchmarks.py",
    )
    parser.add_argument(
        "--collection",
        action="append",
        choices=sorted(COLLECTIONS),
        help="collection to audit; repeat or omit to audit all three",
    )
    parser.add_argument(
        "--shape",
        action="append",
        help="mesh stem to audit; repeat to select a targeted subset",
    )
    parser.add_argument("--topology-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--parameterization-method", choices=("flash", "cmcf"), default="flash"
    )
    parser.add_argument("--flash-anchor-trials", type=int, default=8)
    parser.add_argument("--flash-fallback-anchor-trials", type=int, default=8)
    parser.add_argument(
        "--repair-topology",
        action="store_true",
        help=(
            "apply bounded degenerate-face, disconnected-link, and genus-one "
            "repair adapters"
        ),
    )
    parser.add_argument("--max-degenerate-faces", type=int, default=8)
    parser.add_argument(
        "--max-inserted-diagonal-ratio", type=float, default=2.5
    )
    parser.add_argument("--max-split-vertices", type=int, default=8)
    parser.add_argument("--max-link-components", type=int, default=4)
    parser.add_argument("--max-generator-cycle-edges", type=int, default=64)
    parser.add_argument(
        "--max-cut-boundary-length-fraction", type=float, default=0.1
    )
    parser.add_argument("--max-boundary-length-fraction", type=float, default=0.25)
    parser.add_argument("--max-boundary-edges", type=int, default=512)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="append one checksummed record per mesh and resume an identical run",
    )
    parser.add_argument(
        "--strata-directory",
        type=Path,
        help="also write one record subset per defect stratum in repair order",
    )
    arguments = parser.parse_args()
    if arguments.workers < 1:
        parser.error("--workers must be positive")
    if arguments.flash_anchor_trials < 1:
        parser.error("--flash-anchor-trials must be positive")
    if arguments.flash_fallback_anchor_trials < 1:
        parser.error("--flash-fallback-anchor-trials must be positive")
    if (
        arguments.max_degenerate_faces < 1
        or arguments.max_inserted_diagonal_ratio <= 0.0
        or arguments.max_split_vertices < 1
        or arguments.max_link_components < 2
        or arguments.max_generator_cycle_edges < 3
        or arguments.max_cut_boundary_length_fraction <= 0.0
    ):
        parser.error("topology-repair limits are invalid")
    collections = arguments.collection or list(COLLECTIONS)
    meshes = discover(arguments.data_root, collections)
    if arguments.shape:
        requested_shapes = set(arguments.shape)
        available_shapes = {path.stem for _, path in meshes}
        missing_shapes = sorted(requested_shapes - available_shapes)
        if missing_shapes:
            parser.error("unknown selected shapes: " + ", ".join(missing_shapes))
        meshes = [
            (collection, path)
            for collection, path in meshes
            if path.stem in requested_shapes
        ]
    data_root = arguments.data_root.resolve()
    inventory = [
        {
            "collection": collection,
            "path": str(path.resolve().relative_to(data_root)),
            "bytes": path.stat().st_size,
            "sha256": file_digest(path),
        }
        for collection, path in meshes
    ]
    run_contract = {
        "schema_version": 1,
        "source_tree_sha256": _source_tree_digest(),
        "data_root": str(data_root),
        "collections": collections,
        "topology_only": arguments.topology_only,
        "parameterization_method": arguments.parameterization_method,
        "flash_anchor_trials": arguments.flash_anchor_trials,
        "flash_fallback_anchor_trials": arguments.flash_fallback_anchor_trials,
        "repair_topology": arguments.repair_topology,
        "max_degenerate_faces": arguments.max_degenerate_faces,
        "max_inserted_diagonal_ratio": (
            arguments.max_inserted_diagonal_ratio
        ),
        "max_split_vertices": arguments.max_split_vertices,
        "max_link_components": arguments.max_link_components,
        "max_generator_cycle_edges": arguments.max_generator_cycle_edges,
        "max_cut_boundary_length_fraction": (
            arguments.max_cut_boundary_length_fraction
        ),
        "max_boundary_length_fraction": arguments.max_boundary_length_fraction,
        "max_boundary_edges": arguments.max_boundary_edges,
        "inventory": inventory,
    }
    run_key = _canonical_digest(run_contract)
    expected_keys = {
        f"{collection}/{path.stem}" for collection, path in meshes
    }
    try:
        resumed = _checkpoint_records(arguments.checkpoint, run_key, expected_keys)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    records: list[dict] = list(resumed.values())
    pending = [
        (collection, path)
        for collection, path in meshes
        if f"{collection}/{path.stem}" not in resumed
    ]
    if resumed:
        print(
            f"[resume] recovered {len(resumed)}/{len(meshes)} checksummed records",
            file=sys.stderr,
        )

    def report(completed: int, collection: str, name: str, record: dict) -> None:
        records.append(record)
        _append_checkpoint(arguments.checkpoint, run_key, record)
        status = (
            "topology"
            if arguments.topology_only
            else "pass"
            if record["parameterization"].get("certified")
            else "reject"
        )
        print(f"[{completed}/{len(meshes)}] {collection}/{name}: {status}", file=sys.stderr)

    if arguments.workers == 1:
        for completed, (collection, path) in enumerate(
            pending, start=len(records) + 1
        ):
            record = audit_one(
                collection,
                str(path),
                str(arguments.data_root),
                not arguments.topology_only,
                arguments.parameterization_method,
                arguments.flash_anchor_trials,
                arguments.flash_fallback_anchor_trials,
                arguments.repair_topology,
                arguments.max_degenerate_faces,
                arguments.max_inserted_diagonal_ratio,
                arguments.max_split_vertices,
                arguments.max_link_components,
                arguments.max_generator_cycle_edges,
                arguments.max_cut_boundary_length_fraction,
                arguments.max_boundary_length_fraction,
                arguments.max_boundary_edges,
            )
            report(completed, collection, path.name, record)
    else:
        with ProcessPoolExecutor(max_workers=arguments.workers) as executor:
            futures = {
                executor.submit(
                    audit_one,
                    collection,
                    str(path),
                    str(arguments.data_root),
                    not arguments.topology_only,
                    arguments.parameterization_method,
                    arguments.flash_anchor_trials,
                    arguments.flash_fallback_anchor_trials,
                    arguments.repair_topology,
                    arguments.max_degenerate_faces,
                    arguments.max_inserted_diagonal_ratio,
                    arguments.max_split_vertices,
                    arguments.max_link_components,
                    arguments.max_generator_cycle_edges,
                    arguments.max_cut_boundary_length_fraction,
                    arguments.max_boundary_length_fraction,
                    arguments.max_boundary_edges,
                ): (collection, path.name)
                for collection, path in pending
            }
            for completed, future in enumerate(
                as_completed(futures), start=len(records) + 1
            ):
                collection, name = futures[future]
                report(completed, collection, name, future.result())
    records.sort(key=lambda record: (record["collection"], record["family"], record["shape"]))
    payload = {
        "audit": "Broad correspondence collection scope",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(arguments.data_root),
        "run_key": run_key,
        "run_contract": run_contract,
        "checkpoint": (
            None if arguments.checkpoint is None else str(arguments.checkpoint)
        ),
        "collections_requested": collections,
        "defect_stratification": {
            "order": list(DEFECT_STRATA),
            "policy": (
                "Assign the first required operation in repair order; retain all "
                "overlapping raw defects and repair requirements in each topology "
                "record; re-audit after every surgery."
            ),
        },
        "completion_policy": {
            "max_boundary_length_fraction": arguments.max_boundary_length_fraction,
            "max_boundary_edges": arguments.max_boundary_edges,
        },
        "parameterization_policy": {
            "method": arguments.parameterization_method,
            "flash_anchor_trials": arguments.flash_anchor_trials,
            "flash_fallback_anchor_trials": (
                arguments.flash_fallback_anchor_trials
            ),
        },
        "topology_repair_policy": {
            "enabled": arguments.repair_topology,
            "max_degenerate_faces": arguments.max_degenerate_faces,
            "max_inserted_diagonal_ratio": (
                arguments.max_inserted_diagonal_ratio
            ),
            "max_split_vertices": arguments.max_split_vertices,
            "max_link_components": arguments.max_link_components,
            "max_handles": 1,
            "max_generator_cycle_edges": arguments.max_generator_cycle_edges,
            "max_cut_boundary_length_fraction": (
                arguments.max_cut_boundary_length_fraction
            ),
        },
        "summary": summarize(records),
        "records": records,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n")
    if arguments.strata_directory is not None:
        write_stratum_inventories(payload, arguments.strata_directory)
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
