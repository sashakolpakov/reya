#!/usr/bin/env python3
"""End-to-end complete-shape TOSCA benchmark against Möbius Registration.

TOSCA supplies canonical-label ground-truth files across independently
triangulated poses within each class. Errors are normalized by sqrt(target
area). Graph-geodesic errors use
exact shortest paths on target mesh edges for either all vertices (small
meshes) or a deterministic, explicitly recorded vertex sample (large meshes).
Continuous surface outputs are assigned to their nearest target vertex for
that metric only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reya import cap_boundary_loops, register_nonrigid
from reya._validation import triangle_areas


DEFAULT_PAIRS = (("wolf0", "wolf1"), ("wolf0", "wolf2"))
POSE_PATTERN = re.compile(r"[A-Za-z]+[0-9]+")


def parse_pair(value: str) -> tuple[str, str]:
    fields = value.split(":")
    if len(fields) != 2 or any(POSE_PATTERN.fullmatch(field) is None for field in fields):
        raise argparse.ArgumentTypeError("pairs must have the form source:target, e.g. cat0:cat10")
    classes = [re.match(r"[A-Za-z]+", field).group(0).lower() for field in fields]
    if classes[0] != classes[1]:
        raise argparse.ArgumentTypeError("source and target must belong to the same TOSCA class")
    return fields[0].lower(), fields[1].lower()


def _faces(path: Path, vertex_count: int) -> np.ndarray:
    faces = np.loadtxt(path, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"{path.name} is not a triangle array")
    if faces.min() == 1 and faces.max() == vertex_count:
        faces = faces - 1
    if faces.min() != 0 or faces.max() != vertex_count - 1:
        raise ValueError(f"{path.name} has invalid vertex indices")
    return faces


def _off(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open() as stream:
        if stream.readline().strip() != "OFF":
            raise ValueError(f"{path.name} is not an ASCII OFF mesh")
        counts = stream.readline().split()
        if len(counts) != 3:
            raise ValueError(f"{path.name} has a malformed OFF count line")
        vertex_count, face_count, _ = map(int, counts)
        vertices = np.loadtxt(stream, max_rows=vertex_count)
        rows = np.loadtxt(stream, dtype=np.int64, max_rows=face_count)
    if rows.ndim != 2 or rows.shape[1] != 4 or np.any(rows[:, 0] != 3):
        raise ValueError(f"{path.name} must contain only triangles")
    return vertices, _faces_from_array(rows[:, 1:], len(vertices), path.name)


def _faces_from_array(
    faces: np.ndarray, vertex_count: int, name: str
) -> np.ndarray:
    faces = np.asarray(faces, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"{name} is not a triangle array")
    if faces.min() < 0 or faces.max() >= vertex_count:
        raise ValueError(f"{name} has invalid vertex indices")
    return faces


def _ground_truth(path: Path, vertex_count: int) -> np.ndarray:
    values = np.asarray(np.loadtxt(path, dtype=np.int64)).reshape(-1)
    if values.shape != (vertex_count,) or np.any(values < 0):
        raise ValueError(f"{path.name} has invalid canonical labels")
    return values


def unique_ground_truth_pairs(
    source_labels: np.ndarray, target_labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return unambiguous source/target pairs sharing one canonical label."""
    source_values, source_inverse, source_counts = np.unique(
        source_labels, return_inverse=True, return_counts=True
    )
    del source_values
    target_values, target_first, target_counts = np.unique(
        target_labels, return_index=True, return_counts=True
    )
    target_unique = target_counts == 1
    labels = target_values[target_unique]
    target_indices = target_first[target_unique]
    source_candidates = np.flatnonzero(source_counts[source_inverse] == 1)
    positions = np.searchsorted(labels, source_labels[source_candidates])
    present = positions < len(labels)
    present[present] &= labels[positions[present]] == source_labels[source_candidates[present]]
    source_indices = source_candidates[present]
    truth_indices = target_indices[positions[present]]
    if len(source_indices) == 0:
        raise ValueError("source and target have no unambiguous shared ground-truth labels")
    metadata = {
        "source_vertices": len(source_labels),
        "target_vertices": len(target_labels),
        "source_unique_labels": int(np.count_nonzero(source_counts == 1)),
        "target_unique_labels": int(np.count_nonzero(target_counts == 1)),
        "unambiguous_shared_labels": len(source_indices),
        "source_evaluation_fraction": float(len(source_indices) / len(source_labels)),
    }
    return source_indices, truth_indices, metadata


def load_pair(
    root: Path, source_name: str, target_name: str
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict,
]:
    source_off = root / f"{source_name}.off"
    target_off = root / f"{target_name}.off"
    if source_off.is_file() or target_off.is_file():
        if not source_off.is_file() or not target_off.is_file():
            raise ValueError("both poses must use the same mesh format")
        source, source_faces = _off(source_off)
        target, target_faces = _off(target_off)
        if source.shape != target.shape:
            raise ValueError("compatible TOSCA ground truth requires equal vertex counts")
        shared_triangulation = bool(np.array_equal(source_faces, target_faces))
        source_indices = np.arange(len(source), dtype=np.int64)
        truth_indices = source_indices.copy()
        metadata = {
            "ground_truth_type": "compatible original TOSCA vertex numbering",
            "source_vertices": len(source),
            "target_vertices": len(target),
            "source_unique_labels": len(source),
            "target_unique_labels": len(target),
            "unambiguous_shared_labels": len(source),
            "source_evaluation_fraction": 1.0,
            # Original TOSCA poses retain registered vertex numbering even
            # when an intrinsic diagonal is different.  Correspondence ground
            # truth is the vertex identity; equal face arrays are recorded as
            # a separate property and are not required.
            "shared_triangulation": shared_triangulation,
        }
        return (
            source_faces,
            target_faces,
            source,
            target,
            source_indices,
            truth_indices,
            metadata,
        )

    source = np.loadtxt(root / f"{source_name}.xyz")
    target = np.loadtxt(root / f"{target_name}.xyz")
    if (
        source.ndim != 2
        or target.ndim != 2
        or source.shape[1] != 3
        or target.shape[1] != 3
    ):
        raise ValueError(f"{source_name} and {target_name} have invalid coordinates")
    source_faces = _faces(root / f"{source_name}.tri", len(source))
    target_faces = _faces(root / f"{target_name}.tri", len(target))
    source_labels = _ground_truth(root / f"{source_name}.gt", len(source))
    target_labels = _ground_truth(root / f"{target_name}.gt", len(target))
    source_indices, truth_indices, metadata = unique_ground_truth_pairs(
        source_labels, target_labels
    )
    metadata["shared_triangulation"] = bool(np.array_equal(source_faces, target_faces))
    metadata["ground_truth_type"] = "unambiguous shared canonical labels"
    return (
        source_faces,
        target_faces,
        source,
        target,
        source_indices,
        truth_indices,
        metadata,
    )


def summary(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p75": float(np.quantile(values, 0.75)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "pck_0.05": float(np.mean(values <= 0.05)),
        "pck_0.10": float(np.mean(values <= 0.10)),
    }


def edge_graph(vertices: np.ndarray, faces: np.ndarray) -> sparse.csr_matrix:
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    rows = np.concatenate((edges[:, 0], edges[:, 1]))
    cols = np.concatenate((edges[:, 1], edges[:, 0]))
    values = np.concatenate((lengths, lengths))
    graph = sparse.coo_matrix(
        (values, (rows, cols)), shape=(len(vertices), len(vertices))
    ).tocsr()
    return graph


def geodesic_sample(pair_count: int, requested: int) -> np.ndarray:
    """Return all small-mesh vertices or a deterministic large-mesh sample."""
    if requested < 0:
        raise ValueError("--geodesic-samples must be non-negative")
    if requested == 0 or pair_count <= 5_000 or requested >= pair_count:
        return np.arange(pair_count, dtype=np.int64)
    return np.unique(
        np.linspace(0, pair_count - 1, requested, dtype=np.int64)
    )


def add_edge_geodesic_metrics(
    methods: dict[str, dict],
    index_maps: dict[str, np.ndarray],
    vertices: np.ndarray,
    faces: np.ndarray,
    source_indices: np.ndarray,
    truth_indices: np.ndarray,
    area_scale: float,
    requested_samples: int,
    *,
    detail_arrays: dict[str, np.ndarray] | None = None,
) -> tuple[float, dict]:
    sample = geodesic_sample(len(source_indices), requested_samples)
    sampled_source = source_indices[sample]
    sampled_truth = truth_indices[sample]
    started = time.perf_counter()
    distances = dijkstra(
        edge_graph(vertices, faces), directed=False, indices=sampled_truth
    )
    elapsed = time.perf_counter() - started
    rows = np.arange(len(sample))
    if detail_arrays is not None:
        detail_arrays["g_query_position"] = sample
    for name, prediction in index_maps.items():
        sampled_prediction = prediction[sampled_source]
        values = distances[rows, sampled_prediction] / area_scale
        if not np.all(np.isfinite(values)):
            raise RuntimeError("target edge graph is disconnected")
        methods[name]["normalized_edge_geodesic"] = summary(values)
        if detail_arrays is not None:
            detail_arrays[f"g_{name}_target_raw_id"] = sampled_prediction
            detail_arrays[f"g_{name}_normalized_edge_geodesic"] = values
    policy = (
        "all unambiguous pairs"
        if len(sample) == len(source_indices)
        else "index-stratified pair sample"
    )
    metadata = {
        "policy": policy,
        "sample_count": len(sample),
        "population_count": len(source_indices),
        "sample_pair_index_sha256": hashlib.sha256(sample.tobytes()).hexdigest(),
    }
    return elapsed, metadata


def write_ply(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    with path.open("w") as stream:
        stream.write("ply\nformat ascii 1.0\n")
        stream.write(f"element vertex {len(vertices)}\n")
        stream.write("property float x\nproperty float y\nproperty float z\n")
        stream.write(f"element face {len(faces)}\n")
        stream.write("property list uchar int vertex_indices\nend_header\n")
        np.savetxt(stream, vertices, fmt="%.17g %.17g %.17g")
        np.savetxt(
            stream,
            np.column_stack((np.full(len(faces), 3), faces)),
            fmt="%d",
        )


def read_crane_vertices(path: Path, count: int) -> np.ndarray:
    raw = path.read_bytes()
    marker = b"end_header\n"
    offset = raw.index(marker) + len(marker)
    header = raw[:offset].decode("ascii")
    if "format binary_little_endian 1.0" in header:
        dtype = np.dtype(
            [
                ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                ("px", "<f8"), ("py", "<f8"), ("pz", "<f8"),
                ("red", "u1"), ("green", "u1"), ("blue", "u1"),
            ]
        )
        values = np.frombuffer(raw, dtype=dtype, count=count, offset=offset)
        return np.column_stack((values["x"], values["y"], values["z"]))
    if "format ascii 1.0" in header:
        return np.loadtxt(path, skiprows=header.count("\n"), max_rows=count)[:, :3]
    raise ValueError("unsupported Crane PLY encoding")


def run_command(command: list[str]) -> tuple[float, str]:
    started = time.perf_counter()
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    elapsed = time.perf_counter() - started
    return elapsed, completed.stdout + completed.stderr


def crane_pair(
    source: np.ndarray,
    target: np.ndarray,
    source_faces: np.ndarray,
    target_faces: np.ndarray,
    bin_dir: Path,
    resolution: int,
    scratch: Path,
) -> tuple[np.ndarray, dict]:
    sphere_map = bin_dir / "SphereMap"
    register = bin_dir / "Register"
    if not sphere_map.is_file() or not register.is_file():
        raise FileNotFoundError("--crane-bin must contain SphereMap and Register")
    source_input, target_input = scratch / "source.ply", scratch / "target.ply"
    source_sphere, target_sphere = scratch / "source-sphere.ply", scratch / "target-sphere.ply"
    output = scratch / "correspondence.ply"
    write_ply(source_input, source, source_faces)
    write_ply(target_input, target, target_faces)
    source_seconds, source_log = run_command(
        [str(sphere_map), "--in", str(source_input), "--out", str(source_sphere)]
    )
    target_seconds, target_log = run_command(
        [str(sphere_map), "--in", str(target_input), "--out", str(target_sphere)]
    )
    register_seconds, register_log = run_command(
        [
            str(register), "--in", str(source_sphere), str(target_sphere),
            "--out", str(output), "--res", str(resolution),
            "--correspondence", "--verbose",
        ]
    )
    return read_crane_vertices(output, len(source)), {
        "source_parameterization_seconds": source_seconds,
        "target_parameterization_seconds": target_seconds,
        "registration_seconds": register_seconds,
        "cold_pair_seconds": source_seconds + target_seconds + register_seconds,
        "stdout": source_log + target_log + register_log,
    }


def evaluate_points(
    points: np.ndarray,
    source_indices: np.ndarray,
    target_truth: np.ndarray,
    area_scale: float,
) -> dict[str, float]:
    return summary(
        np.linalg.norm(points[source_indices] - target_truth, axis=1) / area_scale
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="directory created by fetch_tosca_wolf.py")
    parser.add_argument("--crane-bin", type=Path)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--flash-anchor-trials", type=int, default=8)
    parser.add_argument("--flash-fallback-anchor-trials", type=int, default=8)
    parser.add_argument(
        "--centering-measure",
        choices=("vertex-lumped", "triangle-3", "triangle-7"),
        default="triangle-3",
    )
    parser.add_argument("--skip-geodesic", action="store_true")
    parser.add_argument(
        "--cap-boundaries",
        action="store_true",
        help="explicitly cap small manifold boundary loops before registration",
    )
    parser.add_argument("--max-boundary-length-fraction", type=float, default=0.25)
    parser.add_argument("--max-boundary-edges", type=int, default=512)
    parser.add_argument(
        "--geodesic-samples",
        type=int,
        default=512,
        help="large-mesh vertex sample; 0 forces all vertices (small meshes always use all)",
    )
    parser.add_argument(
        "--pair",
        action="append",
        type=parse_pair,
        metavar="SOURCE:TARGET",
        help="complete-shape pair to evaluate; repeat for more pairs",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.flash_anchor_trials < 1 or args.flash_fallback_anchor_trials < 1:
        parser.error("FLASH anchor-trial budgets must be positive")
    pairs = DEFAULT_PAIRS if args.pair is None else tuple(args.pair)

    records = []
    for source_name, target_name in pairs:
        (
            source_faces,
            target_faces,
            source,
            target,
            evaluation_source,
            evaluation_truth,
            ground_truth_metadata,
        ) = load_pair(args.data, source_name, target_name)
        completion_metadata = None
        if args.cap_boundaries:
            source_completion = cap_boundary_loops(
                source,
                source_faces,
                max_boundary_length_fraction=args.max_boundary_length_fraction,
                max_boundary_edges=args.max_boundary_edges,
            )
            target_completion = cap_boundary_loops(
                target,
                target_faces,
                max_boundary_length_fraction=args.max_boundary_length_fraction,
                max_boundary_edges=args.max_boundary_edges,
            )
            source, source_faces = source_completion.vertices, source_completion.faces
            target, target_faces = target_completion.vertices, target_completion.faces
            completion_metadata = {
                "policy": "one centroid fan per oriented boundary loop",
                "max_boundary_length_fraction": args.max_boundary_length_fraction,
                "max_boundary_edges": args.max_boundary_edges,
                "source": {
                    "boundary_edges": source_completion.boundary_edges,
                    "boundary_loops": source_completion.boundary_loops,
                    "added_vertices": source_completion.added_vertices,
                    "added_faces": source_completion.added_faces,
                    "boundary_length_fraction": source_completion.boundary_length_fraction,
                    "max_loop_length": source_completion.max_loop_length,
                },
                "target": {
                    "boundary_edges": target_completion.boundary_edges,
                    "boundary_loops": target_completion.boundary_loops,
                    "added_vertices": target_completion.added_vertices,
                    "added_faces": target_completion.added_faces,
                    "boundary_length_fraction": target_completion.boundary_length_fraction,
                    "max_loop_length": target_completion.max_loop_length,
                },
            }
        target_truth = target[evaluation_truth]
        area_scale = float(np.sqrt(triangle_areas(target, target_faces).sum()))
        started = time.perf_counter()
        result = register_nonrigid(
            source,
            source_faces,
            target,
            target_faces,
            flash_anchor_trials=args.flash_anchor_trials,
            flash_fallback_anchor_trials=args.flash_fallback_anchor_trials,
            centering_measure=args.centering_measure,
        )
        reya_seconds = time.perf_counter() - started
        methods: dict[str, dict] = {}
        methods["reya_density_vertex"] = {
            "normalized_euclidean": evaluate_points(
                target[result.src_to_dst],
                evaluation_source,
                target_truth,
                area_scale,
            ),
            "exact_vertex_fraction": float(
                np.mean(result.src_to_dst[evaluation_source] == evaluation_truth)
            ),
        }
        methods["reya_spherical_vertex"] = {
            "normalized_euclidean": evaluate_points(
                target[result.geometric_src_to_dst],
                evaluation_source,
                target_truth,
                area_scale,
            ),
            "exact_vertex_fraction": float(
                np.mean(
                    result.geometric_src_to_dst[evaluation_source]
                    == evaluation_truth
                )
            ),
        }
        methods["reya_smooth_transfer"] = {
            "normalized_euclidean": evaluate_points(
                result.surface_transfer.surface_points,
                evaluation_source,
                target_truth,
                area_scale,
            )
        }
        crane_points = None
        crane_timing = None
        if args.crane_bin is not None:
            with tempfile.TemporaryDirectory(prefix="reya-tosca-crane-") as directory:
                crane_points, crane_timing = crane_pair(
                    source,
                    target,
                    source_faces,
                    target_faces,
                    args.crane_bin,
                    args.resolution,
                    Path(directory),
                )
            methods["crane_mobius_registration"] = {
                "normalized_euclidean": evaluate_points(
                    crane_points,
                    evaluation_source,
                    target_truth,
                    area_scale,
                )
            }

        geodesic_seconds = None
        geodesic_evaluation = None
        if not args.skip_geodesic:
            index_maps = {
                "reya_density_vertex": result.src_to_dst,
                "reya_spherical_vertex": result.geometric_src_to_dst,
                "reya_smooth_transfer": cKDTree(target).query(
                    result.surface_transfer.surface_points
                )[1],
            }
            if crane_points is not None:
                index_maps["crane_mobius_registration"] = cKDTree(target).query(
                    crane_points
                )[1]
            geodesic_seconds, geodesic_evaluation = add_edge_geodesic_metrics(
                methods,
                index_maps,
                target,
                target_faces,
                evaluation_source,
                evaluation_truth,
                area_scale,
                args.geodesic_samples,
            )

        records.append(
            {
                "pair": f"{source_name}-{target_name}",
                "source_vertices": len(source),
                "target_vertices": len(target),
                "source_faces": len(source_faces),
                "target_faces": len(target_faces),
                "normalization": "sqrt(target surface area)",
                "ground_truth_evaluation": ground_truth_metadata,
                "boundary_completion": completion_metadata,
                "reya_cold_pair_seconds": reya_seconds,
                "crane_timing": crane_timing,
                "geodesic_matrix_seconds": geodesic_seconds,
                "geodesic_evaluation": geodesic_evaluation,
                "diagnostics": {
                    "source_min_spherical_face_area": result.source_parameterization.min_spherical_face_area,
                    "target_min_spherical_face_area": result.target_parameterization.min_spherical_face_area,
                    "source_centering_kappa": result.source_parameterization.centering.min_jacobian_eigenvalue,
                    "target_centering_kappa": result.target_parameterization.centering.min_jacobian_eigenvalue,
                    "source_inertia_gamma": result.alignment.source_eigengap,
                    "target_inertia_gamma": result.alignment.target_eigengap,
                    "candidate_margin_rho": result.alignment.candidate_margin,
                },
                "methods": methods,
            }
        )

    payload = {
        "benchmark": "TOSCA complete shapes with unambiguous shared canonical labels",
        "dataset_provenance": json.loads((args.data / "provenance.json").read_text()),
        "python": sys.version,
        "platform": platform.platform(),
        "crane_grid_resolution": args.resolution if args.crane_bin else None,
        "centering_measure": args.centering_measure,
        "parameterization_options": {
            "flash_anchor_trials": args.flash_anchor_trials,
            "flash_fallback_anchor_trials": args.flash_fallback_anchor_trials,
            "centering_measure": args.centering_measure,
        },
        "geodesic_note": (
            "Exact shortest paths on target mesh edges for the recorded deterministic "
            "vertex sample; continuous surface outputs are assigned to their nearest "
            "target vertex before scoring."
        ),
        "records": records,
    }
    output = json.dumps(payload, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
