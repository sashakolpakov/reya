#!/usr/bin/env python3
"""End-to-end TOSCA wolf benchmark against Möbius Registration.

TOSCA supplies compatible vertex numbering within each class, so vertex i is
the ground truth mate of vertex i.  Errors are normalized by sqrt(target area).
The graph-geodesic metric uses shortest paths on target mesh edges; continuous
surface outputs are assigned to their nearest target vertex and explicitly
labeled.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reya import register_nonrigid
from reya._validation import triangle_areas


def load_tosca(root: Path) -> tuple[np.ndarray, list[np.ndarray]]:
    face_sets = [
        np.loadtxt(root / f"wolf{index}.tri", dtype=np.int64) - 1
        for index in range(3)
    ]
    faces = face_sets[0]
    poses = [np.loadtxt(root / f"wolf{index}.xyz") for index in range(3)]
    ground_truth = [
        np.loadtxt(root / f"wolf{index}.gt", dtype=np.int64)
        for index in range(3)
    ]
    if faces.shape != (8684, 3) or any(pose.shape != (4344, 3) for pose in poses):
        raise ValueError("unexpected TOSCA wolf dimensions")
    if faces.min() != 0 or faces.max() != 4343:
        raise ValueError("TOSCA wolf face indices are not the expected 1-based topology")
    if any(not np.array_equal(candidate, faces) for candidate in face_sets[1:]):
        raise ValueError("TOSCA wolf poses do not share the expected triangulation")
    expected = np.arange(len(poses[0]))
    for index, mapping in enumerate(ground_truth):
        values = np.asarray(mapping).reshape(-1)
        if values.shape != expected.shape:
            raise ValueError(f"wolf{index}.gt has an unexpected size")
        if np.array_equal(values, expected + 1):
            values = values - 1
        if not np.array_equal(values, expected):
            raise ValueError(f"wolf{index}.gt is not the expected identity mapping")
    return faces, poses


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


def edge_geodesics(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    rows = np.concatenate((edges[:, 0], edges[:, 1]))
    cols = np.concatenate((edges[:, 1], edges[:, 0]))
    values = np.concatenate((lengths, lengths))
    graph = sparse.coo_matrix(
        (values, (rows, cols)), shape=(len(vertices), len(vertices))
    ).tocsr()
    return dijkstra(graph, directed=False)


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
    faces: np.ndarray,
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
    write_ply(source_input, source, faces)
    write_ply(target_input, target, faces)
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
    target: np.ndarray,
    area_scale: float,
) -> dict[str, float]:
    return summary(np.linalg.norm(points - target, axis=1) / area_scale)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="directory created by fetch_tosca_wolf.py")
    parser.add_argument("--crane-bin", type=Path)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--skip-geodesic", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    faces, poses = load_tosca(args.data)
    records = []
    for target_index in (1, 2):
        source, target = poses[0], poses[target_index]
        area_scale = float(np.sqrt(triangle_areas(target, faces).sum()))
        started = time.perf_counter()
        result = register_nonrigid(source, faces, target, faces)
        reya_seconds = time.perf_counter() - started
        methods: dict[str, dict] = {}
        methods["reya_density_vertex"] = {
            "normalized_euclidean": evaluate_points(
                target[result.src_to_dst], target, area_scale
            ),
            "exact_vertex_fraction": float(
                np.mean(result.src_to_dst == np.arange(len(source)))
            ),
        }
        methods["reya_spherical_vertex"] = {
            "normalized_euclidean": evaluate_points(
                target[result.geometric_src_to_dst], target, area_scale
            ),
            "exact_vertex_fraction": float(
                np.mean(result.geometric_src_to_dst == np.arange(len(source)))
            ),
        }
        methods["reya_smooth_transfer"] = {
            "normalized_euclidean": evaluate_points(
                result.surface_transfer.surface_points, target, area_scale
            )
        }
        crane_points = None
        crane_timing = None
        if args.crane_bin is not None:
            with tempfile.TemporaryDirectory(prefix="reya-tosca-crane-") as directory:
                crane_points, crane_timing = crane_pair(
                    source,
                    target,
                    faces,
                    args.crane_bin,
                    args.resolution,
                    Path(directory),
                )
            methods["crane_mobius_registration"] = {
                "normalized_euclidean": evaluate_points(
                    crane_points, target, area_scale
                )
            }

        geodesic_seconds = None
        if not args.skip_geodesic:
            geodesic_started = time.perf_counter()
            distances = edge_geodesics(target, faces) / area_scale
            geodesic_seconds = time.perf_counter() - geodesic_started
            truth = np.arange(len(target))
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
            for name, prediction in index_maps.items():
                methods[name]["normalized_edge_geodesic"] = summary(
                    distances[truth, prediction]
                )

        records.append(
            {
                "pair": f"wolf0-wolf{target_index}",
                "vertices": len(source),
                "faces": len(faces),
                "normalization": "sqrt(target surface area)",
                "reya_cold_pair_seconds": reya_seconds,
                "crane_timing": crane_timing,
                "geodesic_matrix_seconds": geodesic_seconds,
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
        "benchmark": "TOSCA full wolf, ground truth vertex i -> i",
        "dataset_provenance": json.loads((args.data / "provenance.json").read_text()),
        "python": sys.version,
        "platform": platform.platform(),
        "crane_grid_resolution": args.resolution if args.crane_bin else None,
        "geodesic_note": (
            "Shortest paths on target mesh edges; continuous surface outputs are "
            "assigned to their nearest target vertex before scoring."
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
