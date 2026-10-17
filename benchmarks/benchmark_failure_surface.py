#!/usr/bin/env python3
"""Map REYA's operating envelope on controlled genus-zero meshes.

This benchmark is deliberately diagnostic rather than adversarial.  Each
one-parameter family has a known construction, and every rejected run is
assigned to the first registered gate that rejected it.  A second sweep uses
known vertex identities to distinguish spherical-map certification from
correspondence accuracy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import time
from typing import Callable

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reya import cap_boundary_loops, mobius_transform, register_nonrigid
from reya import spherical_parameterize
from reya._validation import triangle_areas


def octasphere(level: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a deterministic, recursively subdivided octahedron."""
    vertices = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
            [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
        ],
        dtype=np.int64,
    )
    for _ in range(level):
        output_vertices = vertices.tolist()
        midpoint_cache: dict[tuple[int, int], int] = {}
        output_faces: list[list[int]] = []

        def midpoint(a: int, b: int) -> int:
            key = tuple(sorted((int(a), int(b))))
            if key not in midpoint_cache:
                point = vertices[a] + vertices[b]
                point /= np.linalg.norm(point)
                midpoint_cache[key] = len(output_vertices)
                output_vertices.append(point.tolist())
            return midpoint_cache[key]

        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            output_faces.extend(
                ([a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca])
            )
        vertices = np.asarray(output_vertices)
        faces = np.asarray(output_faces, dtype=np.int64)
    return vertices, faces


def asymmetric_surface(directions: np.ndarray) -> np.ndarray:
    radius = (
        1.0
        + 0.22 * directions[:, 0]
        + 0.13 * directions[:, 1] * directions[:, 2]
        + 0.09 * directions[:, 0] ** 2 * directions[:, 2]
    )
    return directions * radius[:, None] * np.array([1.4, 0.9, 1.1])


def compact_mesh(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    used = np.unique(faces)
    inverse = np.full(len(vertices), -1, dtype=np.int64)
    inverse[used] = np.arange(len(used))
    return vertices[used], inverse[faces]


def remove_polar_cap(
    vertices: np.ndarray, faces: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    directions = vertices / np.linalg.norm(vertices, axis=1)[:, None]
    face_height = directions[faces, 2].mean(axis=1)
    kept = faces[face_height <= threshold]
    return compact_mesh(vertices, kept)


def pinch_one_edge(
    vertices: np.ndarray, faces: np.ndarray, remaining_fraction: float
) -> np.ndarray:
    """Move one vertex toward its nearest neighbour without crossing it."""
    result = vertices.copy()
    incident = np.unique(faces[np.any(faces == 0, axis=1)])
    neighbours = incident[incident != 0]
    distances = np.linalg.norm(vertices[neighbours] - vertices[0], axis=1)
    neighbour = int(neighbours[np.argmin(distances)])
    moved = vertices[neighbour] + remaining_fraction * (
        vertices[0] - vertices[neighbour]
    )
    result[0] = moved / np.linalg.norm(moved)
    return result


def triangle_metrics(vertices: np.ndarray, faces: np.ndarray) -> dict[str, float | int]:
    tri = vertices[faces]
    e01 = tri[:, 1] - tri[:, 0]
    e12 = tri[:, 2] - tri[:, 1]
    e20 = tri[:, 0] - tri[:, 2]
    squared = np.column_stack(
        (
            np.einsum("ij,ij->i", e01, e01),
            np.einsum("ij,ij->i", e12, e12),
            np.einsum("ij,ij->i", e20, e20),
        )
    )
    areas = triangle_areas(vertices, faces)
    quality = 4.0 * np.sqrt(3.0) * areas / squared.sum(axis=1)
    ordered = np.sort(squared, axis=1)
    obtuse = ordered[:, 2] > ordered[:, 0] + ordered[:, 1]
    centered = vertices - vertices.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    vertex_area = np.zeros(len(vertices), dtype=float)
    np.add.at(vertex_area, faces.ravel(), np.repeat(areas / 3.0, 3))
    return {
        "vertices": len(vertices),
        "faces": len(faces),
        "surface_area": float(areas.sum()),
        "minimum_triangle_quality": float(quality.min()),
        "p01_triangle_quality": float(np.quantile(quality, 0.01)),
        "median_triangle_quality": float(np.median(quality)),
        "obtuse_face_fraction": float(np.mean(obtuse)),
        "point_cloud_axis_ratio": float(singular[0] / singular[-1]),
        "maximum_vertex_area_fraction": float(vertex_area.max() / vertex_area.sum()),
        "vertex_area_coefficient_of_variation": float(
            vertex_area.std() / vertex_area.mean()
        ),
    }


def topology_metrics(vertices: np.ndarray, faces: np.ndarray) -> dict[str, int]:
    directed = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges, counts = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
    return {
        "euler_characteristic": int(len(vertices) - len(edges) + len(faces)),
        "boundary_edges": int(np.count_nonzero(counts == 1)),
        "nonmanifold_edges": int(np.count_nonzero(counts > 2)),
    }


def conformal_distortion(
    source: np.ndarray, sphere: np.ndarray, faces: np.ndarray
) -> dict[str, float]:
    """Return chordal per-face quasiconformal condition numbers."""
    conditions = []
    for points, mapped in zip(source[faces], sphere[faces]):
        source_e1 = points[1] - points[0]
        source_e2 = points[2] - points[0]
        source_length = np.linalg.norm(source_e1)
        source_x = np.array(
            [
                [source_length, 0.0],
                [np.dot(source_e2, source_e1) / source_length,
                 np.linalg.norm(np.cross(source_e1, source_e2)) / source_length],
            ]
        )
        mapped_e1 = mapped[1] - mapped[0]
        mapped_e2 = mapped[2] - mapped[0]
        mapped_length = np.linalg.norm(mapped_e1)
        mapped_x = np.array(
            [
                [mapped_length, 0.0],
                [np.dot(mapped_e2, mapped_e1) / mapped_length,
                 np.linalg.norm(np.cross(mapped_e1, mapped_e2)) / mapped_length],
            ]
        )
        jacobian = np.linalg.solve(source_x, mapped_x)
        singular = np.linalg.svd(jacobian, compute_uv=False)
        conditions.append(float(singular[0] / singular[-1]))
    values = np.asarray(conditions)
    return {
        "median_face_conformal_condition": float(np.median(values)),
        "p95_face_conformal_condition": float(np.quantile(values, 0.95)),
        "maximum_face_conformal_condition": float(values.max()),
    }


def classify_failure(error: Exception) -> str:
    message = str(error).lower()
    if "closed edge-manifold" in message:
        tail = message.split("non-manifold edges=", 1)
        if len(tail) == 2 and tail[1].split(")", 1)[0].strip() != "0":
            return "topology_nonmanifold"
        return "topology_boundary"
    rules = (
        ("non-manifold", "topology_nonmanifold"),
        ("euler characteristic", "topology_genus"),
        ("boundary is too large", "completion_policy"),
        ("boundary has", "completion_policy"),
        ("degenerate cap", "completion_degeneracy"),
        ("collapsed or near-collapsed triangle", "input_degeneracy"),
        ("numerically degenerate triangle", "input_degeneracy"),
        ("zero enclosed volume", "input_zero_volume"),
        ("pole chart", "pole_chart_collapse"),
        ("beltrami chart", "pole_chart_collapse"),
        ("beltrami coefficient", "beltrami_singularity"),
        ("locally injective", "spherical_injectivity"),
        ("flipped/collapsed faces", "spherical_injectivity"),
        ("cover s^2", "spherical_coverage"),
        ("centering", "mobius_centering"),
        ("cmcf", "cmcf_convergence"),
        ("flash", "flash_all_anchors"),
    )
    for fragment, label in rules:
        if fragment in message:
            return label
    return "unclassified"


def make_cases(profile: str) -> list[dict]:
    resolution_levels = range(1, 5 if profile == "full" else 3)
    base_level = 3 if profile == "full" else 2
    base, faces = octasphere(base_level)
    cases: list[dict] = []

    def add(
        family: str,
        parameter_name: str,
        value: float | int | str,
        vertices: np.ndarray,
        case_faces: np.ndarray = faces,
        *,
        completion: bool = False,
    ) -> None:
        cases.append(
            {
                "case": f"{family}:{value}",
                "family": family,
                "parameter": parameter_name,
                "value": value,
                "vertices": vertices,
                "faces": case_faces,
                "completion": completion,
            }
        )

    for level in resolution_levels:
        directions, resolution_faces = octasphere(level)
        add(
            "resolution", "subdivision_level", level,
            asymmetric_surface(directions), resolution_faces,
        )

    for aspect in ([1, 2, 4, 8, 16] if profile == "full" else [1, 8]):
        add("elongation", "axis_ratio", aspect, base * np.array([1, 1, aspect]))

    for neck in ([1, 0.5, 0.25, 0.125, 0.0625] if profile == "full" else [1, 0.125]):
        radius = neck + (1.0 - neck) * base[:, 2] ** 2
        dumbbell = base.copy()
        dumbbell[:, :2] *= radius[:, None]
        dumbbell[:, 2] *= 2.0
        add("neck", "equatorial_radius", neck, dumbbell)

    concentration_values = [0, 0.5, 0.8, 0.95, 0.99] if profile == "full" else [0, 0.95]
    for concentration in concentration_values:
        sampled = mobius_transform(base, np.array([0.0, 0.0, concentration]))
        add("sampling", "mobius_parameter_norm", concentration, sampled)

    sliver_values = [1, 0.3, 0.1, 0.03, 0.01, 0.003] if profile == "full" else [1, 0.01]
    for remaining in sliver_values:
        add("sliver", "edge_remaining_fraction", remaining, pinch_one_edge(base, faces, remaining))

    hole_thresholds = [0.99, 0.9, 0.75, 0.5] if profile == "full" else [0.9]
    for threshold in hole_thresholds:
        hole_vertices, hole_faces = remove_polar_cap(base, faces, threshold)
        add(
            "hole", "face_center_height_threshold", threshold,
            hole_vertices, hole_faces, completion=True,
        )
    hole_vertices, hole_faces = remove_polar_cap(base, faces, 0.9)
    add("open_control", "completion", "disabled", hole_vertices, hole_faces)

    corrupted_faces = np.vstack((faces, faces[0]))
    add("nonmanifold_control", "duplicate_face", 1, base, corrupted_faces)
    return cases


def run_parameterization_case(
    case: dict,
    method: str,
    centering_measure: str,
    *,
    flow_iterations: int,
    flash_anchor_trials: int,
    flash_fallback_anchor_trials: int,
    max_boundary_length_fraction: float,
    max_boundary_edges: int,
) -> dict:
    vertices = case["vertices"]
    faces = case["faces"]
    record = {
        key: case[key]
        for key in ("case", "family", "parameter", "value", "completion")
    }
    record["method"] = method
    record["centering_measure"] = centering_measure
    record["input"] = {
        **triangle_metrics(vertices, faces),
        **topology_metrics(vertices, faces),
    }
    started = time.perf_counter()
    stage = "completion" if case["completion"] else "parameterization"
    try:
        if case["completion"]:
            completed = cap_boundary_loops(
                vertices,
                faces,
                max_boundary_length_fraction=max_boundary_length_fraction,
                max_boundary_edges=max_boundary_edges,
            )
            vertices, faces = completed.vertices, completed.faces
            record["completion_record"] = {
                "boundary_edges": completed.boundary_edges,
                "boundary_loops": completed.boundary_loops,
                "added_vertices": completed.added_vertices,
                "added_faces": completed.added_faces,
                "boundary_length_fraction": completed.boundary_length_fraction,
            }
            stage = "parameterization"
        result = spherical_parameterize(
            vertices,
            faces,
            method=method,
            flow_iterations=flow_iterations,
            flash_anchor_trials=flash_anchor_trials,
            flash_fallback_anchor_trials=flash_fallback_anchor_trials,
            centering_measure=centering_measure,
        )
        record.update(
            {
                "status": "certified",
                "failure_stage": None,
                "failure_class": None,
                "seconds": time.perf_counter() - started,
                "initializer": result.flash_initializer,
                "anchor_attempts": result.anchor_attempts,
                "fixed_fraction": result.flash_fixed_fraction,
                "flow_iterations": result.flow_iterations,
                "minimum_spherical_face_area": result.min_spherical_face_area,
                "sphere_area_error": abs(result.sphere_area - 4.0 * np.pi),
                "centering_residual": result.centering.residual,
                "centering_minimum_jacobian_eigenvalue": (
                    result.centering.min_jacobian_eigenvalue
                ),
                **conformal_distortion(vertices, result.sphere_vertices, faces),
            }
        )
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
        record.update(
            {
                "status": "rejected",
                "failure_stage": stage,
                "failure_class": classify_failure(error),
                "error": str(error),
                "seconds": time.perf_counter() - started,
            }
        )
    return record


def _rotation() -> np.ndarray:
    axis = np.array([0.2, 0.4, 0.8])
    axis /= np.linalg.norm(axis)
    angle = 0.73
    cross = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    return np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * cross @ cross


def _twist(vertices: np.ndarray, amount: float) -> np.ndarray:
    result = vertices.copy()
    scale = max(float(np.ptp(vertices[:, 2])), np.finfo(float).tiny)
    angles = amount * (vertices[:, 2] - vertices[:, 2].mean()) / scale
    cosine, sine = np.cos(angles), np.sin(angles)
    result[:, 0] = cosine * vertices[:, 0] - sine * vertices[:, 1]
    result[:, 1] = sine * vertices[:, 0] + cosine * vertices[:, 1]
    return result


def correspondence_cases(
    profile: str,
) -> list[tuple[str, float, Callable[[np.ndarray], np.ndarray]]]:
    cases: list[tuple[str, float, Callable[[np.ndarray], np.ndarray]]] = [
        ("rigid", 0.0, lambda vertices: vertices @ _rotation().T)
    ]
    twists = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5] if profile == "full" else [0.5, 1.5]
    for amount in twists:
        cases.append(
            ("twist", amount, lambda vertices, amount=amount: _twist(vertices, amount))
        )
    radial_amounts = [0.05, 0.1, 0.25, 0.5] if profile == "full" else [0.25]
    for amount in radial_amounts:
        cases.append(
            (
                "radial",
                amount,
                lambda vertices, amount=amount: vertices
                * (1.0 + amount * vertices[:, 1] * vertices[:, 2])[:, None],
            )
        )
    aspects = [1.1, 1.25, 1.5, 2.0] if profile == "full" else [2.0]
    for aspect in aspects:
        cases.append(
            (
                "anisotropic",
                aspect,
                lambda vertices, aspect=aspect: vertices
                * np.array([1.0, 1.0, aspect]),
            )
        )
    return cases


def run_correspondence_case(
    family: str,
    severity: float,
    deformation: Callable[[np.ndarray], np.ndarray],
    method: str,
    centering_measure: str,
    *,
    level: int,
    flow_iterations: int,
    flash_anchor_trials: int,
    flash_fallback_anchor_trials: int,
) -> dict:
    directions, faces = octasphere(level)
    source = asymmetric_surface(directions)
    target = deformation(source.copy())
    target_area_scale = float(np.sqrt(triangle_areas(target, faces).sum()))
    record = {
        "case": f"{family}:{severity}",
        "family": family,
        "severity": severity,
        "method": method,
        "centering_measure": centering_measure,
        "vertices": len(source),
        "faces": len(faces),
    }
    started = time.perf_counter()
    try:
        result = register_nonrigid(
            source,
            faces,
            target,
            faces,
            parameterization_method=method,
            flow_iterations=flow_iterations,
            flash_anchor_trials=flash_anchor_trials,
            flash_fallback_anchor_trials=flash_fallback_anchor_trials,
            centering_measure=centering_measure,
        )
        truth = np.arange(len(source))
        selected_error = np.linalg.norm(target[result.src_to_dst] - target, axis=1)
        geometric_error = np.linalg.norm(
            target[result.geometric_src_to_dst] - target, axis=1
        )
        smooth_error = np.linalg.norm(
            result.surface_transfer.surface_points - target, axis=1
        )
        record.update(
            {
                "status": "completed",
                "failure_class": None,
                "seconds": time.perf_counter() - started,
                "density_exact_vertex_fraction": float(
                    np.mean(result.src_to_dst == truth)
                ),
                "sphere_exact_vertex_fraction": float(
                    np.mean(result.geometric_src_to_dst == truth)
                ),
                "density_median_normalized_euclidean": float(
                    np.median(selected_error) / target_area_scale
                ),
                "sphere_median_normalized_euclidean": float(
                    np.median(geometric_error) / target_area_scale
                ),
                "smooth_median_normalized_euclidean": float(
                    np.median(smooth_error) / target_area_scale
                ),
                "density_pck_0.05": float(
                    np.mean(selected_error / target_area_scale <= 0.05)
                ),
                "candidate_margin": result.alignment.candidate_margin,
                "source_inertia_eigengap": result.alignment.source_eigengap,
                "target_inertia_eigengap": result.alignment.target_eigengap,
            }
        )
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
        record.update(
            {
                "status": "rejected",
                "failure_class": classify_failure(error),
                "error": str(error),
                "seconds": time.perf_counter() - started,
            }
        )
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("smoke", "full"), default="full")
    parser.add_argument("--methods", nargs="+", choices=("flash", "cmcf"), default=["flash", "cmcf"])
    parser.add_argument(
        "--centering-measures",
        nargs="+",
        choices=("vertex-lumped", "triangle-3", "triangle-7"),
        default=["vertex-lumped"],
    )
    parser.add_argument("--flow-iterations", type=int, default=80)
    parser.add_argument("--flash-anchor-trials", type=int, default=8)
    parser.add_argument("--flash-fallback-anchor-trials", type=int, default=8)
    parser.add_argument("--max-boundary-length-fraction", type=float, default=0.25)
    parser.add_argument("--max-boundary-edges", type=int, default=512)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    parameterization_records = []
    for case in make_cases(args.profile):
        for method in args.methods:
            for centering_measure in args.centering_measures:
                parameterization_records.append(
                    run_parameterization_case(
                        case,
                        method,
                        centering_measure,
                        flow_iterations=args.flow_iterations,
                        flash_anchor_trials=args.flash_anchor_trials,
                        flash_fallback_anchor_trials=(
                            args.flash_fallback_anchor_trials
                        ),
                        max_boundary_length_fraction=args.max_boundary_length_fraction,
                        max_boundary_edges=args.max_boundary_edges,
                    )
                )

    correspondence_level = 3 if args.profile == "full" else 2
    correspondence_records = []
    for family, severity, deformation in correspondence_cases(args.profile):
        for method in args.methods:
            for centering_measure in args.centering_measures:
                correspondence_records.append(
                    run_correspondence_case(
                        family,
                        severity,
                        deformation,
                        method,
                        centering_measure,
                        level=correspondence_level,
                        flow_iterations=args.flow_iterations,
                        flash_anchor_trials=args.flash_anchor_trials,
                        flash_fallback_anchor_trials=(
                            args.flash_fallback_anchor_trials
                        ),
                    )
                )

    payload = {
        "benchmark": "controlled parameterization and correspondence failure surface",
        "profile": args.profile,
        "definitions": {
            "triangle_quality": "4 sqrt(3) times triangle area divided by the sum of squared edge lengths; 1 is equilateral and 0 is collapsed",
            "point_cloud_axis_ratio": "largest divided by smallest singular value of centered vertex coordinates",
            "normalized_euclidean": "3D target-point distance divided by sqrt(target surface area)",
            "exact_vertex_fraction": "fraction of source vertices assigned their known same-index target vertex",
            "pck_0.05": "fraction with normalized Euclidean error at most 0.05",
            "certified": "all topology, nondegeneracy, face-orientation, 4pi coverage, and Möbius-centering gates passed",
            "failure_stage": "first pipeline stage that raised: completion or parameterization",
            "failure_class": "stable category derived from the exact exception retained in the same record",
            "candidate_margin": "second-smallest minus smallest four-candidate moment score; it measures decision stability within, not validity of, the rotation model",
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "settings": {
            "methods": args.methods,
            "centering_measures": args.centering_measures,
            "flow_iterations": args.flow_iterations,
            "flash_anchor_trials": args.flash_anchor_trials,
            "flash_fallback_anchor_trials": args.flash_fallback_anchor_trials,
            "completion_max_boundary_length_fraction": args.max_boundary_length_fraction,
            "completion_max_boundary_edges": args.max_boundary_edges,
        },
        "parameterization_records": parameterization_records,
        "correspondence_records": correspondence_records,
    }
    output = json.dumps(payload, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
