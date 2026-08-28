#!/usr/bin/env python3
"""Audit topology, explicit completion, and certified maps on original TOSCA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.benchmark_tosca_wolf import load_pair, parse_pair
from benchmarks.fetch_tosca_off import DEFAULT_PAIRS
from reya import cap_boundary_loops, spherical_parameterize
from reya._validation import validate_closed_genus_zero


def topology(vertices: np.ndarray, faces: np.ndarray) -> dict:
    directed = np.vstack(
        (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])
    )
    edges, counts = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
    record = {
        "vertices": len(vertices),
        "faces": len(faces),
        "edges": len(edges),
        "euler_characteristic": int(len(vertices) - len(edges) + len(faces)),
        "boundary_edges": int(np.count_nonzero(counts == 1)),
        "nonmanifold_edges": int(np.count_nonzero(counts > 2)),
    }
    try:
        validate_closed_genus_zero(vertices, faces)
        record["closed_genus_zero"] = True
        record["topology_error"] = None
    except ValueError as error:
        record["closed_genus_zero"] = False
        record["topology_error"] = str(error)
    return record


def audit_pose(
    name: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    flash_anchor_trials: int,
    flash_fallback_anchor_trials: int,
    max_boundary_length_fraction: float,
    max_boundary_edges: int,
) -> dict:
    record = {"pose": name, "original": topology(vertices, faces)}
    try:
        completion = cap_boundary_loops(
            vertices,
            faces,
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
            "max_loop_length": completion.max_loop_length,
        }
    except ValueError as error:
        record["completion"] = {"accepted": False, "error": str(error)}
        record["parameterization"] = {
            "certified": False,
            "error": "completion rejected before spherical parameterization",
        }
        return record

    started = time.perf_counter()
    try:
        result = spherical_parameterize(
            completion.vertices,
            completion.faces,
            flash_anchor_trials=flash_anchor_trials,
            flash_fallback_anchor_trials=flash_fallback_anchor_trials,
        )
        record["parameterization"] = {
            "certified": True,
            "seconds": time.perf_counter() - started,
            "anchor_attempts": result.anchor_attempts,
            "flash_fixed_fraction": result.flash_fixed_fraction,
            "minimum_spherical_face_area": result.min_spherical_face_area,
            "sphere_area": result.sphere_area,
            "centering_residual": result.centering.residual,
        }
    except (RuntimeError, ValueError) as error:
        record["parameterization"] = {
            "certified": False,
            "seconds": time.perf_counter() - started,
            "error": str(error),
        }
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="directory created by fetch_tosca_off.py")
    parser.add_argument(
        "--pair", action="append", type=parse_pair, metavar="SOURCE:TARGET"
    )
    parser.add_argument("--max-boundary-length-fraction", type=float, default=0.25)
    parser.add_argument("--max-boundary-edges", type=int, default=512)
    parser.add_argument("--flash-anchor-trials", type=int, default=8)
    parser.add_argument("--flash-fallback-anchor-trials", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.flash_anchor_trials < 1 or args.flash_fallback_anchor_trials < 1:
        parser.error("FLASH anchor-trial budgets must be positive")
    pairs = DEFAULT_PAIRS if args.pair is None else tuple(args.pair)

    records = []
    for source_name, target_name in pairs:
        source_faces, target_faces, source, target, *_ = load_pair(
            args.data, source_name, target_name
        )
        records.append(
            {
                "family": "".join(character for character in source_name if character.isalpha()),
                "pair": f"{source_name}-{target_name}",
                "source": audit_pose(
                    source_name,
                    source,
                    source_faces,
                    flash_anchor_trials=args.flash_anchor_trials,
                    flash_fallback_anchor_trials=args.flash_fallback_anchor_trials,
                    max_boundary_length_fraction=args.max_boundary_length_fraction,
                    max_boundary_edges=args.max_boundary_edges,
                ),
                "target": audit_pose(
                    target_name,
                    target,
                    target_faces,
                    flash_anchor_trials=args.flash_anchor_trials,
                    flash_fallback_anchor_trials=args.flash_fallback_anchor_trials,
                    max_boundary_length_fraction=args.max_boundary_length_fraction,
                    max_boundary_edges=args.max_boundary_edges,
                ),
            }
        )

    payload = {
        "audit": "Original TOSCA topology and certified spherical-map scope",
        "completion_policy": {
            "type": "one centroid fan per oriented boundary loop",
            "max_boundary_length_fraction": args.max_boundary_length_fraction,
            "max_boundary_edges": args.max_boundary_edges,
        },
        "parameterization_options": {
            "flash_anchor_trials": args.flash_anchor_trials,
            "flash_fallback_anchor_trials": args.flash_fallback_anchor_trials,
        },
        "dataset_provenance": json.loads((args.data / "provenance.json").read_text()),
        "records": records,
    }
    output = json.dumps(payload, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
