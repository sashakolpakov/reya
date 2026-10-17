#!/usr/bin/env python3
"""Prepare any available pairs from the pinned official BeCoS F2F test split.

Unlike the small TOSCA-only reproducer, this adapter follows the official
correspondence graph and therefore supports every dataset combination in the
142-pair test split.  It never changes the split: missing licensed inputs are
reported by their official pair IDs and paths, and ``--skip-missing`` merely
allows the available subset to be materialized.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
import multiprocessing
import platform
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import traceback
import types
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.audit_becos_protocol import ARTIFACTS, OFFICIAL_COMMIT, _commit
from benchmarks.prepare_becos_tosca_f2f_slice import (
    EXPECTED_REMESH_VERSIONS,
    _array_sha256,
    _sha256,
    _verify_fast_simplification_source,
    _versions,
    _write_off,
)


OFFICIAL_CORRESPONDENCE_ASSETS = (
    "config/adjacency_matrix.csv",
    "config/templates_all.csv",
    "corres_comp/corres.py",
    "preprocessing/corres_graph.py",
)


def _read_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    mesh = trimesh.load(path, process=False, maintain_order=True)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"expected one triangle mesh in {path}")
    vertices = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"invalid vertices in {path}: {vertices.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"non-triangular faces in {path}: {faces.shape}")
    return vertices, faces


def _remesh_worker(
    official_root: Path,
    fast_simplification_source: Path,
    mesh_path: Path,
    mesh_name: str,
    face_count: int,
    result_path: Path,
    error_path: Path,
) -> None:
    try:
        sys.path.insert(0, str(fast_simplification_source))
        sys.path.insert(0, str(official_root))
        from preprocessing.remesh import remesh

        vertices, faces = _read_mesh(mesh_path)
        remesh_to_original, original_to_remesh, remeshed_vertices, remeshed_faces = (
            remesh(mesh_name, vertices, faces, face_count)
        )
        np.savez(
            result_path,
            remesh_to_original=remesh_to_original,
            original_to_remesh=original_to_remesh,
            vertices=remeshed_vertices,
            faces=remeshed_faces,
        )
    except Exception:
        error_path.write_text(traceback.format_exc())
        raise


def _remesh_isolated(
    official_root: Path,
    fast_simplification_source: Path,
    mesh_path: Path,
    mesh_name: str,
    face_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run one official remesh in a fresh process to reset native state."""
    with tempfile.TemporaryDirectory(prefix="becos-remesh-") as temporary:
        temporary_root = Path(temporary)
        result_path = temporary_root / "result.npz"
        error_path = temporary_root / "error.txt"
        process = multiprocessing.get_context("spawn").Process(
            target=_remesh_worker,
            args=(
                official_root,
                fast_simplification_source,
                mesh_path,
                mesh_name,
                face_count,
                result_path,
                error_path,
            ),
        )
        process.start()
        process.join()
        if process.exitcode != 0 or not result_path.is_file():
            detail = error_path.read_text() if error_path.is_file() else "no traceback"
            raise RuntimeError(f"isolated BeCoS remesh failed:\n{detail}")
        with np.load(result_path, allow_pickle=False) as result:
            return tuple(
                np.asarray(result[name]).copy()
                for name in (
                    "remesh_to_original",
                    "original_to_remesh",
                    "vertices",
                    "faces",
                )
            )


def _shape_path(data_root: Path, specification: dict[str, Any]) -> Path:
    relative = Path(specification["file_path"])
    if relative.parts and relative.parts[0] == "data":
        relative = Path(*relative.parts[1:])
    return data_root / relative


def _verified_test_pairs(official_root: Path) -> list[tuple[dict, dict]]:
    pairing_path = official_root / "config/pairings_original_full_full.pkl"
    expected = ARTIFACTS["config/pairings_original_full_full.pkl"]
    if (
        not pairing_path.is_file()
        or pairing_path.stat().st_size != expected["bytes"]
        or _sha256(pairing_path) != expected["sha256"]
    ):
        raise ValueError("official full-to-full pairing pickle failed byte verification")
    with pairing_path.open("rb") as stream:
        _, test, _ = pickle.load(stream)
    if len(test) != 142:
        raise ValueError(f"official F2F test split has {len(test)} pairs, expected 142")
    return test


def _verify_correspondence_assets(official_root: Path) -> dict[str, str]:
    missing = [
        relative
        for relative in OFFICIAL_CORRESPONDENCE_ASSETS
        if not (official_root / relative).is_file()
    ]
    default_faces = official_root / "corres_comp/default_faces"
    templates = official_root / "precomputed_corr_templates"
    if not default_faces.is_dir():
        missing.append("corres_comp/default_faces")
    if not templates.is_dir():
        missing.append("precomputed_corr_templates")
    if missing:
        raise FileNotFoundError(
            "official sparse checkout lacks correspondence assets: "
            + ", ".join(missing)
        )
    tracked = [
        *OFFICIAL_CORRESPONDENCE_ASSETS,
        "corres_comp/default_faces",
        "precomputed_corr_templates",
    ]
    clean = subprocess.run(
        ["git", "-C", str(official_root), "diff", "--quiet", "HEAD", "--", *tracked],
        check=False,
    )
    if clean.returncode != 0:
        raise ValueError("official BeCoS correspondence assets differ from the pinned commit")
    return {
        relative: _sha256(official_root / relative)
        for relative in OFFICIAL_CORRESPONDENCE_ASSETS
    }


def _install_import_stubs() -> None:
    """Avoid importing BeCoS visualization dependencies for correspondence I/O."""
    if "matplotlib.pyplot" not in sys.modules:
        matplotlib = types.ModuleType("matplotlib")
        matplotlib.__path__ = []  # type: ignore[attr-defined]
        pyplot = types.ModuleType("matplotlib.pyplot")
        matplotlib.pyplot = pyplot  # type: ignore[attr-defined]
        sys.modules["matplotlib"] = matplotlib
        sys.modules["matplotlib.pyplot"] = pyplot

    shape_util = types.ModuleType("utils.shape_util")
    shape_util.read_file = lambda filename, verbose=False: _read_mesh(Path(filename))
    sys.modules["utils.shape_util"] = shape_util


def _official_correspondence_runtime(
    official_root: Path,
    same_triangulation_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    sys.path.insert(0, str(official_root))
    _install_import_stubs()
    graph_module = importlib.import_module("preprocessing.corres_graph")
    correspondence_module = importlib.import_module("corres_comp.corres")
    counts = {} if same_triangulation_counts is None else same_triangulation_counts
    original_reader = getattr(
        correspondence_module,
        "_reya_original_read_corres_same_dataset",
        correspondence_module.read_corres_same_dataset,
    )
    correspondence_module._reya_original_read_corres_same_dataset = original_reader

    def read_same_triangulation(
        general_config: dict[str, Any],
        source: dict[str, Any],
        target: dict[str, Any],
        data_dir: str,
    ) -> np.ndarray:
        count = counts.get(source["org_dataset"])
        if count is not None:
            # The official consumer represents a declared same-triangulation
            # edge by i -> i. It normally opens the source mesh only to infer
            # this length. Deriving the count from a present endpoint avoids a
            # hidden dependency on an unused intermediate-template geometry.
            return np.arange(count, dtype=np.int64)
        return original_reader(general_config, source, target, data_dir)

    correspondence_module.read_corres_same_dataset = read_same_triangulation
    return {
        "graph": graph_module.build_adjacency_graph(plot_graph=False),
        "get_shortest_path": graph_module.get_shortest_path,
        "get_corr_for_path": correspondence_module.get_corr_for_path,
        "combine_corres_paths": correspondence_module.combine_corres_paths,
    }


def _same_triangulation_count_adapters(
    pairs: list[tuple[dict, dict]], data_root: Path, available: list[int]
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """Resolve geometry-free identity edges from supplied endpoint meshes.

    SMAL's official configuration declares one common triangulation, but its
    correspondence graph routes every category through a horse template. That
    intermediate mesh is opened only to determine the identity-array length;
    neither its vertices nor faces enter correspondence composition. Verify a
    single common count across the available SMAL endpoints and record every
    asset from which it was established.
    """
    observations: dict[str, dict[str, Any]] = {}
    counts: set[int] = set()
    for pair_id in available:
        for shape in pairs[pair_id]:
            if shape["org_dataset"] != "smal":
                continue
            path = _shape_path(data_root, shape)
            key = str(path.resolve())
            if key in observations:
                continue
            vertices, faces = _read_mesh(path)
            counts.add(len(vertices))
            observations[key] = {
                "path": key,
                "sha256": _sha256(path),
                "vertices": len(vertices),
                "faces": len(faces),
            }
    if not observations:
        return {}, []
    if len(counts) != 1:
        raise ValueError(
            "official same-triangulation SMAL endpoints have inconsistent "
            f"vertex counts: {sorted(counts)}"
        )
    count = counts.pop()
    if count < 4:
        raise ValueError("official SMAL endpoint has fewer than four vertices")
    return {"smal": count}, [
        {
            "dataset": "smal",
            "vertex_count": count,
            "semantics": (
                "official same_triangulation identity i -> i; intermediate "
                "template geometry is not consumed"
            ),
            "endpoint_assets": list(observations.values()),
        }
    ]


def _remeshed_p2p(
    official_root: Path,
    data_root: Path,
    runtime: dict[str, Any],
    source: dict[str, Any],
    target: dict[str, Any],
    source_remesh_to_original: np.ndarray,
    target_original_to_remesh: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    config = {
        "use_corres_precomputation": False,
        "save_corres_precomputation": False,
        "use_shape_precomputation": False,
        "save_shape_precomputation": False,
    }
    path = runtime["get_shortest_path"](
        str(official_root / "config"),
        runtime["graph"],
        source,
        target,
        "templates_all.csv",
    )
    correspondence_path = runtime["get_corr_for_path"](config, path, str(data_root))
    # Match the official generator's adjust_path_remeshing() order exactly.
    # This is materially different from composing an original-space p2p after
    # the fact: some same-triangulation metadata (notably KIDS) describes a
    # lower-resolution template while the distributed endpoint is high-res.
    remeshed_source = source.copy()
    remeshed_source["name"] = source["name"] + "_remeshed"
    remeshed_target = target.copy()
    remeshed_target["name"] = target["name"] + "_remeshed"
    combined_path = [remeshed_source, *path, remeshed_target]
    combined_correspondence_path = [
        {
            "corres": np.asarray(source_remesh_to_original, dtype=np.int64),
            "same_tr": False,
            "barycentric": False,
        },
        *correspondence_path,
        {
            "corres": np.asarray(target_original_to_remesh, dtype=np.int64),
            "same_tr": False,
            "barycentric": False,
        },
    ]
    correspondence = np.asarray(
        runtime["combine_corres_paths"](
            config,
            combined_correspondence_path,
            combined_path,
            str(data_root),
        )
    )
    if correspondence.ndim != 1:
        raise ValueError(
            f"official correspondence remained {correspondence.ndim}D for "
            f"{source['name']} -> {target['name']}"
        )
    if not np.all(np.isfinite(correspondence)) or not np.all(
        correspondence == np.floor(correspondence)
    ):
        raise ValueError("official correspondence contains non-integral values")
    if len(correspondence) != len(source_remesh_to_original):
        raise ValueError(
            f"official remeshed correspondence has {len(correspondence)} queries, "
            f"expected {len(source_remesh_to_original)}"
        )
    return correspondence.astype(np.int64), path


def _path_receipt(path: list[dict[str, Any]]) -> list[str]:
    return [f"{shape['org_dataset']}:{shape['name']}" for shape in path]


def _pair_label(pair: tuple[dict, dict]) -> str:
    return (
        f"{pair[0]['org_dataset']}:{pair[0]['name']} -> "
        f"{pair[1]['org_dataset']}:{pair[1]['name']}"
    )


def _availability(
    pairs: list[tuple[dict, dict]], data_root: Path, selected: list[int]
) -> tuple[list[int], list[dict[str, Any]]]:
    available: list[int] = []
    missing: list[dict[str, Any]] = []
    for pair_id in selected:
        pair = pairs[pair_id]
        absent = [
            str(_shape_path(data_root, shape))
            for shape in pair
            if not _shape_path(data_root, shape).is_file()
        ]
        if absent:
            missing.append(
                {"pair_id": pair_id, "pair": _pair_label(pair), "missing": absent}
            )
        else:
            available.append(pair_id)
    return available, missing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("official_code_root", type=Path)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--fast-simplification-source", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--pair", action="append", type=int, dest="pair_ids")
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="prepare available official IDs and record, but do not relabel, missing pairs",
    )
    arguments = parser.parse_args()

    official_root = arguments.official_code_root.resolve()
    data_root = arguments.data_root.resolve()
    output_root = arguments.output_root.resolve()
    if _commit(official_root) != OFFICIAL_COMMIT:
        parser.error(f"official repository must be pinned to {OFFICIAL_COMMIT}")
    try:
        pairs = _verified_test_pairs(official_root)
        correspondence_assets = _verify_correspondence_assets(official_root)
    except (FileNotFoundError, OSError, ValueError) as error:
        parser.error(str(error))

    selected = (
        list(range(len(pairs)))
        if arguments.pair_ids is None
        else arguments.pair_ids
    )
    if len(selected) != len(set(selected)):
        parser.error("--pair cannot repeat a pair ID")
    invalid = [pair_id for pair_id in selected if pair_id < 0 or pair_id >= len(pairs)]
    if invalid:
        parser.error("unknown official F2F pair IDs: " + ", ".join(map(str, invalid)))
    available, missing = _availability(pairs, data_root, selected)
    if missing and not arguments.skip_missing:
        examples = "; ".join(
            f"{record['pair_id']}: {', '.join(record['missing'])}"
            for record in missing[:5]
        )
        parser.error(
            f"{len(missing)} of {len(selected)} selected official pairs lack inputs; "
            f"use --skip-missing to materialize the rest. First missing: {examples}"
        )
    if not available:
        parser.error("none of the selected official pairs have both endpoint meshes")

    versions = _versions()
    if versions != EXPECTED_REMESH_VERSIONS:
        parser.error(
            f"remeshing versions are {versions}, expected {EXPECTED_REMESH_VERSIONS}"
        )
    fast_simplification_source = arguments.fast_simplification_source.resolve()
    try:
        deterministic_remesher = _verify_fast_simplification_source(
            fast_simplification_source
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    try:
        same_triangulation_counts, count_adapters = (
            _same_triangulation_count_adapters(pairs, data_root, available)
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    runtime = _official_correspondence_runtime(
        official_root, same_triangulation_counts
    )
    receipts = []
    reproducibility_witness = None
    for pair_id in available:
        source, target = pairs[pair_id]
        source_path = _shape_path(data_root, source)
        target_path = _shape_path(data_root, target)
        print(f"Preparing official F2F pair {pair_id:03d}: {_pair_label(pairs[pair_id])}")

        source_mesh = _remesh_isolated(
            official_root,
            fast_simplification_source,
            source_path,
            source["name"],
            source["desired_n_face_remeshed"],
        )
        if reproducibility_witness is None:
            repeated = _remesh_isolated(
                official_root,
                fast_simplification_source,
                source_path,
                source["name"],
                source["desired_n_face_remeshed"],
            )
            if any(
                not np.array_equal(left, right)
                for left, right in zip(source_mesh, repeated)
            ):
                parser.error("patched remesher failed fresh-process reproducibility")
            reproducibility_witness = {
                "mesh": source["name"],
                "desired_faces": source["desired_n_face_remeshed"],
                "fresh_process_runs": 2,
                "array_sha256": [_array_sha256(value) for value in source_mesh],
            }
        target_mesh = _remesh_isolated(
            official_root,
            fast_simplification_source,
            target_path,
            target["name"],
            target["desired_n_face_remeshed"],
        )
        source_remesh_to_original, _, source_vertices, source_faces = source_mesh
        (
            target_remesh_to_original,
            target_original_to_remesh,
            target_vertices,
            target_faces,
        ) = target_mesh

        ground_truth_01, path_01 = _remeshed_p2p(
            official_root,
            data_root,
            runtime,
            source,
            target,
            source_remesh_to_original,
            target_original_to_remesh,
        )
        ground_truth_10, path_10 = _remeshed_p2p(
            official_root,
            data_root,
            runtime,
            target,
            source,
            target_remesh_to_original,
            source_mesh[1],
        )

        pair_root = output_root / "test" / str(pair_id)
        if pair_root.exists() and any(pair_root.iterdir()):
            parser.error(f"refusing to overwrite non-empty pair directory: {pair_root}")
        pair_root.mkdir(parents=True, exist_ok=True)
        source_name = source["name"].replace("/", "_")
        target_name = target["name"].replace("/", "_")
        source_output = pair_root / f"0_{source_name}.off"
        target_output = pair_root / f"1_{target_name}.off"
        truth_01_output = pair_root / "corres_01.npy"
        truth_10_output = pair_root / "corres_10.npy"
        _write_off(source_output, source_vertices, source_faces)
        _write_off(target_output, target_vertices, target_faces)
        np.save(truth_01_output, ground_truth_01)
        np.save(truth_10_output, ground_truth_10)

        outputs = (source_output, target_output, truth_01_output, truth_10_output)
        receipts.append(
            {
                "split": "test",
                "pair_id": pair_id,
                "pair": _pair_label(pairs[pair_id]),
                "source_input": {
                    "path": str(source_path),
                    "sha256": _sha256(source_path),
                },
                "target_input": {
                    "path": str(target_path),
                    "sha256": _sha256(target_path),
                },
                "source": {
                    "vertices": len(source_vertices),
                    "faces": len(source_faces),
                    "desired_faces": source["desired_n_face_remeshed"],
                },
                "target": {
                    "vertices": len(target_vertices),
                    "faces": len(target_faces),
                    "desired_faces": target["desired_n_face_remeshed"],
                },
                "correspondence_path_01": _path_receipt(path_01),
                "correspondence_path_10": _path_receipt(path_10),
                "ground_truth_01": {
                    "queries": len(ground_truth_01),
                    "matched": int(np.count_nonzero(ground_truth_01 >= 0)),
                    "unique_targets": int(
                        len(np.unique(ground_truth_01[ground_truth_01 >= 0]))
                    ),
                },
                "outputs": {
                    path.name: {"bytes": path.stat().st_size, "sha256": _sha256(path)}
                    for path in outputs
                },
            }
        )

    receipt = {
        "preparation": "pinned official BeCoS full-to-full available-pair adapter",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "official_commit": OFFICIAL_COMMIT,
        "official_pairing_sha256": ARTIFACTS[
            "config/pairings_original_full_full.pkl"
        ]["sha256"],
        "official_correspondence_assets_sha256": correspondence_assets,
        "data_root": str(data_root),
        "requested_pair_count": len(selected),
        "requested_pair_ids": selected,
        "prepared_pair_count": len(available),
        "prepared_pair_ids": available,
        "missing_pair_count": len(missing),
        "missing_pairs": missing,
        "versions": versions,
        "deterministic_remesher": {
            **deterministic_remesher,
            "reproducibility_witness": reproducibility_witness,
        },
        "same_triangulation_count_adapters": count_adapters,
        "extrinsic_policy": (
            "omit dataset scaling, rigid alignment, and random rotations; REYA and "
            "target-area-normalized geodesic error are invariant to these transforms"
        ),
        "pairs": receipts,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    receipt_path = (
        arguments.receipt
        if arguments.receipt is not None
        else output_root / "becos-f2f-preparation-receipt.json"
    )
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
