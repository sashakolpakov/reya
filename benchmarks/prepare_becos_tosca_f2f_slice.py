#!/usr/bin/env python3
"""Prepare the official BeCoS TOSCA-to-TOSCA full-to-full test slice.

The official pairing pickle and official remeshing implementation determine
the pair IDs, face counts, and vertex maps.  Extrinsic pose normalization is
omitted because REYA and the normalized geodesic metric are invariant to it.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import multiprocessing
from pathlib import Path
import pickle
import platform
import sys
import tempfile
import traceback

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.audit_becos_protocol import (
    ARTIFACTS,
    OFFICIAL_COMMIT,
    _commit,
)


EXPECTED_REMESH_VERSIONS = {
    "numpy": "1.24.4",
    "libigl": "2.5.1",
    "fast-simplification": "0.1.7",
    "trimesh": "4.4.0",
}
FAST_SIMPLIFICATION_SOURCE_SHA256 = {
    "setup.py": "e2dbf80a103229fdee9a38649156b25825a9b0a308dabd2d483c220faac0ed81",
    "fast_simplification/Simplify.h": (
        "88ab59b377a4e2e0acd5e9937a75d2bc6f7459a2a5294efb3e5aca97e95caaf7"
    ),
    "fast_simplification/_simplify.pyx": (
        "83c6bc7c78df5d98318a9c4342d6386a029cc5881e3cc415a9d5d55e8131a901"
    ),
    "fast_simplification/wrapper.h": (
        "4831c61e9f919a0d1715d11276dad1b522b00dc1743153d975be0eccfada2a3e"
    ),
    "fast_simplification/simplify.py": (
        "7be9e7d802a504c215d82c47c05f355bd28b4d52f18b4c4542b93a902e78cec4"
    ),
    "fast_simplification/_version.py": (
        "3d30ed95f65b045dbc194021e053d286ba35851cf1c79d093c9d299383c52f79"
    ),
    "fast_simplification/Replay.h": (
        "48b8c33470da8deaa0a0b38917d0502e9392693aad9616bbf6ad28c17bacba1c"
    ),
    "fast_simplification/wrapper_replay.h": (
        "9a7026e1bb9177f2ec44e5e6e89ef95c56cd37192f2b9f03ecb6b884e8eb9e66"
    ),
    "fast_simplification/_replay.pyx": (
        "60220472e640c4992d5ad97e12a93d894baf5f67251cfb6197b7d6cc72f66199"
    ),
    "fast_simplification/replay.py": (
        "31154bca4f0f052758485b77837f11d42f5df19a1931c63d05a3d29f89c5f3ab"
    ),
}
FAST_SIMPLIFICATION_ORIGINAL_HEADER_SHA256 = (
    "3a40cc31021bf2f96db14c0cf196eb9320bba45b4b15709dc4a9310fa08fe823"
)
FAST_SIMPLIFICATION_PATCH = (
    Path(__file__).resolve().parent
    / "patches"
    / "fast-simplification-0.1.7-initialize-records.patch"
)
FAST_SIMPLIFICATION_PATCH_SHA256 = (
    "d01d175a719276986ca5d6f4f3c94cabcbb28189731d3e94b3f78e780cbd4f00"
)
TOSCA_MESH_SHA256 = {
    "victoria0": "51cc10a936077a3d7655610d31d8fc2f18fb9e13e73f8e7c07016f1914cba368",
    "victoria1": "ed02dd5b81e3bcdb3d417ca73a4d2bd0b7317d41c081fe446a0414aae3d1fee4",
    "victoria4": "d35986f9a2588d3e9ccf97888a59fb828bee333b3ec3819128270189ae3d01f7",
    "victoria24": "121d33e94ae8c208c011ff55c5c5cc36067b5c6464f182e01b85e9847e9387e4",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def _verify_fast_simplification_source(source_root: Path) -> dict[str, object]:
    observed = {
        relative: _sha256(source_root / relative)
        for relative in FAST_SIMPLIFICATION_SOURCE_SHA256
        if (source_root / relative).is_file()
    }
    if observed != FAST_SIMPLIFICATION_SOURCE_SHA256:
        raise ValueError(
            "fast-simplification source is not the verified v0.1.7 tree with "
            "REYA's deterministic record-initialization patch applied"
        )
    if not FAST_SIMPLIFICATION_PATCH.is_file() or (
        _sha256(FAST_SIMPLIFICATION_PATCH) != FAST_SIMPLIFICATION_PATCH_SHA256
    ):
        raise RuntimeError("checked deterministic remesher patch failed verification")
    extension_root = source_root / "fast_simplification"
    simplify_extensions = sorted(extension_root.glob("_simplify*.so")) + sorted(
        extension_root.glob("_simplify*.pyd")
    )
    replay_extensions = sorted(extension_root.glob("_replay*.so")) + sorted(
        extension_root.glob("_replay*.pyd")
    )
    if len(simplify_extensions) != 1 or len(replay_extensions) != 1:
        raise ValueError(
            "patched fast-simplification source must be built in place before use"
        )
    header = source_root / "fast_simplification" / "Simplify.h"
    if min(simplify_extensions[0].stat().st_mtime, replay_extensions[0].stat().st_mtime) < (
        header.stat().st_mtime
    ):
        raise ValueError(
            "fast-simplification native extensions are older than the patched header; "
            "rebuild them with setup.py build_ext --inplace --force"
        )
    return {
        "source_root": str(source_root),
        "source_sha256": observed,
        "original_header_sha256": FAST_SIMPLIFICATION_ORIGINAL_HEADER_SHA256,
        "patched_header_sha256": FAST_SIMPLIFICATION_SOURCE_SHA256[
            "fast_simplification/Simplify.h"
        ],
        "patch": str(FAST_SIMPLIFICATION_PATCH),
        "patch_sha256": FAST_SIMPLIFICATION_PATCH_SHA256,
        "native_extensions": {
            simplify_extensions[0].name: _sha256(simplify_extensions[0]),
            replay_extensions[0].name: _sha256(replay_extensions[0]),
        },
    }


def _write_off(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    with path.open("w") as stream:
        stream.write(f"OFF\n{len(vertices)} {len(faces)} 0\n")
        np.savetxt(stream, vertices, fmt="%.17g")
        np.savetxt(
            stream,
            np.column_stack((np.full(len(faces), 3), faces)),
            fmt="%d",
        )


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
        import trimesh

        sys.path.insert(0, str(fast_simplification_source))
        sys.path.insert(0, str(official_root))
        from preprocessing.remesh import remesh

        with mesh_path.open("rb") as stream:
            payload = trimesh.exchange.off.load_off(stream)
        vertices = np.asarray(payload["vertices"], dtype=float)
        faces = np.asarray(payload["faces"], dtype=np.int64)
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
    """Run one remesh in a fresh process to reset native simplifier state."""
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


def _official_tosca_pairs(pairing_path: Path) -> dict[int, tuple[dict, dict]]:
    with pairing_path.open("rb") as stream:
        _, test, _ = pickle.load(stream)
    return {
        index: pair
        for index, pair in enumerate(test)
        if pair[0]["org_dataset"] == "tosca"
        and pair[1]["org_dataset"] == "tosca"
    }


def _versions() -> dict[str, str]:
    return {
        distribution: importlib.metadata.version(distribution)
        for distribution in EXPECTED_REMESH_VERSIONS
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("official_code_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument(
        "--fast-simplification-source",
        type=Path,
        required=True,
        help=(
            "verified v0.1.7 source tree with the checked deterministic patch "
            "applied and native extensions built in place"
        ),
    )
    parser.add_argument(
        "--tosca-data-root",
        type=Path,
        help="defaults to OFFICIAL_CODE_ROOT/data/tosca-off",
    )
    parser.add_argument("--pair", action="append", type=int, dest="pair_ids")
    arguments = parser.parse_args()

    official_root = arguments.official_code_root.resolve()
    pairing_path = official_root / "config" / "pairings_original_full_full.pkl"
    expected_pairing = ARTIFACTS["config/pairings_original_full_full.pkl"]
    if (
        not pairing_path.is_file()
        or pairing_path.stat().st_size != expected_pairing["bytes"]
        or _sha256(pairing_path) != expected_pairing["sha256"]
    ):
        parser.error("official full-to-full pairing pickle failed byte verification")
    observed_commit = _commit(official_root)
    if observed_commit != OFFICIAL_COMMIT:
        parser.error(
            f"official repository is at {observed_commit}, expected {OFFICIAL_COMMIT}"
        )
    observed_versions = _versions()
    if observed_versions != EXPECTED_REMESH_VERSIONS:
        parser.error(
            f"remeshing versions are {observed_versions}, expected "
            f"{EXPECTED_REMESH_VERSIONS}"
        )
    fast_simplification_source = arguments.fast_simplification_source.resolve()
    try:
        deterministic_remesher = _verify_fast_simplification_source(
            fast_simplification_source
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    # Load these only after validating their distributions and the official
    # code/pairing identities above.
    pairs = _official_tosca_pairs(pairing_path)
    selected = sorted(pairs) if arguments.pair_ids is None else arguments.pair_ids
    if len(selected) != len(set(selected)):
        parser.error("--pair cannot repeat a pair ID")
    unknown = sorted(set(selected) - set(pairs))
    if unknown:
        parser.error(
            "requested IDs are not official TOSCA-to-TOSCA F2F test pairs: "
            + ", ".join(map(str, unknown))
        )
    data_root = (
        arguments.tosca_data_root.resolve()
        if arguments.tosca_data_root is not None
        else official_root / "data" / "tosca-off"
    )

    receipts = []
    reproducibility_witness = None
    for pair_id in selected:
        source_spec, target_spec = pairs[pair_id]
        source_path = data_root / f"{source_spec['name']}.off"
        target_path = data_root / f"{target_spec['name']}.off"
        for specification, path in (
            (source_spec, source_path),
            (target_spec, target_path),
        ):
            expected = TOSCA_MESH_SHA256.get(specification["name"])
            if expected is None or not path.is_file() or _sha256(path) != expected:
                parser.error(f"official TOSCA mesh failed verification: {path}")

        (
            source_remesh_to_original,
            source_original_to_remesh,
            remeshed_source_vertices,
            remeshed_source_faces,
        ) = _remesh_isolated(
            official_root,
            fast_simplification_source,
            source_path,
            source_spec["name"],
            source_spec["desired_n_face_remeshed"],
        )
        if reproducibility_witness is None:
            repeated = _remesh_isolated(
                official_root,
                fast_simplification_source,
                source_path,
                source_spec["name"],
                source_spec["desired_n_face_remeshed"],
            )
            first = (
                source_remesh_to_original,
                source_original_to_remesh,
                remeshed_source_vertices,
                remeshed_source_faces,
            )
            if any(
                not np.array_equal(left, right)
                for left, right in zip(first, repeated)
            ):
                parser.error(
                    "patched BeCoS remesher failed its fresh-process byte-reproducibility witness"
                )
            reproducibility_witness = {
                "mesh": source_spec["name"],
                "desired_faces": source_spec["desired_n_face_remeshed"],
                "fresh_process_runs": 2,
                "array_sha256": [_array_sha256(value) for value in first],
            }
        (
            _,
            target_original_to_remesh,
            remeshed_target_vertices,
            remeshed_target_faces,
        ) = _remesh_isolated(
            official_root,
            fast_simplification_source,
            target_path,
            target_spec["name"],
            target_spec["desired_n_face_remeshed"],
        )
        ground_truth = target_original_to_remesh[source_remesh_to_original]

        pair_root = arguments.output_root / "test" / str(pair_id)
        pair_root.mkdir(parents=True, exist_ok=True)
        source_output = pair_root / f"0_{source_spec['name']}.off"
        target_output = pair_root / f"1_{target_spec['name']}.off"
        truth_output = pair_root / "corres_01.npy"
        _write_off(source_output, remeshed_source_vertices, remeshed_source_faces)
        _write_off(target_output, remeshed_target_vertices, remeshed_target_faces)
        np.save(truth_output, ground_truth.astype(np.int64))
        receipts.append(
            {
                "split": "test",
                "pair_id": pair_id,
                "source": {
                    "name": source_spec["name"],
                    "desired_faces": source_spec["desired_n_face_remeshed"],
                    "vertices": len(remeshed_source_vertices),
                    "faces": len(remeshed_source_faces),
                },
                "target": {
                    "name": target_spec["name"],
                    "desired_faces": target_spec["desired_n_face_remeshed"],
                    "vertices": len(remeshed_target_vertices),
                    "faces": len(remeshed_target_faces),
                },
                "ground_truth": {
                    "queries": len(ground_truth),
                    "unique_targets": len(np.unique(ground_truth)),
                },
                "outputs": {
                    path.name: {"bytes": path.stat().st_size, "sha256": _sha256(path)}
                    for path in (source_output, target_output, truth_output)
                },
            }
        )

    receipt = {
        "preparation": "official BeCoS TOSCA-to-TOSCA F2F intrinsic-equivalent slice",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "official_commit": observed_commit,
        "official_pairing_sha256": expected_pairing["sha256"],
        "versions": observed_versions,
        "deterministic_remesher": {
            **deterministic_remesher,
            "reproducibility_witness": reproducibility_witness,
            "reason": (
                "the official v0.1.7 native records contain uninitialized fields; "
                "identical fresh-process inputs otherwise produce different collapses"
            ),
        },
        "extrinsic_policy": (
            "omit dataset scaling, rigid alignment, and random rotations; REYA and "
            "target-area-normalized geodesic error are invariant to these transforms"
        ),
        "pairs": receipts,
    }
    receipt_path = arguments.output_root / "becos-tosca-f2f-slice-receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
