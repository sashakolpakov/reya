#!/usr/bin/env python3
"""Run the official sparse SHREC 2007 correspondence query with native REYA.

The Surface Correspondence Benchmark stores each query endpoint as
``dataset, class, instance`` and an ordered list of manually selected landmark
vertices for every mesh.  This adapter validates the official query and
landmark payload, then reuses the end-to-end native registration runner.  It
does not treat unrelated vertex indices as ground truth and does not apply the
benchmark's optional bilateral-symmetry correction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks import benchmark_native_rivin_registration as native


OFFICIAL_QUERY_SHA256 = (
    "3f0ebd5cb133bdbe219d139e632b8fc0445caf42e9671f7305dbbf82af7b5172"
)
OFFICIAL_SELECTED_LANDMARKS_SHA256 = (
    "f6e97b161660725b66a724fe4189acaa5e449f6adf3b5faeb4d7b8ec50c0d38d"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def official_pairs(query: Path) -> tuple[tuple[str, str], ...]:
    """Parse the official six-line query records into global mesh numbers."""
    lines = [line.strip() for line in query.read_text().splitlines() if line.strip()]
    if len(lines) % 6:
        raise ValueError("the SHREC query does not contain complete six-line records")
    pairs = []
    for offset in range(0, len(lines), 6):
        source_dataset, source_class, source_instance = lines[offset : offset + 3]
        target_dataset, target_class, target_instance = lines[offset + 3 : offset + 6]
        if source_dataset != "SHREC" or target_dataset != "SHREC":
            raise ValueError("the query contains a non-SHREC endpoint")
        source_class = int(source_class)
        target_class = int(target_class)
        source_instance = int(source_instance)
        target_instance = int(target_instance)
        if source_class != target_class:
            raise ValueError("the official protocol must not pair different classes")
        if not 1 <= source_class <= 20 or not 1 <= source_instance <= 20:
            raise ValueError("source class or instance lies outside 1 through 20")
        if not 1 <= target_instance <= 20:
            raise ValueError("target instance lies outside 1 through 20")
        source = (source_class - 1) * 20 + source_instance
        target = (target_class - 1) * 20 + target_instance
        pairs.append((str(source), str(target)))
    if len(pairs) != len(set(pairs)):
        raise ValueError("the official query contains duplicate directed pairs")
    return tuple(pairs)


def parse_numeric_pair(value: str) -> tuple[str, str]:
    """Parse two global SHREC mesh numbers for the reused base runner."""
    fields = value.split(":")
    if len(fields) != 2 or any(not field.isdigit() for field in fields):
        raise argparse.ArgumentTypeError("SHREC pairs must contain two mesh numbers")
    source, target = map(int, fields)
    if not 1 <= source <= 400 or not 1 <= target <= 400:
        raise argparse.ArgumentTypeError("SHREC mesh numbers must lie from 1 through 400")
    if (source - 1) // 20 != (target - 1) // 20:
        raise argparse.ArgumentTypeError("SHREC pair endpoints must share a class")
    return str(source), str(target)


def select_official_pairs(
    official: tuple[tuple[str, str], ...],
    requested: list[tuple[str, str]] | None,
) -> tuple[tuple[str, str], ...]:
    """Return an optional ordered subset without leaving the official protocol."""
    if requested is None:
        return official
    selected = tuple(requested)
    if len(selected) != len(set(selected)):
        raise ValueError("SHREC pair selection contains a duplicate directed pair")
    unavailable = [pair for pair in selected if pair not in official]
    if unavailable:
        rendered = ", ".join(f"{source}:{target}" for source, target in unavailable)
        raise ValueError(
            f"SHREC pair selection is absent from the pinned official query: {rendered}"
        )
    return selected


def landmark_digest(directory: Path, mesh_names: set[str]) -> str:
    """Hash landmark file names and bytes in numeric mesh order."""
    digest = hashlib.sha256()
    for name in sorted(mesh_names, key=int):
        path = directory / f"{name}.vts"
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def landmark_indices(path: Path, vertices: np.ndarray) -> np.ndarray:
    """Read zero-based ordered landmark indices and verify stored coordinates."""
    rows = np.asarray(np.loadtxt(path), dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 4:
        raise ValueError(f"{path} is not a four-column landmark file")
    indices = rows[:, 0].astype(np.int64)
    if not np.array_equal(rows[:, 0], indices):
        raise ValueError(f"{path} contains non-integral vertex indices")
    if np.any(indices < 0) or np.any(indices >= len(vertices)):
        raise ValueError(f"{path} contains an out-of-range vertex index")
    if len(np.unique(indices)) != len(indices):
        raise ValueError(f"{path} contains duplicate landmark vertices")
    coordinate_error = np.max(np.linalg.norm(vertices[indices] - rows[:, 1:4], axis=1))
    if coordinate_error > 1e-10:
        raise ValueError(
            f"{path} landmark coordinates disagree with its mesh by {coordinate_error:g}"
        )
    return indices


def make_sparse_loader(correspondences: Path):
    """Return a pair loader using ordered sparse manual landmarks."""

    def load_pair(root: Path, source_name: str, target_name: str):
        source, source_faces = native.read_off(root / f"{source_name}.off")
        target, target_faces = native.read_off(root / f"{target_name}.off")
        source_indices = landmark_indices(
            correspondences / f"{source_name}.vts", source
        )
        target_indices = landmark_indices(
            correspondences / f"{target_name}.vts", target
        )
        if len(source_indices) != len(target_indices):
            raise ValueError(
                f"{source_name} and {target_name} have different landmark counts"
            )
        source_class = (int(source_name) - 1) // 20 + 1
        target_class = (int(target_name) - 1) // 20 + 1
        if source_class != target_class:
            raise ValueError("sparse landmark correspondence is only defined within class")
        metadata = {
            "ground_truth_type": "ordered manually selected SHREC 2007 landmarks",
            "symmetry_correction": "not applied",
            "class": source_class,
            "source_vertices": len(source),
            "target_vertices": len(target),
            "source_unique_labels": len(source_indices),
            "target_unique_labels": len(target_indices),
            "unambiguous_shared_labels": len(source_indices),
            "source_evaluation_fraction": float(len(source_indices) / len(source)),
            "shared_triangulation": bool(np.array_equal(source_faces, target_faces)),
            "source_landmarks_sha256": sha256(
                correspondences / f"{source_name}.vts"
            ),
            "target_landmarks_sha256": sha256(
                correspondences / f"{target_name}.vts"
            ),
        }
        return (
            source_faces,
            target_faces,
            source,
            target,
            source_indices,
            target_indices,
            metadata,
        )

    return load_pair


def make_failure_cached_uniformizer(original):
    """Cache deterministic native failure receipts beside successful maps."""

    def run(
        executable,
        mesh,
        scratch,
        label,
        timeout_seconds,
        fast_uncertified,
        uniformizer_tolerance,
    ):
        key = native.uniformization_cache_key(
            executable,
            mesh,
            fast_uncertified,
            uniformizer_tolerance,
        )
        failure = scratch / f"{label}-{key}-failure.json"
        if failure.is_file():
            receipt = json.loads(failure.read_text())
            receipt["cache_hit"] = True
            raise native.UniformizationError(
                f"cached native uniformization failure for {label} at "
                f"{receipt.get('failure_stage')}: {receipt.get('message')}",
                receipt,
            )
        try:
            return original(
                executable,
                mesh,
                scratch,
                label,
                timeout_seconds,
                fast_uncertified,
                uniformizer_tolerance,
            )
        except native.UniformizationError as error:
            receipt = dict(error.receipt)
            receipt["cache_hit"] = False
            staging = failure.with_name(f".{failure.name}.{os.getpid()}.tmp")
            staging.write_text(json.dumps(receipt, indent=2) + "\n")
            staging.replace(failure)
            raise

    return run


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("data", type=Path)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--pair", action="append", type=parse_numeric_pair)
    parser.add_argument("--reference-all", action="store_true")
    known, remaining = parser.parse_known_args()
    if known.reference_all:
        parser.error(
            "the official SHREC adapter already uses the pinned query; "
            "use --pair to select an official subset"
        )
    benchmark_root = known.data.parents[2]
    query = benchmark_root / "Results" / "Corr_SHREC.query"
    correspondences = known.data.parent / "Corrs"
    if sha256(query) != OFFICIAL_QUERY_SHA256:
        raise ValueError("the SHREC query does not match the pinned official protocol")
    official = official_pairs(query)
    mesh_names = {name for pair in official for name in pair}
    if landmark_digest(correspondences, mesh_names) != OFFICIAL_SELECTED_LANDMARKS_SHA256:
        raise ValueError("the selected landmark files do not match the pinned protocol")
    pairs = select_official_pairs(official, known.pair)

    native.load_pair = make_sparse_loader(correspondences)
    native.parse_pair = parse_numeric_pair
    native.run_uniformizer = make_failure_cached_uniformizer(native.run_uniformizer)
    # Bind both this pinned-protocol adapter and the unchanged base runner into
    # the checkpoint key.  Mutating the base module's ``__file__`` would omit
    # the registration implementation itself from provenance.
    native.PROTOCOL_ADAPTER_PATH = Path(__file__).resolve()
    sys.argv = [
        sys.argv[0],
        str(known.data),
        str(known.executable),
        *remaining,
        *(item for pair in pairs for item in ("--pair", f"{pair[0]}:{pair[1]}")),
    ]
    native.main()


if __name__ == "__main__":
    main()
