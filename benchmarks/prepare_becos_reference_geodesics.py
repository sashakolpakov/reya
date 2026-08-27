#!/usr/bin/env python3
"""Generate BeCoS target geodesics with the pinned public consumer code."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import sys
import time


REFERENCE_CONSUMER_COMMIT = "6a86eb09af8805e030fcd77d46e1788daf0b5e43"
REFERENCE_FILES = {
    "generate_geodesic.py": (
        "117b33e28445f668d16c3be5e0506e9cbae711712b911a486a604791e4076c3a"
    ),
    "dataloaders/mesh_container.py": (
        "33128475612ee600eec2a755484c855e77203320679c44fe43cc5bd25432b84b"
    ),
    "pyFM/mesh/geometry.py": (
        "dc21f2655a7d26447863bb239495d34a9303ecbb598db046d1344bd6efec2454"
    ),
    "pyFM/mesh/trimesh.py": (
        "b805c33572a5b468440c5b2745b29e118a64c56966869a62b2571050a572fe93"
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def verify_reference_consumer(reference_root: Path) -> dict[str, str]:
    observed = {}
    for relative, expected in REFERENCE_FILES.items():
        path = reference_root / relative
        if not path.is_file():
            raise FileNotFoundError(f"pinned reference file is missing: {path}")
        digest = _sha256(path)
        if digest != expected:
            raise ValueError(
                f"reference file {relative} has SHA-256 {digest}, expected {expected}"
            )
        observed[relative] = digest
    return observed


def _one_target(pair_root: Path) -> Path:
    targets = sorted(pair_root.glob("1_*.off"))
    if len(targets) != 1:
        raise ValueError(
            f"{pair_root} must contain exactly one 1_*.off target; found {len(targets)}"
        )
    return targets[0]


def _package_versions(*, numpy_version: str, torch_version: str) -> dict[str, str]:
    names = (
        "numpy",
        "scipy",
        "torch",
        "potpourri3d",
        "robust-laplacian",
        "trimesh",
        "plyfile",
    )
    versions = {name: metadata.version(name) for name in names}
    # These two packages are imported directly by this process. Record the
    # versions of the actual modules, rather than merely the first dist-info
    # metadata visible on sys.path.
    versions["numpy"] = numpy_version
    versions["torch"] = torch_version
    return versions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("reference_consumer_root", type=Path)
    parser.add_argument("--dependency-root", type=Path)
    parser.add_argument("--split", choices=("train", "test", "val"), default="test")
    parser.add_argument("--pair", action="append", required=True, dest="pair_ids")
    parser.add_argument("--receipt", type=Path)
    arguments = parser.parse_args()

    dataset_root = arguments.dataset_root.resolve()
    reference_root = arguments.reference_consumer_root.resolve()
    if arguments.dependency_root is not None:
        sys.path.insert(0, str(arguments.dependency_root.resolve()))
    sys.path.insert(0, str(reference_root))
    try:
        consumer_files = verify_reference_consumer(reference_root)
        import numpy as np
        import torch
        from dataloaders.mesh_container import MeshContainer
        from pyFM.mesh import TriMesh
    except (FileNotFoundError, ImportError, OSError, ValueError) as error:
        parser.error(str(error))

    if len(arguments.pair_ids) != len(set(arguments.pair_ids)):
        parser.error("--pair cannot repeat a pair ID")
    pairs = []
    for pair_id in arguments.pair_ids:
        pair_root = dataset_root / arguments.split / pair_id
        if not pair_root.is_dir():
            parser.error(f"pair directory does not exist: {pair_root}")
        try:
            target = _one_target(pair_root)
        except ValueError as error:
            parser.error(str(error))
        output = pair_root / "1_geodesics.pt"
        if output.exists():
            parser.error(f"refusing to overwrite existing reference matrix: {output}")
        pairs.append((pair_id, target, output))

    started = time.perf_counter()
    records = []
    for completed, (pair_id, target, output) in enumerate(pairs, start=1):
        pair_started = time.perf_counter()
        print(
            f"[{completed}/{len(pairs)}] generating {arguments.split}/{pair_id} "
            f"target geodesics from {target.name}",
            flush=True,
        )
        mesh = MeshContainer().load_from_file(str(target))
        distances = TriMesh(mesh.vert, mesh.face).get_geodesic()
        if distances.shape != (mesh.n, mesh.n):
            raise RuntimeError(
                f"reference generator returned shape {distances.shape}, expected "
                f"{(mesh.n, mesh.n)}"
            )
        if not np.all(np.isfinite(distances)):
            raise RuntimeError("reference generator returned non-finite distances")
        tensor = torch.from_numpy(distances).float()
        torch.save(tensor, output)
        records.append(
            {
                "split": arguments.split,
                "pair_id": pair_id,
                "target": {
                    "file": target.name,
                    "sha256": _sha256(target),
                    "vertices": mesh.n,
                },
                "matrix": {
                    "file": output.name,
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "minimum": float(distances.min()),
                    "maximum": float(distances.max()),
                    "negative_entries": int(np.count_nonzero(distances < 0.0)),
                    "bytes": output.stat().st_size,
                    "sha256": _sha256(output),
                },
                "elapsed_seconds": time.perf_counter() - pair_started,
            }
        )
        del tensor, distances, mesh
        gc.collect()

    receipt = {
        "preparation": "pinned public BeCoS target robust-heat geodesics",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "reference_consumer_commit": REFERENCE_CONSUMER_COMMIT,
        "reference_consumer_files_sha256": consumer_files,
        "dataset_root": str(dataset_root),
        "versions": _package_versions(
            numpy_version=np.__version__, torch_version=torch.__version__
        ),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "pair_count": len(records),
        "pairs": records,
        "total_elapsed_seconds": time.perf_counter() - started,
    }
    receipt_path = (
        arguments.receipt
        if arguments.receipt is not None
        else dataset_root / "becos-reference-geodesic-receipt.json"
    )
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
