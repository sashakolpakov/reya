#!/usr/bin/env python3
"""Extract exactly the DT4D meshes used by BeCoS's 142-pair F2F test split.

OpenDataLab catalogs DeformingThings4D but does not host its payload.  The
catalog points to the authors' repository, whose licensed ``.anime`` archive
is supplied after the requester accepts the dataset terms.  This adapter takes
that archive *after extraction* and materializes only the original-resolution
OBJ endpoints named by BeCoS's hash-pinned full-to-full test pairing pickle.

REYA is not involved here: this is a deterministic dataset adapter.  The
resulting directory is input to ``prepare_becos_f2f.py``, which runs the
official BeCoS remeshing and correspondence graph before REYA evaluation.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.audit_becos_protocol import OFFICIAL_COMMIT, _commit
from benchmarks.prepare_becos_f2f import _verified_test_pairs


OPENDATALAB_PAGE = "https://opendatalab.com/OpenDataLab/DeformingThings4D"
DT4D_REPOSITORY = "https://github.com/rabbityl/DeformingThings4D"
DT4D_REQUEST_FORM = (
    "https://docs.google.com/forms/d/e/"
    "1FAIpQLSckMLPBO8HB8gJsIXFQHtYVQaTPTdd-rZQzyr9LIIkHA515Sg/viewform"
)
INFO_FILES = {
    "dt4d_animal": {
        "path": "data/info_dt4d_animals.json",
        "sha256": "5a6c49744af7d83aebbe54ec2a3a7c23d5d81f533b4ad383650fc1ecc75d00d5",
        "source_directory": "animals",
        "output_directory": "dt4d_animals",
        "expected_test_endpoints": 199,
    },
    "dt4d_human": {
        "path": "data/info_dt4d_humanoids.json",
        "sha256": "798e3adcd3b121f450efd6936884b919debf51f5e844d10c3bf6f541f7831825",
        "source_directory": "humanoids",
        "output_directory": "dt4d_humanoids",
        "expected_test_endpoints": 30,
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _canonical_path(path: str) -> Path:
    relative = Path(path)
    if relative.parts and relative.parts[0] == "data":
        relative = Path(*relative.parts[1:])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe BeCoS endpoint path: {path}")
    return relative


def _verify_official_root(root: Path) -> list[tuple[dict, dict]]:
    observed_commit = _commit(root)
    if observed_commit != OFFICIAL_COMMIT:
        raise ValueError(
            f"BeCoS checkout is {observed_commit!r}, expected {OFFICIAL_COMMIT}"
        )
    for metadata in INFO_FILES.values():
        path = root / metadata["path"]
        if not path.is_file() or _sha256(path) != metadata["sha256"]:
            raise ValueError(f"BeCoS DT4D inventory failed verification: {path}")
    return _verified_test_pairs(root)


def _required_endpoints(
    pairs: list[tuple[dict, dict]],
) -> dict[str, dict[Path, dict[str, Any]]]:
    required: dict[str, dict[Path, dict[str, Any]]] = {
        dataset: {} for dataset in INFO_FILES
    }
    for pair in pairs:
        for shape in pair:
            dataset = shape["org_dataset"]
            if dataset in required:
                relative = _canonical_path(shape["file_path"])
                previous = required[dataset].setdefault(relative, shape)
                if previous["name"] != shape["name"]:
                    raise ValueError(f"BeCoS endpoint identity is inconsistent: {relative}")
    observed = {dataset: len(paths) for dataset, paths in required.items()}
    expected = {
        dataset: int(metadata["expected_test_endpoints"])
        for dataset, metadata in INFO_FILES.items()
    }
    if observed != expected:
        raise ValueError(f"BeCoS DT4D endpoint counts changed: {observed}, expected {expected}")
    return required


def _frame_catalog(
    official_root: Path,
) -> dict[str, dict[Path, tuple[Path, int]]]:
    catalogs: dict[str, dict[Path, tuple[Path, int]]] = {}
    for dataset, metadata in INFO_FILES.items():
        inventory = json.loads((official_root / metadata["path"]).read_text())
        catalog: dict[Path, tuple[Path, int]] = {}
        for category, actions in inventory.items():
            for action, frames in actions.items():
                sequence = f"{category}_{action}"
                source = (
                    Path(str(metadata["source_directory"]))
                    / sequence
                    / f"{sequence}.anime"
                )
                for frame in frames:
                    output = (
                        Path(str(metadata["output_directory"]))
                        / category
                        / f"{action}{int(frame):03d}.obj"
                    )
                    candidate = (source, int(frame))
                    if output in catalog and catalog[output] != candidate:
                        raise ValueError(f"ambiguous DT4D frame inventory: {output}")
                    catalog[output] = candidate
        catalogs[dataset] = catalog
    return catalogs


def extraction_plan(
    official_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pairs = _verify_official_root(official_root)
    required = _required_endpoints(pairs)
    catalogs = _frame_catalog(official_root)
    plan: list[dict[str, Any]] = []
    missing_inventory: list[str] = []
    for dataset in INFO_FILES:
        for output, shape in sorted(required[dataset].items()):
            candidate = catalogs[dataset].get(output)
            if candidate is None:
                missing_inventory.append(output.as_posix())
                continue
            source, frame = candidate
            plan.append(
                {
                    "dataset": dataset,
                    "shape": shape["name"],
                    "source": source,
                    "frame": frame,
                    "output": output,
                }
            )
    if missing_inventory:
        raise ValueError(
            "pinned BeCoS DT4D inventory omitted required endpoints: "
            + ", ".join(missing_inventory)
        )
    return plan, {
        "official_test_pairs": len(pairs),
        "required_endpoints": len(plan),
        "animal_endpoints": len(required["dt4d_animal"]),
        "human_endpoints": len(required["dt4d_human"]),
        "required_sequences": len({entry["source"] for entry in plan}),
    }


def _locate_payload_root(root: Path, *, allow_missing: bool = False) -> Path:
    candidates = (root, root / "DeformingThings4D")
    valid = [
        candidate
        for candidate in candidates
        if (candidate / "animals").is_dir() and (candidate / "humanoids").is_dir()
    ]
    if not valid and allow_missing:
        return root
    if len(valid) != 1:
        raise FileNotFoundError(
            "DT4D root must contain animals/ and humanoids/ (directly or under "
            "one DeformingThings4D/ directory)"
        )
    return valid[0]


def _read_anime_frames(
    path: Path, frame_numbers: list[int]
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray], dict[str, Any]]:
    with path.open("rb") as stream:
        header = np.fromfile(stream, dtype="<i4", count=3)
        if header.shape != (3,):
            raise ValueError(f"DT4D animation has a truncated header: {path}")
        frame_count, vertex_count, triangle_count = map(int, header)
        if frame_count < 1 or vertex_count < 4 or triangle_count < 4:
            raise ValueError(f"DT4D animation has invalid dimensions: {path}")
        vertices = np.fromfile(stream, dtype="<f4", count=3 * vertex_count)
        faces = np.fromfile(stream, dtype="<i4", count=3 * triangle_count)
        if len(vertices) != 3 * vertex_count or len(faces) != 3 * triangle_count:
            raise ValueError(f"DT4D animation has a truncated base mesh: {path}")
        vertices = vertices.reshape(vertex_count, 3).astype(float)
        faces = faces.reshape(triangle_count, 3).astype(np.int64)
        if np.any(faces < 0) or np.any(faces >= vertex_count):
            raise ValueError(f"DT4D animation has out-of-range faces: {path}")
        expected_bytes = (
            12
            + 12 * vertex_count
            + 12 * triangle_count
            + 12 * vertex_count * (frame_count - 1)
        )
        if path.stat().st_size != expected_bytes:
            raise ValueError(
                f"DT4D animation has {path.stat().st_size} bytes, expected "
                f"{expected_bytes}: {path}"
            )
        frame_vertices: dict[int, np.ndarray] = {}
        offset_start = 12 + 12 * vertex_count + 12 * triangle_count
        for frame in sorted(set(frame_numbers)):
            if not 0 <= frame < frame_count:
                raise ValueError(
                    f"requested frame {frame} outside [0, {frame_count}): {path}"
                )
            if frame == 0:
                frame_vertices[frame] = vertices.copy()
                continue
            stream.seek(offset_start + 12 * vertex_count * (frame - 1))
            offset = np.fromfile(stream, dtype="<f4", count=3 * vertex_count)
            if len(offset) != 3 * vertex_count:
                raise ValueError(f"DT4D animation frame {frame} is truncated: {path}")
            frame_vertices[frame] = vertices + offset.reshape(vertex_count, 3)
    return vertices, faces, frame_vertices, {
        "frames": frame_count,
        "vertices": vertex_count,
        "faces": triangle_count,
        "bytes": path.stat().st_size,
    }


def _official_largest_component_obj(vertices: np.ndarray, faces: np.ndarray) -> bytes:
    try:
        import trimesh
    except ImportError as error:
        raise RuntimeError(
            "DT4D extraction requires trimesh; run this with the BeCoS environment"
        ) from error
    mesh = trimesh.Trimesh(
        vertices=vertices, faces=faces, process=False, maintain_order=True
    )
    components = sorted(
        mesh.split(only_watertight=False), key=lambda item: len(item.vertices), reverse=True
    )
    if not components:
        raise ValueError("DT4D animation frame has no connected triangle component")
    payload = components[0].export(file_type="obj")
    return payload.encode() if isinstance(payload, str) else bytes(payload)


def _write_if_consistent(path: Path, payload: bytes, *, force: bool) -> str:
    existed = path.is_file()
    if existed:
        if path.read_bytes() == payload:
            return "verified-existing"
        if not force:
            raise FileExistsError(
                f"refusing to replace differing DT4D endpoint without --force: {path}"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return "replaced" if existed else "created"


def extract(
    plan: list[dict[str, Any]],
    source_root: Path,
    output_root: Path,
    *,
    force: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[Path, list[dict[str, Any]]] = defaultdict(list)
    for endpoint in plan:
        grouped[endpoint["source"]].append(endpoint)
    missing_sources = [source for source in sorted(grouped) if not (source_root / source).is_file()]
    if missing_sources:
        rendered = "\n".join(str(source_root / source) for source in missing_sources)
        raise FileNotFoundError(
            f"licensed DT4D payload is missing {len(missing_sources)} required .anime files:\n"
            + rendered
        )

    sequence_receipts = []
    endpoint_receipts = []
    for completed, source in enumerate(sorted(grouped), start=1):
        source_path = source_root / source
        endpoints = grouped[source]
        frames = [int(endpoint["frame"]) for endpoint in endpoints]
        _, faces, frame_vertices, metadata = _read_anime_frames(source_path, frames)
        sequence_receipts.append(
            {
                "relative_path": source.as_posix(),
                "sha256": _sha256(source_path),
                **metadata,
                "extracted_frames": sorted(set(frames)),
            }
        )
        for endpoint in sorted(endpoints, key=lambda item: item["output"]):
            payload = _official_largest_component_obj(
                frame_vertices[int(endpoint["frame"])], faces
            )
            output = output_root / endpoint["output"]
            status = _write_if_consistent(output, payload, force=force)
            endpoint_receipts.append(
                {
                    "dataset": endpoint["dataset"],
                    "shape": endpoint["shape"],
                    "source": source.as_posix(),
                    "frame": int(endpoint["frame"]),
                    "output": endpoint["output"].as_posix(),
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "status": status,
                }
            )
        print(
            f"[sequence {completed}/{len(grouped)}] {source}: "
            f"{len(endpoints)} required frame(s)",
            file=sys.stderr,
            flush=True,
        )
    return sequence_receipts, endpoint_receipts


def _render_plan(plan: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            **entry,
            "source": entry["source"].as_posix(),
            "output": entry["output"].as_posix(),
        }
        for entry in plan
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("official_becos_root", type=Path)
    parser.add_argument("dt4d_root", type=Path)
    parser.add_argument("output_data_root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--receipt", type=Path)
    arguments = parser.parse_args()

    try:
        official_root = arguments.official_becos_root.resolve(strict=True)
        plan, summary = extraction_plan(official_root)
        source_root = _locate_payload_root(
            arguments.dt4d_root.resolve(strict=True),
            allow_missing=arguments.dry_run,
        )
        missing_sources = sorted(
            {
                entry["source"].as_posix()
                for entry in plan
                if not (source_root / entry["source"]).is_file()
            }
        )
        sequence_receipts: list[dict[str, Any]] = []
        endpoint_receipts: list[dict[str, Any]] = []
        if not arguments.dry_run:
            sequence_receipts, endpoint_receipts = extract(
                plan,
                source_root,
                arguments.output_data_root.resolve(),
                force=arguments.force,
            )
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    payload = {
        "adapter": "targeted DT4D extraction for official BeCoS F2F test split",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "opendatalab_catalog": OPENDATALAB_PAGE,
            "dt4d_repository": DT4D_REPOSITORY,
            "licensed_payload_request": DT4D_REQUEST_FORM,
            "official_becos_commit": OFFICIAL_COMMIT,
            "official_becos_root": str(official_root),
            "dt4d_payload_root": str(source_root),
        },
        "policy": {
            "split": "full-to-full test",
            "pairing_membership_changed": False,
            "mesh_operation": (
                "official BeCoS DT4D rule: frame reconstruction followed by "
                "largest connected triangle component"
            ),
            "dry_run": arguments.dry_run,
        },
        "summary": {
            **summary,
            "missing_source_sequences": len(missing_sources),
            "extracted_endpoints": len(endpoint_receipts),
        },
        "missing_sources": missing_sources,
        "sequences": sequence_receipts,
        "endpoints": endpoint_receipts if not arguments.dry_run else _render_plan(plan),
    }
    rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if arguments.receipt is not None:
        arguments.receipt.parent.mkdir(parents=True, exist_ok=True)
        arguments.receipt.write_text(rendered)
        print(f"wrote {arguments.receipt}", file=sys.stderr)
    else:
        print(rendered, end="")
    if missing_sources:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
