from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.prepare_becos_dt4d import (
    _canonical_path,
    _frame_catalog,
    _locate_payload_root,
    _read_anime_frames,
)


def _write_anime(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vertices = np.asarray(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ],
        dtype="<f4",
    )
    faces = np.asarray(
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype="<i4"
    )
    offsets = np.asarray(
        [np.full_like(vertices, 0.25), np.full_like(vertices, -0.5)], dtype="<f4"
    )
    payload = b"".join(
        (
            np.asarray([3, len(vertices), len(faces)], dtype="<i4").tobytes(),
            vertices.tobytes(),
            faces.tobytes(),
            offsets.tobytes(),
        )
    )
    path.write_bytes(payload)
    return vertices, faces, offsets


def test_anime_reader_seeks_only_requested_frames_and_checks_dimensions(
    tmp_path: Path,
) -> None:
    path = tmp_path / "shape.anime"
    vertices, faces, offsets = _write_anime(path)

    base, observed_faces, frames, receipt = _read_anime_frames(path, [2, 0])

    assert np.array_equal(base, vertices)
    assert np.array_equal(observed_faces, faces)
    assert np.array_equal(frames[0], vertices)
    assert np.array_equal(frames[2], vertices + offsets[1])
    assert receipt == {
        "frames": 3,
        "vertices": 4,
        "faces": 4,
        "bytes": path.stat().st_size,
    }


def test_anime_reader_rejects_trailing_or_truncated_payload(tmp_path: Path) -> None:
    path = tmp_path / "shape.anime"
    _write_anime(path)
    path.write_bytes(path.read_bytes()[:-1])

    with pytest.raises(ValueError, match="bytes, expected"):
        _read_anime_frames(path, [0])


def test_pinned_inventory_maps_actions_and_zero_padded_frames(tmp_path: Path) -> None:
    animal = tmp_path / "data" / "info_dt4d_animals.json"
    animal.parent.mkdir()
    animal.write_text(json.dumps({"bear": {"Run2": [0, 7]}}))
    human = tmp_path / "data" / "info_dt4d_humanoids.json"
    human.write_text(json.dumps({"person": {"Fall": [12]}}))

    catalogs = _frame_catalog(tmp_path)

    assert catalogs["dt4d_animal"][Path("dt4d_animals/bear/Run2007.obj")] == (
        Path("animals/bear_Run2/bear_Run2.anime"),
        7,
    )
    assert catalogs["dt4d_human"][Path("dt4d_humanoids/person/Fall012.obj")] == (
        Path("humanoids/person_Fall/person_Fall.anime"),
        12,
    )


def test_payload_root_accepts_the_two_documented_layouts(tmp_path: Path) -> None:
    direct = tmp_path / "direct"
    (direct / "animals").mkdir(parents=True)
    (direct / "humanoids").mkdir()
    assert _locate_payload_root(direct) == direct

    wrapped = tmp_path / "wrapped"
    payload = wrapped / "DeformingThings4D"
    (payload / "animals").mkdir(parents=True)
    (payload / "humanoids").mkdir()
    assert _locate_payload_root(wrapped) == payload


def test_becos_paths_are_confined_to_the_output_root() -> None:
    assert _canonical_path("data/dt4d_animals/bear/frame001.obj") == Path(
        "dt4d_animals/bear/frame001.obj"
    )
    with pytest.raises(ValueError, match="unsafe"):
        _canonical_path("data/../outside.obj")
