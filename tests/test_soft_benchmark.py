import argparse
import hashlib
import json

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from benchmarks import benchmark_soft_correspondence as runner
from ._meshes import asymmetric_surface, rotation


def _write_mesh(directory, name, vertices, faces):
    path = directory / f"{name}.off"
    with path.open("w") as stream:
        stream.write(f"OFF\n{len(vertices)} {len(faces)} 0\n")
        np.savetxt(stream, vertices)
        np.savetxt(stream, faces, fmt="3 %d %d %d")
    return path


def test_soft_xyz_uses_weighted_points_and_target_area_scale():
    vertices = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    hard, soft = runner._metrics(
        vertices, 10.0, np.array([1, 0]), csr_matrix(np.full((2, 2), 0.5))
    )
    assert hard["mean"] == pytest.approx(0.1)
    assert soft["median"] == pytest.approx(0.05)
    assert hard["pck_0.05"] == 0
    assert soft["pck_0.05"] == hard["pck_0.10"] == 1


def test_soft_benchmark_keeps_rejections_and_scores_rotated_pair(tmp_path):
    directory = tmp_path / "cows_off"
    directory.mkdir()
    vertices, faces = asymmetric_surface()
    source = _write_mesh(directory, "cow0", vertices, faces)
    _write_mesh(directory, "cow1", vertices @ rotation().T, faces)
    permutation = np.arange(len(vertices))
    permutation[[0, 1]] = [1, 0]
    _write_mesh(directory, "cow2", vertices[permutation], permutation[faces])

    report = runner.benchmark(tmp_path, [("cow0", "cow2"), ("cow0", "cow1")])
    json.dumps(report, allow_nan=False)
    expected_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    assert report["assets"]["cow0"]["sha256"] == expected_hash
    assert report["rejected"] == report["completed"] == 1
    rejected, completed = report["records"]
    assert "indexed topology" in rejected["failure"]
    assert completed["selected_candidate"] in completed["candidate_scores"]
    assert set(completed["methods"]) == {
        "original_hard",
        "original_soft_xyz",
        "refined_hard",
        "refined_soft_xyz",
    }
    assert completed["methods"]["original_hard"]["mean"] < 1e-10
    assert completed["methods"]["refined_hard"]["mean"] < 1e-10


def test_soft_panel_rejects_cross_dataset_identity_labels():
    assert runner.parse_pair("faust000:faust010") == ("faust000", "faust010")
    with pytest.raises(argparse.ArgumentTypeError):
        runner.parse_pair("faust000:cow0")
