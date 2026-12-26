from dataclasses import dataclass
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import benchmark_soft_intrinsic as panel
from benchmarks.benchmark_soft_correspondence import DEFAULT_PAIRS
from reya.geodesic import MapQuality


def test_intrinsic_protocol_preserves_replay_and_uses_disjoint_fresh_meshes():
    replay = list(panel.replay_cases())
    protocol = json.loads(panel.INTRINSIC.read_text())
    fresh = list(panel.fresh_cases(protocol))
    assert len(replay) == 18 and len(fresh) == 12
    old = {mesh for pair in DEFAULT_PAIRS for mesh in pair}
    old.update(mesh for pair, *_ in replay for mesh in pair)
    new = {mesh for pair, *_ in fresh for mesh in pair}
    assert new == protocol["assets"].keys()
    assert len(new) == 24 and new.isdisjoint(old)
    assert len({seed for _, seed, *_ in replay + fresh}) == 30
    assert all(n != m for _, _, (n, m), *_ in fresh)
    for i, ((a, b), *_) in enumerate(fresh):
        assert (a[:-1] == b[:-1]) == (i < 6)
        assert (a[-1] == b[-1]) == (6 <= i < 9)


@dataclass
class Quality:
    residual: float


@pytest.fixture
def mock_registration(monkeypatch):
    points = np.eye(3)
    faces = np.array([[0, 1, 2]])
    arrays = (points, faces, points, faces, points.copy())
    monkeypatch.setattr(panel, "registered", lambda *args: (*arrays, 1.0))
    initial = SimpleNamespace(
        src_to_dst=np.arange(3), forward=np.eye(3), selected_candidate="v1"
    )

    def register(x, f, y, g):
        assert x is y is points and f is g is faces
        return SimpleNamespace(method="intrinsic", correspondence=initial)

    def refine(matches, x, f, y, g):
        assert matches is initial and x is y is points and f is g is faces
        return SimpleNamespace(
            initial_quality=Quality(0.2), quality=Quality(0.2),
            changed=False, correspondence=matches, alternatives={},
        )

    monkeypatch.setattr(panel, "register_soft_nonrigid", register)
    monkeypatch.setattr(panel, "refine_with_geodesics", refine)
    return {
        "method": "intrinsic",
        "mesh_and_truth_sha256": hashlib.sha256(b"".join(a.tobytes() for a in arrays)).hexdigest(),
        "vertex": {"mean": 0.0, "median": 0.0, "pck10": 1.0},
        "position": {"mean": 0.0, "median": 0.0, "pck10": 1.0},
    }


def test_paired_scores_check_inputs_and_historical_baseline(tmp_path, mock_registration):
    case = (["src", "dst"], 99, [3, 3], {})
    old = mock_registration
    results = panel.run(tmp_path, [
        (*case, old), (*case, dict(old, mesh_and_truth_sha256="incorrect")),
        (*case, dict(old, position={"mean": 0.5})), (*case, None),
    ])
    valid, wrong_hash, drift, fresh = results["records"]
    assert valid["v1_verified"] and "v1_verified" not in fresh
    assert valid["initial_quality"] == valid["quality"] == {"residual": 0.2}
    assert wrong_hash["stage"] == "resampling" and "baseline" not in wrong_hash
    assert drift["stage"] == "verify_baseline" and "geodesic" not in drift
    summary = results["summary"]
    assert summary["planned"] == 4 and summary["completed"] == 2
    assert summary["changed"] == 0
    assert summary["baseline"] == summary["geodesic"]
    assert summary["geodesic"]["vertex"]["pck10"] == 1


def test_refinement_rejection_keeps_first_solve(monkeypatch, tmp_path, mock_registration):
    def fail(*args):
        raise ValueError("failed refinement")

    monkeypatch.setattr(panel, "refine_with_geodesics", fail)
    result = panel.run(tmp_path, [(["src", "dst"], 99, [3, 3], {}, None)])
    row, = result["records"]
    assert row["status"] == "rejected" and row["stage"] == "geodesic"
    assert row["baseline"]["position"]["mean"] == 0
    summary = result["summary"]
    assert summary["baseline_completed"] == summary["planned"] == 1
    assert summary["completed"] == 0
    assert summary["baseline"] == summary["geodesic"] == {}


def test_frozen_geodesic_results_match_protocol_and_keep_baselines():
    protocol = json.loads(panel.INTRINSIC.read_text())
    checked = json.loads((panel.HISTORY.parent / "soft_intrinsic_v2.json").read_text())
    assert checked["protocol_sha256"] == panel._sha256(panel.INTRINSIC)
    for group, inputs in (
        ("replay", panel.replay_cases()),
        ("fresh_resampling", panel.fresh_cases(protocol)),
    ):
        records = checked[group]["records"]
        assert checked[group]["summary"] == panel.aggregate(records)
        for row, (pair, seed, sizes, _, old) in zip(records, inputs, strict=True):
            assert (row["pair"], row["seed"], row["counts"]) == (pair, seed, sizes)
            if old is not None:
                assert row["mesh_and_truth_sha256"] == old["mesh_and_truth_sha256"]
                assert row["v1_verified"]
                panel._verify_baseline(row, old)
            if row["status"] == "completed":
                before = MapQuality(**row["initial_quality"])
                after = MapQuality(**row["quality"])
                scores = row["alternative_scores"]
                assert row["changed"] == (min(scores.values(), default=np.inf) < 0.95 * before.score)
                if row["changed"]:
                    assert after.score == pytest.approx(min(scores.values()))
                    assert scores[row["geodesic"]["selected_candidate"]] == pytest.approx(after.score)
                else:
                    assert before == after
                    assert row["geodesic"] == row["baseline"]
            else:
                assert row["stage"] and row["error"]
