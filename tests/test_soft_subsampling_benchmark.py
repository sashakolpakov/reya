import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import benchmark_soft_subsampling as panel
from benchmarks.benchmark_soft_correspondence import DEFAULT_PAIRS


def test_subsampling_protocol_keeps_all_v2_pairs_and_separates_new_inputs():
    replay = list(panel.replay_cases())
    protocol = json.loads(panel.PROTOCOL.read_text())
    fresh = list(panel.v2.fresh_cases(protocol))
    assert len(replay) == 30 and len(fresh) == 10
    old = {mesh for pair in DEFAULT_PAIRS for mesh in pair}
    old.update(mesh for pair, *_ in replay for mesh in pair)
    new = {mesh for pair, *_ in fresh for mesh in pair}
    assert len(new) == 20 and new.isdisjoint(old)
    assert new == protocol["assets"].keys()
    assert len({seed for _, seed, *_ in replay + fresh}) == 40
    for i, ((a, b), _, (n, m), *_) in enumerate(fresh):
        assert n != m
        assert (a[:-1] == b[:-1]) == (i < 2)
        assert (a[-1] == b[-1]) == (2 <= i < 4)


def test_subsampling_replay_checks_inputs_and_both_geodesic_scores(tmp_path, monkeypatch):
    x = np.eye(3)
    f = np.array([[0, 1, 2]])
    arrays = (x, f, x, f, x.copy())
    monkeypatch.setattr(panel.v2, "registered", lambda *args: (*arrays, 1.0))

    def register(a, b, c, d):
        assert a is c is x and b is d is f
        return SimpleNamespace(method="intrinsic", correspondence="initial")

    def refine(initial, a, b, c, d):
        assert initial == "initial" and a is c is x and b is d is f
        baseline = SimpleNamespace(
            src_to_dst=np.arange(3), forward=x, selected_candidate="geodesic",
        )
        final = SimpleNamespace(
            src_to_dst=np.arange(3)[::-1], forward=x[::-1], selected_candidate="other",
        )
        return SimpleNamespace(
            geodesic=SimpleNamespace(correspondence=baseline), correspondence=final,
            votes={"other": np.int64(3)}, scores={"other": 0.1}, changed=True,
        )

    monkeypatch.setattr(panel, "register_soft_nonrigid", register)
    monkeypatch.setattr(panel, "refine_with_subsampling", refine)
    case = (["src", "dst"], 10, [3, 3], {})
    metrics = {"mean": 0.0, "median": 0.0, "pck10": 1.0}
    old = {
        "mesh_and_truth_sha256": hashlib.sha256(b"".join(a.tobytes() for a in arrays)).hexdigest(),
        "geodesic": {"vertex": metrics, "position": metrics},
        "method": "intrinsic",
    }
    drift = dict(metrics, median=0.25)
    result = panel.run(tmp_path, [
        (*case, old), (*case, dict(old, mesh_and_truth_sha256="bad")),
        (*case, dict(old, geodesic={"vertex": drift, "position": metrics})),
        (*case, dict(old, geodesic={"vertex": metrics, "position": drift})),
        (*case, None),
    ])
    replay, wrong, hard, soft, fresh = result["records"]
    assert replay["v2_verified"] and "v2_verified" not in fresh
    assert wrong["stage"] == "resampling"
    assert hard["stage"] == soft["stage"] == "verify_v2"
    assert replay["votes"] == {"other": 3}
    assert replay["scores"] == {"other": 0.1}
    summary = result["summary"]
    assert summary["planned"] == 5 and summary["completed"] == summary["changed"] == 2
    assert summary["geodesic"]["vertex"]["pck10"] == 1
    assert summary["subsampling"]["position"]["pck10"] == pytest.approx(1 / 3)
    json.dumps(result, allow_nan=False)


def test_all_rejected_subsampling_cases_do_not_contribute_accuracy():
    assert panel.aggregate([{"status": "rejected"}]) == {
        "planned": 1, "completed": 0, "changed": 0, "intrinsic": 0,
        "geodesic": {}, "subsampling": {},
    }


def test_checked_subsampling_report_preserves_all_cases_and_votes():
    protocol = json.loads(panel.PROTOCOL.read_text())
    report = json.loads((panel.HISTORY.parent / "soft_subsampling_v3.json").read_text())
    assert report["protocol_sha256"] == panel._sha256(panel.PROTOCOL)
    for group, cases in (
        ("replay", panel.replay_cases()),
        ("fresh_resampling", panel.v2.fresh_cases(protocol)),
    ):
        records = report[group]["records"]
        assert report[group]["summary"] == panel.aggregate(records)
        for row, (pair, seed, sizes, _, old) in zip(records, cases, strict=True):
            assert (row["pair"], row["seed"], row["counts"]) == (pair, seed, sizes)
            if row["status"] != "completed":
                assert row["stage"] and row["error"]
                continue
            if old is not None:
                assert row["mesh_and_truth_sha256"] == old["mesh_and_truth_sha256"]
                assert row["v2_verified"]
                panel._verify(row, old)
            votes, scores = row["votes"], row["scores"]
            assert votes.keys() == scores.keys()
            assert all(0 <= count <= 9 for count in votes.values())
            base = row["geodesic"]["selected_candidate"]
            if scores:
                assert votes[base] == 0
                winner = min(scores, key=scores.get)
                assert row["changed"] == (votes[winner] >= 8 and scores[winner] < 0.97 * scores[base])
            if row["changed"]:
                assert row["subsampling"]["selected_candidate"] == min(scores, key=scores.get)
            else:
                assert row["geodesic"] == row["subsampling"]
