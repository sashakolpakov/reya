import csv
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import benchmark_site_transfer as panel


def test_whole_score_ties_and_unproposed_sources_count_in_recall(tmp_path):
    reference = np.array([3, 0, 4, 1]), np.array([6, 4, 0, 3])
    # Source 2 is outside the reference. Source 1 has the wrong target and
    # source 4 makes no proposal. Both misses count against recall.
    pairs = np.array([[2, 0], [0, 4], [1, 7], [3, 6]])
    scores = np.array([3, 1, 0, 0]) + panel.CUTOFF
    rankings = {
        "previous": (pairs, np.array([19, 18, 18, 17])),
        "sites": (pairs[::-1], scores[::-1]),
    }
    report = panel.evaluate(reference, rankings, "test", tmp_path)
    assert report["eligible"] == 4
    assert report["previous"] == {"accepted": 2, "correct": 1, "precision": 0.5, "recall": 0.25}
    assert report["sites"] == {"accepted": 3, "correct": 2, "precision": 2 / 3, "recall": 0.5}
    curve = report["curves"]["sites"]
    assert curve["average_precision"] == pytest.approx((1 + 2 / 3) / 4)
    assert set(curve["at_precision"]) == {"0.8", "0.85", "0.9", "0.91", "0.95"}
    assert all(point["recall"] == 0.25 for point in curve["at_precision"].values())
    assert curve["at_previous_precision"]["recall"] == 0.5
    assert curve["at_previous_recall"]["precision"] == 1
    with (tmp_path / "test-sites.csv").open() as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["score", "accepted", "correct", "precision", "recall"]
        rows = list(reader)
    assert [int(row["accepted"]) for row in rows] == [1, 3]
    assert float(rows[-1]["score"]) == panel.CUTOFF


def test_precision_floors_allow_later_recovery_and_no_previous_acceptances():
    i = np.arange(10)
    pairs = np.column_stack((i, i))
    pairs[1, 1] = 10
    rankings = {
        "previous": (np.empty((0, 2), int), np.empty(0)),
        "sites": (pairs, np.arange(10, 0, -1.0)),
    }
    result = panel.evaluate((i, i), rankings, "test")
    assert result["previous"]["precision"] is None
    assert result["curves"]["previous"]["average_precision"] == 0
    assert result["curves"]["previous"]["at_precision"]["0.8"] is None
    assert "at_previous_precision" not in result["curves"]["sites"]
    floors = result["curves"]["sites"]["at_precision"]
    assert floors["0.9"]["recall"] == 0.9
    assert floors["0.91"]["recall"] == 0.1


def test_both_rankings_receive_independent_population_maps(monkeypatch):
    x, y = np.zeros((5, 3)), np.ones((7, 3))
    f, g, left, right, p, q = (object() for _ in range(6))
    source, target = (object(), object()), (object(), object())
    fit = SimpleNamespace(aligned_source=x + 2, aligned_target=y + 4)

    def register(a, b, *, orientation, k):
        assert a is x and b is y and orientation == "either" and k == 8
        return SimpleNamespace(refine=lambda: fit)

    def match(a, b, u, v, *, source_graph, target_graph, k):
        assert k == 8
        if a is fit.aligned_source:
            assert b is y and (u, v, source_graph, target_graph) == (f, g, left, right)
            return p
        assert a is fit.aligned_target and b is x
        assert (u, v, source_graph, target_graph) == (g, f, right, left)
        return q

    def sites(forward, backward, a, b, *, spacing, aligned_source, target):
        assert aligned_source is fit.aligned_source and target is y and spacing == panel.SPACING
        return forward, backward, a, b

    monkeypatch.setattr(panel.pointcloud, "register_point_clouds", register)
    monkeypatch.setattr(panel.pointcloud, "match_point_features", match)
    monkeypatch.setattr(panel.pointcloud, "rank_point_pairs", lambda *args: args)
    monkeypatch.setattr(panel.pointcloud, "rank_point_sites", sites)
    result, maps = panel.predict(x, y, f, g, left, right, source, target)
    assert maps == (p, q)
    assert result["previous"] == (p, q, left, right)
    assert result["sites"] == (p, q, source[1:], target[1:])
    assert result["outgoing"] == (p, q, source[:1], target[:1])
    assert result["both"] == (p, q, source, target)


def test_type_split_is_exhaustive_and_runs_after_ranking(tmp_path, monkeypatch):
    x, y = np.zeros((5, 3)), np.ones((6, 3))
    src = panel.fw.Somata(x, np.array(["D", "A", "A", "D", "E"]), None, np.arange(5))
    dst = panel.fw.Somata(y, np.array(["A", "D", "D", "A", "E", ""]), None, np.arange(6))
    i, j = np.array([3, 1, 0, 2]), np.array([2, 0, 1, 3])
    log = []

    def predict(a, b, *args):
        assert a is x and b is y
        log.append("ranked")
        # Only the two D cells are proposed. The fixed digest puts D in
        # development and A in reserve, regardless of row order.
        proposal = (np.array([[0, 1], [3, 2]]), np.array([20.0, 18.0]))
        forward = np.eye(5, 6)[[1, 0, 3, 2, 4]]
        return {"previous": proposal, "sites": proposal}, (forward, forward.T)

    def proxies(path, source, target):
        assert log == ["ranked"]
        assert path == tmp_path / panel.cross.NBLAST
        return i, j

    def sites(path, ids):
        return (np.array([0, 1, 1]), np.zeros((3, 3))), (np.array([0, 2]), np.zeros((2, 3)))

    monkeypatch.setattr(panel.panel, "inputs", lambda *a, **k: [None] * 5)
    monkeypatch.setattr(panel.fw, "load", lambda *a, **k: (None, src))
    monkeypatch.setattr(panel.hb, "load", lambda path: dst)
    monkeypatch.setattr(panel.syn, "load_features", lambda *a, **k: [None] * 5)
    monkeypatch.setattr(panel.panel, "descriptors", lambda *a: (None, None))
    monkeypatch.setattr(panel.flywire_sites, "load", sites)
    monkeypatch.setattr(panel.hemibrain_sites, "load", sites)
    monkeypatch.setattr(panel, "predict", predict)
    monkeypatch.setattr(panel.morphology, "morphology_pairs", proxies)
    monkeypatch.setattr(panel.columns, "column_pairs", lambda *a: (i[:1], j[:1]))
    monkeypatch.setattr(panel, "version", lambda name: "test")
    report = panel.benchmark(tmp_path, tmp_path / "tables")
    groups = report["groups"]
    assert groups["morphology_development"]["previous"]["correct"] == 2
    assert groups["morphology_reserved"]["previous"]["accepted"] == 0
    assert groups["morphology_all"]["eligible"] == 4
    assert groups["morphology_all"]["type_count"] == 2
    assert groups["morphology_development"]["candidate_coverage"]["reciprocal"] == 2
    assert groups["singleton"]["eligible"] == groups["columns"]["eligible"] == 1
    assert len(list((tmp_path / "tables").glob("*.csv"))) == 10
    assert report["site_coverage"]["source"] == {
        "outgoing": {"sites": 3, "cells": 2}, "incoming": {"sites": 2, "cells": 2},
        "both": 1, "either": 3,
    }


def test_candidate_coverage_counts_only_reference_edges_in_sparse_maps():
    from scipy.sparse import csr_matrix

    i, j = np.arange(4), np.arange(1, 5)
    p = csr_matrix((np.ones(4), (i, [1, 2, 0, 0])), shape=(4, 5))
    q = csr_matrix((np.ones(5), (np.arange(5), [1, 0, 3, 2, 2])), shape=(5, 4))
    assert panel.candidate_coverage((i, j), p, q) == {
        "forward": 2, "backward": 2, "either": 3, "reciprocal": 1,
    }


@pytest.mark.parametrize("name", [panel.SOURCE_SITES, panel.TARGET_SITES])
def test_site_inputs_protected_from_output(tmp_path, name):
    with pytest.raises(SystemExit):
        panel.main(["--data", str(tmp_path), "--output", str(tmp_path / name)])


def test_site_report_replays_previous_counts_and_partitions_types():
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "docs/_data"
    previous = json.loads((path / "cross_precision.json").read_text())
    current = json.loads((path / "site_transfer.json").read_text())
    groups = current["groups"]
    assert current["spacing_um"] == panel.SPACING
    assert current["cutoffs"] == {"previous": panel.pr.CUTOFF, "sites": panel.CUTOFF}
    for key, scores in previous["scores"].items():
        sample = groups["morphology_all" if key == "morphology" else key]
        assert sample["eligible"] == scores["cutoff"]["eligible"]
        assert sample["previous"]["correct"] == scores["cutoff"]["hits"]
        assert sample["previous"]["accepted"] == scores["cutoff"]["proposed"]
        assert sample["curves"]["previous"]["average_precision"] == pytest.approx(
            scores["ranked"]["average_precision"]
        )
    development, reserved, pooled = (groups["morphology_" + g] for g in ("development", "reserved", "all"))
    assert development["eligible"] + reserved["eligible"] == pooled["eligible"]
    assert development["type_count"] + reserved["type_count"] == pooled["type_count"]
    for key, count in pooled["candidate_coverage"].items():
        assert development["candidate_coverage"][key] + reserved["candidate_coverage"][key] == count
    for method in ("previous", "sites", "outgoing", "both"):
        for key in ("accepted", "correct"):
            assert development[method][key] + reserved[method][key] == pooled[method][key]
        for group in groups.values():
            point = group[method]
            assert 0 <= point["correct"] <= point["accepted"] <= group["eligible"]
            assert point["recall"] == point["correct"] / group["eligible"]
            if point["accepted"]:
                assert point["precision"] == point["correct"] / point["accepted"]
            curve = group["curves"][method]
            assert curve["all"]["correct"] <= group["candidate_coverage"]["reciprocal"]
            assert 0 <= curve["average_precision"] <= curve["all"]["recall"] <= 1
