import json
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from benchmarks import benchmark_site_prior as panel
from benchmarks import plot_precision_recall as plot


def test_site_rankings_reuse_the_enriched_maps_and_incoming_channel(monkeypatch):
    pc = panel.pointcloud
    x, y = np.zeros((2, 3)), np.ones((2, 3))
    a, b = np.zeros((2, 1)), np.ones((2, 1))
    fit = SimpleNamespace(aligned_source=x + 1, aligned_target=y + 1)
    left, right = object(), object()
    src, dst = ["out", "in"], ["out2", "in2"]
    p, q, u, v = (csr_matrix(np.eye(2)) for _ in range(4))
    calls = []

    def search(s, t, f, g, **kwargs):
        k = len(calls)
        assert kwargs["k"] == 8
        expected = [a, b] if k < 2 else [np.column_stack((a, 2 * b)), np.column_stack((b, 2 * a))]
        np.testing.assert_array_equal(f, expected[k % 2])
        np.testing.assert_array_equal(g, expected[1 - k % 2])
        calls.append((s, t))
        return (p, q, u, v)[k]

    def features(forward, reverse, source_sites, target_sites, **kwargs):
        assert forward is p and reverse is q
        assert source_sites is src and target_sites is dst
        return b, a

    def rank(forward, reverse, source_sites, target_sites, **kwargs):
        assert forward is u and reverse is v
        assert source_sites == ["in"] and target_sites == ["in2"]
        assert kwargs["aligned_source"] is fit.aligned_source
        assert kwargs["target"] is y and kwargs["mode"] == "occupancy"
        return kwargs["prior_power"]

    def scores(forward, reverse, l, r):
        assert forward is u and reverse is v and (l, r) == (left, right)
        return np.arange(2), np.arange(2), np.zeros(2)

    monkeypatch.setattr(pc, "register_point_clouds", lambda *a, **k: SimpleNamespace(refine=lambda: fit))
    monkeypatch.setattr(pc, "match_point_features", search)
    monkeypatch.setattr(pc, "point_site_features", features)
    monkeypatch.setattr(pc, "rank_point_pairs", scores)
    monkeypatch.setattr(pc, "rank_point_sites", rank)
    monkeypatch.setattr(panel, "_pair_scores", scores)
    _, _, rankings, matrix = panel.predict(x, y, a, b, left, right, src, dst)
    assert len(calls) == 4 and matrix.nnz == 2
    assert rankings["occupancy"] == 1 and rankings["softened"] == .5


def test_conflicts_compare_only_stronger_edges_and_count_both_endpoints_once():
    # Four reference edges on the diagonal. The first three lose to
    # stronger choices at one or both endpoints. The fourth wins.
    scores = csr_matrix(np.diag([0., 9., -1., 18., 0.]))
    pairs = np.array([[0, 2], [2, 1], [3, 3], [1, 4]])
    ids = np.arange(4)
    graph = pairs, np.array([13., 12., 18., 7.])
    assert panel.conflicts(ids, ids, scores, graph) == {
        "above_cutoff_before_assignment": 1, "blocked_source_only": 1,
        "blocked_target_only": 1, "blocked_both": 1,
    }
    assert not any(panel.conflicts(ids[:0], ids[:0], scores, graph).values())


def test_report_and_explorer_separate_recovery_from_filtering(tmp_path):
    old, new = csr_matrix(np.eye(4)[[1, 0, 2, 3]]), csr_matrix(np.eye(4))
    pairs = np.array([[3, 3], [0, 0], [1, 1]])
    ref = np.arange(3)
    rankings = {
        "graph": (pairs, np.array([19., 18., 3.])),
        "occupancy": (pairs, np.array([1., .9, .8])),
        "softened": (pairs, np.array([1., .775, .775])),
    }
    groups = {}
    for key in (*plot.SITE_GROUPS, "morphology_all", "lineage"):
        groups[key] = panel.evaluate(
            (ref, ref), (old, old), (new, new), rankings, new, key, tmp_path / "tables",
        )
    row = groups["morphology_all"]
    assert row["recovered"] == 2
    assert row["graph"]["assigned_recovered"] == 2 and row["graph"]["accepted_recovered"] == 1
    assert row["softened"]["average_precision"] == pytest.approx(2 / 3)
    assert row["softened"]["at_precision"]["0.9"]["correct"] == 2
    data = {"groups": groups, "population_edges": 4, "cutoffs": panel.CUTOFFS}
    (tmp_path / "site_prior.json").write_text(json.dumps(data))
    plot.main([str(tmp_path), "--site-prior"])
    chart = ElementTree.parse(tmp_path / "site-prior.svg")
    assert len(chart.findall(".//{*}polyline")) == 4
    html = (tmp_path / "site-prior.html").read_text()
    assert "Softened occupancy" in html and "Reset to 0.775" in html
    slider, _ = json.JSONDecoder().raw_decode(html.split("const data=")[1])
    for group in slider.values():
        assert group["old"][:2] == [1, 1]
        assert group["steps"]["775"] == [2, 2] and group["steps"]["776"] == [0, 0]
        assert group["occupancy"]["801"] == [1, 1]
    with pytest.raises(SystemExit):
        panel.main(["--data", str(tmp_path), "--output", str(tmp_path / panel.sites.SOURCE_SITES)])


def test_published_prior_study_reproduces_graph_baseline_and_candidate_support():
    data = panel.ROOT / "docs" / "_data"
    old = json.loads((data / "site_coordinates.json").read_text())
    new = json.loads((data / "site_prior.json").read_text())
    for key in ("files", "k", "spacing_um", "feature_multiplier"):
        assert new[key] == old[key]
    for key, group in new["groups"].items():
        previous = old["comparisons"]["across"]["groups"][key]["boundary"]
        assert group["reciprocal"] == previous["reciprocal"]
        assert group["recovered"] == previous["gained"]
        assert group["graph"]["assigned_recovered"] == previous["added_assigned"]
        for name in ("accepted", "correct", "assigned", "proposed", "average_precision"):
            assert group["graph"][name] == pytest.approx(previous[name])
        for name in new["cutoffs"]:
            row = group[name]
            assert row["accepted_recovered"] <= row["assigned_recovered"] <= group["recovered"]
            assert row["correct"] <= row["assigned"] <= group["reciprocal"] <= group["eligible"]
