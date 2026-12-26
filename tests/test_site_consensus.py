import json
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from benchmarks import benchmark_site_consensus as panel
from benchmarks import plot_precision_recall as plot


def test_predict_keeps_the_two_searches_separate_until_after_balancing(monkeypatch):
    pc = panel.pointcloud
    x, y = np.zeros((2, 3)), np.ones((2, 3))
    f, g = x[:, :1], y[:, :1]
    fit = SimpleNamespace(aligned_source=x + 2, aligned_target=y + 2)
    src, dst = ["out", "in"], ["out2", "in2"]
    calls = []

    def search(a, b, u, v, **kwargs):
        n = len(calls)
        assert kwargs["k"] == (256 if n >= 4 else 8)
        if n in (2, 3):
            # Only the short search receives extra coordinates.
            expected = np.column_stack((f, 2 * g)), np.column_stack((g, 2 * f))
        else:
            expected = f, g
        np.testing.assert_array_equal(u, expected[n % 2])
        np.testing.assert_array_equal(v, expected[1 - n % 2])
        calls.append(n)
        return n

    def expand(p, q, source, destination, **kwargs):
        assert (p, q, source, destination) == (0, 1, src, dst)
        assert kwargs["k"] == 256
        return 6, 7

    def supplement(p, q, a, b):
        assert (p, q, a, b) == (6, 7, 4, 5)
        return 8, 9

    def balance(p, q, source, destination, *, prior_power=1, **kwargs):
        assert (source, destination) == (src[1:], dst[1:])
        assert kwargs["mode"] == "occupancy" and kwargs["aligned_source"] is fit.aligned_source
        if (p, q) == (2, 3):
            assert prior_power == .5
            return csr_matrix([[.35, .45], [0, 0]])
        assert (p, q) == (8, 9) and prior_power == 1
        return csr_matrix([[.35, 0], [.5, 0]])

    monkeypatch.setattr(pc, "register_point_clouds", lambda *a, **k: SimpleNamespace(refine=lambda: fit))
    monkeypatch.setattr(pc, "match_point_features", search)
    monkeypatch.setattr(pc, "point_site_features", lambda *a, **k: (g, f))
    monkeypatch.setattr(pc, "expand_point_candidates", expand)
    monkeypatch.setattr(pc, "supplement_point_candidates", supplement)
    monkeypatch.setattr(pc, "point_site_weights", balance)
    original, current, rankings, edges = panel.predict(x, y, f, g, None, None, src, dst)
    assert original == (0, 1) and current == (2, 3)
    assert edges == {"short": 2, "wide": 2, "consensus": 3}
    np.testing.assert_array_equal(rankings["consensus"][0], [[0, 0]])
    np.testing.assert_allclose(rankings["consensus"][1], [.7 / (1.35 + np.sqrt(.225 * .25))])
    np.testing.assert_array_equal(rankings["peak"][0], rankings["consensus"][0])
    with pytest.raises(ValueError, match="populations"):
        panel.rank_searches(csr_matrix((3, 2)), csr_matrix((2, 3)))


def test_peak_changes_only_the_winner_weight_and_can_promote_a_one_search_pair():
    short = csr_matrix([[.6, .2], [.1, 0]])
    wide = csr_matrix([[.6, 0], [0, .9]])
    rankings, _ = panel.rank_searches(short, wide)
    np.testing.assert_array_equal(rankings["consensus"][0], [[0, 0], [1, 1]])
    pairs, scores = rankings["peak"]
    np.testing.assert_array_equal(pairs, [[1, 1], [0, 0]])
    strength = np.array([.9, .6])
    np.testing.assert_allclose(scores, 2 * strength / (1 + strength + np.sqrt(.1 * .05)))
    empty = csr_matrix((3, 2))
    rankings, _ = panel.rank_searches(empty, empty)
    assert rankings["peak"][0].shape == (0, 2) and rankings["peak"][1].size == 0


def test_curve_recovery_uses_fixed_subset_and_whole_ties(tmp_path):
    # Source 0 has a recovered pair, source 1 is missing from both short maps.
    # Source 2 has no assignment. Source 4 is outside the reference panel.
    i = np.array([3, 1, 2, 0])
    labels = np.array(["a", "b", "a", "b", "c"])
    original = (csr_matrix(np.eye(5)[[1, 0, 2, 3, 4]]),) * 2
    current = (csr_matrix(np.eye(5)[[0, 4, 2, 3, 1]]),) * 2
    pairs = np.array([[4, 4], [0, 0], [1, 1], [3, 2]])
    rankings = {
        "short": (pairs[:2], np.array([1., .76])),
        "wide": (pairs, np.array([1., .9, .8, .8])),
        "consensus": (pairs, np.array([1., .775, .775, .75])),
        "peak": (pairs, np.array([1., .85, .85, .75])),
    }
    groups = {
        key: panel.evaluate((i, i), labels, original, current, rankings, key, tmp_path / "tables")
        for key in (*plot.SITE_GROUPS, "morphology_all")
    }
    result = groups["morphology_all"]
    assert result["missing"] == 2 and result["recovered"] == 1
    assert result["wide"]["at_precision"]["0.9"]["correct"] == 1
    assert result["paired_bootstrap"]["types"] == 2
    assert result["paired_bootstrap"]["peak_minus_consensus"]["average_precision"] == [0, 0]
    row = result["consensus"]
    assert row["accepted_missing"] == 2 and row["accepted_recovered"] == 1
    assert row["average_precision"] == pytest.approx(.5)
    assert row["at_precision"]["0.95"]["recovered"] == 1
    assert row["at_precision"]["0.95"]["correct"] == 2
    report = {"cutoff": panel.expansion.CUTOFF, "groups": groups}
    (tmp_path / "site_consensus.json").write_text(json.dumps(report))
    plot.main([str(tmp_path), "--site-consensus"])
    svg = ElementTree.parse(tmp_path / "site-consensus.svg")
    assert len(svg.findall(".//{*}polyline")) == 4
    html = (tmp_path / "site-consensus.html").read_text()
    data, _ = json.JSONDecoder().raw_decode(html.split("const data=")[1])
    group = data["morphology_all"]
    assert group["old"][:2] == [3, 2] and group["short"]["775"] == [0, 0]
    assert group["steps"]["775"] == [2, 2] and group["steps"]["776"] == [0, 0]
    assert group["peak"]["776"] == [2, 2]
    with pytest.raises(SystemExit):
        panel.main(["--data", str(tmp_path), "--output", str(tmp_path / panel.sites.SOURCE_SITES)])


def test_published_comparators_reproduce_both_individual_searches():
    root = panel.ROOT / "docs" / "_data"
    short = json.loads((root / "site_prior.json").read_text())
    wide = json.loads((root / "assignment.json").read_text())
    new = json.loads((root / "site_consensus.json").read_text())
    assert new["files"] == short["files"] == wide["files"]
    assert new["population_edges"]["short"] == short["population_edges"]
    assert new["population_edges"]["wide"] == wide["population_edges"]["expanded"]
    assert new["groups"].keys() == short["groups"].keys() == wide["groups"].keys()
    for key, group in new["groups"].items():
        baseline = short["groups"][key]
        expanded = wide["groups"][key]
        assert group["eligible"] == baseline["eligible"] == expanded["eligible"]
        assert group["recovered"] == baseline["recovered"]
        assert group["missing"] == group["eligible"] - expanded["original"]["reciprocal"]
        for metric in ("accepted", "correct", "proposed"):
            assert group["short"][metric] == baseline["softened"][metric]
            assert group["wide"][metric] == expanded["assignment"][metric]
        assert group["short"]["assigned_recovered"] == baseline["softened"]["assigned_recovered"]
        assert group["wide"]["assigned_missing"] == expanded["assignment"]["added_ranked"]
        assert group["wide"]["accepted_missing"] == expanded["assignment"]["added_accepted"]
        assert group["short"]["average_precision"] == pytest.approx(baseline["softened"]["average_precision"])
        wide_ap = expanded["curves"]["assignment"]["average_precision"]
        assert group["wide"]["average_precision"] == pytest.approx(wide_ap)
        for metric in ("assigned", "proposed", "assigned_missing", "assigned_recovered"):
            assert group["consensus"][metric] == group["peak"][metric]
        for name in ("short", "wide", "consensus", "peak"):
            row = group[name]
            assert row["accepted_recovered"] <= row["assigned_recovered"] <= group["recovered"]
            assert row["assigned_recovered"] <= row["assigned_missing"] <= group["missing"]
            assert row["correct"] <= row["assigned"] <= row["proposed"] <= group["eligible"]
