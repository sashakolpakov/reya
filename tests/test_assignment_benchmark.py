import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from benchmarks import benchmark_assignment as panel


def test_assignment_reuses_combined_maps_and_incoming_sites(monkeypatch):
    args = tuple(object() for _ in range(6)) + (("out", "in"), ("out2", "in2"))
    original, wide, baseline = (object() for _ in range(3))
    before = (np.array([[0, 1]]), np.array([.5]))
    revised = (np.array([[0, 0]]), np.array([.6]))
    expanded = object(), object()
    aligned = object()

    def predict(*inputs, supplement):
        assert inputs == args and supplement is True
        return {"previous": before, "sites": baseline}, original, expanded, wide

    def register(x, y, *, orientation, k):
        assert (x, y) == args[:2] and orientation == "either" and k == panel.sites.fw.K
        return SimpleNamespace(refine=lambda: SimpleNamespace(aligned_source=aligned))

    def rank(p, q, source, target_sites, *, spacing, aligned_source, target, mode):
        assert (p, q) == expanded
        assert source == ("in",) and target_sites == ("in2",)
        assert aligned_source is aligned and target is args[1]
        assert spacing == panel.sites.SPACING and mode == "occupancy"
        return revised

    monkeypatch.setattr(panel.expansion, "predict", predict)
    monkeypatch.setattr(panel.pointcloud, "register_point_clouds", register)
    monkeypatch.setattr(panel.pointcloud, "rank_point_sites", rank)
    rankings, *maps = panel.predict(*args)
    assert maps == [original, expanded, wide]
    assert rankings["sites"] is baseline and rankings["assignment"] is revised
    np.testing.assert_array_equal(rankings["protected"][0], before[0])
    np.testing.assert_array_equal(rankings["protected"][1], before[1])


def test_protection_blocks_both_conflicts_and_keeps_scores_on_agreement():
    previous = np.array([[2, 2], [0, 0], [3, 3]]), np.array([.9, .5, .49])
    revised = np.array([[0, 1], [1, 0], [3, 4], [2, 2]]), np.array([.8, .7, .6, .3])
    pairs, values = panel.protect_prior(previous, revised)
    np.testing.assert_array_equal(pairs, [[3, 4], [0, 0], [2, 2]])
    np.testing.assert_array_equal(values, [.6, .5, .3])
    empty = np.empty((0, 2), dtype=int), np.empty(0)
    np.testing.assert_array_equal(panel.protect_prior(empty, revised)[0], revised[0])
    np.testing.assert_array_equal(panel.protect_prior(previous, empty)[0], previous[0][:2])


def test_assignment_report_tracks_added_agreements_and_uses_all_eligible_sources(monkeypatch, tmp_path):
    src = SimpleNamespace(xyz=np.zeros((6, 3)), cell_type=np.array(list("AABBCC")))
    reference = np.arange(5)
    lineage = np.array([2, 5])
    monkeypatch.setattr(panel.sites, "references", lambda *args: {"morphology_all": (reference,) * 2})
    monkeypatch.setattr(panel.flywire_lineage, "lineage_pairs", lambda *args: (lineage,) * 2)
    monkeypatch.setattr(panel.sites.fw, "environment", lambda path: {"runner": path.name})
    monkeypatch.setattr(panel, "version", lambda name: "test")
    # Source 1 has only forward support initially. Source 4 has no assignment.
    original = csr_matrix(np.eye(6)), csr_matrix(np.diag([1, 0, 0, 0, 1, 1]))
    combined = (csr_matrix(np.ones((6, 6)) / 6),) * 2
    rankings = {
        "sites": (np.array([[0, 0], [1, 2], [2, 1], [3, 3]]), np.array([.9, .8, .8, .5])),
        "assignment": (np.array([[0, 0], [1, 1], [2, 4], [3, 3], [5, 5]]),
                       np.array([.9, .775, .775, .5, 1.])),
    }
    rankings["protected"] = panel.protect_prior(rankings["sites"], rankings["assignment"])
    result = panel.report(None, tmp_path, None, None, src, src, (rankings, original, combined, original))
    assert result["cutoffs"] == {"sites": .775, "assignment": .775, "protected": .775}
    assert result["protected_minimum"] == .5
    assert "benchmark_candidate_expansion.py" in result["helpers_sha256"]
    group = result["groups"]["morphology_all"]
    assert group["eligible"] == 5 and group["type_count"] == 3
    assert group["added"] == 3 and group["lost"] == 0
    assert group["sites"]["added_ranked"] == 1 and group["sites"]["added_accepted"] == 0
    assert group["assignment"] == {
        "ranked": 3, "proposed": 4, "added_ranked": 2, "added_accepted": 1,
        "accepted": 3, "correct": 2, "precision": 2 / 3, "recall": 2 / 5,
    }
    assert group["curves"]["assignment"]["at_precision"]["0.9"]["accepted"] == 1
    assert group["curves"]["assignment"]["at_previous_precision"]["accepted"] == 4
    for name in ("sites", "assignment"):
        with (tmp_path / f"morphology_all-{name}.csv").open() as stream:
            assert [int(row["accepted"]) for row in csv.DictReader(stream)] == [1, 3, 4]
    other = result["groups"]["lineage_other_sources"]
    assert result["groups"]["lineage"]["eligible"] == 2 and other["eligible"] == 1
    assert other["sites"]["precision"] is None and other["assignment"]["correct"] == 1


def test_output_cannot_replace_inputs(tmp_path):
    with pytest.raises(SystemExit):
        panel.main(["--data", str(tmp_path), "--output", str(tmp_path / panel.sites.TARGET_SITES)])


def test_recorded_comparison_replays_the_same_combined_search():
    data = panel.ROOT / "docs" / "_data"
    old = json.loads((data / "expansion_supplement.json").read_text())
    new = json.loads((data / "assignment.json").read_text())
    for key in ("files", "population_edges", "source_count", "target_count"):
        assert old[key] == new[key]
    for name, previous in old["groups"].items():
        group = new["groups"][name]
        for key in ("eligible", "added", "lost", "expanded"):
            assert group[key] == previous[key]
        for key in ("added_ranked", "added_accepted"):
            assert group["sites"][key] == previous[key]
        assert group["curves"]["sites"]["average_precision"] == pytest.approx(
            previous["curves"]["sites"]["average_precision"], abs=1e-12,
        )
        for method in new["cutoffs"]:
            row = group[method]
            assert row["added_accepted"] <= row["added_ranked"] <= group["added"]
            assert row["correct"] <= row["ranked"] <= row["proposed"] <= group["eligible"]
