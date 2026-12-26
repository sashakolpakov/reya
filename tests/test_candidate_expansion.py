import csv
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from benchmarks import benchmark_candidate_expansion as panel


def test_breakdown_separates_new_candidates_from_new_agreements(tmp_path):
    # All four reference edges are diagonal. The second pair was one-sided,
    # the third and fourth absent. The new ranking omits the fourth pair.
    i = np.arange(4)
    p = np.eye(5)[[0, 1, 3, 4, 2]]
    q = np.eye(5)[[0, 2, 3, 4, 1]]
    initial = (csr_matrix(p), csr_matrix(q))
    extended = (csr_matrix(np.ones((5, 5)) / 5),) * 2
    rankings = {
        "previous": (np.array([[0, 0], [2, 3]]), np.array([1., .5])),
        "sites": (np.array([[0, 0], [1, 1], [2, 2], [4, 4]]),
                  np.array([1., panel.CUTOFF, .3, .8])),
    }
    result = panel.evaluate((i, i), rankings, initial, extended, initial, "example", tmp_path)
    assert result["original"]["reciprocal"] == 1
    assert result["original"]["either"] == 2
    assert result["expanded"]["reciprocal"] == 4
    assert result["lost"] == 0
    assert result["added"] == 3
    assert result["added_ranked"] == 2
    assert result["added_accepted"] == 1
    assert result["sites"]["recall"] == .5
    assert result["same_cutoff"]["correct"] == 1
    assert result["curves"]["sites"]["average_precision"] == .75
    with (tmp_path / "example-sites.csv").open() as stream:
        assert [int(row["correct"]) for row in csv.DictReader(stream)] == [1, 2, 3]


def test_coverage_can_improve_without_recovering_assignments():
    i = np.arange(3)
    original = (csr_matrix(np.roll(np.eye(3), 1, axis=1)),) * 2
    wider = (csr_matrix(np.eye(3)),) * 2
    empty = np.empty((0, 2), dtype=int), np.empty(0)
    rankings = {"previous": empty, "sites": empty}
    result = panel.evaluate((i, i), rankings, original, wider, wider, "example")
    assert result["added"] == 3 and result["added_ranked"] == result["added_accepted"] == 0
    assert result["sites"]["precision"] is None
    assert result["curves"]["sites"]["average_precision"] == 0


@pytest.mark.parametrize("name", [panel.sites.SOURCE_SITES, panel.sites.TARGET_SITES])
def test_output_cannot_replace_the_pinned_tables(tmp_path, name):
    with pytest.raises(SystemExit):
        panel.main(["--data", str(tmp_path), "--output", str(tmp_path / name)])


def test_published_expansion_replays_original_support_and_scores():
    data = Path(__file__).resolve().parents[1] / "docs" / "_data"
    before = json.loads((data / "site_transfer.json").read_text())
    after = json.loads((data / "expansion.json").read_text())
    assert before["files"] == after["files"]
    assert after["cutoffs"] == {"previous": panel.sites.CUTOFF, "sites": panel.CUTOFF}
    assert after["expansion_k"] == after["wide_graph_k"] == panel.K
    groups = after["groups"]
    for name, original in before["groups"].items():
        group = groups[name]
        assert group["eligible"] == original["eligible"]
        assert group["original"] == original["candidate_coverage"]
        assert group["previous"] == original["sites"]
        assert group["curves"]["previous"]["average_precision"] == pytest.approx(
            original["curves"]["sites"]["average_precision"]
        )
    for group in groups.values():
        assert group["lost"] == 0
        assert group["expanded"]["reciprocal"] == group["expanded"]["either"]
        assert group["original"]["reciprocal"] + group["added"] == group["expanded"]["reciprocal"]
        assert 0 <= group["added_accepted"] <= group["added_ranked"] <= group["added"]
        assert group["added_accepted"] <= group["sites"]["correct"]
        assert group["sites"]["correct"] <= group["curves"]["sites"]["all"]["correct"]
        assert group["curves"]["sites"]["all"]["correct"] <= group["expanded"]["reciprocal"]
    for key in ("eligible", "type_count", "added", "added_ranked", "added_accepted"):
        assert groups["morphology_all"][key] == sum(
            groups["morphology_" + group][key] for group in ("development", "reserved")
        )


@pytest.mark.parametrize("supplement", [False, True])
def test_population_search_uses_wide_edges_only_on_request(supplement, monkeypatch):
    from types import SimpleNamespace

    x, y = np.zeros((4, 3)), np.ones((6, 3))
    fit = SimpleNamespace(aligned_source=x + 3, aligned_target=y - 3)
    left, right, f, g = (object() for _ in range(4))
    src, dst = (1, 2), (3, 4)
    narrow = (object(), object())
    wide = (object(), object())
    sites = (object(), object())
    union = (object(), object())

    def match(a, b, u, v, *, k, source_graph, target_graph):
        assert k in (panel.sites.fw.K, panel.K)
        maps = wide if k == panel.K else narrow
        if a is fit.aligned_source:
            assert b is y and u is f and v is g and source_graph is left and target_graph is right
            return maps[0]
        assert a is fit.aligned_target and b is x and u is g and v is f
        assert source_graph is right and target_graph is left
        return maps[1]

    def expand(p, q, a, b, **options):
        assert (p, q) == narrow and a == src and b == dst
        assert options["k"] == panel.K and options["spacing"] == panel.sites.SPACING
        return sites

    def combine(*maps):
        assert supplement and maps == (*sites, *wide)
        return union

    def score(p, q, a, b, **options):
        assert a == (2,) and b == (4,)
        assert options["aligned_source"] is fit.aligned_source and options["target"] is y
        return p, q

    pc = panel.pointcloud
    monkeypatch.setattr(pc, "register_point_clouds", lambda *a, **kw: SimpleNamespace(refine=lambda: fit))
    monkeypatch.setattr(pc, "match_point_features", match)
    monkeypatch.setattr(pc, "expand_point_candidates", expand)
    monkeypatch.setattr(pc, "supplement_point_candidates", combine)
    monkeypatch.setattr(pc, "rank_point_sites", score)
    args = x, y, f, g, left, right, src, dst
    ranked, original, final, control = panel.predict(*args, supplement=supplement)
    assert original == narrow and control == wide
    assert final == (union if supplement else sites)
    assert ranked == {"previous": narrow, "sites": final}


def test_published_supplement_has_the_union_of_both_searches():
    data = Path(__file__).resolve().parents[1] / "docs" / "_data"
    site = json.loads((data / "expansion.json").read_text())
    combined = json.loads((data / "expansion_supplement.json").read_text())
    assert site["files"] == combined["files"]
    assert site["cutoffs"] == combined["cutoffs"]
    assert site["population_edges"]["expanded"] <= combined["population_edges"]["expanded"]
    for name, group in site["groups"].items():
        extended = combined["groups"][name]
        for key in ("eligible", "previous", "original", "wide_graph"):
            assert extended[key] == group[key]
        assert extended["lost"] == 0
        assert extended["expanded"]["reciprocal"] >= max(
            group["expanded"]["reciprocal"], group["wide_graph"]["reciprocal"]
        )
        assert 0 <= extended["added_accepted"] <= extended["added_ranked"] <= extended["added"]
    all_pairs = combined["groups"]["morphology_all"]
    assert all_pairs["expanded"]["reciprocal"] == all_pairs["eligible"] == 2135
    assert all_pairs["added"] == 372
