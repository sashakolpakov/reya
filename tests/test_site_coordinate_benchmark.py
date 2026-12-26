import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from benchmarks import benchmark_site_coordinates as panel


def test_coordinate_search_reuses_alignment_and_preserves_candidate_count(monkeypatch):
    x, y = np.zeros((3, 3)), np.ones((4, 3))
    f, g = np.zeros((3, 2)), np.ones((4, 2))
    a, b = np.eye(3), np.eye(4)
    left, right = [object(), object()], [object(), object()]
    fit = SimpleNamespace(aligned_source=x + 2, aligned_target=y + 3)
    first, second = np.arange(3 * 234).reshape(3, -1), np.arange(4 * 234).reshape(4, -1)
    maps, calls = [], []

    def register(src, dst, *, k, orientation):
        assert src is x and dst is y and k == 8 and orientation == "reflected"
        return SimpleNamespace(refine=lambda: fit)

    def search(src, dst, u, v, *, source_graph, target_graph, k):
        assert k == 8
        if dst is y:
            assert src is fit.aligned_source and source_graph is a and target_graph is b
        else:
            assert src is fit.aligned_target and source_graph is b and target_graph is a
        calls.append((u, v))
        maps.append(object())
        return maps[-1]

    def features(p, q, source, target_sites, **kwargs):
        assert maps == [p, q] and source is left and target_sites is right
        assert kwargs["aligned_source"] is fit.aligned_source and kwargs["target"] is y
        return first, second

    pc = panel.pointcloud
    monkeypatch.setattr(pc, "register_point_clouds", register)
    monkeypatch.setattr(pc, "match_point_features", search)
    monkeypatch.setattr(pc, "point_site_features", features)
    monkeypatch.setattr(pc, "rank_point_pairs", lambda *args: (None, None))
    result = panel.predict(x, y, f, g, a, b, left, right, cross=False)
    assert list(result) == ["graph", "fourier", "boundary"]
    assert len(calls) == 6 and calls[0][0] is f and calls[0][1] is g
    for offset, width in ((2, 104), (4, 117)):
        for pos, (base, new) in enumerate(((f, first), (g, second))):
            added = new.reshape(len(base), 2, 117)[:, :, :width].reshape(len(base), -1)
            expected = np.column_stack((base, 2 * added))
            np.testing.assert_array_equal(calls[offset][pos], expected)
            np.testing.assert_array_equal(calls[offset + 1][1 - pos], expected)


def test_retrieval_gains_are_separate_from_correct_assignments():
    ref = np.arange(3)
    old = csr_matrix(np.eye(4)[[0, 1, 3, 2]])
    new = csr_matrix(np.eye(4)[[0, 3, 2, 1]])
    pairs = np.array([[0, 0], [1, 3], [3, 1]])
    scores = np.array([18., 18., 10.])
    report = panel.evaluate((ref, ref), {
        "graph": (old, old, np.array([[0, 0]]), np.array([5.])),
        "boundary": (new, new, pairs, scores),
    })
    row = report["boundary"]
    assert row["reciprocal"] == row["mutual_first"] == 2
    assert row["gained"] == row["lost"] == 1
    assert row["added_assigned"] == 0 and row["assigned"] == 1
    assert row["accepted"] == 2 and row["correct"] == 1
    assert row["average_precision"] == pytest.approx(.5 / 3)


def test_site_split_preserves_all_sites_and_local_indices():
    ids = np.array([4, 1, 4, 2, 0])
    xyz = np.arange(15).reshape(5, 3)
    left, right = panel._split_sites([(ids, xyz)], 2)
    np.testing.assert_array_equal(left[0][0], [1, 0])
    np.testing.assert_array_equal(right[0][0], [2, 2, 0])
    np.testing.assert_array_equal(left[0][1], xyz[[1, 4]])
    np.testing.assert_array_equal(right[0][1], xyz[[0, 2, 3]])
    with pytest.raises(SystemExit):
        panel.main(["--output", str(panel.ROOT / "data" / panel.sites.SOURCE_SITES)])


def test_published_search_matches_the_original_maps_and_assignment():
    data = panel.ROOT / "docs" / "_data"
    old = json.loads((data / "assignment.json").read_text())
    graph = json.loads((data / "cross_precision.json").read_text())
    new = json.loads((data / "site_coordinates.json").read_text())
    assert new["files"] == old["files"]
    assert new["k"] == old["graph_k"] == 8
    across = new["comparisons"]["across"]["groups"]
    for name, previous in old["groups"].items():
        assert across[name]["eligible"] == previous["eligible"]
        assert across[name]["graph"]["reciprocal"] == previous["original"]["reciprocal"]
    for name, previous in graph["scores"].items():
        row = across["morphology_all" if name == "morphology" else name]["graph"]
        assert row["assigned"] == previous["ranked"]["hits"]
        assert row["correct"] == previous["cutoff"]["hits"]
        assert row["accepted"] == previous["cutoff"]["proposed"]
        assert row["average_precision"] == pytest.approx(previous["ranked"]["average_precision"])
    for task in new["comparisons"].values():
        for group in task["groups"].values():
            for name in new["added_columns"]:
                row = group[name]
                before = group["graph"]["reciprocal"]
                assert row["reciprocal"] == before + row["gained"] - row["lost"]
                assert row["added_assigned"] <= min(row["assigned"], row["gained"])
                assert row["correct"] <= row["assigned"] <= row["reciprocal"] <= group["eligible"]
                assert row["correct"] <= row["accepted"] <= row["proposed"] <= group["eligible"]
