from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import benchmark_cross_precision as panel


def test_right_to_right_cohorts_use_the_mirrored_morphology_release():
    url, digest = panel.FILES["cross/mirrored.feather"]
    assert "nblast_flywire_mirrored_hemibrain_min_comp.feather" in url
    assert digest == panel.morphology.SHA256


def test_proxy_scoring_keeps_wrong_targets_missing_proposals_and_whole_ties():
    reference = np.array([3, 0, 4, 1]), np.array([6, 4, 0, 3])
    # Source 2 is outside the reference. Source 1 picks a non-proxy target,
    # and source 4 has no proposal. Both remain in the recall denominator.
    old = np.array([[2, 0], [0, 4], [1, 7]])
    ranked = np.array([[2, 0], [0, 4], [1, 7], [3, 6]])
    scores = np.array([20.0, 18.0, 18.0, 17.0])
    result = panel.evaluate(reference, old, ranked, scores)
    assert result["supported"] == result["cutoff"] == {"hits": 1, "proposed": 2, "eligible": 4}
    assert result["ranked"] == {
        "hits": 2, "proposed": 3, "eligible": 4,
        "average_precision": pytest.approx((1 / 2 + 2 / 3) / 4),
    }


def test_abstention_on_all_proxy_sources_preserves_denominator():
    reference = np.array([0]), np.array([3])
    outside = np.array([[1, 3]])
    result = panel.evaluate(reference, outside, outside, np.array([30.0]))
    assert result["ranked"] == {"hits": 0, "proposed": 0, "eligible": 1, "average_precision": 0.0}
    assert result["supported"] == result["cutoff"] == {"hits": 0, "proposed": 0, "eligible": 1}


def test_predict_computes_independent_weighted_maps_on_entire_clouds(monkeypatch):
    x, y = np.zeros((5, 3)), np.ones((7, 3))
    fit = SimpleNamespace(aligned_source=x + 2, aligned_target=y + 4)
    f, g, left, right, p, q = (object() for _ in range(6))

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

    def one_way(forward, a, b, *, min_weight, min_overlap):
        assert (forward, a, b) == (p, left, right)
        assert (min_weight, min_overlap) == (0.9, 0.5)
        return "old", "quality"

    def rank(forward, reverse, a, b):
        assert (forward, reverse, a, b) == (p, q, left, right)
        return "pairs", "scores"

    monkeypatch.setattr(panel, "register_point_clouds", register)
    monkeypatch.setattr(panel, "match_point_features", match)
    monkeypatch.setattr(panel.partial, "_one_way", one_way)
    monkeypatch.setattr(panel, "rank_point_pairs", rank)
    assert panel.predict(x, y, f, g, left, right) == ("old", "pairs", "scores")


@pytest.mark.parametrize("name", [panel.LABELS, panel.NBLAST])
def test_output_cannot_overwrite_proxy_files(tmp_path, name):
    with pytest.raises(SystemExit):
        panel.main(["--data", str(tmp_path), "--output", str(tmp_path / name)])
