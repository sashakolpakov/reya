import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks import benchmark_partial_identity as panel


def test_independent_views_mask_all_regions_of_a_directed_pair(monkeypatch):
    # First two records describe the same directed pair in different regions.
    contacts = np.array([[0, 0, 1], [1, 1, 0], [1, 2, 1], [50, 100, 100]])

    class Draws:
        def __init__(self):
            self.calls = 0

        def random(self, size):
            assert size == 2
            self.calls += 1
            return np.array([0.1, 0.9]) if self.calls == 1 else np.array([0.9, 0.1])

        def poisson(self, rate):
            np.testing.assert_array_equal(rate, [25, 50, 50])
            return np.array([25, 55, 40])

    first, second = panel.samples(contacts, "independent", Draws())
    np.testing.assert_array_equal(first, [0, 0, 40])
    np.testing.assert_array_equal(second, [25, 55, 0])
    monkeypatch.setattr(panel, "DROP", 1.0)
    assert not any(draw.any() for draw in panel.samples(contacts, "independent", Draws()))
    left, right = panel.samples(contacts, "split", np.random.default_rng(0))
    np.testing.assert_array_equal(left + right, contacts[3])
    with pytest.raises(ValueError, match="profile"):
        panel.samples(contacts, "unknown", Draws())


def test_observed_graph_keeps_weak_contacts_and_uses_only_retained_endpoints(monkeypatch):
    monkeypatch.setattr(panel.original, "KEEP", 1.0)
    xyz = np.eye(3)
    contacts = np.array([[0, 0, 1], [1, 1, 2], [1, 2, 1], [6, 8, 7]])
    weights = np.array([2, 3, 1])
    x, counts, graph, order = panel.original.observation(
        xyz, contacts, weights, np.random.default_rng(4),
    )
    original_x, original_f, original_graph, original_order = panel.original.view(
        xyz, contacts, weights, np.random.default_rng(4),
    )
    np.testing.assert_array_equal(original_x, x)
    np.testing.assert_array_equal(original_order, order)
    weighted, thresholded = panel.original.measurements(counts, graph, 5)
    all_features, all_edges = panel.original.measurements(counts, graph, 1)
    assert (original_graph != thresholded).nnz == 0
    np.testing.assert_array_equal(weighted, original_f)
    assert thresholded.nnz == 1 and graph.nnz == all_edges.nnz == 2
    np.testing.assert_array_equal(all_features[:, :12], weighted[:, :12])
    assert np.any(all_features[:, 12:] != weighted[:, 12:])


def test_partial_pair_precision_counts_absent_sources():
    src = np.array([2, 4, 3, 1, 0])
    dst = np.array([2, 0, 1, 5])
    pairs = np.array([[0, 0], [1, 3], [3, 1]])
    assert panel.retention(pairs, src, dst) == {
        "present": 3, "missing": 2, "accepted": 3, "correct": 1, "accepted_missing": 1,
    }


def test_partial_report_replays_every_original_identity_score():
    data = Path(__file__).resolve().parents[1] / "docs/_data"
    original = json.loads((data / "flywire_identity.json").read_text())
    updated = json.loads((data / "partial_identity.json").read_text())
    baseline = {r["seed"]: r["scores"]["combined"] for r in original["records"]}
    assert [(r["profile"], r["seed"]) for r in updated["records"]] == [
        (profile, seed) for profile, seeds in panel.TRIALS.items() for seed in seeds
    ]
    for r in updated["records"]:
        old = r["scores"]["five_contacts"]
        if r["profile"] == "split":
            assert old == baseline[r["seed"]]
        for scores in r["scores"].values():
            for group in ("shared", "repeated_target_type"):
                subset = scores[group]
                assert subset["queries"] == old[group]["queries"]
                assert 0 <= subset["first"] <= subset["in_eight"] <= subset["queries"]
        selected = r["supported_pairs"]
        assert selected["present"] == old["shared"]["queries"]
        assert selected["missing"] + selected["present"] == r["source_count"]
        assert selected["correct"] + selected["accepted_missing"] <= selected["accepted"]
        assert selected["correct"] <= r["scores"]["partners"]["shared"]["first"]


def test_transfer_compares_partner_settings_to_original_cross_specimen_scores():
    data = Path(__file__).resolve().parents[1] / "docs/_data"
    reference = json.loads((data / "synapse_features.json").read_text())["across"]
    report = json.loads((data / "partner_transfer.json").read_text())
    weighted, partners = report["records"]
    assert weighted["scores"] == reference["scores"]["combined"]
    assert partners["options"] == panel.OPTIONS
    assert partners["scores"]["all"]["pairs"] == weighted["scores"]["all"]["pairs"]
    for key in ("source_count", "target_count"):
        assert report[key] == reference[key]
