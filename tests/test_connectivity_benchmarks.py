import json
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from benchmarks import benchmark_flywire as fw
from benchmarks import benchmark_flywire_identity as identity
from benchmarks import benchmark_synapse_features as panel


def test_neighbor_coordinates_follow_direction_and_keep_empty_profiles_finite():
    counts = np.zeros((3, 4, 2))
    counts[0, 0] = [9, 16]
    counts[1, 2] = [4, 0]
    graph = csr_matrix(([8], ([0], [1])), shape=(3, 3))
    regional, features = panel.descriptors(counts, graph)
    assert regional.shape == (3, 12)
    np.testing.assert_allclose(regional[0, :2], [0.6, 0.8])
    np.testing.assert_allclose(features[:, :12], regional)
    np.testing.assert_allclose(features[0, 12:], [0, 0, 1.5, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(features[1, 12:], [0, 0, 0, 0, 0.9, 1.2, 0, 0])
    np.testing.assert_array_equal(features[2, 12:], 0)
    assert np.isfinite(features).all()


def test_proxy_queries_preserve_distractors_and_complementary_splits():
    def sample(labels):
        return fw.Somata(np.zeros((len(labels), 3)), np.array(labels, dtype=object), None)

    src = sample(["z", "k", "q", "k", "a"])
    dst = sample(["", "a", "k", "z", "q", "k"])
    i, j = fw.singleton_pairs(src, dst)
    mapping = csr_matrix([
        [0, 0, 0, 1, 0, 0], [0, 0, 1, 0, 0, 0], [0.6, 0, 0, 0, 0.4, 0],
        [0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 1],
    ])
    full = panel.score(mapping, src, dst, i, j)
    subset = panel.score(mapping[i], src, dst, i, j, queries_only=True)
    assert subset["all"] == {"pairs": 3, "first": 1, "in_eight": 2}
    for key, value in subset.items():
        assert full[key] == value
    for key, value in subset["all"].items():
        assert subset["development"][key] + subset["remainder"][key] == value
    assert full["same_type_outside_proxies"] == {"labeled_source": 2, "fraction": 1.0}
    with pytest.raises(ValueError, match="shape"):
        panel.score(mapping[i, :5], src, dst, i, j, queries_only=True)


def test_same_type_is_insufficient_for_identity_and_absent_targets_are_excluded():
    src = np.array([1, 0, 2, 3])
    dst = np.array([0, 1, 3, 4, 5])
    labels = np.array(["A", "A", "B", "", "C", "D"])
    mapping = csr_matrix([
        [0.9, 0.1, 0, 0, 0], [1, 0, 0, 0, 0],
        [0, 0, 0, 1, 0], [0, 0, 1, 0, 0],
    ])
    assert identity.evaluate(mapping, src, dst, labels) == {
        "shared": {"queries": 3, "first": 2, "in_eight": 3},
        "repeated_target_type": {"queries": 2, "first": 1, "in_eight": 2},
    }


def test_observation_rebuilds_only_visible_contacts(monkeypatch):
    monkeypatch.setattr(identity, "KEEP", 1.0)
    xyz = np.eye(3)
    contacts = np.array([[0, 0, 1], [1, 1, 2], [1, 2, 1], [9, 7, 6]])
    # Two separate regions can jointly clear the edge threshold.
    weights = np.array([3, 2, 4])
    _, f, graph, order = identity.view(xyz, contacts, weights, np.random.default_rng(3))
    inverse = np.argsort(order)
    np.testing.assert_array_equal(graph[inverse][:, inverse].toarray(), [[0, 5, 0], [0, 0, 0], [0, 0, 0]])
    np.testing.assert_allclose(f[inverse[1], :2], np.sqrt([0.6, 0.4]))


def test_input_verification_refuses_replacement_of_wrong_revision(tmp_path, monkeypatch):
    path = tmp_path / "test.dat"
    path.write_bytes(b"unexpected")
    monkeypatch.setattr(panel, "FILES", {"test.dat": ("https://example.invalid", "0" * 64)})
    with pytest.raises(ValueError, match="SHA-256"):
        list(panel.inputs(tmp_path, download=True))
    assert path.read_bytes() == b"unexpected"


@pytest.mark.parametrize("case, reference", [("within", "flywire_v2"), ("across", "hemibrain_v2")])
def test_feature_report_uses_original_proxy_denominators_and_geometry(case, reference):
    data = Path(__file__).resolve().parents[1] / "docs/_data"
    baseline = json.loads((data / f"{reference}.json").read_text())
    result = json.loads((data / "synapse_features.json").read_text())[case]
    n = baseline["singleton_proxy_pairs"]
    assert result["feature_columns"] == 8 * len(result["regions"]) + 4
    for method in result["scores"].values():
        assert method["all"]["pairs"] == n
        for metric, count in method["all"].items():
            assert method["development"][metric] + method["remainder"][metric] == count
        assert 0 <= method["all"]["first"] <= method["all"]["in_eight"] <= n
    geometry = result["scores"]["geometry"]["all"]
    assert geometry["first"] == round(n * baseline["refined"]["singleton_top1_fraction"])
    assert geometry["in_eight"] == round(n * baseline["refined"]["singleton_top8_fraction"])
