import json

import numpy as np
import pytest
from scipy.spatial import cKDTree

from benchmarks import benchmark_pointcloud as panel


def test_profiles_separate_permutation_from_independent_samples():
    x, y, truth, ids = panel._pair("permuted", 4)
    np.testing.assert_array_equal(y[ids], truth)
    assert not np.array_equal(ids, np.arange(len(x)))
    # A similarity alone would preserve all pair distances up to one scale.
    ratios = np.linalg.norm(np.diff(truth, axis=0), axis=1) / np.linalg.norm(np.diff(x, axis=0), axis=1)
    assert np.ptp(ratios) > 0.1

    x, y, truth, ids = panel._pair("independent", 4)
    assert ids is None and len(x) != len(y)
    assert np.all(cKDTree(y).query(truth)[0] > 0)
    np.testing.assert_array_equal(y, panel._pair("independent", 4)[1])


def test_smoke_report_has_normalized_errors_and_only_genuine_exact_matches(tmp_path, capsys):
    path = tmp_path / "results" / "cloud.json"
    panel.main(["--output", str(path)])
    assert capsys.readouterr().out == path.read_text()
    report = json.loads(path.read_text())
    permuted, independent = report["records"]
    errors = report["density"]["median_error"]
    assert 0 < errors["marked"] < errors["uniform"]
    graph = report["graph"]
    strict, relaxed = graph["thresholds"]
    assert (strict["cutoff"], relaxed["cutoff"]) == (20, 18)
    assert 0 < strict["correct"] <= relaxed["correct"] <= graph["shared"]
    sites, = report["sites"]
    assert sites["cutoff"] == .775 and sites["shared"] == 300
    assert 0 < sites["wide_only_correct"] <= sites["correct"] <= sites["accepted"] <= 300
    for row in (permuted, independent):
        _, y, _, _ = panel._pair(row["profile"], row["seed"])
        radius = np.linalg.norm(y - y.mean(axis=0)) / np.sqrt(len(y))
        assert row["target_rms_radius"] == pytest.approx(radius)
        assert set(row["methods"]) == {"global", "refined"}
    for scores in permuted["methods"].values():
        assert scores["exact_fraction"] == 1.0
        assert scores["transformed_median"] < 1e-8
        assert scores["interpolated_median"] < 1e-8
    for scores in independent["methods"].values():
        assert set(scores) == {"transformed_median", "interpolated_median"}
        assert all(0 < value < 0.3 for value in scores.values())
