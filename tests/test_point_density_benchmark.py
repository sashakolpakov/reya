import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from benchmarks import benchmark_point_density as panel


def test_query_diagnostics_compare_against_spacing_before_the_move():
    before = np.array([[0., 0, 0], [0., 0, 0], [2., 0, 0], [8., 0, 0], [8., 4, 0]])
    after = before.copy()
    after[:, 2] = [0., .1, 1., 2., 3.]
    # Half-spacing limits are 0, 0, 1, 2, 2. Two shifts exceed them.
    assert panel.query_diagnostics(before, after) == pytest.approx({
        "median_shift_um": 1., "p90_shift_um": 2.6, "over_limit": 2,
    })


def test_six_coordinates_encode_rms_of_both_physical_distances():
    x = np.array([[40., 0., 0.], [3., 4., 5.]])
    y = np.array([[2., 3., 1.], [0., 0., 0.], [1., 5., 3.]])
    local = SimpleNamespace(aligned_source=x * 2, aligned_target=y - 7)
    features = panel.paired_positions(x, y, local)
    a, b = features["source_features"], features["target_features"]
    assert a.shape == (2, 6) and b.shape == (3, 6)
    d2 = np.sum((a[:, None] - b[None, :]) ** 2, axis=2)
    f = np.sum((local.aligned_source[:, None] - y) ** 2, axis=2)
    r = np.sum((x[:, None] - local.aligned_target) ** 2, axis=2)
    np.testing.assert_allclose(d2, .5 * (f + r) / panel.SCALE ** 2)


def test_exclusion_removes_rows_from_fit_and_displacement_votes(monkeypatch):
    x = np.arange(39, dtype=float).reshape(-1, 3)
    y = x[:11]
    original = csr_matrix(np.ones((len(x), len(y))))
    masks = []

    def fit(src, dst, w, *args):
        masks.append(w.sum(axis=1).A1 == 0)
        np.testing.assert_array_equal(w[~masks[-1]].toarray(), 1)
        return SimpleNamespace(transform=lambda points: points)

    def shift(points, aligned, target, w, *args):
        np.testing.assert_array_equal(w.sum(axis=1).A1 == 0, masks[-1])
        return aligned + masks[-1][:, None]

    monkeypatch.setattr(panel.pc, "_fit_coupling", fit)
    monkeypatch.setattr(panel.pc, "_density_shift", shift)
    result = panel.excluded_positions(x, y, original, x, "either")
    assert len(masks) == panel.FOLDS
    np.testing.assert_array_equal(np.sum(masks, axis=0), 1)
    np.testing.assert_array_equal(result, x + 1)
    np.testing.assert_array_equal(original.toarray(), 1)


def test_density_pipeline_uses_measurements_before_pose_and_keeps_candidate_support(monkeypatch):
    rng = np.random.default_rng(713)
    x = rng.normal(size=(40, 3))
    y = x[:, [1, 2, 0]] * [1, 1, -1] + 9
    counts = rng.uniform(0, 50, (len(x), 4, 7))
    graph = csr_matrix(rng.uniform(0, 1, (len(x), len(x))))
    seen = []
    search = panel.pc.match_point_features

    def verify(*args, **kwargs):
        assert kwargs["spatial_weight"] == 0 and kwargs["k"] == 8
        seen.append(search(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(panel.pc, "match_point_features", verify)
    positions, rankings, diag = panel.predict(x, y, counts, counts, graph, graph, cross=True)
    assert len(seen) == 2 and diag["mark_columns"] == 28
    assert diag["parity"]["coupling"] == -1
    assert "query_conditioned" in positions
    assert set(rankings) == {"graph", "geometry", "density"}
    for direction in ("forward", "reverse"):
        assert diag["query_movement"][direction]["over_limit"] == 0
    assert all(z.shape == x.shape and np.isfinite(z).all() for z in positions.values())
    for pairs, scores in rankings.values():
        i, j = pairs.T
        assert len(i) and np.all(np.diff(scores) <= 0)
        assert np.all(seen[0][i, j].A1 > 0) and np.all(seen[1][j, i].A1 > 0)


def test_evaluate_keeps_unassigned_references_and_excludes_other_sources(tmp_path):
    x = np.arange(30, dtype=float).reshape(-1, 3)
    ref = np.array([3, 1, 9])
    ranking = np.array([[0, 0], [3, 3], [1, 2]]), np.array([22., 19., 18.])
    result = panel.evaluate((ref, ref), x, {"fit": x}, {"graph": ranking})
    assert result["positions"]["fit"]["median_um"] == 0
    assert result["positions"]["fit"]["first"] == result["eligible"] == 3
    row = result["rankings"]["graph"]
    assert row["correct"] == 1 and row["accepted"] == 2
    assert row["average_precision"] == pytest.approx(1 / 3)
    with pytest.raises(SystemExit):
        panel.main(["--data", str(tmp_path), "--output", str(tmp_path / panel.sites.cross.NBLAST)])


def test_published_density_panel_reproduces_cohorts_and_geometry():
    root = panel.ROOT / "docs" / "_data"
    site = json.loads((root / "site_sharing.json").read_text())
    result = json.loads((root / "point_density.json").read_text())
    assert result["files"] == {k: site["files"][k] for k in panel.sites.cross.FILES}
    for name, study in result["comparisons"].items():
        assert result["query_fraction"] == .5
        assert all(row["over_limit"] == 0 for row in study["query_movement"].values())
        assert study["graph_columns"] == 2 * study["mark_columns"] + 4
        if name == "across":
            assert study["source_count"] == site["source_count"]
            assert study["target_count"] == site["target_count"]
        for key, group in study["groups"].items():
            n = group["eligible"]
            if name == "across":
                assert n == site["groups"][key]["eligible"]
            for row in group["positions"].values():
                assert 0 <= row["first"] <= row["in_eight"] <= n
                assert row["median_um"] <= row["p90_um"]
            for row in group["rankings"].values():
                assert row["correct"] <= row["assigned"] <= row["proposed"] <= n
    spatial = result["comparisons"]["across"]["groups"]["singleton"]["positions"]
    assert spatial["global_geometry"]["median_um"] == pytest.approx(31.83, abs=.005)
    assert spatial["refined_geometry"]["median_um"] == pytest.approx(21.62, abs=.005)
