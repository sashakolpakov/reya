import json
from xml.etree import ElementTree

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from benchmarks import benchmark_site_density as runner
from benchmarks import plot_precision_recall as plot
from reya import pointcloud as pc


def test_reusing_histograms_matches_public_api_and_preserves_search_weights():
    rng = np.random.default_rng(97)
    x = rng.normal(size=(12, 3)) * 50
    y = x + rng.normal(size=x.shape)
    y[:, 0] *= -1
    shift = np.roll(np.eye(len(x)), 1, axis=1)
    graph = csr_matrix(shift)

    def maps(weight):
        m = csr_matrix((1 - weight) * shift + weight * np.eye(len(x)))
        return m, m.T.tocsr()

    def sites(points):
        owner = np.repeat(np.arange(len(x)), 15)
        return [(owner, points[owner] + rng.normal(size=(len(owner), 3)))]

    current, combined = maps(.74), maps(.65)
    before = [m.copy() for m in (*current, *combined)]
    incoming = sites(x), sites(y)
    fit = pc.register_point_coupling(x, y, *current, orientation="either")
    local = fit.refine_density()
    scales = fit.residual_scales(local, scale=20)
    a, b = local.aligned_source, local.aligned_target
    positions = {
        "consensus": (a, y, None, None, None),
        "density": (a, y, x, b, None),
        "adaptive": (a, y, x, b, scales),
    }
    rankings, sizes = runner.rank(
        runner.evidence(current, incoming, .5), runner.evidence(combined, incoming, 1),
        current, graph, graph, positions,
    )
    assert set(rankings) == {*positions, "consensus_support", "adaptive_support"}
    assert sizes == {"short": 24, "wide": 24, "consensus": 24}
    for key, (ax, target, source, ay, scale) in positions.items():
        options = dict(
            mode="occupancy", spacing=10., source=source, target=target, aligned_source=ax,
            aligned_target=ay, position_scales=scale,
        )
        short = pc.point_site_weights(*current, *incoming, prior_power=.5, **options)
        wide = pc.point_site_weights(*combined, *incoming, **options)
        expected, values = pc.rank_site_weights(.5 * (short + wide), mode="occupancy")
        np.testing.assert_array_equal(rankings[key][0], expected)
        np.testing.assert_allclose(rankings[key][1], values)
    for m, original in zip((*current, *combined), before):
        np.testing.assert_array_equal(m.toarray(), original.toarray())


def test_outgoing_support_reorders_winners_without_changing_pairs_or_using_loops():
    pairs = np.array([[0, 0], [1, 1], [2, 2]])
    scores = np.array([.61, .6, 0.])
    # Row zero has a self-loop and no outgoing partner. Row one has a
    # shared partner with one incoming edge on each side after loop removal.
    graph = csr_matrix([[999., 0, 0], [0, 0, 100], [0, 0, 0]])
    eye = csr_matrix(np.eye(3))
    selected, adjusted = runner.supported((pairs, scores), (eye, eye), graph, graph)
    np.testing.assert_array_equal(selected, pairs[[1, 0, 2]])
    weight = 100 * 2**(-.3)
    offset = np.array([0, 2 * weight / (10 + 2 * weight), 0]) - .5
    expected = scores / (scores + (1 - scores) * np.exp(-offset))
    np.testing.assert_allclose(adjusted, expected[[1, 0, 2]])
    assert graph[0, 0] == 999


def test_density_curves_use_whole_ties_and_include_each_ablation(tmp_path):
    pairs = np.array([[0, 0], [1, 2], [2, 1]])
    original = (csr_matrix(np.eye(3)),) * 2
    scores = np.array([.9, .775, .775])
    ref = (np.arange(3),) * 2
    rankings = {k: (pairs, scores) for contrast in runner.CONTRASTS for k in contrast}
    groups = {
        group: runner.panel.evaluate(
            ref, np.array(["a", "b", "b"]), original, original, rankings, group,
            tmp_path / "tables", contrasts=runner.CONTRASTS,
        ) for group in (*plot.SITE_GROUPS, "morphology_all")
    }
    draws = groups["morphology_all"]["paired_bootstrap"]
    assert draws["types"] == 2
    for new, old in runner.CONTRASTS:
        assert draws[f"{new}_minus_{old}"]["average_precision"] == [0, 0]
    path = tmp_path / "site_density.json"
    path.write_text(json.dumps({"groups": groups, "cutoff": .775}))
    plot.main([str(tmp_path), "--site-density"])
    svg = ElementTree.parse(tmp_path / "site-density.svg")
    assert len(svg.findall(".//{*}polyline")) == 4
    html = (tmp_path / "site-density.html").read_text()
    data, _ = json.JSONDecoder().raw_decode(html.split("const data=")[1])
    for key in ("steps", "consensus_support", "density", "adaptive"):
        assert data["morphology_all"][key]["775"] == [3, 1]
        assert data["morphology_all"][key]["776"] == [1, 1]
    with pytest.raises(SystemExit):
        runner.main(["--data", str(tmp_path), "--output", str(tmp_path / runner.sites.SOURCE_SITES)])


def test_site_density_receipt_keeps_candidates_and_reference_denominators():
    root = runner.ROOT / "docs" / "_data"
    baseline = json.loads((root / "site_consensus.json").read_text())
    report = json.loads((root / "site_density.json").read_text())
    for key in ("files", "population_edges", "source_count", "target_count", "prior_power",
                "cutoff", "development_split", "site_ranking"):
        assert report[key] == baseline[key]
    assert report["groups"].keys() == baseline["groups"].keys()
    for key, group in report["groups"].items():
        previous = baseline["groups"][key]
        for name in ("eligible", "missing", "recovered"):
            assert group[name] == previous[name]
        for name in ("assigned", "assigned_missing", "assigned_recovered", "accepted", "correct"):
            assert group["consensus"][name] == previous["consensus"][name]
        for method in ("consensus", "adaptive"):
            for metric in ("assigned", "proposed", "assigned_missing", "assigned_recovered"):
                assert group[method][metric] == group[method + "_support"][metric]
        for name in ("consensus", "adaptive", "density"):
            row = group[name]
            assert row["correct"] <= row["assigned"] <= row["proposed"] <= group["eligible"]
            assert row["assigned_recovered"] <= row["assigned_missing"] <= group["missing"]


def test_single_search_edge_cannot_reach_fixed_cutoff_even_with_partner_support():
    # The larger weight in either arm is at most one. Use the limiting case
    # and give each edge a shared, very strong partner and no competitors.
    eye = csr_matrix(np.eye(2))
    graph = csr_matrix([[0, 1e10], [1e10, 0]])
    pairs, values = pc.rank_site_weights(.5 * eye, mode="occupancy")
    np.testing.assert_allclose(values, 2 / 3)
    _, adjusted = runner.supported((pairs, values), (eye, eye), graph, graph)
    maximum = 2 * np.exp(.5) / (1 + 2 * np.exp(.5))
    np.testing.assert_allclose(adjusted, maximum)
    assert maximum < runner.panel.expansion.CUTOFF
