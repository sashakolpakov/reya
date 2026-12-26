import json
from xml.etree import ElementTree

from benchmarks import plot_precision_recall as plot


def test_site_slider_includes_threshold_ties_and_both_endpoints():
    rows = [
        dict(score=1, accepted=1, correct=1),
        dict(score=0.927, accepted=4, correct=3),
        dict(score=0, accepted=5, correct=3),
    ]
    steps = plot.slider_rows(rows, sites=True)
    assert len(steps) == 1001
    assert steps[1000] == steps[928] == [1, 1]
    assert steps[927] == steps[1] == [4, 3]
    assert steps[0] == [5, 3]


def test_site_plot_reads_fixed_counts_and_generates_offline_controls(tmp_path):
    tables = tmp_path / "tables"
    tables.mkdir()
    groups = {}
    for group in ("morphology_development", "morphology_reserved"):
        groups[group] = {
            "eligible": 10,
            "previous": {"accepted": 0, "correct": 0},
            "sites": {"accepted": 4, "correct": 3},
        }
        header = "score,accepted,correct,precision,recall\n"
        (tables / f"{group}-previous.csv").write_text(header + "18,2,1,0.5,0.1\n")
        (tables / f"{group}-sites.csv").write_text(header + "0.927,4,3,0.75,0.3\n")
    report = {"groups": groups, "cutoffs": {"previous": 18.5, "sites": 0.927}}
    (tmp_path / "site_transfer.json").write_text(json.dumps(report))
    plot.main([str(tmp_path), "--sites"])

    chart = ElementTree.parse(tmp_path / "site-transfer.svg")
    text = list(chart.getroot().itertext())
    assert text.count("Graph ≥ 18.5 · 0 / 0") == 2
    assert text.count("Sites ≥ 0.927 · 3 / 4") == 2
    assert "Development types" in text and "Reserved types" in text
    assert "55%" in text and "50%" in text
    assert len(chart.findall(".//{*}polyline")) == 4

    html = (tmp_path / "sites.html").read_text()
    assert 'min="0" max="1" step="0.001" value="0.927"' in html
    assert "Reset to 0.927" in html and "Full axes" in html
    assert "disjoint cell types from the same two brains" in html
    assert "cannot confirm individual neuron identity" in html
    for group in groups:
        for wide in (0, 1):
            assert html.count(f'id="mark-{group}-{wide}"') == 1
    assert not (tmp_path / "curve.html").exists()
