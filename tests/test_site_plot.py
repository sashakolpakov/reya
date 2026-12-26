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


def test_default_explorer_keeps_the_fixed_filter_and_ranks_reciprocal_pairs(tmp_path):
    tables = tmp_path / "tables"
    tables.mkdir()
    groups = {}
    for group in plot.GROUPS:
        groups[group] = {
            "previous": {"present": 4, "accepted": 2, "correct": 1, "accepted_missing": 1},
            "reciprocal": {"accepted": 3, "correct": 3},
        }
        for method in ("one_way", "reciprocal"):
            (tables / f"{group}-{method}.csv").write_text(
                "score,accepted,correct,precision,recall,accepted_missing\n18,3,3,1,.75,0\n"
            )
    (tmp_path / "precision_recall.json").write_text(json.dumps({"groups": groups}))
    plot.main([str(tmp_path)])
    svg = ElementTree.parse(tmp_path / "precision-recall.svg")
    lines = svg.findall(".//{*}polyline")
    assert len(lines) == 4 and all(line.get("points") for line in lines)
    html = (tmp_path / "curve.html").read_text()
    assert 'min="-20" max="30" step="0.1" value="18"' in html
    assert "Of which absent" in html and "Wide-only" not in html
    data, _ = json.JSONDecoder().raw_decode(html.split("const data=")[1])
    for group in groups:
        assert data[group]["old"] == [2, 1, 1]
        assert data[group]["steps"]["180"] == [3, 3, 0]


def test_sharing_explorer_joins_exclusive_counts_at_the_selected_threshold(tmp_path):
    tables = tmp_path / "tables"
    tables.mkdir()
    groups = {}
    for group in (*plot.SITE_GROUPS, "morphology_all"):
        groups[group] = {"eligible": 10, "missing": 5, "wide_only": 3}
        for method in ("adaptive_support", "scores_support", "sharing_support"):
            active = method != "adaptive_support"
            groups[group][method] = {
                "assigned_wide_only": 2, "accepted": 4 if active else 1, "correct": 3 if active else 1,
            }
            base = tables / f"{group}-{method}"
            complete = "score,accepted,correct,precision,recall\n.9,1,1,1,.1\n"
            exclusive = "score,accepted,correct,wide_only\n"
            if active:
                complete += ".8,3,2,.6667,.2\n.775,4,3,.75,.3\n"
                exclusive += ".8,2,1,1\n"
            base.with_suffix(".csv").write_text(complete)
            (tables / f"{base.name}-exclusive.csv").write_text(exclusive)
    report = {"groups": groups, "cutoff": .775}
    (tmp_path / "site_sharing.json").write_text(json.dumps(report))
    plot.main([str(tmp_path), "--site-sharing"])
    svg = ElementTree.parse(tmp_path / "site-sharing.svg")
    assert len(svg.findall(".//{*}polyline")) == 4
    text = list(svg.getroot().itertext())
    assert text.count("Mean · 1 / 1") == text.count("Sharing · 3 / 4") == 2
    html = (tmp_path / "site-sharing.html").read_text()
    assert 'min="0" max="1" step="0.001" value="0.775"' in html
    assert "<th>Wide-only</th><th>Recovered</th>" in html
    assert "cannot confirm individual neuron identity" in html
    data, _ = json.JSONDecoder().raw_decode(html.split("const data=")[1])
    for group, counts in data.items():
        assert counts["wideOnly"] == 3
        assert counts["mean"]["775"] == [1, 1, 0, 0, 0]
        for name in ("rescored", "steps"):
            assert counts[name]["801"] == [1, 1, 0, 0, 0]
            assert counts[name]["800"] == [3, 2, 2, 1, 1]
            assert counts[name]["775"] == [4, 3, 2, 1, 1]
        if group in plot.SITE_GROUPS:
            for mark in ("old", "mark"):
                for wide in (0, 1):
                    assert html.count(f'id="{mark}-{group}-{wide}"') == 1
