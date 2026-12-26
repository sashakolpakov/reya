import json
from xml.etree import ElementTree

import pytest

from benchmarks import plot_precision_recall as plot


def test_expansion_chart_compares_original_and_expanded_site_cutoffs(tmp_path):
    tables = tmp_path / "tables"
    tables.mkdir()
    groups = {}
    for group in ("morphology_development", "morphology_reserved"):
        groups[group] = {
            "eligible": 10,
            "previous": {"accepted": 2, "correct": 2},
            "sites": {"accepted": 4, "correct": 3},
        }
        header = "score,accepted,correct,precision,recall\n"
        (tables / f"{group}-previous.csv").write_text(header + "0.85,2,2,1,0.2\n")
        (tables / f"{group}-sites.csv").write_text(header + "0.9,1,1,1,0.1\n0.825,4,3,0.75,0.3\n")
    report = {"groups": groups, "cutoffs": {"previous": 0.85, "sites": 0.825}}
    (tmp_path / "expansion.json").write_text(json.dumps(report))
    plot.main([str(tmp_path), "--expansion"])

    chart = ElementTree.parse(tmp_path / "expansion.svg")
    text = list(chart.getroot().itertext())
    assert "Original sites" in text and "Expanded sites" in text
    assert text.count("Original ≥ 0.85 · 2 / 2") == 2
    assert text.count("Expanded ≥ 0.825 · 3 / 4") == 2
    assert len(chart.findall(".//{*}polyline")) == 4

    html = (tmp_path / "expansion.html").read_text()
    assert "graph" not in html.lower()
    assert "Expanded site score" in html and "Reset to 0.825" in html
    assert "cannot confirm individual neuron identity" in html
    data, _ = json.JSONDecoder().raw_decode(html.split("const data=")[1])
    for group in groups:
        assert data[group]["old"][:2] == [2, 2]
        assert data[group]["steps"]["825"] == [4, 3]
        assert data[group]["steps"]["826"] == [1, 1]
    assert not (tmp_path / "sites.html").exists()


def test_expansion_mode_excludes_sites_mode(tmp_path):
    with pytest.raises(SystemExit):
        plot.main([str(tmp_path), "--sites", "--expansion"])
