import json
from xml.etree import ElementTree

import pytest

from benchmarks import plot_precision_recall as plot


def test_assignment_plot_keeps_mass_fixed_and_slides_both_alternatives(tmp_path):
    tables = tmp_path / "tables"
    tables.mkdir()
    groups = {}
    header = "score,accepted,correct,precision,recall\n"
    for group in ("morphology_development", "morphology_reserved", "morphology_all", "lineage"):
        groups[group] = {
            "eligible": 10, "added": 6,
            "sites": {"accepted": 2, "correct": 2, "added_ranked": 2, "added_accepted": 1},
            "assignment": {"accepted": 4, "correct": 3, "added_ranked": 4, "added_accepted": 2},
        }
        (tables / f"{group}-sites.csv").write_text(header + "0.88,2,2,1,0.2\n")
        (tables / f"{group}-assignment.csv").write_text(header + "0.9,1,1,1,0.1\n0.775,4,3,0.75,0.3\n")
        (tables / f"{group}-protected.csv").write_text(header + "0.775,3,2,0.666667,0.2\n")
    report = {"groups": groups, "cutoffs": {"sites": 0.775, "assignment": 0.775, "protected": 0.775}}
    (tmp_path / "assignment.json").write_text(json.dumps(report))
    plot.main([str(tmp_path), "--assignment"])

    chart = ElementTree.parse(tmp_path / "assignment.svg")
    text = list(chart.getroot().itertext())
    assert "Mass" in text and "Occupancy" in text
    assert text.count("Mass ≥ 0.775 · 2 / 2") == 2
    assert text.count("Occupancy ≥ 0.775 · 3 / 4") == 2
    assert len(chart.findall(".//{*}polyline")) == 4

    html = (tmp_path / "assignment.html").read_text()
    assert "Occupancy score" in html and "Reset to 0.775" in html
    assert "Among 6 recovered candidates" in html
    assert "cannot confirm individual neuron identity" in html
    data, _ = json.JSONDecoder().raw_decode(html.split("const data=")[1])
    for group in groups:
        assert data[group]["old"][:2] == [2, 2]
        assert data[group]["steps"]["775"] == [4, 3]
        assert data[group]["steps"]["776"] == [1, 1]
        assert data[group]["protected"]["775"] == [3, 2]
        assert data[group]["protected"]["776"] == [0, 0]
    assert not (tmp_path / "expansion.html").exists()


@pytest.mark.parametrize("mode", ["--sites", "--expansion"])
def test_assignment_plot_is_a_separate_mode(tmp_path, mode):
    with pytest.raises(SystemExit):
        plot.main([str(tmp_path), "--assignment", mode])
