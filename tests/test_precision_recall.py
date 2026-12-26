import csv
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks import benchmark_precision_recall as benchmark


def test_curve_groups_ties_and_counts_unproposed_true_pairs(tmp_path):
    # One correct at the top, a tie with one error and one hit, then a
    # missing target. Two more true pairs never appeared in the ranking.
    scores = np.array([1.0, 2.0, 1.0, -2.0])
    correct = np.array([True, True, False, False])
    absent = np.array([False, False, False, True])
    previous = {"correct": 2, "accepted": 3}
    output = tmp_path / "table.csv"
    result = benchmark.curve(scores, correct, 4, reference=previous, missing=absent, output=output)
    assert result["average_precision"] == pytest.approx((1 + 2/3) / 4)
    assert result["all"]["recall"] == result["all"]["precision"] == .5
    assert result["at_previous_precision"] == result["at_previous_recall"]
    assert result["at_previous_precision"]["accepted"] == 3
    assert result["at_precision"]["0.99"]["recall"] == .25
    with output.open() as stream:
        table = list(csv.DictReader(stream))
    assert [int(row["accepted"]) for row in table] == [1, 3, 4]
    assert [int(row["accepted_missing"]) for row in table] == [0, 0, 1]
    assert benchmark.curve(scores[::-1], correct[::-1], 4, reference=previous) == result


def test_unattainable_floors_and_empty_rankings():
    for n in (0, 2):
        report = benchmark.curve(np.ones(n), np.zeros(n, bool), 3,
                                 reference={"correct": 1, "accepted": 1})
        assert report["average_precision"] == 0
        assert report["at_previous_precision"] is None
        assert report["at_previous_recall"] is None
        assert all(point is None for point in report["at_precision"].values())


def test_checked_trials_reproduce_old_filter_and_pool_raw_counts():
    data = Path(__file__).resolve().parents[1] / "docs/_data"
    old = json.loads((data / "partial_identity.json").read_text())
    previous = {r["seed"]: r["supported_pairs"] for r in old["records"] if r["profile"] == "independent"}
    report = json.loads((data / "precision_recall.json").read_text())
    assert report["reciprocal_cutoff"] == benchmark.CUTOFF
    assert report["strict_cutoff"] == benchmark.STRICT_CUTOFF
    for group, seeds in benchmark.TRIALS.items():
        section = report["groups"][group]
        rows = section["records"]
        assert tuple(item["seed"] for item in rows) == seeds
        if group == "replay":
            assert {item["seed"]: item["previous"] for item in rows} == previous
        else:
            assert set(seeds).isdisjoint(previous)
        for name in ("previous", "reciprocal", "strict"):
            totals = section[name]
            assert totals == {key: sum(item[name][key] for item in rows) for key in totals}
            assert totals["correct"] + totals["accepted_missing"] <= totals["accepted"]
            assert totals["accepted_missing"] <= totals["missing"]
            assert totals["present"] == section["previous"]["present"]
        for key in ("correct", "accepted", "accepted_missing"):
            assert section["strict"][key] <= section["reciprocal"][key]
        for method in section["curves"].values():
            assert 0 <= method["average_precision"] <= method["all"]["recall"] <= 1
            for floor, point in method["at_precision"].items():
                if point:
                    assert point["precision"] == point["correct"] / point["accepted"] >= float(floor)
                    assert point["recall"] == point["correct"] / section["previous"]["present"]


def test_slider_respects_whole_ties_and_includes_cutoff():
    from benchmarks.plot_precision_recall import slider_rows

    table = [
        dict(score=20, accepted=1, correct=1, accepted_missing=0),
        dict(score=18, accepted=3, correct=2, accepted_missing=1),
        dict(score=-1.5, accepted=4, correct=2, accepted_missing=2),
    ]
    steps = slider_rows(table)
    assert steps[201] == [0, 0, 0]
    assert steps[200] == steps[181] == [1, 1, 0]
    assert steps[180] == [3, 2, 1]
    assert steps[-15] == steps[-200] == [4, 2, 2]
