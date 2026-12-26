import csv

import numpy as np
import pytest

from benchmarks import flywire_lineage as lineage


def _cells(ids, types):
    return lineage.fw.Somata(np.zeros((len(ids), 3)), np.array(types), None, np.array(ids))


def _tables(tmp_path, monkeypatch, left, right):
    fly, hemi = tmp_path / "annotations.tsv", tmp_path / "hemibrain.csv"
    for path, module, key, delimiter, rows in (
        (fly, lineage.fw, "root_id", "\t", left),
        (hemi, lineage.hb, "bodyId", ",", right),
    ):
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream, delimiter=delimiter)
            writer.writerow([key, "ito_lee_hemilineage"])
            writer.writerows(rows)
        monkeypatch.setattr(module, "SHA256", lineage._sha256(path))
    return fly, hemi


def test_pair_by_cohort_type_and_lineage_after_independent_shuffles(tmp_path, monkeypatch):
    src = _cells([4, 2, 3, 1, 5, 6], ["B", "A", "B", "A", "", ""])
    dst = _cells(["10", "30", "20", "40", "50", "60"], ["A", "B", "A", "B", "", ""])
    # X occurs in both types. Missing lineages still count towards type
    # frequency. Out-of-cohort IDs have no bearing on uniqueness.
    tables = _tables(
        tmp_path, monkeypatch,
        [(1, "Y"), (2, "X"), (3, "X"), (4, ""), (5, "Z"), (6, ""), (99, "X")],
        [(10, "X"), (20, "Y"), (30, "putative_primary"), (40, "X"), (50, "Z"), (60, "")],
    )
    i, j = lineage.lineage_pairs(*tables, src, dst)
    np.testing.assert_array_equal(i, [1, 3, 2])
    np.testing.assert_array_equal(j, [0, 2, 3])


def test_exclude_ambiguous_keys_singletons_and_unknown_lineages(tmp_path, monkeypatch):
    src = _cells(range(8), list("AAABBCDD"))
    dst = _cells(range(8), list("AAABCCDD"))
    tables = _tables(
        tmp_path, monkeypatch,
        enumerate(["X", "X", "Y", "X", "Y", "X", "putative_primary", ""]),
        enumerate(["X", "Y", "Y", "X", "X", "Y", "putative_primary", ""]),
    )
    with pytest.raises(ValueError, match="no shared"):
        lineage.lineage_pairs(*tables, src, dst)


@pytest.mark.parametrize("which", [0, 1])
def test_both_files_are_pinned_before_evaluation(tmp_path, monkeypatch, which):
    tables = _tables(tmp_path, monkeypatch, [], [])
    tables[which].write_bytes(b"changed revision")
    with pytest.raises(ValueError, match="SHA-256"):
        lineage.lineage_pairs(*tables, None, None)


@pytest.mark.parametrize("ids, records, message", [
    ([1, 1], [(1, "X")], "unique ID"),
    ([1, 2], [(1, "X")], "missing cohort ID"),
    ([1, 2], [(1, "X"), (1, "Y"), (2, "Z")], "duplicate cohort ID"),
])
def test_cohort_must_join_one_to_one(tmp_path, monkeypatch, ids, records, message):
    tables = _tables(tmp_path, monkeypatch, records, [])
    with pytest.raises(ValueError, match=message):
        lineage.lineage_pairs(*tables, _cells(ids, ["A", "A"]), None)
