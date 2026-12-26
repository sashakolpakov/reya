import csv
import gzip

import numpy as np
import pytest

from benchmarks import benchmark_flywire as fw
from benchmarks import flywire_columns as columns


def _sample(ids, types):
    return fw.Somata(np.zeros((len(ids), 3)), np.array(types), None, np.array(ids))


def _files(tmp_path, monkeypatch, labels, instances):
    fly, hb = tmp_path / "labels.csv.gz", tmp_path / "instances.csv"
    with gzip.open(fly, "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["root_id", "label", "date_created"])
        writer.writerows((i, tag, "2023-10-12 07:16:40") for i, tag in labels)
        writer.writerow([1, "PEN1_L3;PEN1", "2022-02-07 05:29:37"])
        writer.writerow([1, "PEN1_R8", "2022-02-07 05:29:37"])
    with hb.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["bodyId", "instance"])
        writer.writerows(instances)
    monkeypatch.setattr(columns, "SHA256", columns._sha256(fly))
    monkeypatch.setattr(columns.hb, "SHA256", columns._sha256(hb))
    return fly, hb


def test_column_pairs_use_in_cohort_ids_and_consistent_standalone_annotations(tmp_path, monkeypatch):
    pen1, pen2 = "PEN_a(PEN1)", "PEN_b(PEN2)"
    src = _sample([6, 3, 5, 2, 4, 1], [pen2, "PEG", pen2, pen1, "PEG", pen1])
    dst = _sample([10, 40, 60, 30, 20, 50], [pen1, "PEG", pen2, "PEG", pen1, pen2])
    labels = [
        (1, "PEN1_R3"), (1, "PEN1_R3"), (2, "PEN1_R6"), (2, "PEN1_R7"),
        (3, "PEG_R1"), (4, "PEG_R2;PEG"), (5, "PEN2_R3"), (6, "PEN1_R4"),
        (99, "PEG_R1"),
    ]
    instances = [
        (10, "PEN_a(PB06a)_R3"), (20, "PEN_a(PB06a)_R6"),
        (30, "PEG(PB07)_R1"), (40, "PEG(PB07)_R2"),
        (50, "PEN_b(PB06b)_R3"), (60, "PEN_a(PB06a)_R4"), (98, "PEG(PB07)_R1"),
    ]
    files = _files(tmp_path, monkeypatch, labels, instances)
    i, j = columns.column_pairs(*files, src, dst)
    np.testing.assert_array_equal(i, [1, 5, 2])
    np.testing.assert_array_equal(j, [3, 0, 5])


def test_reject_nonunique_glomeruli_singleton_types_and_other_side(tmp_path, monkeypatch):
    src = _sample([1, 2, 3, 4, 5], ["EPG"] * 4 + ["PEG"])
    dst = _sample([6, 7, 8, 9, 10], ["EPG"] * 4 + ["PEG"])
    labels = [(1, "EPG_R1"), (2, "EPG_R1"), (3, "EPG_R2"), (4, "EPG_L3"), (5, "PEG_R4")]
    instances = [
        (6, "EPG(PB08)_R1"), (7, "EPG(PB08)_R2"), (8, "EPG(PB08)_R2"),
        (9, "EPG(PB08)_L3"), (10, "PEG(PB07)_R4"),
    ]
    files = _files(tmp_path, monkeypatch, labels, instances)
    with pytest.raises(ValueError, match="no shared"):
        columns.column_pairs(*files, src, dst)


def test_duplicate_cohort_ids_cannot_silently_override_a_cell(tmp_path, monkeypatch):
    files = _files(tmp_path, monkeypatch, [(1, "PEG_R3")], [(10, "PEG(PB07)_R3")])
    src = _sample([1, 1], ["PEG", "PEG"])
    dst = _sample([10, 20], ["PEG", "PEG"])
    with pytest.raises(ValueError, match="unique ID"):
        columns.column_pairs(*files, src, dst)


@pytest.mark.parametrize("which", [0, 1])
def test_both_annotation_revisions_are_pinned(tmp_path, monkeypatch, which):
    files = _files(tmp_path, monkeypatch, [], [])
    files[which].write_bytes(b"other revision")
    with pytest.raises(ValueError, match="SHA-256"):
        columns.column_pairs(*files, None, None)
