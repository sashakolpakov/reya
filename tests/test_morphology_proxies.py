from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import morphology_proxies as mp


def test_strict_positive_reciprocal_maxima():
    scores = np.array([
        [0.9, 0.9, 0.0, 0.0],  # Row tie still defeats the next row for target 0.
        [0.8, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.7, 0.0],  # Column tie with the last row.
        [0.0, 0.0, 0.0, 0.6],
        [0.0, 0.0, 0.0, 0.6],
        [0.0, 0.0, 0.0, 0.8],  # A higher value resolves the earlier tie.
        [0.0, 0.0, 0.7, 0.0],
    ])
    i, j = mp._mutual_pairs(enumerate(scores), ["A"] * 7, ["A"] * 4)
    np.testing.assert_array_equal(i, [5])
    np.testing.assert_array_equal(j, [3])


def test_competition_includes_other_types_and_untyped_cells():
    scores = np.array([
        [0.7, 0.0, 0.8, 0.0],  # Stronger hit of another type.
        [0.0, 0.7, 0.0, 0.0],  # Untyped source wins the reverse comparison.
        [0.0, 0.8, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    i, j = mp._mutual_pairs(enumerate(scores), ["A", "A", "", "B"], ["A", "A", "B", "B"])
    assert not len(i) and not len(j)


def test_type_must_be_nonempty_and_repeated_in_both_cohorts():
    src = ["A", "A", "B", "C", "C", "", ""]
    dst = ["A", "A", "B", "C", "B", "", ""]
    i, j = mp._mutual_pairs(enumerate(np.eye(len(src))), src, dst)
    np.testing.assert_array_equal(i, [0, 1])
    np.testing.assert_array_equal(j, [0, 1])


def test_missing_scores_and_unordered_source_indices(tmp_path, monkeypatch):
    path = tmp_path / "fixture"
    path.write_bytes(b"fixture")
    monkeypatch.setattr(mp, "SHA256", mp._sha256(path))
    src = SimpleNamespace(ids=["s0", "s1", "s2", "s3"], cell_type=["A", "B", "A", "B"])
    dst = SimpleNamespace(ids=["t0", "t1", "t2", "t3"], cell_type=["B", "B", "A", "A"])

    def scores(path, source_ids, target_ids):
        assert source_ids == src.ids and target_ids == dst.ids
        yield 2, np.array([np.nan, 0, 0, 0.5])
        yield 1, np.array([0.6, 0, 0, 0])
        yield 0, np.array([np.nan, -0.1, 0, 0])

    monkeypatch.setattr(mp, "_scores", scores)
    i, j = mp.morphology_pairs(path, src, dst)
    np.testing.assert_array_equal(i, [1, 2])
    np.testing.assert_array_equal(j, [0, 3])


def test_bad_checksum_fails_before_reading_feather(tmp_path):
    path = tmp_path / "incorrect.feather"
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        mp.morphology_pairs(path, None, None)
