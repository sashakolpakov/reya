import csv
import json

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from benchmarks import benchmark_site_sharing as runner
from reya._point_sites import _SiteEvidence


def test_exclusive_decisions_and_fixed_reference_subset_count_different_pairs(tmp_path):
    # True pairs are diagonal. Sources 0, 3 and 4 are missing in both earlier
    # searches. Source 3 is unassigned and source 4 falls below the cutoff.
    ref = (np.array([2, 3, 4, 5, 1, 0]),) * 2
    eye = np.eye(8)
    original = (csr_matrix(eye[[3, 1, 2, 4, 5, 0, 6, 7]]),) * 2
    current = (csr_matrix(eye[[3, 1, 2, 0, 7, 5, 6, 4]]),
               csr_matrix(eye[[0, 4, 2, 3, 1, 5, 6, 7]]))
    wide = .4 * eye
    wide[2, 6] = .4
    # Source 1 is a correct exclusive decision present in the original search.
    # Source 2 is a wrong exclusive decision despite its available short match.
    # Source 5 is a short recovery, and source 7 has no reference.
    pairs = np.array([[7, 7], [0, 0], [1, 1], [2, 6], [5, 5], [4, 4]])
    scores = np.array([.95, .9, .775, .775, .775, .5])
    result = runner.evaluate(
        ref, np.arange(8), original, current, csr_matrix(wide),
        {"sharing": (pairs, scores)}, "lineage", tmp_path / "tables",
    )
    assert result["eligible"] == 6 and result["missing"] == 4
    assert result["recovered"] == 1 and result["wide_only"] == 3
    row = result["sharing"]
    assert row["proposed"] == 5 and row["assigned"] == 4
    assert row["accepted"] == 4 and row["correct"] == 3
    assert row["assigned_wide_only"] == 2 and row["accepted_wide_only"] == 1
    assert row["exclusive_accepted"] == 3 and row["exclusive_correct"] == 2
    with (tmp_path / "tables/lineage-sharing-exclusive.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(float(r["score"]), int(r["accepted"]), int(r["correct"]), int(r["wide_only"]))
            for r in rows] == [(.9, 1, 1, 1), (.775, 3, 2, 1), (.5, 4, 3, 2)]


def test_score_only_control_keeps_mean_winners_and_rescores_retained_pairs():
    def evidence(values):
        a = np.asarray(values)
        return _SiteEvidence(csr_matrix(a), 1 - a.sum(axis=1), 1 - a.sum(axis=0))

    short = evidence([[.45, 0, 0, 0], [0, 0, .64, 0], [0, 0, 0, 0]])
    wide = evidence([[.2, .6, 0, 0], [0, 0, .64, 0], [0, 0, 0, .85]])
    current = (csr_matrix(np.eye(4)[[0, 2, 0]]), csr_matrix(np.eye(3)[[0, 1, 1, 2]]))
    left = csr_matrix(([12.], ([0], [1])), shape=(3, 3))
    right = csr_matrix(([10.], ([0], [2])), shape=(4, 4))
    rankings, counts = runner.rank(short, wide, current, left, right)
    assert counts == {"short": 2, "wide": 4, "consensus": 4}
    by_pair = {}
    for key, (pairs, scores) in rankings.items():
        assert np.all(np.diff(scores) <= 0)
        by_pair[key] = dict(zip(map(tuple, pairs), scores, strict=True))
    for key in ("adaptive", "adaptive_support", "scores_support"):
        assert by_pair[key].keys() == {(0, 0), (1, 2), (2, 3)}
    for key in ("sharing", "sharing_support"):
        assert by_pair[key].keys() == {(0, 1), (1, 2), (2, 3)}
    control = by_pair["scores_support"]
    assert control[2, 3] > by_pair["adaptive_support"][2, 3]
    for pair in control.keys() & by_pair["sharing_support"].keys():
        assert control[pair] == pytest.approx(by_pair["sharing_support"][pair])


@pytest.mark.parametrize("name", runner.FILES)
def test_sharing_runner_rejects_input_overwrite(tmp_path, name, monkeypatch):
    monkeypatch.setattr(runner, "benchmark", lambda *_: pytest.fail("started benchmark"))
    with pytest.raises(SystemExit) as error:
        runner.main(["--data", str(tmp_path), "--output", str(tmp_path / name)])
    assert error.value.code == 2


def test_site_sharing_receipt_preserves_baseline_and_partitions_missing_pairs():
    root = runner.ROOT / "docs" / "_data"
    report = json.loads((root / "site_sharing.json").read_text())
    assert report["files"] == {
        name: {"url": url, "sha256": digest} for name, (url, digest) in runner.FILES.items()
    }
    assert report["population_edges"] == {"short": 58956, "wide": 6321080, "consensus": 6321090}
    assert report["cutoff"] == runner.CUTOFF
    assert report["population_exclusive_accepted"].keys() == {
        "adaptive", "adaptive_support", "scores_support", "sharing", "sharing_support",
    }
    pooled = report["groups"]["morphology_all"]
    assert (pooled["eligible"], pooled["missing"], pooled["wide_only"]) == (2135, 372, 308)
    for method, assigned, correct, accepted in (
        ("adaptive_support", 1221, 398, 438), ("sharing_support", 1223, 401, 441),
    ):
        row = pooled[method]
        assert (row["assigned"], row["correct"], row["accepted"]) == (assigned, correct, accepted)
    for group in report["groups"].values():
        assert group["wide_only"] + group["recovered"] == group["missing"]
        for name, total in report["population_exclusive_accepted"].items():
            row = group[name]
            assert row["accepted_wide_only"] <= row["assigned_wide_only"] <= group["wide_only"]
            assert row["accepted_wide_only"] <= row["exclusive_correct"] <= row["correct"]
            assert row["exclusive_correct"] <= row["exclusive_accepted"] <= min(total, row["accepted"])
            for field in ("assigned", "accepted"):
                assert row[field + "_missing"] == row[field + "_recovered"] + row[field + "_wide_only"]
    assert pooled["sharing_support"]["accepted_wide_only"] == 2


def test_benchmark_ranking_matches_public_api():
    rng = np.random.default_rng(713)
    x = rng.normal(size=(12, 3)) * 100
    ids = np.arange(len(x))
    short = csr_matrix(np.eye(len(x)))
    p = csr_matrix(.7 * np.eye(len(x)) + .3 * np.roll(np.eye(len(x)), 1, axis=1))
    wide = p, p.T.tocsr()
    channels = [(np.repeat(ids, 12), np.repeat(x, 12, axis=0))]
    opts = dict(spacing=5., wide=wide, aligned_source=x, target=x, source=x,
                aligned_target=x, position_scales=(np.ones(len(x)), np.ones(len(x))))
    args = short, short, channels, channels
    evidence = runner._point_sites._evidence(*args, **opts)
    rankings, _ = runner.rank(*evidence, (short, short), p, p)
    pairs, scores = runner.pc.rank_point_sites(*args, **opts)
    np.testing.assert_array_equal(rankings["sharing"][0], pairs)
    np.testing.assert_allclose(rankings["sharing"][1], scores)
