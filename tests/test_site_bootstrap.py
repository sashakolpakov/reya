import json

import numpy as np
import pytest

from benchmarks import brain_panel
from benchmarks.site_bootstrap import compare

CONTRASTS = [("consensus", "short"), ("consensus", "wide")]


def test_whole_ties_unassigned_cells_and_empty_comparator():
    # The tenth proposal is tied with eight hits. The eleventh cell has no proposal.
    scores = np.array([2] + [1] * 9)
    rankings = {
        "consensus": (scores, [True] * 9 + [False], np.arange(10)),
        "short": ([], [], []),
        "wide": (scores, [True, False] + [True] * 8, np.r_[0, 9:0:-1]),
    }
    result = compare(["A"] * 11, rankings, contrasts=CONTRASTS, draws=3)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert (result["draws"], result["seed"], result["types"]) == (3, 2026, 1)
    delta = result["consensus_minus_short"]
    assert delta["average_precision"] == pytest.approx([(1 + 8 * .9) / 11] * 2)
    assert delta["hits_at_90"] == [9, 9]
    assert delta["hits_at_95"] == [1, 1]
    assert all(interval == [0, 0] for interval in result["consensus_minus_wide"].values())


def test_paired_draws_match_explicitly_repeating_cell_types():
    labels = np.array(["C", "A", "B", "C", "A", "C", "D"])
    rankings = {
        "consensus": ([4, 3, 3, 1], [1, 0, 1, 1], [0, 4, 5, 2]),
        "short": ([3, 1], [1, 0], [1, 2]),
        "wide": ([4, 3, 2], [0, 1, 1], [4, 0, 5]),
    }
    draws, seed = 137, 42
    result = compare(labels, rankings, contrasts=CONTRASTS, draws=draws, seed=seed)
    rng = np.random.default_rng(seed)
    samples = {key: [] for key in rankings}
    for counts in rng.multinomial(4, [.25] * 4, size=draws):
        # Include type D in the denominator even though no method assigns it.
        copies = counts[[2, 0, 1, 2, 0, 2, 3]]
        for key, (scores, hits, indices) in rankings.items():
            repeated = np.repeat(np.arange(len(scores)), copies[indices])
            curve = brain_panel.curve(
                np.asarray(scores)[repeated], np.asarray(hits, bool)[repeated],
                copies.sum(),
            )
            floors = curve["at_precision"]
            counts_at_floor = [floors[p]["correct"] if floors[p] else 0 for p in ("0.9", "0.95")]
            samples[key].append([curve["average_precision"], *counts_at_floor])
    for key in ("short", "wide"):
        delta = np.asarray(samples["consensus"]) - samples[key]
        expected = np.percentile(delta, [2.5, 97.5], axis=0)
        for column, metric in enumerate(("average_precision", "hits_at_90", "hits_at_95")):
            np.testing.assert_allclose(result[f"consensus_minus_{key}"][metric], expected[:, column])


@pytest.mark.parametrize("indices", [[0, 0], [-1, 0], [0, 2], [0.0, 0.5]])
def test_rejects_invalid_reference_positions(indices):
    rankings = dict.fromkeys(("short", "wide", "consensus"), ([2, 1], [1, 0], indices))
    with pytest.raises(ValueError, match="indices"):
        compare(["A", "B"], rankings, contrasts=CONTRASTS)
