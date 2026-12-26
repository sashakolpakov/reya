"""Paired cell-type bootstrap for fixed cross-specimen site rankings."""

import numpy as np


def _prepare(groups, ranking):
    scores, hits, indices = map(np.asarray, ranking)
    if scores.ndim != 1 or hits.shape != scores.shape or indices.shape != scores.shape:
        raise ValueError("scores, hits and indices must be matching vectors")
    if not np.isfinite(scores).all() or np.any(scores[1:] > scores[:-1]):
        raise ValueError("scores must be finite and descending")
    if indices.size and (
        indices.dtype.kind not in "iu" or indices.min() < 0 or indices.max() >= len(groups)
        or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError("indices must be unique reference positions")
    ends = np.flatnonzero(scores[:-1] != scores[1:])
    if len(scores):
        ends = np.append(ends, len(scores) - 1)
    return groups[indices.astype(np.intp)], hits.astype(bool), ends


def _metrics(weights, total, groups, hits, ends):
    counts = weights[:, groups]
    accepted = counts.cumsum(axis=1)[:, ends]
    correct = (counts * hits).cumsum(axis=1)[:, ends]
    # A draw can omit every type represented in a prefix of the ranking.
    precision = correct / np.maximum(accepted, 1)
    added = np.diff(correct, axis=1, prepend=0)
    ap = (added * precision).sum(axis=1) / total
    floors = [correct.max(axis=1, where=precision >= p, initial=0) for p in (.90, .95)]
    return np.column_stack((ap, *floors))


def compare(labels, rankings, *, draws=2000, seed=2026, contrasts=None):
    """Return paired 95% percentile intervals for differences in ranking metrics.

    Each ranking contains descending scores, hits and positions in the reference
    labels. Draw entire cell types with replacement, including unassigned cells
    in the AP denominator. Precision floors count zero hits if never reached.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or not labels.size or draws < 1:
        raise ValueError("expected a nonempty label vector and positive draw count")
    _, groups, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    n = len(sizes)
    if contrasts is None:
        contrasts = [("consensus", "short"), ("consensus", "wide")]
        if "peak" in rankings:
            contrasts.extend([("peak", "consensus"), ("peak", "wide")])
    arms = {key: _prepare(groups, ranking) for key, ranking in rankings.items()}
    rng = np.random.default_rng(seed)
    probabilities = np.full(n, 1 / n)
    differences = {pair: [] for pair in contrasts}
    for start in range(0, draws, 64):
        weights = rng.multinomial(n, probabilities, size=min(64, draws - start))
        total = weights @ sizes
        values = {key: _metrics(weights, total, *arm) for key, arm in arms.items()}
        for (a, b), batches in differences.items():
            batches.append(values[a] - values[b])

    result = {"draws": int(draws), "seed": int(seed), "types": n}
    for (a, b), batches in differences.items():
        bounds = np.percentile(np.concatenate(batches), [2.5, 97.5], axis=0)
        result[f"{a}_minus_{b}"] = {
            "average_precision": bounds[:, 0].tolist(),
            "hits_at_90": bounds[:, 1].tolist(),
            "hits_at_95": bounds[:, 2].tolist(),
        }
    return result
