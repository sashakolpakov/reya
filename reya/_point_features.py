"""Feature coordinates and optional directed graph support for aligned clouds."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix, hstack

from .registration import _neighbor_count, _soft_neighbors


def _rows(values, name, *, n=None, d=None):
    a = np.asarray(values, dtype=float)
    if (a.ndim != 2 or min(a.shape) == 0 or (n is not None and len(a) != n)
            or (d is not None and a.shape[1] != d) or not np.isfinite(a).all()):
        raise ValueError(f"{name} must be a finite nonempty matrix of shape ({n or 'n'}, {d or 'd'})")
    return a


def _inverse_norm(a):
    norm = np.sqrt(a.multiply(a).sum(axis=1).A1)
    return np.divide(1, norm, out=np.zeros_like(norm), where=norm > 0)


def _unit(a):
    return a.multiply(_inverse_norm(a)[:, None]).tocsr()


def _adjacency(graph, n):
    a = csr_matrix(graph, dtype=float, copy=True)
    if a.shape != (n, n) or not np.isfinite(a.data).all() or np.any(a.data < 0):
        raise ValueError(f"graph must be finite, nonnegative and have shape ({n}, {n})")
    a.sum_duplicates()
    a.eliminate_zeros()
    return a


def _profiles(graph, n, mode="weighted"):
    """Represent each vertex by its incoming and outgoing edge distributions."""
    a = _adjacency(graph, n)
    if mode == "partners":
        # The same neighbor is less informative when many points share it.
        # Count senders for outgoing links, recipients for incoming links.
        def presence(edges):
            counts = edges.getnnz(axis=0)
            edges.data[:] = (1 + counts[edges.indices]) ** -0.15
            return edges

        incoming = a.T.tocsr()
        return _unit(hstack([presence(a), presence(incoming)], format="csr"))
    a.data = np.sqrt(a.data)
    return _unit(hstack([_unit(a), _unit(a.T)], format="csr"))


def _transport(left, right, mapping):
    """Compute the mean of the two directional cosines in blocks.

    Transport source profiles into target coordinates and conversely. Both
    dot products have the same numerator by associativity, so the reverse
    transport is only needed for its row norms.
    """
    def move(profiles, weights):
        n = weights.shape[0]
        return hstack([profiles[:, :n] @ weights, profiles[:, n:] @ weights], format="csr")

    moved = move(left, mapping)
    a = _inverse_norm(moved)
    b = _inverse_norm(move(right, mapping.T))
    transpose = right.T.tocsr()

    def similarity(rows):
        overlap = (moved[rows] @ transpose).toarray()
        overlap *= 0.5 * (a[rows, None] + b)
        return overlap

    return similarity


def _neighbors(x, y, k, *, similarity=None, weight=0, competition=None):
    """Search the full Cartesian product without storing a dense all-pairs map."""
    limit = max(1, (4 * 1024**2) // len(y))
    yy = np.einsum("ij,ij->i", y, y)
    indices = np.empty((len(x), k), dtype=np.intp)
    costs = np.empty((len(x), k))
    minima = np.full(len(y), np.inf)
    for start in range(0, len(x), limit):
        rows = slice(start, start + limit)
        block = x[rows]
        scores = block @ y.T
        scores *= -2
        scores += yy
        scores += np.einsum("ij,ij->i", block, block)[:, None]
        np.maximum(scores, 0, out=scores)
        if similarity is not None:
            bonus = similarity(rows)
            bonus *= weight
            if competition is not None:
                # Discount a target that already has strong support elsewhere.
                bonus -= competition
                np.maximum(bonus, 0, out=bonus)
            scores -= bonus
        minima = np.minimum(minima, scores.min(axis=0))
        ids = np.argpartition(scores, k - 1, axis=1)[:, :k]
        indices[rows] = ids
        costs[rows] = np.take_along_axis(scores, ids, axis=1)
    return costs, indices, minima


def _matrix(weights, indices, m):
    n, k = weights.shape
    weights /= weights.sum(axis=1, keepdims=True)
    result = csr_matrix((weights.ravel(), indices.ravel(), np.arange(n + 1) * k), shape=(n, m))
    result.eliminate_zeros()
    return result


def _softmax(costs, indices, m, temperature):
    return _matrix(np.exp((costs.min(axis=1, keepdims=True) - costs) / temperature), indices, m)


def _bridge(costs, indices, m, temperature):
    """Dampen popular destinations before transporting neighbor profiles."""
    a = _softmax(costs, indices, m, temperature)
    for step in range(2):
        a.data /= np.maximum(1, a.sum(axis=0).A1)[a.indices]
        if step == 0:
            a.data /= np.repeat(a.sum(axis=1).A1, np.diff(a.indptr))
    return a


def _interpolate(x, y, k):
    if x.shape[1] <= 16:
        return _soft_neighbors(x, y, k)
    _, ids, _ = _neighbors(x, y, k)
    # Recompute selected distances directly for coincident and near-tied rows.
    distances = np.empty(ids.shape)
    for j in range(k):
        distances[:, j] = np.linalg.norm(x - y[ids[:, j]], axis=1)
    weights = np.divide(distances.min(axis=1, keepdims=True), distances,
                        out=np.ones_like(distances), where=distances > 0) ** 2
    return _matrix(weights, ids, len(y))


def match_point_features(
    aligned_source: ArrayLike,
    target: ArrayLike,
    source_features: ArrayLike,
    target_features: ArrayLike,
    *,
    k: int = 8,
    feature_weight: float = 1.0,
    spatial_weight: float = 1.0,
    source_graph: csr_matrix | None = None,
    target_graph: csr_matrix | None = None,
    graph_weight: float = 16.0,
    graph_mode: Literal["weighted", "partners"] = "weighted",
) -> csr_matrix:
    """Match already aligned 3D points using additional measured coordinates.

    Supply the transformed or locally refined source and the original target.
    Feature arrays have one row per point and the same positive column count.
    Use comparable units across clouds. The metric concatenates positions
    divided by the target root mean square radius and feature vectors scaled
    by ``feature_weight``. Set ``spatial_weight`` to scale the normalized
    positions, or to zero to compare features alone. No spatial refit is done.

    Return a sparse forward matrix with rows summing to one and at most
    ``k`` entries per row. Without graphs, weights are inverse squared
    distances. Optionally pass both within-cloud graphs as nonnegative
    square adjacency matrices, with rows indexing senders. The default
    weighted mode compares square-root edge weights in two rounds.
    Use ``graph_mode="partners"`` when observed edge counts are noisy.
    It compares the presence of partners over three rounds and gives
    less weight to popular partners. Both modes reward agreement using
    ``graph_weight`` as the maximum score bonus. The final weights then
    use a softmax over the best scores. These are interpolation weights,
    without a one-to-one constraint or probability calibration.

    High-dimensional and graph searches score all pairs in blocks. Graph
    matching needs the complete clouds, including unlabelled points.
    """
    src = _rows(aligned_source, "aligned_source", d=3)
    dst = _rows(target, "target", d=3)
    f = _rows(source_features, "source_features", n=len(src))
    g = _rows(target_features, "target_features", n=len(dst), d=f.shape[1])
    k = _neighbor_count(k, len(dst))
    for name, weight in (("feature_weight", feature_weight), ("graph_weight", graph_weight),
                         ("spatial_weight", spatial_weight)):
        if not np.isfinite(weight) or weight < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if graph_mode not in ("weighted", "partners"):
        raise ValueError("graph_mode must be 'weighted' or 'partners'")
    if spatial_weight == feature_weight == 0:
        raise ValueError("at least one coordinate weight must be positive")
    if (source_graph is None) != (target_graph is None):
        raise ValueError("supply both source_graph and target_graph")
    center = dst.mean(axis=0)
    radius = np.sqrt(np.mean(np.sum((dst - center) ** 2, axis=1)))
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("target must have finite positive radius")
    if feature_weight == 0 and (source_graph is None or graph_weight == 0):
        return _soft_neighbors(src, dst, k)
    # A common offset cancels in distances. Remove it before the blocked
    # dot products to avoid subtracting nearly equal large squared norms.
    origin = g.mean(axis=0)

    def augmented(points, features):
        result = np.empty((len(points), 3 + features.shape[1]))
        result[:, :3] = spatial_weight * (points - center) / radius
        np.subtract(features, origin, out=result[:, 3:])
        result[:, 3:] *= feature_weight
        return result

    x, y = augmented(src, f), augmented(dst, g)
    del f, g
    if source_graph is None or graph_weight == 0:
        return _interpolate(x, y, k)

    left = _profiles(source_graph, len(src), graph_mode)
    right = _profiles(target_graph, len(dst), graph_mode)
    if not left.nnz or not right.nnz:
        return _interpolate(x, y, k)
    # The internal support stays fixed even when only one answer is requested.
    m = len(y)
    support = min(8, m)
    costs, ids, minima = _neighbors(x, y, support)
    rounds = 3 if graph_mode == "partners" else 2
    for step in range(rounds):
        mapping = _bridge(costs, ids, m, 0.15 if step == 0 else 1.0)
        final = step == rounds - 1
        costs, ids, minima = _neighbors(
            x, y, k if final else support,
            similarity=_transport(left, right, mapping), weight=graph_weight,
            competition=0.5 * np.maximum(0, -minima) if final else None,
        )
    return _softmax(costs, ids, m, 1.0)


def supported_point_pairs(
    forward: csr_matrix,
    source_graph: csr_matrix,
    target_graph: csr_matrix,
    *,
    min_weight: float = 0.9,
    min_overlap: float = 0.5,
) -> np.ndarray:
    """Select unambiguous first choices backed by directed neighbor matches.

    Return integer pairs of source and target indices, sorted by source.
    Input rows must sum to one. Use a map with several candidates per row
    so the largest weight measures competition. Both thresholds are in
    [0, 1]. These are heuristic filters, without a probability guarantee.

    Each unique first choice votes for its partners. Count the distinct
    mapped neighbors also observed at the proposed target, separately for
    incoming and outgoing edges. Ignore self-loops and edge magnitudes.
    The overlap is twice the number shared divided by the total directed
    degree of the two points plus two. Require positive support as well
    as the two thresholds. For competing sources keep only a unique maximum
    of weight times overlap. No second choices are substituted.
    """
    for threshold in (min_weight, min_overlap):
        if not 0 <= threshold <= 1:
            raise ValueError("thresholds must be in [0, 1]")
    matrix = csr_matrix(forward, dtype=float, copy=True)
    if (min(matrix.shape) == 0 or not np.isfinite(matrix.data).all()
            or np.any(matrix.data < 0) or not np.allclose(matrix.sum(axis=1).A1, 1)):
        raise ValueError("forward must be a nonempty nonnegative matrix with rows summing to one")
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    n, m = matrix.shape
    left, right = _adjacency(source_graph, n), _adjacency(target_graph, m)
    for graph in (left, right):
        graph.setdiag(0)
        graph.eliminate_zeros()
        graph.data.fill(1)

    best = np.asarray(matrix.argmax(axis=1)).ravel()
    weight = np.asarray(matrix[np.arange(n), best]).ravel()
    maxima = matrix.data == np.repeat(weight, np.diff(matrix.indptr))
    unique = np.add.reduceat(maxima, matrix.indptr[:-1]) == 1
    sources = np.flatnonzero(unique)
    votes = csr_matrix((np.ones(len(sources)), (sources, best[sources])), shape=(n, m))

    def shared(a, b):
        # Several source neighbors may make the same choice. Count it once.
        matched = (a @ votes).sign()
        return matched.multiply(b[best]).sum(axis=1).A1

    def degree(graph):
        return graph.getnnz(axis=0) + graph.getnnz(axis=1)

    common = shared(left, right) + shared(left.T, right.T)
    overlap = 2 * common / (degree(left) + degree(right)[best] + 2)
    eligible = unique & (weight >= min_weight) & (common > 0) & (overlap >= min_overlap)
    candidates = np.flatnonzero(eligible)
    quality = weight * overlap
    strongest = np.zeros(m)
    np.maximum.at(strongest, best[candidates], quality[candidates])
    winners = candidates[quality[candidates] == strongest[best[candidates]]]
    ties = np.bincount(best[winners], minlength=m)
    keep = winners[ties[best[winners]] == 1]
    return np.column_stack((keep, best[keep]))
