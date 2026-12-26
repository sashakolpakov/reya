"""Compare spatial distributions of secondary points attached to each observation."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.spatial.distance import cdist

from ._point_features import _greedy_pairs, _rows, _stochastic, _unit
from .registration import _neighbor_count


@dataclass(frozen=True)
class _SiteEvidence:
    """Retain positive slack factors. Finite iterations can leave sums above one."""

    weights: csr_matrix
    source_slack: np.ndarray
    target_slack: np.ndarray


def _sites(channels, n):
    result = []
    for owners, points in channels:
        ids = np.asarray(owners)
        xyz = np.asarray(points, dtype=float)
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or xyz.shape != (len(ids), 3)
                or np.any(ids < 0) or np.any(ids >= n) or not np.isfinite(xyz).all()):
            raise ValueError("each site needs an in-range integer owner and a finite 3D position")
        result.append((ids.astype(np.intp, copy=False), xyz))
    return result


def _centroids(channel, n):
    owner, points = channel
    count = np.bincount(owner, minlength=n)
    total = np.column_stack([np.bincount(owner, weights=v, minlength=n) for v in points.T])
    return total / np.maximum(1, count[:, None]), count


def _corners(coords, shape):
    """Trilinear weights at the eight corners of each occupied grid cell."""
    cell = np.floor(coords).astype(np.int64)
    fraction = coords - cell
    base = np.ravel_multi_index(cell.T, shape)
    for a, b, c in product((0, 1), repeat=3):
        weights = np.prod(np.where((a, b, c), fraction, 1 - fraction), axis=1)
        yield base + (a * shape[1] + b) * shape[2] + c, weights


def _fit_sites(left, right, anchors, shape, spacing):
    """Fit one robust affine map and a smooth correction across all channels."""
    i, j = anchors
    pairs = []
    for source, target in zip(left, right):
        x, a = _centroids(source, shape[0])
        y, b = _centroids(target, shape[1])
        keep = (a[i] >= 8) & (b[j] >= 8)
        pairs.append(np.column_stack((x[i[keep]], y[j[keep]])))
    x, y = np.split(np.vstack(pairs), 2, axis=1)
    if len(x) < 4:
        raise ValueError("need at least four well-supported site anchors")
    origin = x.mean(axis=0)
    design = np.column_stack((x - origin, np.ones(len(x))))
    if np.linalg.matrix_rank(design) < 4 or np.linalg.matrix_rank(y - y.mean(axis=0)) < 3:
        raise ValueError("site anchors must span three dimensions")
    weight = np.ones(len(x))
    for _ in range(12):
        w = np.sqrt(weight[:, None])
        affine = np.linalg.lstsq(design * w, y * w, rcond=None)[0]
        delta = y - design @ affine
        weight = 1 / (1 + np.sum((delta / spacing)**2, axis=1))

    # Smooth the residuals on a shared lattice. Bound its size even for
    # clouds with outliers or a very fine comparison grid.
    aligned = design @ affine
    step = max(spacing, np.ptp(aligned, axis=0).max() / 96)
    low = aligned.min(axis=0) - step
    grid = (aligned - low) / step
    dims = np.floor(grid.max(axis=0)).astype(int) + 3
    field = np.zeros((*dims, 3))
    corners = tuple(_corners(grid, dims))
    for sigma in (3.0, 1.5, 0.75):
        error = delta - np.column_stack([
            map_coordinates(field[..., dim], grid.T, order=1) for dim in range(3)
        ])
        residuals = weight[:, None] * np.column_stack((error, np.ones(len(x))))
        sums = np.zeros((np.prod(dims), 4))
        for ids, part in corners:
            np.add.at(sums, ids, part[:, None] * residuals)
        smooth = gaussian_filter(sums.reshape(*dims, 4), (sigma, sigma, sigma, 0))
        field += smooth[..., :3] / (smooth[..., 3:] + 0.1)

    def transform(points):
        result = (points - origin) @ affine[:3] + affine[3]
        query = ((result - low) / step).T
        for dim in range(3):
            result[:, dim] += map_coordinates(field[..., dim], query, order=1, mode="constant")
        return result

    return transform


def _histogram(owner, coords, n, dims, occupied, *, binary):
    """Normalize interpolated counts or the support of occupied grid cells."""
    size = int(np.prod(dims)) if occupied is None else len(occupied)
    total = csr_matrix((n, size))
    for start in range(0, len(owner), 200_000):
        rows = slice(start, start + 200_000)
        indices, values = zip(*_corners(coords[rows], dims))
        columns = np.concatenate(indices)
        if occupied is not None:
            columns = np.searchsorted(occupied, columns)
        # Include all eight corners in binary mode, even on a grid plane.
        weights = np.ones(len(columns)) if binary else np.concatenate(values)
        total += csr_matrix((weights, (np.tile(owner[rows], 8), columns)), shape=(n, size))
    if binary:
        total.data.fill(1)
        return _unit(total)
    return _unit(total.sqrt())


def _histograms(left, right, shape, transform, spacing, *, binary=False):
    """Yield one pair of sparse histograms per channel with data on both sides."""
    for (r, x), (s, y) in zip(left, right):
        if not len(r) or not len(s):
            continue
        x = transform(x)
        low = np.minimum(x.min(axis=0), y.min(axis=0))
        extent = (np.maximum(x.max(axis=0), y.max(axis=0)) - low) / spacing
        if not np.isfinite(extent).all() or np.prod(extent + 2) >= 2**63:
            raise ValueError("spacing too small for site extent")
        dims = np.floor(extent).astype(int) + 2
        x, y = (x - low) / spacing, (y - low) / spacing
        # Sparse matrix arithmetic may allocate a scratch vector per column.
        # Compress empty space when the lattice is much larger than the data.
        occupied = None
        if np.prod(dims) > max(2**20, 8 * (len(r) + len(s))):
            occupied = np.unique(np.concatenate([
                ids for cloud in (x, y) for ids, _ in _corners(cloud, dims)
            ]))
        yield (_histogram(r, x, shape[0], dims, occupied, binary=binary),
               _histogram(s, y, shape[1], dims, occupied, binary=binary))


def _similarity(left, right, i, j, shape, transform, spacing, *, binary=False):
    scores = np.zeros(len(i))
    for a, b in _histograms(left, right, shape, transform, spacing, binary=binary):
        # For broad searches, avoid copying the same histogram hundreds of
        # times. Reciprocal edges come from CSR nonzero() in source order.
        if len(i) * 64 >= shape[0] * shape[1]:
            for rows, overlap in _overlap_blocks(a, b):
                k = slice(*np.searchsorted(i, [rows.start, rows.stop]))
                scores[k] += overlap[i[k] - rows.start, j[k]]
            continue
        for start in range(0, len(i), 1024):
            batch = slice(start, start + 1024)
            scores[batch] += a[i[batch]].multiply(b[j[batch]]).sum(axis=1).A1
    return scores / len(left)


def _balance(i, j, affinity, shape):
    """Symmetric damped scaling with a unit of slack for each unmatched endpoint."""
    if not np.isfinite(affinity).all():
        raise ValueError("site affinities must be finite, check spacing and position_scales")
    matrix = csr_matrix((affinity, (i, j)), shape=shape)
    a, b = np.ones(shape[0]), np.ones(shape[1])
    for _ in range(24):
        a, b = np.sqrt(a / (1 + matrix @ b)), np.sqrt(b / (1 + matrix.T @ a))
    scores = affinity * a[i] * b[j]
    weights = csr_matrix((scores, (i, j)), shape=shape)
    # Very small reciprocal weights can underflow after the position penalty.
    weights.eliminate_zeros()
    return _SiteEvidence(weights, a, b)


def _inputs(forward, backward, source_sites, target_sites, spacing, aligned_source, target, align):
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("spacing must be positive and finite")
    if not isinstance(align, (bool, np.bool_)):
        raise ValueError("align must be a boolean")
    p, q = _stochastic(forward, "forward"), _stochastic(backward, "backward")
    n, m = p.shape
    if q.shape != (m, n):
        raise ValueError(f"backward must have shape ({m}, {n})")
    left, right = _sites(source_sites, n), _sites(target_sites, m)
    if not left or len(left) != len(right):
        raise ValueError("supply equal nonzero numbers of site channels")
    if (aligned_source is None) != (target is None):
        raise ValueError("supply both aligned_source and target")
    x = y = None
    if aligned_source is not None:
        x = _rows(aligned_source, "aligned_source", n=n, d=3)
        y = _rows(target, "target", n=m, d=3)
    return p, q, left, right, x, y


def _site_frame(p, q, left, right, spacing, align):
    if not align:
        return np.asarray
    i, j = p.multiply(q.T).nonzero()
    if not len(i):
        raise ValueError("need at least four well-supported site anchors")
    keep = (np.asarray(p[i, j]).ravel() >= 0.5) & (np.asarray(q[j, i]).ravel() >= 0.5)
    return _fit_sites(left, right, (i[keep], j[keep]), p.shape, spacing)


def _project_sites(channel, n, transform, spacing, points):
    """Encode projected distributions with samples of their characteristic function."""
    owner, xyz = channel
    axes = np.array([v for v in product((-1, 0, 1), repeat=3) if v > (0, 0, 0)], float)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    counts = np.bincount(owner, minlength=n)
    offsets = np.r_[0, counts.cumsum()]
    order = np.argsort(owner, kind="stable")
    width = len(axes) * 8
    result = np.zeros((n, width if points is None else width + len(axes)))
    # Sample the middle of each equal-mass interval. Sort each projection
    # independently so the descriptor does not depend on input site order.
    midpoints = np.arange(1, 64, 2)
    for start in range(0, n, 128):
        stop = min(n, start + 128)
        ids = order[offsets[start]:offsets[stop]]
        if not len(ids):
            continue
        projections = transform(xyz[ids]) @ axes.T
        rows = start + np.flatnonzero(counts[start:stop])
        samples = np.empty((len(rows), 32, len(axes)))
        for k, row in enumerate(rows):
            lo, hi = offsets[row:row + 2] - offsets[start]
            values = np.sort(projections[lo:hi], axis=0)
            samples[k] = values[midpoints * counts[row] // 64]
        phase = (samples[..., None] / spacing) * [2, 1, 0.5, 0.25]
        coeff = np.concatenate([np.cos(phase).mean(axis=1), np.sin(phase).mean(axis=1)], axis=2)
        flat = coeff.reshape(len(rows), -1)
        result[rows, :width] = flat / np.maximum(1e-12, np.linalg.norm(flat, axis=1, keepdims=True))
        if points is not None:
            # The two outer quantiles describe the extent along each axis.
            origin = points[rows] @ axes.T
            near = np.minimum(abs(samples[:, 0] - origin), abs(samples[:, -1] - origin))
            result[rows, width:] = np.arcsinh(near / spacing) / np.sqrt(width)
    return result


def point_site_features(
    forward: csr_matrix,
    backward: csr_matrix,
    source_sites: Sequence[tuple[ArrayLike, ArrayLike]],
    target_sites: Sequence[tuple[ArrayLike, ArrayLike]],
    *,
    spacing: float,
    aligned_source: ArrayLike | None = None,
    target: ArrayLike | None = None,
    align: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return corresponding feature columns for two clouds with attached sites.

    Use the same maps, channels, target units and anchor requirements as
    ``rank_point_sites``. Set ``align=False`` if sites already share a frame.
    The maps establish the frame and row counts. They do not restrict which
    pairs a subsequent feature search can consider.

    Each channel adds 104 unit-normalized Fourier coordinates per observation.
    These encode the distribution along 13 directions at four scales.
    Supplying aligned primary positions on both sides adds another 13
    coordinates per channel for distances to the projected boundaries.
    Both primary arrays must be in the target frame. Missing channels
    yield zero blocks. Append the returned matrices to the two feature
    arrays for ``match_point_features``, using the same scale on both sides.
    """
    p, q, left, right, x, y = _inputs(
        forward, backward, source_sites, target_sites, spacing, aligned_source, target, align,
    )
    transform = _site_frame(p, q, left, right, spacing, align)
    return (
        np.column_stack([_project_sites(c, p.shape[0], transform, spacing, x) for c in left]),
        np.column_stack([_project_sites(c, p.shape[1], np.asarray, spacing, y) for c in right]),
    )


def _overlap_blocks(a, b):
    # Bound the dense workspace independently of the number of sources.
    step = max(1, 2**21 // b.shape[0])
    transpose = b.T.tocsr()
    for start in range(0, a.shape[0], step):
        rows = slice(start, start + step)
        yield rows, (a[rows] @ transpose).toarray()


def _proposals(a, b, original, peak, k, x, y, spacing):
    """Search all destinations. Preserve original edges even at zero overlap."""
    blocks = []
    for rows, overlap in _overlap_blocks(a, b):
        score = overlap - 0.5 * peak
        score[overlap == 0] = -np.inf
        if x is not None:
            missing = overlap.max(axis=1) == 0
            if missing.any():
                d2 = cdist(x[rows][missing], y, metric="sqeuclidean")
                proximity = 1 / (1 + d2 / (2 * spacing)**2)
                score[missing] = proximity
                overlap[missing] = 0.25 * proximity
        # Strictly beat the first excluded score. An exact tie straddling
        # the boundary must not select an arbitrary subset by row index.
        if k < score.shape[1]:
            boundary = score.shape[1] - k - 1
            cutoff = np.partition(score, boundary, axis=1)[:, boundary]
            keep = score > cutoff[:, None]
        else:
            keep = np.isfinite(score)
        keep[original[rows].nonzero()] = True
        i, j = np.nonzero(keep)
        weights = np.exp(32 * (overlap[i, j] - 1))
        blocks.append(csr_matrix((weights, (i, j)), shape=score.shape))
    return vstack(blocks, format="csr")


def _blend(original, proposals):
    scaled = proposals.multiply(0.75 / proposals.sum(axis=1).A)
    return 0.25 * original + scaled


def _extra_maps(maps, shape, name):
    if not isinstance(maps, (tuple, list)) or len(maps) != 2:
        raise ValueError(f"{name} must contain forward and backward maps")
    a = _stochastic(maps[0], f"{name} forward")
    b = _stochastic(maps[1], f"{name} backward")
    if a.shape != shape or b.shape != shape[::-1]:
        raise ValueError(f"{name} maps must have the same shapes as the original maps")
    return a, b


def _supplement(original, weights):
    """Add only missing directions, preserving relative weights on existing edges."""
    novel = weights - weights.multiply(original.astype(bool))
    combined = original + novel
    scale = 1 / combined.sum(axis=1).A1
    combined.data *= np.repeat(scale, np.diff(combined.indptr))
    return combined


def expand_point_candidates(
    forward: csr_matrix,
    backward: csr_matrix,
    source_sites: Sequence[tuple[ArrayLike, ArrayLike]],
    target_sites: Sequence[tuple[ArrayLike, ArrayLike]],
    *,
    k: int,
    supplement: tuple[csr_matrix, csr_matrix] | None = None,
    spacing: float,
    aligned_source: ArrayLike | None = None,
    target: ArrayLike | None = None,
    align: bool = True,
) -> tuple[csr_matrix, csr_matrix]:
    """Expand both soft maps with neighbors found by comparing site distributions.

    Inputs follow ``rank_point_sites``. Each direction proposes up to ``k``
    positive-overlap neighbors per row. The search discounts destinations
    that have better matches elsewhere and omits ties across the boundary.
    Supply both aligned primary position arrays to search by distance for
    rows with no overlap. Automatic alignment uses the original maps.

    Supply ``supplement=(extra_forward, extra_backward)`` to include
    reciprocal candidates from a broader feature search. Add their
    geometric mean only to missing directions and normalize each row.

    Return two row-stochastic CSR matrices. Both contain the union of
    the old and new edges in either direction, so a row may have more
    than ``k`` entries. Each map mixes its original weights with a softmax
    of the site overlaps. Pass the resulting maps to ``rank_point_sites``
    for one-to-one selection. Expansion scores every pair in blocks.
    """
    p, q, left, right, x, y = _inputs(
        forward, backward, source_sites, target_sites, spacing, aligned_source, target, align,
    )
    n, m = p.shape
    k = _neighbor_count(k, max(n, m))
    extra = None
    if supplement is not None:
        a, b = _extra_maps(supplement, p.shape, "supplement")
        extra = a.sqrt().multiply(b.T.sqrt())
        del a, b
    transform = _site_frame(p, q, left, right, spacing, align)
    channels = list(_histograms(left, right, p.shape, transform, spacing))
    if channels:
        a, b = (hstack(parts, format="csr") for parts in zip(*channels))
        a.data /= len(left)
    else:
        a, b = csr_matrix((n, 1)), csr_matrix((m, 1))
    del channels, left, right
    # A destination's strongest overlap discounts its score in the other
    # direction. Compute both maxima without keeping the Cartesian product.
    first, second = np.empty(n), np.zeros(m)
    for rows, overlap in _overlap_blocks(a, b):
        first[rows] = overlap.max(axis=1)
        np.maximum(second, overlap.max(axis=0), out=second)
    proposals = _proposals(a, b, p, second, k, x, y, spacing)
    reverse = _proposals(b, a, q, first, k, y, x, spacing)
    joint = proposals.maximum(reverse.T).tocsr()
    del a, b, proposals, reverse
    p, q = _blend(p, joint), _blend(q, joint.T.tocsr())
    if extra is None:
        return p, q
    return _supplement(p, extra), _supplement(q, extra.T.tocsr())


def rank_point_sites(
    forward: csr_matrix,
    backward: csr_matrix,
    source_sites: Sequence[tuple[ArrayLike, ArrayLike]],
    target_sites: Sequence[tuple[ArrayLike, ArrayLike]],
    *,
    spacing: float,
    aligned_source: ArrayLike | None = None,
    target: ArrayLike | None = None,
    source: ArrayLike | None = None,
    aligned_target: ArrayLike | None = None,
    position_scales: tuple[ArrayLike, ArrayLike] | None = None,
    align: bool = True,
    wide: tuple[csr_matrix, csr_matrix] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rank reciprocal candidates using point clouds attached to each observation.

    Supply independent row-stochastic maps as for ``rank_point_pairs``.
    Each site channel is a pair of integer owner indices and a (k, 3)
    position array. Channel order must agree. Owners index the original
    observations. A single observation may own many sites or none.

    Set ``spacing`` to a positive grid spacing in target units. By default
    well-supported reciprocal matches align all source sites to the target
    frame with an affine fit and a local correction. This needs at least
    four noncoplanar centroid pairs with eight sites on each side and
    both map weights at least one half. Use ``align=False`` when site
    positions already share a frame. Optionally pass aligned primary
    source positions and target positions to favor nearby candidates.
    To average squared errors in both frames, also pass ``source`` and
    ``aligned_target``. Use the same physical units on both sides. In
    that case ``position_scales`` can supply positive multipliers for
    the two distance scales, one per source and one per target. See
    ``PointCloudRegistration.residual_scales``.

    Compare interpolated site distributions and occupied grid corners
    at half the spacing. Each scale fits its own alignment. Missing
    channels contribute zero overlap. For a second, wider search pass
    ``wide=(wide_forward, wide_backward)`` with the same indexing, e.g.
    from ``expand_point_candidates``. With two searches, soften the short
    prior by normalizing its square roots after selecting the anchors.
    Both searches balance independently. A candidate seen by just one
    search gets more weight when its endpoints are free in the other.

    Returns one-to-one index pairs and descending, uncalibrated scores.
    Contested ties abstain. Close rivals limit exclusive candidates'
    confidence even when very little mass remains unmatched.
    """
    short, broad = _evidence(
        forward, backward, source_sites, target_sites, spacing=spacing, wide=wide,
        aligned_source=aligned_source, target=target, align=align, source=source,
        aligned_target=aligned_target, position_scales=position_scales,
    )
    return _rank(short, broad)


def _evidence(forward, backward, source_sites, target_sites, *, spacing, wide=None,
              aligned_source=None, target=None, source=None, aligned_target=None,
              position_scales=None, align=True):
    """Validate the shared inputs once and balance each candidate list."""
    p, q, left, right, x, y = _inputs(
        forward, backward, source_sites, target_sites, spacing, aligned_source, target, align,
    )
    positions = _positions(p.shape, x, y, source, aligned_target, position_scales)
    extra = None if wide is None else _extra_maps(wide, p.shape, "wide")

    def search(u, v, *, soften):
        edges = _site_affinity(u, v, left, right, spacing, align, soften)
        return _spatial_balance(edges, p.shape, spacing, positions)

    short = search(p, q, soften=extra is not None)
    return short, None if extra is None else search(*extra, soften=False)


def _positions(shape, x, y, source, aligned_target, position_scales):
    if source is None and aligned_target is None and position_scales is None:
        return x, y, None, None, None
    if x is None or y is None or source is None or aligned_target is None:
        raise ValueError("supply source, aligned_source, target and aligned_target for both frames")
    a = _rows(source, "source", n=shape[0], d=3)
    b = _rows(aligned_target, "aligned_target", n=shape[1], d=3)
    if position_scales is not None:
        sx, sy = (np.asarray(v, dtype=float) for v in position_scales)
        for scale, n in zip((sx, sy), shape):
            if scale.shape != (n,) or not np.isfinite(scale).all() or np.any(scale <= 0):
                raise ValueError("position_scales must contain a positive finite scale per point")
        position_scales = sx, sy
    return x, y, a, b, position_scales


def _site_affinity(p, q, left, right, spacing, align, soften):
    """Use a separate site alignment at each histogram scale."""
    i, j = p.sqrt().multiply(q.T.sqrt()).nonzero()
    if not len(i):
        return i, j, np.empty(0)
    u = np.asarray(p[i, j]).ravel()
    v = np.asarray(q[j, i]).ravel()

    def compare(step, *, binary=False):
        transform = np.asarray
        if align:
            anchors = (u >= 0.5) & (v >= 0.5)
            transform = _fit_sites(left, right, (i[anchors], j[anchors]), p.shape, step)
        return _similarity(left, right, i, j, p.shape, transform, step, binary=binary)

    evidence = 8 * (compare(spacing) - 0.25) + 16 * (compare(spacing / 2, binary=True) - 0.25)
    if soften:
        # _inputs made private copies and removed explicit zeros. Normalize
        # over the full directional rows, including one-sided alternatives.
        for mapping in (p, q):
            np.sqrt(mapping.data, out=mapping.data)
            mapping.data /= np.repeat(mapping.sum(axis=1).A1, np.diff(mapping.indptr))
        u = np.asarray(p[i, j]).ravel()
        v = np.asarray(q[j, i]).ravel()
    affinity = np.sqrt(u) * np.sqrt(v) * np.exp(evidence)
    return i, j, affinity


def _spatial_balance(edges, shape, spacing, positions):
    i, j, affinity = edges
    x, y, a, b, scales = positions
    if x is not None:
        # Keep the two sets of coordinate differences bounded on wide searches.
        for start in range(0, len(i), 65_536):
            idx = slice(start, start + 65_536)
            r, c = i[idx], j[idx]
            d2 = np.sum(((x[r] - y[c]) / (2 * spacing))**2, axis=1)
            if a is not None:
                reverse = np.sum(((a[r] - b[c]) / (2 * spacing))**2, axis=1)
                if scales is not None:
                    with np.errstate(invalid="ignore", divide="ignore"):
                        d2 /= scales[0][r]**2
                        reverse /= scales[1][c]**2
                d2 = (d2 + reverse) / 2
            affinity[idx] /= 1 + d2
    return _balance(i, j, affinity, shape)


def _select(weights):
    """Choose disjoint pairs, including all competing candidates in tie handling."""
    i = np.repeat(np.arange(weights.shape[0]), np.diff(weights.indptr))
    j = weights.indices
    keep = _greedy_pairs(i, j, weights.data, weights.shape)
    return np.column_stack((i[keep], j[keep])).astype(np.intp)


def _ordered(pairs, scores):
    order = np.argsort(-scores, kind="stable")
    return pairs[order], scores[order]


def _rank(short, broad=None):
    if broad is None:
        pairs = _select(short.weights)
        return _ordered(pairs, _confidence(short.weights, *pairs.T))
    assignment = _shared_weights(short, broad)
    return _shared_scores(_select(assignment), short, broad, assignment)


def _availability(search, i, j):
    return np.sqrt(search.source_slack[i]) * np.sqrt(search.target_slack[j])


def _shared_weights(first, second):
    """Impute only exclusive edges, discounted by competition in the other search."""
    common = first.weights.astype(bool).multiply(second.weights.astype(bool))
    total = first.weights + second.weights
    for own, other in ((first, second), (second, first)):
        extra = own.weights - own.weights.multiply(common)
        rows = np.repeat(np.arange(extra.shape[0]), np.diff(extra.indptr))
        extra.data *= _availability(other, rows, extra.indices)
        total += extra
    total.data *= .5
    total.eliminate_zeros()
    return total


def _rivals(matrix, i, j):
    """Strongest alternative at each endpoint of disjoint pairs."""
    rivals = matrix.copy()
    rivals[i, j] = 0
    return (rivals.max(axis=1).toarray().ravel()[i],
            rivals.max(axis=0).toarray().ravel()[j])


def _confidence(matrix, i, j):
    """Compare observed weights to the strongest alternative at each endpoint."""
    if not len(i):
        return np.empty(0)
    row, col = _rivals(matrix, i, j)
    chosen = np.asarray(matrix[i, j]).ravel()
    return 2 * chosen / (1 + chosen + np.sqrt(row * col))


def _shared_scores(pairs, first, second, assignment):
    if not len(pairs):
        return pairs, np.empty(0)
    i, j = pairs.T
    a, b = (np.asarray(s.weights[i, j]).ravel() for s in (first, second))
    shared = (a > 0) & (b > 0)
    scores = np.empty(len(i))
    if shared.any():
        # Keep the original confidence for every retained two-search edge.
        # An imputed vote must not count as a second observation of a rival.
        mean = (first.weights + second.weights) * .5
        scores[shared] = _confidence(mean, i[shared], j[shared])
    if (~shared).any():
        r, c = i[~shared], j[~shared]
        left, right = _availability(first, r, c), _availability(second, r, c)
        h = np.where(a[~shared] > 0, left, right)
        g = np.where(a[~shared] > 0, right, left)
        mass = (a[~shared] + b[~shared]) * g
        # A crowded row can have tiny slack even if all its candidates
        # are nearly tied. Limit the odds by the squared winner/rival ratio.
        rival = np.maximum(*_rivals(assignment, r, c))
        chosen = np.asarray(assignment[r, c]).ravel()
        bound = (chosen / np.hypot(chosen, rival))**2
        scores[~shared] = np.minimum(mass / (mass + h), bound)
    return _ordered(pairs, scores)
