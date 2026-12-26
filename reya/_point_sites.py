"""Compare spatial distributions of secondary points attached to each observation."""
from __future__ import annotations

from itertools import product
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import csr_matrix

from ._point_features import _greedy_pairs, _rows, _stochastic, _unit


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


def _histogram(owner, coords, n, dims, occupied):
    """Normalize square roots of each owner's interpolated site counts."""
    size = int(np.prod(dims)) if occupied is None else len(occupied)
    total = csr_matrix((n, size))
    for start in range(0, len(owner), 200_000):
        rows = slice(start, start + 200_000)
        indices, values = zip(*_corners(coords[rows], dims))
        columns = np.concatenate(indices)
        if occupied is not None:
            columns = np.searchsorted(occupied, columns)
        total += csr_matrix((np.concatenate(values), (np.tile(owner[rows], 8), columns)),
                            shape=(n, size))
    return _unit(total.sqrt())


def _similarity(left, right, i, j, shape, transform, spacing):
    scores = np.zeros(len(i))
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
        a = _histogram(r, x, shape[0], dims, occupied)
        b = _histogram(s, y, shape[1], dims, occupied)
        for start in range(0, len(i), 1024):
            batch = slice(start, start + 1024)
            scores[batch] += a[i[batch]].multiply(b[j[batch]]).sum(axis=1).A1
    return scores / len(left)


def _balance(i, j, affinity, shape):
    """Symmetric damped scaling with a unit of slack for each unmatched endpoint."""
    matrix = csr_matrix((affinity, (i, j)), shape=shape)
    a, b = np.ones(shape[0]), np.ones(shape[1])
    for _ in range(24):
        a, b = np.sqrt(a / (1 + matrix @ b)), np.sqrt(b / (1 + matrix.T @ a))
    return affinity * a[i] * b[j]


def rank_point_sites(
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

    The result is an array of one-to-one index pairs and descending
    scores. A missing channel contributes zero overlap for that pair.
    Scores reflect competition in both directions and are uncalibrated.
    """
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
    if aligned_source is not None:
        x = _rows(aligned_source, "aligned_source", n=n, d=3)
        y = _rows(target, "target", n=m, d=3)
    i, j = p.sqrt().multiply(q.T.sqrt()).nonzero()
    if not len(i):
        return np.empty((0, 2), dtype=np.intp), np.empty(0)
    u = np.asarray(p[i, j]).ravel()
    v = np.asarray(q[j, i]).ravel()
    transform = np.asarray
    if align:
        keep = (u >= 0.5) & (v >= 0.5)
        transform = _fit_sites(left, right, (i[keep], j[keep]), p.shape, spacing)
    overlap = _similarity(left, right, i, j, p.shape, transform, spacing)
    affinity = np.sqrt(u) * np.sqrt(v) * np.exp(16 * (overlap - 0.25))
    if aligned_source is not None:
        affinity /= 1 + np.sum(((x[i] - y[j]) / (2 * spacing))**2, axis=1)
    scores = _balance(i, j, affinity, p.shape)
    keep = _greedy_pairs(i, j, scores, p.shape)
    return np.column_stack((i[keep], j[keep])).astype(np.intp), scores[keep]
