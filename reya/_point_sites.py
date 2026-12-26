"""Compare spatial distributions of secondary points attached to each observation."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Literal, Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.spatial.distance import cdist

from ._point_features import _greedy_pairs, _rows, _stochastic, _unit
from .registration import _neighbor_count


@dataclass(frozen=True)
class SiteEvidence:
    """Balanced candidate weights and the two vectors used to scale them.

    Obtain this from ``point_site_weights(..., return_slack=True)``. Each
    weight equals the affinity times its source and target slack factors.
    Keep the factors with their matrix. Finite balancing iterations mean
    that subtracting a row or column sum from one can give a different,
    even negative, value.
    """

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


def _confidence(i, j, scores, keep, shape):
    """Compare each selected edge to the best alternative at either endpoint."""
    other = scores.copy()
    other[keep] = 0
    a, b = np.zeros(shape[0]), np.zeros(shape[1])
    np.maximum.at(a, i, other)
    np.maximum.at(b, j, other)
    # No other selected edge shares either endpoint of this pair.
    rival = np.sqrt(a[i[keep]] * b[j[keep]])
    chosen = scores[keep]
    return 2 * chosen / (1 + chosen + rival)


def _balance(i, j, affinity, shape):
    """Symmetric damped scaling with a unit of slack for each unmatched endpoint."""
    matrix = csr_matrix((affinity, (i, j)), shape=shape)
    a, b = np.ones(shape[0]), np.ones(shape[1])
    for _ in range(24):
        a, b = np.sqrt(a / (1 + matrix @ b)), np.sqrt(b / (1 + matrix.T @ a))
    scores = affinity * a[i] * b[j]
    return SiteEvidence(csr_matrix((scores, (i, j)), shape=shape), a, b)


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


def expand_point_candidates(
    forward: csr_matrix,
    backward: csr_matrix,
    source_sites: Sequence[tuple[ArrayLike, ArrayLike]],
    target_sites: Sequence[tuple[ArrayLike, ArrayLike]],
    *,
    k: int,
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
    return _blend(p, joint), _blend(q, joint.T.tocsr())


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
    mode: Literal["mass", "occupancy"] = "mass",
    prior_power: float = 1.0,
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

    The default ``mode="mass"`` compares interpolated site distributions.
    Use ``mode="occupancy"`` to combine the mass comparison with a second
    grid at half the spacing. On this grid, each occupied corner counts
    once per owner regardless of sampling density. Automatic alignment
    is fitted separately at each scale. After one-to-one selection the
    score also accounts for competing matches at the two endpoints.

    Set ``prior_power`` between zero and one to reduce the influence
    of the initial weights during assignment. Each map's positive
    weights are raised to this power and normalized by row. One keeps
    the original weights. Zero makes each row uniform on its support.
    The original weights always determine the site alignment anchors.

    The result is an array of one-to-one index pairs and descending
    scores. A missing channel contributes zero overlap for that pair.
    Scores reflect competition in both directions and are uncalibrated.
    To combine searches before selection, see ``point_site_weights``
    and ``rank_site_weights``.
    """
    weights = point_site_weights(
        forward, backward, source_sites, target_sites, spacing=spacing,
        aligned_source=aligned_source, target=target, align=align, mode=mode,
        source=source, aligned_target=aligned_target, position_scales=position_scales,
        prior_power=prior_power,
    )
    return rank_site_weights(weights, mode=mode)


def point_site_weights(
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
    mode: Literal["mass", "occupancy"] = "mass",
    prior_power: float = 1.0,
    return_slack: bool = False,
) -> csr_matrix | SiteEvidence:
    """Return balanced weights for all reciprocal site candidates.

    Site arguments are as for ``rank_point_sites``. The sparse result has
    the shape of ``forward``. It retains competing edges before one-to-one
    selection and allows unmatched mass at each endpoint. Leave row and
    column sums as returned.

    For two searches with the same source and target indexing, average
    their matrices and pass the result to ``rank_site_weights`` with the
    same ``mode``. An edge absent from one search contributes zero there.
    To share evidence on candidates found by only one search, set
    ``return_slack=True`` in both calls and pass the two ``SiteEvidence``
    results to ``rank_site_consensus``.
    """
    if not isinstance(return_slack, (bool, np.bool_)):
        raise ValueError("return_slack must be a boolean")
    if mode not in ("mass", "occupancy"):
        raise ValueError('mode must be "mass" or "occupancy"')
    if not np.isfinite(prior_power) or not 0 <= prior_power <= 1:
        raise ValueError("prior_power must be finite and between zero and one")
    p, q, left, right, x, y = _inputs(
        forward, backward, source_sites, target_sites, spacing, aligned_source, target, align,
    )
    positions = _positions(p.shape, x, y, source, aligned_target, position_scales)
    edges = _site_affinity(p, q, left, right, spacing, align, mode, prior_power)
    return _spatial_balance(edges, p.shape, spacing, positions, return_slack=return_slack)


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


def _site_affinity(p, q, left, right, spacing, align, mode, prior_power):
    """Compute site and search evidence once for any number of spatial priors."""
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

    evidence = 16 * (compare(spacing) - 0.25)
    if mode == "occupancy":
        evidence = 0.5 * evidence + 16 * (compare(spacing / 2, binary=True) - 0.25)
    if prior_power != 1:
        # _inputs made private copies and removed explicit zeros. Normalize
        # over the full directional rows, including one-sided alternatives.
        for mapping in (p, q):
            mapping.data **= prior_power
            mapping.data /= np.repeat(mapping.sum(axis=1).A1, np.diff(mapping.indptr))
        u = np.asarray(p[i, j]).ravel()
        v = np.asarray(q[j, i]).ravel()
    affinity = np.sqrt(u) * np.sqrt(v) * np.exp(evidence)
    return i, j, affinity


def _spatial_balance(edges, shape, spacing, positions, *, return_slack=False):
    i, j, affinity = edges
    x, y, a, b, scales = positions
    if x is not None:
        affinity = affinity.copy()
        # Keep the two sets of coordinate differences bounded on wide searches.
        for start in range(0, len(i), 65_536):
            idx = slice(start, start + 65_536)
            r, c = i[idx], j[idx]
            d2 = np.sum(((x[r] - y[c]) / (2 * spacing))**2, axis=1)
            if a is not None:
                reverse = np.sum(((a[r] - b[c]) / (2 * spacing))**2, axis=1)
                if scales is not None:
                    d2 /= scales[0][r]**2
                    reverse /= scales[1][c]**2
                d2 = (d2 + reverse) / 2
            affinity[idx] /= 1 + d2
    result = _balance(i, j, affinity, shape)
    return result if return_slack else result.weights


def _weight_matrix(weights):
    matrix = csr_matrix(weights, copy=True)
    if min(matrix.shape) == 0 or matrix.dtype.kind not in "buif":
        raise ValueError("weights must be a nonempty real matrix")
    matrix = matrix.astype(float, copy=False)
    matrix.sum_duplicates()
    if not np.isfinite(matrix.data).all() or np.any(matrix.data < 0):
        raise ValueError("weights must be finite and nonnegative")
    matrix.eliminate_zeros()
    return matrix


def rank_site_weights(
    weights: csr_matrix, *, mode: Literal["mass", "occupancy"] = "mass",
) -> tuple[np.ndarray, np.ndarray]:
    """Select one-to-one pairs from a balanced matrix or a weighted mean.

    Supply nonnegative weights from ``point_site_weights``. Zero entries
    cannot win. Selection proceeds by descending weight and abstains on
    contested ties. In ``mass`` mode the score is the selected weight.
    In ``occupancy`` mode competition at both endpoints also affects the
    score. Returns pairs and scores sorted by descending score.
    """
    if mode not in ("mass", "occupancy"):
        raise ValueError('mode must be "mass" or "occupancy"')
    matrix = _weight_matrix(weights)
    i = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
    j, scores = matrix.indices, matrix.data
    keep = _greedy_pairs(i, j, scores, matrix.shape)
    pairs = np.column_stack((i[keep], j[keep])).astype(np.intp)
    if mode == "occupancy":
        values = _confidence(i, j, scores, keep, matrix.shape)
        order = np.argsort(-values, kind="stable")
        return pairs[order], values[order]
    return pairs, scores[keep]


def _checked_evidence(search):
    if not isinstance(search, SiteEvidence):
        raise TypeError("expected SiteEvidence from point_site_weights with return_slack=True")
    weights = _weight_matrix(search.weights)
    factors = []
    for values, n in zip((search.source_slack, search.target_slack), weights.shape):
        scale = np.asarray(values)
        if (scale.shape != (n,) or scale.dtype.kind not in "fiu" or not np.isfinite(scale).all()
                or np.any(scale <= 0) or np.any(scale > 1)):
            raise ValueError("slack factors must have one finite value in (0, 1] per endpoint")
        factors.append(scale.astype(float, copy=False))
    return SiteEvidence(weights, *factors)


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
    return total * .5


def _rivals(matrix, i, j):
    """Strongest alternative at each endpoint of disjoint pairs."""
    rivals = matrix.copy()
    rivals[i, j] = 0
    return (rivals.max(axis=1).toarray().ravel()[i],
            rivals.max(axis=0).toarray().ravel()[j])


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
        row, col = _rivals(mean, i[shared], j[shared])
        chosen = (a[shared] + b[shared]) * .5
        scores[shared] = 2 * chosen / (1 + chosen + np.sqrt(row * col))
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
    order = np.argsort(-scores, kind="stable")
    return pairs[order], scores[order]


def rank_site_consensus(
    first: SiteEvidence, second: SiteEvidence,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine two site searches using the unmatched mass at each endpoint.

    Supply two results of ``point_site_weights(..., return_slack=True)``
    with the same indexing and site mode. The two inputs are interchangeable.
    For an edge present in both searches use the mean weight and standard
    occupancy confidence with the original mean rivals.
    For an edge present in only one search let w be
    its weight, and h and g the geometric means of its two endpoint factors
    in the observing and missing searches respectively.

    The exclusive edge competes at weight w(1 + g)/2. This gives full weight
    when both endpoints are free in the other search. Its score starts at
    w g / (w g + h). The odds are capped at the squared ratio of its
    assignment weight to the strongest rival at either endpoint. As for
    ``rank_site_weights``, contested ties abstain. Returns one-to-one pairs
    and descending, uncalibrated scores.
    """
    first, second = _checked_evidence(first), _checked_evidence(second)
    if first.weights.shape != second.weights.shape:
        raise ValueError("both searches must have the same shape")
    assignment = _shared_weights(first, second)
    pairs, _ = rank_site_weights(assignment)
    return _shared_scores(pairs, first, second, assignment)


def supplement_point_candidates(
    forward: csr_matrix,
    backward: csr_matrix,
    extra_forward: csr_matrix,
    extra_backward: csr_matrix,
) -> tuple[csr_matrix, csr_matrix]:
    """Add missing edges supported in both of two supplemental maps.

    All four maps must be row-stochastic and refer to the same two
    populations in the same order. For each reciprocal supplemental edge
    use the geometric mean of its two weights. Add this weight only where
    the original direction is missing, then normalize each row. This
    preserves the relative weights of pre-existing alternatives.
    """
    p, q = _stochastic(forward, "forward"), _stochastic(backward, "backward")
    a = _stochastic(extra_forward, "extra_forward")
    b = _stochastic(extra_backward, "extra_backward")
    if p.shape != a.shape or q.shape != b.shape or q.shape != p.T.shape:
        raise ValueError("both map pairs must use the same source and target shapes")
    extra = a.sqrt().multiply(b.T.sqrt())

    def add(original, weights):
        novel = weights - weights.multiply(original.astype(bool))
        combined = original + novel
        scale = 1 / combined.sum(axis=1).A1
        combined.data *= np.repeat(scale, np.diff(combined.indptr))
        return combined

    return add(p, extra), add(q, extra.T.tocsr())
