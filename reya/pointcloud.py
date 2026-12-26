"""Mesh-free conformal alignment of point measures in three dimensions."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations, product
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize, root
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import i1e

from ._point_features import _rows, _stochastic
from ._point_features import match_point_features as match_point_features
from ._point_features import rank_point_pairs as rank_point_pairs
from ._point_features import supported_point_pairs as supported_point_pairs
from ._point_sites import SiteEvidence as SiteEvidence
from ._point_sites import expand_point_candidates as expand_point_candidates
from ._point_sites import point_site_features as point_site_features
from ._point_sites import point_site_weights as point_site_weights
from ._point_sites import rank_point_sites as rank_point_sites
from ._point_sites import rank_site_consensus as rank_site_consensus
from ._point_sites import rank_site_weights as rank_site_weights
from ._point_sites import supplement_point_candidates as supplement_point_candidates
from ._validation import as_points
from .mobius import _weights
from .registration import _neighbor_count, _soft_neighbors
from .soft import SoftCorrespondence, _landmark_pairs


@dataclass(frozen=True)
class _Frame:
    center: np.ndarray
    scale: float

    def lift(self, points):
        q = (points - self.center) / self.scale
        f = 2 / (1 + np.einsum("ij,ij->i", q, q))
        return np.column_stack((q * f[:, None], 1 - f))

    def project(self, points):
        denominator = 1 - points[:, 3]
        # Avoid cancellation close to the north pole of the unit sphere.
        north = points[:, 3] > 0
        denominator[north] = np.sum(points[north, :3] ** 2, axis=1) / (1 + points[north, 3])
        if np.any(denominator <= 1e-24):
            raise ValueError("query maps too close to the stereographic pole")
        return self.center + self.scale * points[:, :3] / denominator[:, None]


@dataclass(frozen=True)
class PointCloudRefinement:
    """Local positions in the opposite cloud's frame and sparse matches.

    The two position arrays preserve their respective input orders. These
    independent deformations have no conformality or inverse guarantee.
    """

    aligned_source: np.ndarray
    aligned_target: np.ndarray
    correspondence: SoftCorrespondence
    method: Literal["local", "robust", "density"] = "local"


@dataclass(frozen=True)
class PointCloudRegistration:
    """A conformal map of ambient space and two sparse interpolation maps.

    The orthogonal four-dimensional matrix acts on row vectors in the
    balanced stereographic frames. Its determinant gives the orientation.
    Candidate scores are sampled squared chord costs or, for a supplied
    coupling, the weighted mean squared chord cost over reciprocal pairs.
    """

    correspondence: SoftCorrespondence
    rotation: np.ndarray
    _source: _Frame
    _target: _Frame
    _points: tuple[np.ndarray, np.ndarray] = field(repr=False)
    _mass: tuple[np.ndarray, np.ndarray] = field(repr=False)
    _landmarks: np.ndarray | None = field(repr=False)
    _k: int
    _seed: int
    _coupling: csr_matrix | None = field(default=None, repr=False)

    def transform(self, points: ArrayLike, *, inverse: bool = False) -> np.ndarray:
        """Map rows of 3D coordinates, raising at the map's pole.

        Set ``inverse=True`` to map target coordinates back to the source.
        This evaluates the continuous map, independent of interpolation.
        """
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("query points must be finite with shape (n, 3)")
        if inverse:
            return self._source.project(self._target.lift(points) @ self.rotation.T)
        return self._target.project(self._source.lift(points) @ self.rotation)

    def density(
        self,
        points: ArrayLike,
        *,
        bandwidth: float,
        side: Literal["source", "target"] = "source",
        spherical: bool = False,
    ) -> np.ndarray:
        """Evaluate a normalized density per unit volume in a cloud's 3D frame.

        Supply query points in the original coordinates of the selected side.
        Each observation contributes its fitted mass to an isotropic kernel
        on the balanced unit three-sphere. The bandwidth is a positive chord
        length on that sphere. The lift's volume factor converts the result
        to density in physical coordinates. Use ``spherical=True`` to return
        density per unit surface measure on the sphere before this conversion.
        Both sides use their own samples.

        This evaluates the measure used for global registration. It includes
        each sample's own contribution at that sample. Evaluation takes time
        proportional to the product of the query and observation counts.
        """
        if side not in ("source", "target"):
            raise ValueError("side must be 'source' or 'target'")
        if not isinstance(spherical, (bool, np.bool_)):
            raise ValueError("spherical must be a boolean")
        if (not np.isscalar(bandwidth) or np.asarray(bandwidth).dtype.kind not in "iuf"
                or not np.isfinite(bandwidth) or bandwidth <= 0):
            raise ValueError("bandwidth must be finite and positive")
        index = int(side == "target")
        frame = self._target if index else self._source
        xyz = _rows(points, "points", d=3)
        queries, atoms = frame.lift(xyz), frame.lift(self._points[index])
        # Integral of exp(kappa * (cos(theta) - 1)) over S^3.
        kappa = 1.0 / float(bandwidth) / float(bandwidth)
        normalizer = 4 * np.pi**2 * i1e(kappa) / kappa if kappa > 1e-16 else 2 * np.pi**2
        if not np.isfinite(normalizer) or normalizer < np.finfo(float).tiny:
            raise ValueError("bandwidth is too small for a finite density")
        result = np.empty(len(xyz))
        block = max(1, 2**21 // len(atoms))
        for start in range(0, len(xyz), block):
            rows = slice(start, start + block)
            kernel = cdist(queries[rows], atoms, metric="sqeuclidean")
            kernel *= -0.5 * kappa
            np.exp(kernel, out=kernel)
            result[rows] = kernel @ self._mass[index]
        if spherical:
            return result / normalizer
        offset = (xyz - frame.center) / frame.scale
        dilation = (2 / frame.scale) / (1 + np.einsum("ij,ij->i", offset, offset))
        return result * dilation**3 / normalizer

    def refine_density(
        self,
        source_features: ArrayLike | None = None,
        target_features: ArrayLike | None = None,
        *,
        neighbors: int = 128,
        query_fraction: float = 0.0,
    ) -> PointCloudRefinement:
        """Estimate local shifts from the reciprocal matches of nearby points.

        Requires a fit from ``register_point_coupling``. Each point uses at
        most ``neighbors`` other points in its own cloud. Supply nonnegative
        feature rows to weight neighbors by cosine similarity. For regional
        counts, square roots encode overlap of the corresponding distributions.
        A zero feature row receives no neighbor correction.

        For position prediction, set ``query_fraction`` in (0, 0.5] to
        also use the query's own reciprocal candidates. Their correction
        is bounded by this fraction of the distance to the nearest other
        prediction in the same frame. Zero keeps the neighbor estimate.
        Positive values reuse the evidence for the point being predicted.

        The global transform remains conformal. The two local corrections
        need neither be conformal nor be inverses of one another.
        """
        if self._coupling is None:
            raise ValueError("refine_density requires register_point_coupling")
        if (not np.isscalar(query_fraction) or np.asarray(query_fraction).dtype.kind not in "iuf"
                or not np.isfinite(query_fraction) or not 0 <= query_fraction <= 0.5):
            raise ValueError("query_fraction must be between zero and 0.5")
        if (source_features is None) != (target_features is None):
            raise ValueError("supply both source_features and target_features")
        x, y = self._points
        f = g = None
        if source_features is not None:
            f = _rows(source_features, "source_features", n=len(x))
            g = _rows(target_features, "target_features", n=len(y), d=f.shape[1])
            if np.any(f < 0) or np.any(g < 0):
                raise ValueError("density features must be nonnegative")
        forward = _density_shift(x, self.transform(x), y, self._coupling, f, neighbors)
        reverse = _density_shift(y, self.transform(y, inverse=True), x, self._coupling.T, g, neighbors)
        if query_fraction:
            forward, reverse = _query_positions(
                x, y, forward, reverse, self._coupling, query_fraction,
            )
        return self._refinement(forward, reverse, "density")

    def residual_scales(
        self, refinement: PointCloudRefinement, *, scale: float, neighbors: int = 128,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Estimate relative spatial uncertainty from nearby reciprocal pairs.

        Supply a refinement of this fit and a positive residual scale in
        the common physical units. For each direction, smooth the robust
        squared residuals of other points, then shrink their local mean
        toward the population median. The two vectors scale distances in
        ``point_site_weights`` via its ``position_scales`` argument. Values
        above one reduce the penalty where nearby votes disagree.
        """
        if self._coupling is None:
            raise ValueError("residual_scales requires register_point_coupling")
        if (not np.isscalar(scale) or np.asarray(scale).dtype.kind not in "iuf"
                or not np.isfinite(scale) or scale <= 0):
            raise ValueError("scale must be positive and finite")
        x, y = self._points
        a = _rows(refinement.aligned_source, "aligned_source", n=len(x), d=3)
        b = _rows(refinement.aligned_target, "aligned_target", n=len(y), d=3)
        return (
            _residual_scale(x, a, y, self._coupling, scale, neighbors),
            _residual_scale(y, b, x, self._coupling.T, scale, neighbors),
        )

    def refine(
        self, *, method: Literal["auto", "local", "robust"] = "auto",
    ) -> PointCloudRefinement:
        """Estimate local displacements after global alignment.

        Automatic mode uses robust fitting when both clouds have a typical
        point spacing below the initial loss width. Otherwise it uses local
        averaging. The result reports the chosen method.

        Use "local" to average closest-point residuals over neighborhoods.
        Use "robust" to fit an affine correction and smooth local shifts
        while reducing the influence of distant matches. Missing regions
        and exact symmetries can still cause errors. The original global
        registration is unchanged.
        """
        x, y = self._points
        a, b = self._mass
        pairs = self._landmarks
        reverse_pairs = None if pairs is None else pairs[:, ::-1]
        if method == "auto":
            method = "robust" if _dense(x, a) and _dense(y, b) else "local"
        if method == "robust":
            parity = np.sign(np.linalg.det(self.rotation))
            forward = _robust_deform(x, self.transform(x), y, a, b, pairs, self._seed, parity)
            reverse = _robust_deform(
                y, self.transform(y, inverse=True), x, b, a, reverse_pairs, self._seed, parity,
            )
        elif method == "local":
            forward = _deform(self.transform(x), y, a, b, pairs, self._seed)
            reverse = _deform(self.transform(y, inverse=True), x, b, a, reverse_pairs, self._seed)
        else:
            raise ValueError("method must be 'auto', 'local' or 'robust'")
        return self._refinement(forward, reverse, method)

    def _refinement(self, forward, reverse, method):
        x, y = self._points
        coarse = self.correspondence
        maps = SoftCorrespondence(
            _soft_neighbors(forward, y, self._k), _soft_neighbors(reverse, x, self._k),
            coarse.selected_candidate, coarse.candidate_scores.copy(),
        )
        return PointCloudRefinement(forward, reverse, maps, method)


def _weighted_median(length, weights):
    order = np.argsort(length)
    cumulative = np.cumsum(weights[order])
    return length[order[np.searchsorted(cumulative, cumulative[-1] / 2)]]


def _query_positions(x, y, forward, reverse, coupling, fraction):
    """Bound a vote from the query's own matches in each predicted cloud."""
    edges = coupling.tocoo()
    dx = y[edges.col] - forward[edges.row]
    dy = x[edges.row] - reverse[edges.col]
    # Estimate scales separately so changing the units on one side has
    # no effect on the other. Stop if a residual scale is already zero.
    a, b = np.linalg.norm(dx, axis=1), np.linalg.norm(dy, axis=1)
    u, v = _weighted_median(a, edges.data), _weighted_median(b, edges.data)
    if u == 0 or v == 0:
        return forward, reverse
    weights = edges.data / (1 + 0.5 * ((a / (1.5 * u))**2 + (b / (1.5 * v))**2))

    def move(points, ids, delta):
        # A unit of mass at the neighbor prediction keeps a weak row
        # from snapping to its only reciprocal candidate.
        total = np.bincount(ids, weights, minlength=len(points))
        step = np.column_stack([
            np.bincount(ids, weights * col, minlength=len(points)) for col in delta.T
        ]) / (1 + total[:, None])
        radius = fraction * cKDTree(points).query(points, k=2)[0][:, 1]
        length = np.linalg.norm(step, axis=1)
        over = length > radius
        step[over] *= (radius[over] / length[over])[:, None]
        return points + step

    return move(forward, edges.row, dx), move(reverse, edges.col, dy)


def _density_shift(points, aligned, target, coupling, features, neighbors):
    """Smooth reciprocal displacement and mass separately, then divide."""
    n = len(points)
    count = _neighbor_count(neighbors, n - 1)
    edges = coupling.tocoo()
    delta = target[edges.col] - aligned[edges.row]
    length = np.linalg.norm(delta, axis=1)
    median = _weighted_median(length, edges.data)
    if median == 0:
        return aligned.copy()
    # A large residual may indicate either a bad match or a missing region.
    weights = edges.data / (1 + (length / (1.5 * median)) ** 2)
    mass = np.bincount(edges.row, weights, minlength=n)
    shifts = np.column_stack([
        np.bincount(edges.row, weights * v, minlength=n) for v in delta.T
    ])
    if features is not None:
        norm = np.linalg.norm(features, axis=1, keepdims=True)
        features = features / np.where(norm > 0, norm, 1)
    result = aligned.copy()
    width = 1 if features is None else features.shape[1]
    for rows, ids, kernel in _neighborhoods(points, count, width):
        if features is not None:
            kernel *= np.einsum("ij,ikj->ik", features[rows], features[ids])
        support = np.sum(kernel * mass[ids], axis=1)
        offset = np.einsum("ij,ijk->ik", kernel, shifts[ids])
        # Shrink towards the global fit in neighborhoods with little support.
        result[rows] += offset / (support[:, None] + 0.1)
    return result


def _neighborhoods(points, count, width):
    """Compact quadratic kernels excluding the query, in bounded batches."""
    n = len(points)
    tree = cKDTree(points)
    # Bound temporary storage for the feature vectors of all neighbors.
    step = max(1, 2**21 // ((count + 1) * width))
    for start in range(0, n, step):
        rows = np.arange(start, min(start + step, n))
        distances, ids = tree.query(points[rows], k=count + 1)
        radius = distances[:, -1:]
        kernel = (1 - distances / np.where(radius > 0, radius, 1)) ** 2
        kernel[distances[:, 1] == distances[:, -1]] = 1
        # Exclude by index even when several observations share a position.
        same = ids == rows[:, None]
        kernel[same] = 0
        # If the query was omitted in a tie of coincident points, still
        # respect the requested number of neighbors.
        kernel[~same.any(axis=1), -1] = 0
        yield rows, ids, kernel


def _residual_scale(points, aligned, target, coupling, scale, neighbors):
    n = len(points)
    count = _neighbor_count(neighbors, n - 1)
    edges = coupling.tocoo()
    d2 = np.sum(((target[edges.col] - aligned[edges.row]) / scale)**2, axis=1)
    weights = edges.data / (1 + d2)
    mass = np.bincount(edges.row, weights, minlength=n)
    error = np.bincount(edges.row, weights * d2, minlength=n)
    if not error.sum() or not mass.sum():
        return np.ones(n)
    # One vote at the global mean stabilizes neighborhoods with little mass.
    prior = error.sum() / mass.sum()
    variance = np.empty(n)
    for rows, ids, kernel in _neighborhoods(points, count, 1):
        local_error = np.sum(kernel * error[ids], axis=1)
        local_mass = np.sum(kernel * mass[ids], axis=1)
        variance[rows] = (local_error + prior) / (local_mass + 1)
    return np.sqrt(0.5 * (1 + variance / np.median(variance)))


def _partition(points, count, rng):
    """Compactly supported weights on up to ten nearby control points."""
    controls = points[rng.choice(len(points), count, replace=False)]
    k = min(count, 10)
    distance, indices = cKDTree(controls).query(points, k=k)
    radius = distance[:, -1:]
    # Use equal weights for duplicates or ties at all k distances.
    weights = (radius - distance) ** 2
    weights[weights.sum(axis=1) == 0] = 1
    weights /= weights.sum(axis=1, keepdims=True)
    return csr_matrix(
        (weights.ravel(), indices.ravel(), np.arange(len(points) + 1) * k),
        shape=(len(points), count),
    )


def _deform(points, target, mass, other_mass, pairs, seed):
    """Smooth the displacement field, retaining the individual point positions."""
    rng = np.random.default_rng(seed)
    tree = cKDTree(target)
    limit = min(len(points), max(16, len(points) // 32))
    for count in (64, 256, 1024):
        basis = _partition(points, min(limit, count), rng)
        for _ in range(10):
            forward = tree.query(points)[1]
            reverse = cKDTree(points).query(target)[1]
            total = mass + np.bincount(reverse, weights=other_mass, minlength=len(points))
            residual = mass[:, None] * (target[forward] - points)
            np.add.at(residual, reverse, other_mass[:, None] * (target - points[reverse]))
            if pairs is not None:
                i, j = pairs.T
                total[i] += 2 / len(i)
                residual[i] += 2 * (target[j] - points[i]) / len(i)
            # Average residuals at controls, then interpolate back to the cloud.
            support = (basis.T @ total)[:, None]
            shift = basis.T @ residual
            shift /= np.where(support > 0, support, 1)
            points += basis @ shift
        if count >= limit:
            break
    return points


# In units of the cloud's root mean square spread per coordinate.
_ROBUST_WIDTH = 0.08


def _scale(points, mass):
    centered = points - mass @ points
    return np.sqrt(mass @ np.sum(centered**2, axis=1) / 3)


def _dense(points, mass):
    """Require a typical neighbor inside the initial robust loss width."""
    distinct = np.unique(points, axis=0)
    distances = cKDTree(distinct).query(distinct, k=2)[0][:, 1]
    return np.median(distances) <= _ROBUST_WIDTH * _scale(points, mass)


def _robust_deform(source, aligned, target, a, b, pairs, seed, parity):
    """Fit affine and local displacements with a symmetric Cauchy loss."""
    rng = np.random.default_rng(seed)
    origin, scale = b @ target, _scale(target, b)
    x = (source - a @ source) / _scale(source, a)
    z = (aligned - origin) / scale
    y = (target - origin) / scale
    tree = cKDTree(y)

    def sample(mass, limit):
        if len(mass) <= limit:
            return np.arange(len(mass)), mass
        ids = rng.choice(len(mass), limit, replace=False)
        return ids, mass[ids] / mass[ids].sum()

    def residuals(moved, width, queries):
        # Only the queries are sampled. All points remain eligible neighbors.
        (i, p), (j, q) = queries
        f = tree.query(moved[i])[1]
        g = cKDTree(moved).query(y[j])[1]
        ids = np.concatenate((i, g))
        residual = moved[ids] - y[np.concatenate((f, j))]
        squared = np.sum(residual**2, axis=1)
        weights = np.concatenate((p, q))
        cost = 0.5 * (weights @ np.log1p(squared / width**2))
        grad = residual * (weights / (width**2 + squared))[:, None]
        # Supplied landmarks keep their full quadratic penalty at every scale.
        if pairs is not None:
            left, right = pairs.T
            delta = moved[left] - y[right]
            factor = 1 / (len(left) * width**2)
            cost += factor * np.sum(delta**2)
            ids = np.concatenate((ids, left))
            grad = np.vstack((grad, 2 * factor * delta))
        return cost, ids, grad

    def displace(base, basis, width, penalty, iterations, queries):
        def objective(params):
            update = params.reshape(-1, 3)
            cost, ids, grad = residuals(base + basis @ update, width, queries)
            cost += 0.5 * penalty * np.sum(update**2)
            return cost, (basis[ids].T @ grad + penalty * update).ravel()

        result = minimize(
            objective, np.zeros(3 * basis.shape[1]), jac=True, method="L-BFGS-B",
            options={"maxiter": iterations, "ftol": 1e-7},
        )
        return result.x.reshape(-1, 3)

    # Project the global map onto affine functions of the original points.
    # A large displacement can be genuine shear, or it can just be a missing
    # region. Check both directions on the complete clouds before switching.
    width = _ROBUST_WIDTH
    full = sample(a, len(a)), sample(b, len(b))
    initial = residuals(z, width, full)[0]
    if initial < 1e-18:
        return aligned
    basis = np.column_stack((x, np.ones(len(x))))
    root_mass = np.sqrt(a[:, None])
    matrix = np.linalg.lstsq(root_mass * basis, root_mass * z, rcond=None)[0]
    queries = sample(a, 8192), sample(b, 8192)
    matrix += displace(basis @ matrix, basis, width, 0.02, 30, queries)
    singular = np.linalg.svd(matrix[:3], compute_uv=False)
    if (np.linalg.det(matrix[:3]) * parity > 0 and singular[-1] >= 0.5 and singular[0] <= 2
            and residuals(basis @ matrix, width, full)[0] < initial):
        z = basis @ matrix

    # Increase the query budget as neighborhoods shrink. Penalize the mean
    # squared control displacement relative to the current loss width.
    limit = min(len(x), max(16, len(x) // 32))
    for count in (64, 256, 1024):
        controls = min(limit, count)
        basis = _partition(z, controls, rng)
        budget = max(8192, 32 * controls)
        if budget > 8192:
            queries = sample(a, budget), sample(b, budget)
        penalty = 0.02 / (controls * width**2)
        z += basis @ displace(z, basis, width, penalty, 16, queries)
        if count >= limit:
            break
        width *= 0.7
    return z * scale + origin


def _balance(points, weights):
    """Choose translation and log scale so that the lifted first moment vanishes."""
    mass = _weights(weights, len(points))
    # Several observations at one location constitute one atom.
    _, labels = np.unique(points, axis=0, return_inverse=True)
    if np.bincount(labels.ravel(), weights=mass).max() >= 0.5 - 32 * np.finfo(float).eps:
        raise ValueError("no location may carry half the mass")

    # Robust initial coordinates keep the root solve near unit scale even
    # when a few observations lie far from the main body of the cloud.
    def median(values):
        order = np.argsort(values)
        return values[order[np.searchsorted(np.cumsum(mass[order]), 0.5)]]

    origin = np.array([median(column) for column in points.T])
    extent = median(np.linalg.norm(points - origin, axis=1))
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("point cloud must have finite, positive extent")
    x = (points - origin) / extent

    def moment(params):
        frame = _Frame(params[:3], np.exp(params[3]))
        u = frame.lift(x)
        # Differentiate the stereographic lift w.r.t. center and log scale.
        mean = mass @ u
        jac = u.T @ (mass[:, None] * u) - np.eye(4)
        jac[:3, :3] += mean[3] * np.eye(3)
        jac[3, :3] -= mean[:3]
        jac[:, :3] /= frame.scale
        return mean, jac

    fit = root(moment, np.zeros(4), jac=True, tol=1e-11, options={"factor": 1.0})
    if not np.all(np.isfinite(fit.fun)) or np.linalg.norm(fit.fun) > 1e-9:
        raise ValueError("could not balance the point cloud on the three-sphere")
    frame = _Frame(origin + extent * fit.x[:3], extent * np.exp(fit.x[3]))
    lifted = frame.lift(points)
    if np.linalg.norm(mass @ lifted) > 1e-8:
        raise ValueError("insufficient precision to balance the point cloud")
    return frame, lifted, mass


def _orthogonal(cross, parity):
    left, _, right = np.linalg.svd(cross)
    if parity and np.linalg.det(left @ right) * parity < 0:
        left[:, -1] *= -1
    return left @ right


def _initializations(x, y, a, b, parity, anchors):
    # Try the similarity subgroup as well as general conformal transforms.
    # Within close eigenvalue clusters the axis ordering may change.
    for dim in (3, 4):
        u, v = x[:, :dim], y[:, :dim]
        s, left = np.linalg.eigh(u.T @ (u * a[:, None]))
        t, right = np.linalg.eigh(v.T @ (v * b[:, None]))
        tolerance = 2 * np.max(np.abs(s - t)) + 1e-8
        for order in permutations(range(dim)):
            if np.max(np.abs(t[list(order)] - t)) > tolerance:
                continue
            for signs in product((-1, 1), repeat=dim):
                rotation = np.eye(4)
                rotation[:dim, :dim] = (left * signs) @ right[:, order].T
                if parity and np.linalg.det(rotation) * parity < 0:
                    continue
                label = "".join(f"{i}{'+' if j > 0 else '-'}" for i, j in zip(order, signs))
                yield f"axes{dim}({label})", rotation
    if anchors is not None:
        yield "landmarks", _orthogonal(anchors, parity)


def _sample(points, mass, rng, limit=2048):
    if len(points) <= limit:
        return points, mass
    ids = rng.choice(len(points), limit, p=mass)
    return points[ids], np.full(limit, 1 / limit)


def _align(x, y, a, b, parity, landmarks, seed):
    """Screen inertia frames on sampled queries, then refine against full trees."""
    rng = np.random.default_rng(seed)
    u, p = _sample(x, a, rng)
    v, q = _sample(y, b, rng)
    source, target = cKDTree(x), cKDTree(y)
    anchors = None
    if landmarks is not None:
        i, j = landmarks.T
        anchors = x[i].T @ y[j] / len(i)

    def step(rotation, u, v, p, q):
        forward, f = target.query(u @ rotation)
        reverse, g = source.query(v @ rotation.T)
        loss = (p @ (forward ** 2) + q @ (reverse ** 2)) / 2
        cross = (u.T @ (p[:, None] * y[f]) + x[g].T @ (q[:, None] * v)) / 2
        if anchors is not None:
            loss += 2 * (1 - np.sum(rotation * anchors))
            cross += anchors
        return max(float(loss), 0.0), cross

    def refine(rotation, queries, iterations):
        sign = np.sign(np.linalg.det(rotation))
        for _ in range(iterations):
            _, cross = step(rotation, *queries)
            update = _orthogonal(cross, sign)
            if np.linalg.norm(update - rotation) < 1e-10:
                break
            rotation = update
        return rotation

    candidates = dict(_initializations(x, y, a, b, parity, anchors))
    sample = u, v, p, q
    scores = {key: step(value, *sample)[0] for key, value in candidates.items()}
    for key in sorted(scores, key=scores.get)[:4]:
        candidates[key] = refine(candidates[key], sample, 15)
        scores[key] = step(candidates[key], *sample)[0]
    best = min(scores, key=scores.get)
    rotation = refine(candidates[best], (x, y, a, b), 15)
    return rotation, best, scores


def register_point_clouds(
    source: ArrayLike,
    target: ArrayLike,
    *,
    k: int = 8,
    orientation: Literal["proper", "reflected", "either"] = "proper",
    source_weights: ArrayLike | None = None,
    target_weights: ArrayLike | None = None,
    landmarks: ArrayLike | None = None,
    seed: int = 0,
) -> PointCloudRegistration:
    """Fit a global Möbius transformation between unordered 3D point clouds.

    Each input has shape ``(n, 3)`` with at least four finite points. Counts
    may differ. Optional positive weights define point mass in each cloud.
    No location may hold half or more of the total mass. Set ``orientation``
    to ``"reflected"`` for opposite handedness or ``"either"`` to search both.
    Supply distinct ``(source_index, target_index)`` landmark pairs to guide
    symmetric cases. The seed controls sampling for large clouds.

    The fit uses centered stereographic lifts to the unit three-sphere,
    inertia alignment and bidirectional closest-point refinement. Sparse
    maps use up to ``k`` Euclidean neighbors after applying the fitted map
    in each direction. Similar spatial coverage is important. This global
    model cannot recover arbitrary local deformations or resolve exact
    symmetries from geometry alone.
    """
    if orientation not in ("proper", "reflected", "either"):
        raise ValueError("orientation must be 'proper', 'reflected' or 'either'")
    parity = {"proper": 1, "reflected": -1, "either": 0}[orientation]
    src = as_points(source, name="source")
    dst = as_points(target, name="target")
    _neighbor_count(k, len(dst))
    if landmarks is not None:
        landmarks = _landmark_pairs(landmarks, len(src), len(dst)).copy()
    left, x, a = _balance(src, source_weights)
    right, y, b = _balance(dst, target_weights)
    rotation, best, scores = _align(x, y, a, b, parity, landmarks, seed)
    forward = _soft_neighbors(right.project(x @ rotation), dst, k)
    backward = _soft_neighbors(left.project(y @ rotation.T), src, k)
    maps = SoftCorrespondence(forward, backward, best, scores)
    return PointCloudRegistration(
        maps, rotation, left, right, (src.copy(), dst.copy()), (a, b), landmarks, k, seed,
    )


def register_point_coupling(
    source: ArrayLike,
    target: ArrayLike,
    forward: csr_matrix,
    backward: csr_matrix,
    *,
    k: int = 8,
    orientation: Literal["proper", "reflected", "either"] = "proper",
    background: float = 0.05,
    seed: int = 0,
) -> PointCloudRegistration:
    """Fit a conformal map using the common mass of two feature searches.

    Supply 3D points and independently computed row-stochastic maps from
    source to target and back. To initialize a pose from measurements
    alone, use ``match_point_features`` with ``spatial_weight=0``.

    Each reciprocal pair contributes the product of its two weights.
    The normalized row and column sums determine the mass in each
    cloud. A fraction ``background`` in (0, 1] is reserved for uniform
    mass over all observations. As in ``register_point_clouds``, no
    location may carry half the total mass.

    After balancing, the rotation minimizes weighted squared chord
    distances over reciprocal pairs. Its cross moment must have rank
    four for ``orientation="either"`` or at least three for known parity.
    The returned interpolation maps use spatial neighbors of the fitted
    positions. Use ``refine_density`` to reuse the supplied evidence for
    local shifts. The seed applies only to the ordinary ``refine`` method.
    """
    if orientation not in ("proper", "reflected", "either"):
        raise ValueError("orientation must be 'proper', 'reflected' or 'either'")
    if not np.isfinite(background) or not 0 < background <= 1:
        raise ValueError("background must be finite and in (0, 1]")
    src = as_points(source, name="source")
    dst = as_points(target, name="target")
    _neighbor_count(k, len(dst))
    p, q = _stochastic(forward, "forward"), _stochastic(backward, "backward")
    if p.shape != (len(src), len(dst)) or q.shape != (len(dst), len(src)):
        raise ValueError("forward and backward shapes must match the source and target counts")
    joint = p.multiply(q.T).tocsr()
    joint.eliminate_zeros()
    return _fit_coupling(src, dst, joint, k, orientation, background, seed)


def _fit_coupling(src, dst, joint, k, orientation, background, seed):
    total = joint.sum()
    if total <= 0:
        raise ValueError("the two maps have no reciprocal support")

    def mass(values):
        return (1 - background) * (values / total) + background / len(values)

    left, x, a = _balance(src, mass(joint.sum(axis=1).A1))
    right, y, b = _balance(dst, mass(joint.sum(axis=0).A1))
    cross = x.T @ (joint @ y) / total
    parity = {"proper": 1, "reflected": -1, "either": 0}[orientation]
    # Unit lifts and normalized mass bound each singular value by one.
    # A relative tolerance alone would fit roundoff on independent maps.
    if np.linalg.matrix_rank(cross, tol=1e-12) < (3 if parity else 4):
        raise ValueError("reciprocal pairs have insufficient rank for the requested orientation")
    rotation = _orthogonal(cross, parity)
    loss = max(0.0, float(2 - 2 * np.sum(rotation * cross)))
    maps = SoftCorrespondence(
        _soft_neighbors(right.project(x @ rotation), dst, k),
        _soft_neighbors(left.project(y @ rotation.T), src, k),
        "coupling", {"coupling": loss},
    )
    return PointCloudRegistration(
        maps, rotation, left, right, (src.copy(), dst.copy()), (a, b), None, k, seed, joint,
    )
