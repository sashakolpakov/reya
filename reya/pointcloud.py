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

from ._point_features import match_point_features as match_point_features
from ._point_features import rank_point_pairs as rank_point_pairs
from ._point_features import supported_point_pairs as supported_point_pairs
from ._point_sites import expand_point_candidates as expand_point_candidates
from ._point_sites import point_site_features as point_site_features
from ._point_sites import point_site_weights as point_site_weights
from ._point_sites import rank_point_sites as rank_point_sites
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
    method: Literal["local", "robust"] = "local"


@dataclass(frozen=True)
class PointCloudRegistration:
    """A conformal map of ambient space and two sparse interpolation maps.

    The orthogonal four-dimensional matrix acts on row vectors in the
    balanced stereographic frames. Its determinant gives the orientation.
    Candidate scores on the correspondence are sampled squared chord costs.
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
        coarse = self.correspondence
        maps = SoftCorrespondence(
            _soft_neighbors(forward, y, self._k), _soft_neighbors(reverse, x, self._k),
            coarse.selected_candidate, coarse.candidate_scores.copy(),
        )
        return PointCloudRefinement(forward, reverse, maps, method)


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
