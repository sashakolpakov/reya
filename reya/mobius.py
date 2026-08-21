"""Möbius transformations and conformal barycentric centering on S²."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CenteringResult:
    points: np.ndarray
    iterations: int
    residual: float
    converged: bool
    min_jacobian_eigenvalue: float
    transported_points: np.ndarray | None = None
    transform_centers: tuple[np.ndarray, ...] = ()
    log_area_scale: np.ndarray | None = None
    transported_log_area_scale: np.ndarray | None = None


def _unit_points(points: np.ndarray) -> np.ndarray:
    result = np.asarray(points, dtype=float)
    if result.ndim != 2 or result.shape[1] != 3 or len(result) < 3:
        raise ValueError("points must have shape (n, 3), with n >= 3")
    if not np.all(np.isfinite(result)):
        raise ValueError("points must contain only finite values")
    norms = np.linalg.norm(result, axis=1)
    if np.any(norms <= 1e-15):
        raise ValueError("sphere points must be nonzero")
    result = result / norms[:, None]
    return result


def _weights(weights: np.ndarray | None, n: int) -> np.ndarray:
    if weights is None:
        result = np.full(n, 1.0 / n)
    else:
        result = np.asarray(weights, dtype=float)
        if result.shape != (n,):
            raise ValueError("weights must have shape (n,)")
        if not np.all(np.isfinite(result)) or np.any(result <= 0):
            raise ValueError("weights must be finite and strictly positive")
        result = result / result.sum()
    # A discrete conformal barycenter exists uniquely only for a stable measure.
    if result.max(initial=0.0) >= 0.5 - 32 * np.finfo(float).eps:
        raise ValueError(
            "the spherical measure is unstable: no atom may carry half the mass"
        )
    return result


def mobius_transform(points: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Apply the ball translation induced on S² by ``center``.

    The convention matches Baden--Crane--Kazhdan: positive ``center`` moves
    sphere points toward that direction. The parameter must lie strictly in
    the open unit ball; this makes the map bijective and prevents collapse.
    """
    x = _unit_points(points)
    c = np.asarray(center, dtype=float)
    if c.shape != (3,) or not np.all(np.isfinite(c)):
        raise ValueError("center must be a finite vector of shape (3,)")
    c2 = float(c @ c)
    if c2 >= 1.0:
        raise ValueError("center must lie strictly inside the unit ball")
    if c2 == 0.0:
        return x.copy()
    shifted = x + c
    denominator = np.einsum("ij,ij->i", shifted, shifted)
    result = (1.0 - c2) * shifted / denominator[:, None] + c
    # The algebra preserves the sphere; normalization removes roundoff only.
    return result / np.linalg.norm(result, axis=1)[:, None]


def _log_area_scale(points: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Logarithm of the spherical area Jacobian of one ball translation."""
    c2 = float(center @ center)
    shifted = points + center
    denominator = np.einsum("ij,ij->i", shifted, shifted)
    return 2.0 * (np.log1p(-c2) - np.log(denominator))


def apply_mobius_sequence(
    points: np.ndarray,
    centers: tuple[np.ndarray, ...],
    *,
    inverse: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a stored Möbius composition and its log area Jacobian.

    The inverse is obtained by reversing the accepted translations and
    negating each ball center. This is used to query the certified, uncentered
    spherical triangulation without replacing curved Möbius image edges by
    straight great-circle edges.
    """
    result = _unit_points(points)
    log_area = np.zeros(len(result), dtype=float)
    sequence = tuple(-center for center in reversed(centers)) if inverse else centers
    for center in sequence:
        log_area += _log_area_scale(result, center)
        result = mobius_transform(result, center)
    return result, log_area


def _moments(points: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.einsum("i,ij->j", weights, points)
    second = np.einsum("i,ij,ik->jk", weights, points, points)
    jacobian = 2.0 * (np.eye(3) - second)
    return mean, jacobian


def mobius_center(
    points: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    transport_points: np.ndarray | None = None,
    tolerance: float = 1e-10,
    max_iterations: int = 64,
    max_hyperbolic_step: float = 2.0,
    min_step: float = 2.0**-24,
) -> CenteringResult:
    """Balance a stable weighted measure on S² without permitting collapse.

    A damped Gauss--Newton step is interpreted in the Poincaré metric and then
    backtracked until the first spherical moment decreases. Every accepted
    transform has a center norm below one, so each intermediate map remains a
    Möbius diffeomorphism. If ``transport_points`` is supplied, the identical
    composition of accepted Möbius maps is applied to those evaluation points.
    This permits a continuous measure to determine one transform that is then
    evaluated at mesh vertices without treating the vertices as the measure.
    """
    if tolerance <= 0 or max_iterations < 1:
        raise ValueError("tolerance must be positive and max_iterations >= 1")
    if max_hyperbolic_step <= 0 or min_step <= 0:
        raise ValueError("step limits must be positive")

    x = _unit_points(points)
    transported = (
        None if transport_points is None else _unit_points(transport_points)
    )
    log_area = np.zeros(len(x), dtype=float)
    transported_log_area = (
        None if transported is None else np.zeros(len(transported), dtype=float)
    )
    accepted_centers: list[np.ndarray] = []
    w = _weights(weights, len(x))
    min_eigenvalue = np.inf

    for iteration in range(max_iterations + 1):
        mean, jacobian = _moments(x, w)
        residual = float(np.linalg.norm(mean))
        eigenvalues = np.linalg.eigvalsh(jacobian)
        min_eigenvalue = min(min_eigenvalue, float(eigenvalues[0]))
        if residual <= tolerance:
            return CenteringResult(
                x,
                iteration,
                residual,
                True,
                min_eigenvalue,
                transported,
                tuple(accepted_centers),
                log_area,
                transported_log_area,
            )
        if iteration == max_iterations:
            break
        if eigenvalues[0] <= 128 * np.finfo(float).eps:
            raise ValueError("centering Jacobian is singular; the measure is unstable")

        newton = np.linalg.solve(jacobian, -mean)
        length = float(np.linalg.norm(newton))
        if not np.isfinite(length) or length == 0.0:
            break
        # Interpret the Newton vector as a bounded Poincaré displacement.
        bounded = min(length, max_hyperbolic_step)
        candidate_center = newton * (np.tanh(bounded) / length)

        scale = 1.0
        accepted = False
        while scale >= min_step:
            trial_center = scale * candidate_center
            trial = mobius_transform(x, trial_center)
            trial_mean, _ = _moments(trial, w)
            trial_residual = float(np.linalg.norm(trial_mean))
            if trial_residual < residual * (1.0 - 1e-4 * scale):
                log_area += _log_area_scale(x, trial_center)
                x = trial
                if transported is not None:
                    transported_log_area += _log_area_scale(
                        transported, trial_center
                    )
                    transported = mobius_transform(transported, trial_center)
                accepted_centers.append(trial_center.copy())
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break

    mean, _ = _moments(x, w)
    return CenteringResult(
        x,
        max_iterations,
        float(np.linalg.norm(mean)),
        False,
        min_eigenvalue,
        transported,
        tuple(accepted_centers),
        log_area,
        transported_log_area,
    )
