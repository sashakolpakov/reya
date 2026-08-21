#!/usr/bin/env python3
"""Controlled perturbation sweep for the E-Init-style stability prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reya import mobius_center, register_weighted_sphere

from benchmark_core import fibonacci_measure, rotation


def tangent_noise(points: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(size=points.shape)
    noise -= np.einsum("ij,ij->i", noise, points)[:, None] * points
    norms = np.linalg.norm(noise, axis=1)
    noise /= np.maximum(norms[:, None], np.finfo(float).tiny)
    angles = sigma * rng.normal(size=len(points))
    return np.cos(angles)[:, None] * points + np.sin(angles)[:, None] * noise


def rotation_angle(estimate: np.ndarray, reference: np.ndarray) -> float:
    chord = np.linalg.norm(estimate - reference, ord="fro")
    return float(2.0 * np.arcsin(np.clip(chord / (2.0 * np.sqrt(2.0)), 0.0, 1.0)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--atoms", type=int, default=20_000)
    parser.add_argument(
        "--sigma", type=float, nargs="+", default=[0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    )
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    source, weights = fibonacci_measure(args.atoms)
    source_center = mobius_center(source, weights)
    reference_target = source @ rotation().T
    reference_center = mobius_center(reference_target, weights)
    exact = register_weighted_sphere(
        source_center.points, reference_center.points, weights, weights
    )
    rng = np.random.default_rng(args.seed)
    records = []
    for sigma in args.sigma:
        for trial in range(args.trials):
            perturbed = tangent_noise(reference_target, sigma, rng)
            target_center = mobius_center(perturbed, weights)
            alignment = register_weighted_sphere(
                source_center.points, target_center.points, weights, weights
            )
            kappa = min(
                source_center.min_jacobian_eigenvalue,
                target_center.min_jacobian_eigenvalue,
            )
            gamma = min(alignment.source_eigengap, alignment.target_eigengap)
            aligned_source = source_center.points @ alignment.rotation.T
            chord = np.linalg.norm(aligned_source - target_center.points, axis=1)
            paired = np.mean(2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0)))
            records.append(
                {
                    "sigma_radians": sigma,
                    "trial": trial,
                    "rotation_error_radians": rotation_angle(alignment.rotation, exact.rotation),
                    "paired_mean_error_radians": float(paired),
                    "kappa": kappa,
                    "gamma": gamma,
                    "rho": alignment.candidate_margin,
                    "conditioned_noise": sigma * (1.0 + 1.0 / kappa) / gamma,
                }
            )
    payload = {"atoms": args.atoms, "trials_per_sigma": args.trials, "records": records}
    output = json.dumps(payload, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
