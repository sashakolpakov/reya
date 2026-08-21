#!/usr/bin/env python3
"""Generate Sphinx tables and vector figures from checked-in benchmark JSON."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

_cache = Path(tempfile.gettempdir()) / "reya-doc-cache"
_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "_data"
STATIC = ROOT / "docs" / "_static"
GENERATED = ROOT / "docs" / "generated"
PAPER_FIGURES = ROOT / "paper" / "figures"


def load(name: str) -> tuple[dict, str]:
    raw = (DATA / name).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()[:12]


def save_figure(figure: plt.Figure, name: str) -> None:
    figure.tight_layout()
    figure.savefig(STATIC / name, format="svg", bbox_inches="tight")
    figure.savefig(PAPER_FIGURES / f"{Path(name).stem}.pdf", format="pdf", bbox_inches="tight")
    plt.close(figure)


def table(headers: list[str], rows: list[list[str]], source: str, digest: str) -> str:
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]
    separator = " ".join("=" * width for width in widths)
    lines = [separator, " ".join(value.ljust(widths[i]) for i, value in enumerate(headers)), separator]
    lines.extend(" ".join(value.ljust(widths[i]) for i, value in enumerate(row)) for row in rows)
    lines.extend([separator, "", f"Source: ``docs/_data/{source}`` (SHA-256 prefix ``{digest}``).", ""])
    return "\n".join(lines)


def core_assets() -> None:
    payload, digest = load("core_scaling.json")
    records = payload["records"]
    counts = np.array([record["atoms"] for record in records])
    figure, axis = plt.subplots(figsize=(7.3, 4.4))
    for key, label, marker in (
        ("center_seconds", "Möbius centering", "o"),
        ("align_seconds", "four-candidate alignment", "s"),
        ("lookup_seconds", "KD lookup", "^"),
        ("total_seconds", "total", "D"),
    ):
        axis.loglog(counts, [record[key] for record in records], marker=marker, linewidth=2, label=label)
    axis.set_xlabel("weighted spherical samples")
    axis.set_ylabel("wall time (seconds)")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(frameon=False)
    axis.set_title("Measured core scaling")
    save_figure(figure, "core_scaling.svg")

    rows = []
    for record in records:
        rows.append(
            [
                f'{record["atoms"]:,}',
                f'{1e3 * record["center_seconds"]:.2f}',
                f'{1e3 * record["align_seconds"]:.2f}',
                f'{1e3 * record["lookup_seconds"]:.2f}',
                f'{1e3 * record["total_seconds"]:.2f}',
                f'{record["paired_mean_angular_error"]:.2e}',
            ]
        )
    (GENERATED / "core_table.rst").write_text(
        table(
            ["samples", "center ms", "align ms", "lookup ms", "total ms", "paired rad"],
            rows,
            "core_scaling.json",
            digest,
        )
    )


def crane_assets() -> None:
    payload, digest = load("crane_same_machine.json")
    records = payload["records"]
    resolutions = [str(record["resolution"]) for record in records]
    speedups = [record["speedup"] for record in records]
    figure, axis = plt.subplots(figsize=(7.3, 4.4))
    bars = axis.bar(resolutions, speedups, color="#1e7a5c")
    axis.bar_label(bars, labels=[f"{value:.1f}×" for value in speedups], padding=3)
    axis.set_xlabel("spherical grid resolution")
    axis.set_ylabel("Crane time / REYA time")
    axis.set_yscale("log")
    axis.grid(True, axis="y", which="both", alpha=0.25)
    axis.set_title("Residual-rotation speedup on the same machine")
    save_figure(figure, "crane_speedup.svg")

    rows = []
    for record in records:
        rows.append(
            [
                str(record["resolution"]),
                f'{record["spherical_samples"]:,}',
                f'{1e3 * record["reya_alignment_seconds"]:.2f}',
                f'{1e3 * record["crane_correlation_seconds"]:.2f}',
                f'{record["speedup"]:.1f}x',
                f'{record["reya_rotation_frobenius_error"]:.2e}',
                f'{record["crane_reported_signal_error"]:.2e}',
            ]
        )
    (GENERATED / "crane_table.rst").write_text(
        table(
            ["grid", "samples", "REYA ms", "Crane ms", "speedup", "REYA rot. err", "Crane sig. err"],
            rows,
            "crane_same_machine.json",
            digest,
        )
    )


def robustness_assets() -> None:
    payload, digest = load("robustness.json")
    records = payload["records"]
    sigma_values = sorted({record["sigma_radians"] for record in records})
    positive_sigma = [sigma for sigma in sigma_values if sigma > 0]

    summaries = []
    for sigma in sigma_values:
        group = [record for record in records if record["sigma_radians"] == sigma]
        rotation_error = np.array([record["rotation_error_radians"] for record in group])
        paired_error = np.array([record["paired_mean_error_radians"] for record in group])
        summaries.append(
            {
                "sigma": sigma,
                "rotation_median": float(np.median(rotation_error)),
                "rotation_q1": float(np.quantile(rotation_error, 0.25)),
                "rotation_q3": float(np.quantile(rotation_error, 0.75)),
                "paired_median": float(np.median(paired_error)),
                "rho_median": float(np.median([record["rho"] for record in group])),
                "gamma_median": float(np.median([record["gamma"] for record in group])),
                "kappa_median": float(np.median([record["kappa"] for record in group])),
            }
        )

    plotted = [summary for summary in summaries if summary["sigma"] > 0]
    x = np.array([summary["sigma"] for summary in plotted])
    median = np.array([summary["rotation_median"] for summary in plotted])
    q1 = np.array([summary["rotation_q1"] for summary in plotted])
    q3 = np.array([summary["rotation_q3"] for summary in plotted])
    paired = np.array([summary["paired_median"] for summary in plotted])
    figure, axis = plt.subplots(figsize=(7.3, 4.4))
    axis.loglog(x, median, "o-", linewidth=2, label="rotation error")
    axis.fill_between(x, q1, q3, alpha=0.2, label="rotation IQR")
    axis.loglog(x, paired, "s-", linewidth=2, label="paired point error")
    axis.loglog(x, x, "--", color="#5f6368", label="injected noise")
    axis.set_xlabel("tangent-noise standard deviation (radians)")
    axis.set_ylabel("angular error (radians)")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(frameon=False)
    axis.set_title("Controlled spherical-map perturbation")
    save_figure(figure, "robustness.svg")

    nonzero = [record for record in records if record["conditioned_noise"] > 0 and record["rotation_error_radians"] > 0]
    predictor = np.array([record["conditioned_noise"] for record in nonzero])
    observed = np.array([record["rotation_error_radians"] for record in nonzero])
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.1))
    axes[0].loglog(predictor, observed, "o", alpha=0.45, markersize=4)
    lower = min(predictor.min(), observed.min())
    upper = max(predictor.max(), observed.max())
    axes[0].loglog([lower, upper], [lower, upper], "--", color="#5f6368")
    axes[0].set_xlabel(r"conditioned noise $\epsilon(1+1/\kappa)/\gamma$")
    axes[0].set_ylabel("rotation error (radians)")
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].set_title("Conservative predictor")
    axes[1].semilogx(
        positive_sigma,
        [summary["rho_median"] for summary in plotted],
        "o-",
        color="#1e7a5c",
        label=r"candidate margin $\rho$",
    )
    axes[1].semilogx(
        positive_sigma,
        [summary["gamma_median"] for summary in plotted],
        "s-",
        color="#325d88",
        label=r"eigengap $\gamma$",
    )
    axes[1].set_xlabel("tangent-noise standard deviation")
    axes[1].set_ylabel("diagnostic value")
    axes[1].grid(True, which="both", alpha=0.25)
    axes[1].legend(frameon=False)
    axes[1].set_title("Observed decision margins")
    save_figure(figure, "conditioning.svg")

    rows = []
    for summary in summaries:
        rows.append(
            [
                f'{summary["sigma"]:.1e}',
                f'{summary["rotation_median"]:.2e}',
                f'{summary["paired_median"]:.2e}',
                f'{summary["kappa_median"]:.3f}',
                f'{summary["gamma_median"]:.3e}',
                f'{summary["rho_median"]:.3f}',
            ]
        )
    (GENERATED / "robustness_table.rst").write_text(
        table(
            ["noise rad", "median rot. rad", "median paired rad", "kappa", "gamma", "rho"],
            rows,
            "robustness.json",
            digest,
        )
    )


def main() -> None:
    STATIC.mkdir(parents=True, exist_ok=True)
    GENERATED.mkdir(parents=True, exist_ok=True)
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "savefig.transparent": True,
        }
    )
    core_assets()
    crane_assets()
    robustness_assets()
    print("generated Sphinx tables and SVG figures from docs/_data")


if __name__ == "__main__":
    main()
