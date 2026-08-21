#!/usr/bin/env python3
"""Generate Sphinx tables and vector figures from checked-in benchmark JSON."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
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
ARTIFACT_TIME = datetime(2026, 8, 21, tzinfo=timezone.utc)


def load(name: str) -> tuple[dict, str]:
    raw = (DATA / name).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()[:12]


def save_figure(figure: plt.Figure, name: str) -> None:
    figure.tight_layout()
    svg_path = STATIC / name
    figure.savefig(
        svg_path,
        format="svg",
        bbox_inches="tight",
        metadata={"Date": ARTIFACT_TIME.isoformat()},
    )
    # Matplotlib's multiline SVG paths contain insignificant trailing spaces.
    # Removing them keeps ``git diff --check`` useful for the whole artifact.
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_path.read_text().splitlines()) + "\n"
    )
    figure.savefig(
        PAPER_FIGURES / f"{Path(name).stem}.pdf",
        format="pdf",
        bbox_inches="tight",
        metadata={"CreationDate": ARTIFACT_TIME, "ModDate": ARTIFACT_TIME},
    )
    plt.close(figure)


def table(headers: list[str], rows: list[list[str]], source: str, digest: str) -> str:
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]
    separator = " ".join("=" * width for width in widths)
    lines = [
        separator,
        " ".join(value.ljust(widths[i]) for i, value in enumerate(headers)).rstrip(),
        separator,
    ]
    lines.extend(
        " ".join(value.ljust(widths[i]) for i, value in enumerate(row)).rstrip()
        for row in rows
    )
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


def tosca_assets() -> None:
    payload, digest = load("tosca_wolf.json")
    records = payload["records"]
    method_specs = (
        ("reya_density_vertex", "REYA + density", "#1e7a5c"),
        ("reya_spherical_vertex", "REYA sphere only", "#6f93b5"),
        ("reya_smooth_transfer", "REYA smooth", "#a3b8c9"),
        ("crane_mobius_registration", "Möbius Registration", "#a65353"),
    )
    pairs = [record["pair"].replace("wolf0-", "0→") for record in records]
    x = np.arange(len(records), dtype=float)
    width = 0.19
    figure, axes = plt.subplots(1, 3, figsize=(11.0, 3.8))
    for method_index, (key, label, color) in enumerate(method_specs):
        offset = (method_index - 1.5) * width
        euclidean = [
            record["methods"][key]["normalized_euclidean"]["median"]
            for record in records
        ]
        geodesic = [
            record["methods"][key]["normalized_edge_geodesic"]["median"]
            for record in records
        ]
        axes[0].bar(x + offset, euclidean, width, label=label, color=color)
        axes[1].bar(x + offset, geodesic, width, color=color)
    axes[0].set_title("Euclidean correspondence error")
    axes[1].set_title("Edge-geodesic error")
    for axis in axes[:2]:
        axis.set_xticks(x, pairs)
        axis.set_ylabel(r"median error / $\sqrt{A}$")
        axis.grid(True, axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)

    reya_seconds = [record["reya_cold_pair_seconds"] for record in records]
    crane_seconds = [record["crane_timing"]["cold_pair_seconds"] for record in records]
    axes[2].bar(x - width / 2, reya_seconds, width, color="#1e7a5c", label="REYA")
    axes[2].bar(x + width / 2, crane_seconds, width, color="#a65353", label="Möbius Registration")
    axes[2].set_xticks(x, pairs)
    axes[2].set_ylabel("cold-pair wall time (s)")
    axes[2].set_title("End-to-end time")
    axes[2].grid(True, axis="y", alpha=0.25)
    axes[2].legend(frameon=False, fontsize=8)
    save_figure(figure, "tosca_wolf.svg")

    rows = []
    conditioning_rows = []
    for record in records:
        density = record["methods"]["reya_density_vertex"]
        sphere = record["methods"]["reya_spherical_vertex"]
        crane = record["methods"]["crane_mobius_registration"]
        density_e = density["normalized_euclidean"]["median"]
        crane_e = crane["normalized_euclidean"]["median"]
        density_g = density["normalized_edge_geodesic"]["median"]
        crane_g = crane["normalized_edge_geodesic"]["median"]
        speedup = record["crane_timing"]["cold_pair_seconds"] / record["reya_cold_pair_seconds"]
        rows.append(
            [
                record["pair"],
                f"{density_e:.3f}",
                f'{sphere["normalized_euclidean"]["median"]:.3f}',
                f"{crane_e:.3f}",
                f"{crane_e / density_e:.1f}x",
                f"{density_g:.3f}",
                f"{crane_g:.3f}",
                f"{speedup:.1f}x",
            ]
        )
        diagnostics = record["diagnostics"]
        conditioning_rows.append(
            [
                record["pair"],
                f'{min(diagnostics["source_min_spherical_face_area"], diagnostics["target_min_spherical_face_area"]):.2e}',
                f'{min(diagnostics["source_centering_kappa"], diagnostics["target_centering_kappa"]):.3f}',
                f'{min(diagnostics["source_inertia_gamma"], diagnostics["target_inertia_gamma"]):.3f}',
                f'{diagnostics["candidate_margin_rho"]:.3f}',
                f'{density["exact_vertex_fraction"]:.3f}',
                f'{density["normalized_euclidean"]["pck_0.10"]:.3f}',
            ]
        )
    (GENERATED / "tosca_wolf_table.rst").write_text(
        table(
            ["pair", "REYA E med", "sphere E med", "Crane E med", "E gain", "REYA G med", "Crane G med", "speedup"],
            rows,
            "tosca_wolf.json",
            digest,
        )
    )
    (GENERATED / "tosca_conditioning_table.rst").write_text(
        table(
            ["pair", "min face area", "kappa", "gamma", "rho", "exact", "PCK@.10"],
            conditioning_rows,
            "tosca_wolf.json",
            digest,
        )
    )


def tosca_scope_assets() -> None:
    payload, digest = load("tosca_scope_audit.json")
    records = payload["records"]
    x = np.arange(len(records), dtype=float)
    width = 0.24
    figure, axis = plt.subplots(figsize=(8.4, 4.2))
    axis.bar(
        x - width,
        [2 if record["raw_closed"] else 0 for record in records],
        width,
        label="raw closed topology",
        color="#6f93b5",
    )
    axis.bar(
        x,
        [2 if record["completion_accepted"] else 0 for record in records],
        width,
        label="completion certified",
        color="#d39b45",
    )
    axis.bar(
        x + width,
        [record["certified_poses"] for record in records],
        width,
        label="spherical map certified",
        color="#1e7a5c",
    )
    axis.set_xticks(x, [record["family"] for record in records], rotation=25)
    axis.set_yticks((0, 1, 2))
    axis.set_ylim(0, 2.25)
    axis.set_ylabel("poses passing gate (of 2)")
    axis.set_title("High-resolution TOSCA scope audit")
    axis.grid(True, axis="y", alpha=0.25)
    axis.legend(frameon=False, ncol=3, fontsize=8)
    save_figure(figure, "tosca_scope_audit.svg")

    rows = []
    for record in records:
        rows.append(
            [
                record["family"],
                f'{record["vertices"]:,}',
                str(record["boundary_edges"]),
                f'{record["boundary_length_fraction_max"]:.3f}',
                "yes" if record["raw_closed"] else "no",
                "yes" if record["completion_accepted"] else "no",
                f'{record["certified_poses"]}/{record["poses"]}',
                record["failure_class"],
            ]
        )
    (GENERATED / "tosca_scope_table.rst").write_text(
        table(
            [
                "family",
                "vertices",
                "boundary",
                "length/sqrt(A)",
                "raw closed",
                "cap accepted",
                "maps",
                "failure",
            ],
            rows,
            "tosca_scope_audit.json",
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
            "svg.hashsalt": "reya",
        }
    )
    core_assets()
    crane_assets()
    robustness_assets()
    tosca_assets()
    tosca_scope_assets()
    print("generated Sphinx tables and SVG figures from docs/_data")


if __name__ == "__main__":
    main()
