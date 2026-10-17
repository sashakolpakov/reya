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
from matplotlib.patches import Circle, Polygon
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


def load_query_details(record: dict) -> dict[str, np.ndarray]:
    """Load a checked sidecar only after validating its receipt metadata."""

    metadata = record["query_details"]
    path = DATA / "query_details" / metadata["relative_path"]
    raw = path.read_bytes()
    if len(raw) != metadata["bytes"] or hashlib.sha256(raw).hexdigest() != metadata[
        "sha256"
    ]:
        raise RuntimeError(f"query-detail file integrity failed for {record['pair_id']}")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    expected = metadata["arrays"]
    if set(arrays) != set(expected):
        raise RuntimeError(f"query-detail array set changed for {record['pair_id']}")
    for name, array in arrays.items():
        specification = expected[name]
        if (
            array.dtype.str != specification["dtype"]
            or list(array.shape) != specification["shape"]
            or hashlib.sha256(array.tobytes(order="C")).hexdigest()
            != specification["sha256"]
        ):
            raise RuntimeError(
                f"query-detail array integrity failed for {record['pair_id']}:{name}"
            )
    return arrays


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


def list_table(headers: list[str], rows: list[list[str]], source: str, digest: str) -> str:
    lines = [".. list-table::", "   :header-rows: 1", ""]
    for row_index, row in enumerate([headers, *rows]):
        for column_index, value in enumerate(row):
            prefix = "   * - " if column_index == 0 else "     - "
            lines.append(prefix + value)
    lines.extend(
        ["", f"Source: ``docs/_data/{source}`` (SHA-256 prefix ``{digest}``).", ""]
    )
    return "\n".join(lines)


def multi_source_table(
    headers: list[str], rows: list[list[str]], sources: list[tuple[str, str]]
) -> str:
    """Render a grid table whose rows intentionally combine checked receipts."""

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]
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
    lines.extend([separator, ""])
    source_text = "; ".join(
        f"``docs/_data/{source}`` (SHA-256 prefix ``{digest}``)"
        for source, digest in sources
    )
    lines.extend([f"Sources: {source_text}.", ""])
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
    geodesic_factor = payload.get("geodesic_posthoc_correction", {}).get(
        "factor", 1.0
    )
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
            geodesic_factor
            * record["methods"][key]["normalized_edge_geodesic"]["median"]
            for record in records
        ]
        axes[0].bar(x + offset, euclidean, width, label=label, color=color)
        axes[1].bar(x + offset, geodesic, width, color=color)
    axes[0].set_title("Euclidean correspondence error")
    axes[1].set_title(
        "Edge-geodesic error"
        if geodesic_factor == 1.0
        else f"Edge-geodesic error (corrected x{geodesic_factor:g})"
    )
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
        density_g = geodesic_factor * density["normalized_edge_geodesic"]["median"]
        crane_g = geodesic_factor * crane["normalized_edge_geodesic"]["median"]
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
    wolf_table = table(
            ["pair", "REYA E med", "sphere E med", "Crane E med", "E gain", "REYA G med", "Crane G med", "speedup"],
            rows,
            "tosca_wolf.json",
            digest,
        )
    if geodesic_factor != 1.0:
        wolf_table += (
            f"Graph-geodesic distance summaries apply the receipt's exact "
            f"``{geodesic_factor:g}`` shared-edge correction; legacy "
            "graph-geodesic PCK values are withdrawn.\n"
        )
    (GENERATED / "tosca_wolf_table.rst").write_text(wolf_table)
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


def full_reya_smoke_assets() -> None:
    """Render v2 completion, scoped gates, selector evidence, and query tails."""

    source = "full_reya_smoke_v2.json"
    payload, digest = load(source)
    legacy_source = "full_reya_smoke_v1.json"
    legacy_payload, legacy_digest = load(legacy_source)
    records = payload["records"]
    pair_labels = {
        "tosca-wolf0-to-wolf1": "wolf0->wolf1",
        "tosca-wolf0-to-wolf2": "wolf0->wolf2",
        "shrec07-5-to-6": "SHREC 5->6",
        "scape-mesh000-to-mesh001": "SCAPE 000->001",
        "tosca-cat0-to-cat1": "cat0->cat1",
    }

    status_rows = []
    gate_rows = []
    coverage_tail_rows = []
    query_detail_rows = []
    transfer_conditioning_rows = []
    runtime_rows = []
    query_arrays = {}
    method_labels = {
        "full_reya_density_vertex": "density vertex",
        "sphere_nearest_vertex_ablation": "sphere vertex",
        "continuous_surface_transfer_ablation": "continuous",
    }
    for record in records:
        label = pair_labels[record["pair_id"]]
        if record["status"] == "completed":
            details = load_query_details(record)
            query_arrays[record["pair_id"]] = details
            raw_target_vertices = int(details["raw_target_vertex_count"])
            raw_target_faces = int(details["raw_target_face_count"])
            query_rows = details["q_source_raw_id"]
            selected_faces = details["transfer_target_repaired_face_id"]
            primary_added = int(
                np.count_nonzero(
                    details[
                        "q_full_reya_density_vertex_target_repaired_id"
                    ]
                    >= raw_target_vertices
                )
            )
            sphere_added = int(
                np.count_nonzero(
                    details[
                        "q_sphere_nearest_vertex_ablation_target_repaired_id"
                    ]
                    >= raw_target_vertices
                )
            )
            query_added_faces = int(
                np.count_nonzero(selected_faces[query_rows] >= raw_target_faces)
            )
            all_added_faces = int(np.count_nonzero(selected_faces >= raw_target_faces))
            query_fallback = int(
                np.count_nonzero(
                    details["transfer_locator_used_global_fallback"][query_rows]
                )
            )
            query_detail_rows.append(
                [
                    label,
                    str(record["query_details"]["query_count"]),
                    str(record["query_details"]["transfer_query_count"]),
                    str(record["query_details"]["geodesic_sample_count"]),
                    str(primary_added),
                    str(sphere_added),
                    f"{query_added_faces}/{all_added_faces}",
                    str(query_fallback),
                ]
            )
            transfer_conditioning_rows.append(
                [
                    label,
                    f'{np.min(details["transfer_preclip_min_barycentric"][query_rows]):.3e}',
                    f'{np.min(details["transfer_selected_face_chord_cross_norm"][query_rows]):.3e}',
                    f'{np.max(details["transfer_selected_face_gram_condition_number"][query_rows]):.3e}',
                    f'{np.min(details["transfer_ray_plane_abs_cosine"][query_rows]):.3e}',
                    f'{np.min(details["transfer_minimum_oriented_edge_margin"][query_rows]):.3e}',
                ]
            )
            method = record["methods"]["full_reya_density_vertex"]
            euclidean = method["normalized_euclidean"]
            edge = method["normalized_edge_geodesic"]
            checks = {
                check["metric"]: check for check in record["quality_gates"]["checks"]
            }
            scope = record["quality_gates"].get("scope", "none")
            scope_label = scope.replace("_", " ")
            gate_scope = (
                f"{scope_label}: "
                f"{'pass' if record['quality_gates']['passed'] else 'fail'}"
                if checks
                else "not declared"
            )
            status_rows.append(
                [
                    label,
                    record["panel_stratum"],
                    "completed",
                    f'{euclidean["median"]:.4f}',
                    f'{euclidean["pck_0.10"]:.4f}',
                    f'{edge["median"]:.4f}',
                    gate_scope,
                ]
            )
            if {
                "normalized_euclidean_median_max",
                "pck_0.10_min",
            } <= checks.keys():
                median_gate = checks["normalized_euclidean_median_max"]
                pck_gate = checks["pck_0.10_min"]
                gate_rows.append(
                    [
                        label,
                        scope_label,
                        f'{median_gate["observed"]:.6f}',
                        f'<= {median_gate["threshold"]:.3f}',
                        f'{pck_gate["observed"]:.6f}',
                        f'>= {pck_gate["threshold"]:.2f}',
                        f'{edge["median"]:.6f}',
                        "pass" if record["quality_gates"]["passed"] else "fail",
                    ]
                )
            if scope == "software_no_regression":
                for method_key, method_label in method_labels.items():
                    method = record["methods"][method_key]
                    euclidean = method["normalized_euclidean"]
                    edge = method["normalized_edge_geodesic"]
                    coverage_tail_rows.append(
                        [
                            label,
                            method_label,
                            f'{euclidean["median"]:.4f}',
                            f'{euclidean["p90"]:.4f}',
                            f'{euclidean["p99"]:.4f}',
                            f'{euclidean["pck_0.10"]:.4f}',
                            f'{edge["median"]:.4f}',
                            f'{edge["p90"]:.4f}',
                            f'{edge["p99"]:.4f}',
                        ]
                    )
            timing = record["timing"]
            alignment = record["diagnostics"]["alignment"]
            runtime_rows.append(
                [
                    label,
                    alignment["score_mode"],
                    str(alignment["selected_candidate_index"]),
                    f'{timing["source_uniformization_seconds"]:.6f}',
                    f'{timing["target_uniformization_seconds"]:.6f}',
                    f'{timing["registration_seconds"]:.6f}',
                    f'{timing["edge_geodesic_seconds"]:.6f}',
                    f'{timing["pair_elapsed_seconds"]:.6f}',
                ]
            )
        else:
            repair = record.get("failure", {}).get("unsupported_repair")
            failure = record["failure_stage"].replace("_", " ")
            if repair:
                failure += f" ({repair} unsupported)"
            elif record["failure_stage"] == "source_uniformization":
                failure += " (FLASH rejected both initializers)"
            status_rows.append(
                [
                    label,
                    record["panel_stratum"],
                    "rejected",
                    "--",
                    "--",
                    "--",
                    f"not reached ({failure})",
                ]
            )

    (GENERATED / "full_reya_smoke_status_table.rst").write_text(
        list_table(
            [
                "pair",
                "panel stratum",
                "outcome",
                "E median",
                "PCK@.10",
                "edge median",
                "gate scope/result",
            ],
            status_rows,
            source,
            digest,
        )
    )
    gate_table = table(
        [
            "pair",
            "gate scope",
            "E median",
            "E gate",
            "PCK@.10",
            "PCK gate",
            "edge median",
            "result",
        ],
        gate_rows,
        source,
        digest,
    )
    (GENERATED / "full_reya_smoke_gate_table.rst").write_text(gate_table)
    registered_gate_rows = [
        row for row in gate_rows if row[1] == "registered accuracy"
    ]
    (GENERATED / "full_reya_smoke_wolf_table.rst").write_text(
        table(
            [
                "pair",
                "gate scope",
                "E median",
                "E gate",
                "PCK@.10",
                "PCK gate",
                "edge median",
                "result",
            ],
            registered_gate_rows,
            source,
            digest,
        )
    )
    (GENERATED / "full_reya_smoke_coverage_tail_table.rst").write_text(
        list_table(
            [
                "pair",
                "output",
                "E med",
                "E p90",
                "E p99",
                "E PCK@.10",
                "G med",
                "G p90",
                "G p99",
            ],
            coverage_tail_rows,
            source,
            digest,
        )
    )
    (GENERATED / "full_reya_query_detail_table.rst").write_text(
        list_table(
            [
                "pair",
                "E queries",
                "transfer queries",
                "G sample",
                "density added vertices",
                "sphere added vertices",
                "added faces E/all",
                "locator fallbacks E",
            ],
            query_detail_rows,
            source,
            digest,
        )
    )
    (GENERATED / "full_reya_transfer_conditioning_table.rst").write_text(
        list_table(
            [
                "pair",
                "min preclip bary",
                "min chord cross",
                "max Gram cond.",
                "min ray cosine",
                "min edge margin",
            ],
            transfer_conditioning_rows,
            source,
            digest,
        )
    )

    (GENERATED / "full_reya_runtime_table.rst").write_text(
        table(
            [
                "pair",
                "selector",
                "candidate",
                "source map s",
                "target map s",
                "register s",
                "edge G s",
                "pair s",
            ],
            runtime_rows,
            source,
            digest,
        )
    )

    scape = next(
        record for record in records if record["pair_id"] == "scape-mesh000-to-mesh001"
    )
    scape_alignment = scape["diagnostics"]["alignment"]
    nearest_scores = scape_alignment["nearest_candidate_scores"]
    moment_scores = scape_alignment["moment_candidate_scores"]
    nearest_choice = int(np.argmin(nearest_scores))
    moment_choice = int(np.argmin(moment_scores))
    if nearest_choice != scape_alignment["selected_candidate_index"]:
        raise RuntimeError("SCAPE receipt did not select its nearest-score minimizer")
    candidate_rows = []
    for candidate, (nearest_score, moment_score) in enumerate(
        zip(nearest_scores, moment_scores, strict=True)
    ):
        candidate_rows.append(
            [
                str(candidate),
                f"{nearest_score:.9f}",
                "selected" if candidate == nearest_choice else "--",
                f"{moment_score:.9f}",
                "selected" if candidate == moment_choice else "--",
            ]
        )
    (GENERATED / "full_reya_scape_candidate_table.rst").write_text(
        table(
            [
                "candidate",
                "nearest score",
                "nearest decision",
                "moment score",
                "moment decision",
            ],
            candidate_rows,
            source,
            digest,
        )
    )

    legacy_scape = next(
        record
        for record in legacy_payload["records"]
        if record["pair_id"] == "scape-mesh000-to-mesh001"
    )
    selector_rows = []
    for selector, record in (("moments (v1)", legacy_scape), ("nearest (v2)", scape)):
        method = record["methods"]["full_reya_density_vertex"]
        timing = record["timing"]
        selector_rows.append(
            [
                selector,
                str(record["diagnostics"]["alignment"]["selected_candidate_index"]),
                f'{method["normalized_euclidean"]["median"]:.6f}',
                f'{method["normalized_euclidean"]["pck_0.10"]:.6f}',
                f'{method["normalized_edge_geodesic"]["median"]:.6f}',
                f'{timing["registration_seconds"]:.6f}',
                f'{timing["pair_elapsed_seconds"]:.6f}',
            ]
        )
    (GENERATED / "full_reya_scape_selector_table.rst").write_text(
        multi_source_table(
            [
                "selector",
                "candidate",
                "E median",
                "PCK@.10",
                "G median",
                "register s",
                "pair s",
            ],
            selector_rows,
            [(legacy_source, legacy_digest), (source, digest)],
        )
    )

    coverage_records = [
        record
        for record in records
        if record["status"] == "completed"
        and record.get("quality_gates", {}).get("scope")
        == "software_no_regression"
    ]
    figure, axes = plt.subplots(1, len(coverage_records), figsize=(11.4, 3.6))
    axes = np.atleast_1d(axes)
    colors = ("#1e7a5c", "#6f93b5", "#a65353")
    for axis, record in zip(axes, coverage_records, strict=True):
        details = query_arrays[record["pair_id"]]
        for (method_key, method_label), color in zip(
            method_labels.items(), colors, strict=True
        ):
            values = np.sort(details[f"q_{method_key}_normalized_euclidean"])
            cumulative = np.arange(1, len(values) + 1) / len(values)
            axis.step(values, cumulative, where="post", label=method_label, color=color)
        axis.axvline(0.1, color="#555555", linestyle="--", linewidth=1.0)
        axis.set_title(pair_labels[record["pair_id"]])
        axis.set_xlabel(r"normalized Euclidean error")
        axis.set_ylim(0.0, 1.01)
        axis.grid(True, alpha=0.25)
    axes[0].set_ylabel("empirical coverage")
    axes[-1].legend(frameon=False, fontsize=8, loc="lower right")
    save_figure(figure, "full_reya_query_error_cdf.svg")

    stages = (
        "topology repair",
        "source map",
        "target map",
        "alignment",
        "evaluation",
        "quality gates",
    )
    failed_stage = {
        "source_topology_repair": 0,
        "target_topology_repair": 0,
        "source_uniformization": 1,
        "target_uniformization": 2,
        "registration": 3,
        "evaluation": 4,
        "quality_gates": 5,
    }
    phase = np.zeros((len(records), len(stages)), dtype=int)
    for row, record in enumerate(records):
        if record["status"] == "completed":
            phase[row, :-1] = 2
            checks = record.get("quality_gates", {}).get("checks", [])
            if checks:
                phase[row, -1] = 2 if record["quality_gates"]["passed"] else 1
        else:
            column = failed_stage[record["failure_stage"]]
            phase[row, :column] = 2
            phase[row, column] = 1

    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"width_ratios": (1.7, 1.0)})
    axes[0].imshow(
        phase,
        cmap=matplotlib.colors.ListedColormap(["#d9dde2", "#a65353", "#1e7a5c"]),
        aspect="auto",
        vmin=0,
        vmax=2,
    )
    axes[0].set_xticks(range(len(stages)), stages, rotation=35, ha="right")
    axes[0].set_yticks(
        range(len(records)), [pair_labels[record["pair_id"]] for record in records]
    )
    axes[0].set_title("Pipeline and declared gate status")
    axes[0].tick_params(length=0)

    gated_records = [
        record
        for record in records
        if record["status"] == "completed"
        and record.get("quality_gates", {}).get("checks")
    ]
    x = np.arange(len(gated_records), dtype=float)
    width = 0.34
    median_ratios = []
    pck_ratios = []
    for record in gated_records:
        checks = {
            check["metric"]: check for check in record["quality_gates"]["checks"]
        }
        median_gate = checks["normalized_euclidean_median_max"]
        pck_gate = checks["pck_0.10_min"]
        median_ratios.append(median_gate["observed"] / median_gate["threshold"])
        pck_ratios.append(pck_gate["threshold"] / pck_gate["observed"])
    axes[1].bar(x - width / 2, median_ratios, width, label="E median / maximum", color="#325d88")
    axes[1].bar(x + width / 2, pck_ratios, width, label="PCK minimum / observed", color="#1e7a5c")
    axes[1].axhline(1.0, linestyle="--", linewidth=1.2, color="#a65353", label="gate boundary")
    axes[1].set_xticks(
        x,
        [pair_labels[record["pair_id"]] for record in gated_records],
        rotation=25,
        ha="right",
    )
    axes[1].set_ylim(0.0, 1.08)
    axes[1].set_ylabel("gate utilization (<= 1 passes)")
    axes[1].set_title("Scoped gate utilization")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8)
    save_figure(figure, "full_reya_smoke.svg")


def failure_surface_assets() -> None:
    payload, digest = load("failure_surface.json")
    parameterization = payload["parameterization_records"]
    correspondence = payload["correspondence_records"]
    measure = "triangle-3"
    methods = ("flash", "cmcf")
    method_labels = {"flash": "FLASH", "cmcf": "CMCF"}
    cases = []
    for record in parameterization:
        if record["centering_measure"] == measure and record["case"] not in cases:
            cases.append(record["case"])

    phase = np.zeros((len(methods), len(cases)))
    for method_index, method in enumerate(methods):
        indexed = {
            record["case"]: record
            for record in parameterization
            if record["method"] == method and record["centering_measure"] == measure
        }
        phase[method_index] = [
            1.0 if indexed[case]["status"] == "certified" else 0.0 for case in cases
        ]

    selected_correspondence = [
        record for record in correspondence if record["centering_measure"] == measure
    ]
    corr_cases = []
    for record in selected_correspondence:
        if record["case"] not in corr_cases:
            corr_cases.append(record["case"])
    x = np.arange(len(corr_cases), dtype=float)
    width = 0.35
    figure, axes = plt.subplots(3, 1, figsize=(10.2, 8.8), height_ratios=(1.1, 1.7, 1.7))
    axes[0].imshow(phase, cmap=matplotlib.colors.ListedColormap(["#a65353", "#1e7a5c"]), aspect="auto", vmin=0, vmax=1)
    axes[0].set_yticks(range(len(methods)), [method_labels[method] for method in methods])
    axes[0].set_xticks(range(len(cases)), cases, rotation=65, ha="right", fontsize=7)
    axes[0].set_title("Certified operating points (green) and registered rejection (red)")
    for method_index, method in enumerate(methods):
        records = {
            record["case"]: record
            for record in selected_correspondence
            if record["method"] == method
        }
        offset = (method_index - 0.5) * width
        exact = [
            records[case].get("density_exact_vertex_fraction", np.nan)
            for case in corr_cases
        ]
        error = [records[case].get("density_median_normalized_euclidean", np.nan) for case in corr_cases]
        axes[1].bar(x + offset, exact, width, label=method_labels[method])
        axes[2].bar(x + offset, error, width, label=method_labels[method])
    for axis in axes[1:]:
        axis.set_xticks(x, corr_cases, rotation=20, ha="right")
        axis.grid(True, axis="y", alpha=0.25)
        axis.legend(frameon=False)
    axes[1].set_ylabel("known-index exact fraction")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Correspondence identity recovery")
    axes[2].set_ylabel(r"median 3D error / $\sqrt{A}$")
    axes[2].set_title("Correspondence error (lower is better)")
    save_figure(figure, "failure_surface.svg")

    rows = []
    families = []
    for record in parameterization:
        if record["family"] not in families:
            families.append(record["family"])
    for family in families:
        for method in methods:
            group = [
                record
                for record in parameterization
                if record["family"] == family
                and record["method"] == method
                and record["centering_measure"] == measure
            ]
            accepted = [str(record["value"]) for record in group if record["status"] == "certified"]
            rejected = [record["failure_class"] for record in group if record["status"] == "rejected"]
            rows.append(
                [
                    family,
                    method_labels[method],
                    f"{len(accepted)}/{len(group)}",
                    ", ".join(accepted) if accepted else "none",
                    ", ".join(sorted(set(rejected))) if rejected else "none",
                ]
            )
    (GENERATED / "failure_surface_table.rst").write_text(
        list_table(
            ["family", "backend", "certified", "accepted values", "rejection classes"],
            rows,
            "failure_surface.json",
            digest,
        )
    )

    rows = []
    for record in selected_correspondence:
        rows.append(
            [
                record["case"],
                method_labels[record["method"]],
                f'{record.get("density_exact_vertex_fraction", float("nan")):.3f}',
                f'{record.get("density_median_normalized_euclidean", float("nan")):.3f}',
                f'{record.get("smooth_median_normalized_euclidean", float("nan")):.3f}',
                f'{record.get("density_pck_0.05", float("nan")):.3f}',
                f'{record.get("candidate_margin", float("nan")):.3f}',
            ]
        )
    (GENERATED / "failure_correspondence_table.rst").write_text(
        list_table(
            ["deformation", "backend", "exact", "vertex E med", "smooth E med", "PCK@.05", "rho"],
            rows,
            "failure_surface.json",
            digest,
        )
    )

    rows = []
    for method in methods:
        for centering_measure in payload["settings"]["centering_measures"]:
            group = [
                record
                for record in parameterization
                if record["method"] == method
                and record["centering_measure"] == centering_measure
            ]
            rows.append(
                [
                    method_labels[method],
                    centering_measure,
                    f'{sum(record["status"] == "certified" for record in group)}/{len(group)}',
                    str(sum(record["failure_class"] in {"flash_all_anchors", "cmcf_convergence"} for record in group if record["status"] == "rejected")),
                ]
            )
    (GENERATED / "charge_ablation_table.rst").write_text(
        list_table(
            ["backend", "centering charge", "certified", "backend failures"],
            rows,
            "failure_surface.json",
            digest,
        )
    )


def geometry_assets() -> None:
    """Generate the native uniformizer diagrams without external artwork."""
    vertices = {
        "A": np.array([-1.0, 0.0]),
        "B": np.array([0.0, 1.0]),
        "C": np.array([1.0, 0.0]),
        "D": np.array([0.0, -0.45]),
    }
    boundary = np.stack([vertices[name] for name in ("A", "B", "C", "D")])
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    for axis in axes:
        axis.add_patch(
            Polygon(boundary, closed=True, fill=False, linewidth=2.0, color="#23364d")
        )
        for name, point in vertices.items():
            axis.scatter(*point, s=30, color="#17212b", zorder=4)
            offset = {
                "A": (-0.12, 0.06),
                "B": (0.05, 0.05),
                "C": (0.05, 0.06),
                "D": (0.05, -0.13),
            }[name]
            axis.text(*(point + offset), name, fontsize=11)
        axis.set_aspect("equal")
        axis.set_xlim(-1.25, 1.25)
        axis.set_ylim(-1.2, 1.25)
        axis.axis("off")
    axes[0].add_patch(
        Circle(
            (0.0, 0.0),
            1.0,
            fill=False,
            linestyle="--",
            color="#a65353",
            linewidth=1.5,
        )
    )
    axes[0].plot([-1, 1], [0, 0], color="#a65353", linewidth=2.5)
    axes[0].text(0.05, 0.10, "old diagonal $e$", color="#a65353", ha="center")
    axes[0].text(
        0.0,
        -0.92,
        "$D$ is inside the circle through $A$, $B$, and $C$",
        ha="center",
        color="#7a3030",
    )
    axes[0].set_title("Illegal diagonal", pad=8)
    axes[0].text(0.0, 1.12, r"$\angle B+\angle D>\pi$", ha="center", color="#7a3030")
    axes[1].plot([0, 0], [1, -0.45], color="#1e7a5c", linewidth=2.5)
    axes[1].text(0.08, 0.23, "new diagonal $f$", color="#1e7a5c")
    axes[1].text(
        0.0,
        -0.92,
        r"$\lambda_e\lambda_f=\lambda_a\lambda_c+\lambda_b\lambda_d$",
        ha="center",
        color="#155640",
    )
    axes[1].set_title("Forced Delaunay flip", pad=8)
    save_figure(figure, "penner_flip.svg")

    figure, axis = plt.subplots(figsize=(10.6, 5.2))
    x = np.linspace(-2.7, 2.7, 700)
    energy = 0.16 * (x - 0.65) ** 2 + 0.018 * (x + 0.9) ** 4 + 0.35
    axis.plot(x, energy, color="#23364d", linewidth=2.5)
    walls = (-1.25, 0.25, 1.55)
    labels = (
        "triangulation $T_0$",
        "triangulation $T_1$",
        "triangulation $T_2$",
        "triangulation $T_3$",
    )
    for wall in walls:
        axis.axvline(wall, color="#8a929a", linestyle="--", linewidth=1.2)
    intervals = ((-2.7, -1.25), (-1.25, 0.25), (0.25, 1.55), (1.55, 2.7))
    for label, (left, right) in zip(labels, intervals, strict=True):
        axis.text((left + right) / 2, 1.64, label, ha="center", fontsize=9)
    points = (-2.15, -0.72, 0.82, 1.18)
    for start, end in zip(points[:-1], points[1:], strict=True):
        y0 = np.interp(start, x, energy)
        y1 = np.interp(end, x, energy)
        axis.annotate(
            "",
            xy=(end, y1 + 0.04),
            xytext=(start, y0 + 0.04),
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#1e7a5c",
                "linewidth": 1.7,
                "connectionstyle": "arc3,rad=-0.08",
            },
        )
    minimizer = x[np.argmin(energy)]
    axis.scatter([minimizer], [energy.min()], s=60, color="#d58b2a", zorder=5)
    axis.annotate(
        "unique metric minimizer",
        (minimizer, energy.min()),
        xytext=(1.2, 0.72),
        arrowprops={"arrowstyle": "->", "color": "#8a5b18"},
        color="#8a5b18",
    )
    axis.set_xlabel("one direction in logarithmic vertex-scale space")
    axis.set_ylabel("Rivin--Springborn convex energy")
    axis.set_ylim(0.20, 1.82)
    axis.set_title("One convex energy across Penner cells", pad=12)
    axis.grid(True, axis="y", alpha=0.22)
    save_figure(figure, "penner_cells.svg")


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
    full_reya_smoke_assets()
    failure_surface_assets()
    geometry_assets()
    print("generated Sphinx tables and SVG figures from docs/_data")


if __name__ == "__main__":
    main()
