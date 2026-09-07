#!/usr/bin/env python3
"""Print standalone REYA measurements before derived baseline comparisons."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "_data" / "tosca_wolf.json"


def render(headers: list[str], rows: list[list[str]]) -> str:
    widths = [
        max(len(headers[column]), *(len(row[column]) for row in rows))
        for column in range(len(headers))
    ]
    line = "  ".join("-" * width for width in widths)
    output = [
        "  ".join(value.ljust(widths[index]) for index, value in enumerate(headers)),
        line,
    ]
    output.extend(
        "  ".join(value.ljust(widths[index]) for index, value in enumerate(row))
        for row in rows
    )
    return "\n".join(output)


def summaries(payload: dict) -> tuple[list[list[str]], list[list[str]]]:
    reya_rows: list[list[str]] = []
    comparison_rows: list[list[str]] = []
    for record in payload["records"]:
        reya = record["methods"]["reya_density_vertex"]
        reference = record["methods"]["crane_mobius_registration"]
        reya_euclidean = reya["normalized_euclidean"]["median"]
        reference_euclidean = reference["normalized_euclidean"]["median"]
        reya_graph = reya["normalized_edge_geodesic"]["median"]
        reference_graph = reference["normalized_edge_geodesic"]["median"]
        reya_seconds = record["reya_cold_pair_seconds"]
        reference_seconds = record["crane_timing"]["cold_pair_seconds"]
        reya_rows.append(
            [
                record["pair"],
                f"{reya_euclidean:.6f}",
                f'{reya["normalized_euclidean"]["mean"]:.6f}',
                f'{reya["normalized_euclidean"]["pck_0.05"]:.3f}',
                f'{reya["normalized_euclidean"]["pck_0.10"]:.3f}',
                f'{reya["exact_vertex_fraction"]:.3f}',
                f"{reya_graph:.6f}",
                f"{reya_seconds:.3f}",
            ]
        )
        comparison_rows.append(
            [
                record["pair"],
                f"{reya_euclidean:.6f}",
                f"{reference_euclidean:.6f}",
                f"{reference_euclidean / reya_euclidean:.2f}",
                f"{reya_graph:.6f}",
                f"{reference_graph:.6f}",
                f"{reference_graph / reya_graph:.2f}",
                f"{reya_seconds:.3f}",
                f"{reference_seconds:.3f}",
                f"{reference_seconds / reya_seconds:.2f}",
            ]
        )
    return reya_rows, comparison_rows


def main() -> None:
    payload = json.loads(DATA.read_text())
    reya_rows, comparison_rows = summaries(payload)
    print("REYA measurements")
    print(
        render(
            [
                "pair",
                "Euclidean median",
                "Euclidean mean",
                "fraction <= 0.05",
                "fraction <= 0.10",
                "exact vertex",
                "edge graph median",
                "seconds",
            ],
            reya_rows,
        )
    )
    print()
    print("Comparison")
    print(
        render(
            [
                "pair",
                "REYA Euclidean",
                "reference Euclidean",
                "error ratio",
                "REYA graph",
                "reference graph",
                "graph ratio",
                "REYA seconds",
                "reference seconds",
                "time ratio",
            ],
            comparison_rows,
        )
    )


if __name__ == "__main__":
    main()
