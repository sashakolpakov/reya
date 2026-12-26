#!/usr/bin/env python3
"""Check an extracted REYA kit and run its local benchmarks without downloads."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def core(output: Path, full: bool) -> None:
    def run(script: str, filename: str, *options: str) -> None:
        print(f"Running {script}", flush=True)
        subprocess.run(
            [sys.executable, f"benchmarks/benchmark_{script}.py", *options,
             "--output", str(output / filename)],
            check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
        )

    if full:
        run("core", "core_scaling.json", "--repeats", "7")
        run("robustness", "robustness.json")
        run("failure_surface", "failure_surface.json", "--profile", "full",
            "--centering-measures", "vertex-lumped", "triangle-3")
    else:
        run("core", "core_scaling.json", "--sizes", "1000", "--repeats", "1")
        run("robustness", "robustness.json", "--atoms", "1000", "--trials", "1")


def pointcloud(output: Path, full: bool) -> None:
    from benchmarks import benchmark_pointcloud

    report = benchmark_pointcloud.run(full)
    (output / "pointcloud.json").write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def soft(output: Path, full: bool) -> None:
    from benchmarks import benchmark_soft_holdout as panel
    from reya.correspondence import register_soft

    protocol = json.loads(panel.PROTOCOL.read_bytes())
    protocol["pairs"] = []  # The data-free replay uses only analytic shapes.
    if not full:
        protocol["trials"] = 1
    rows = panel.run(ROOT, protocol)
    for row in rows:
        if row["status"] == "completed":
            x, f, y, g, truth, scale = panel.analytic(row["family"], row["seed"], row["counts"])
            match = register_soft(x, f, y, g).correspondence
            row["methods"]["register_soft"] = panel._metrics(y[match.src_to_dst], truth, scale)
    summary = {
        family: panel.aggregate([r for r in rows if r["family"] == family])
        for family in protocol["families"]
    }
    panel._write_json(output / "analytic.json", {"summary": summary, "records": rows})
    if any(row["status"] != "completed" for row in rows):
        raise SystemExit("Analytic replay had rejected inputs. Inspect analytic.json.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="check the payload without running it")
    mode.add_argument("--full", action="store_true", help="use the full synthetic workload")
    args = parser.parse_args()
    path = ROOT / "manifest.json"
    if not path.is_file():
        parser.error("extract a ZIP built by benchmarks/package_repro.py first")
    manifest = json.loads(path.read_bytes())
    for name, digest in manifest["sha256"].items():
        item = ROOT / name
        if not item.is_file() or hashlib.sha256(item.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Missing or altered kit file: {name}")
    suite = manifest["suite"]
    print(f"Verified REYA {suite} kit.", flush=True)
    if not args.verify_only:
        output = ROOT / "results" / ("full" if args.full else "smoke")
        output.mkdir(parents=True, exist_ok=True)
        {"core": core, "pointcloud": pointcloud, "soft": soft}[suite](output, args.full)
        print(f"Results written to {output}")


if __name__ == "__main__":
    main()
