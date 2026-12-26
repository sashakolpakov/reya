import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from benchmarks import package_repro


@pytest.mark.parametrize("suite", ["core", "pointcloud", "soft"])
def test_kit_is_deterministic_and_runs_away_from_checkout(tmp_path, suite):
    archive = package_repro.build(suite, tmp_path)
    assert archive.read_bytes() == package_repro.build(suite, tmp_path / "again").read_bytes()
    with ZipFile(archive) as kit:
        assert all(path.startswith(archive.stem + "/") for path in kit.namelist())
        kit.extractall(tmp_path)
    root = tmp_path / archive.stem
    index = json.loads((root / "manifest.json").read_text())
    assert index["suite"] == suite
    payload = {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*") if p.is_file() and p != root / "manifest.json"
    }
    assert index["sha256"] == payload
    assert all(p.split("/")[0] in {
        "reya", "benchmarks", "docs", "examples", "CITATION.cff", "LICENSE", "README.md",
        "reproduce.py", "requirements.txt",
    } for p in payload)
    assert not any(Path(p).suffix in {".off", ".ply", ".npz", ".pyc", ".zip"} for p in payload)
    assert {"numpy", "scipy"} == {
        line.split("==")[0] for line in (root / "requirements.txt").read_text().splitlines()
    }

    runner = [sys.executable, str(root / "reproduce.py")]
    subprocess.run([sys.executable, "-S", runner[1], "--verify-only"], cwd=tmp_path, check=True)
    assert not (root / "results").exists()
    if suite != "soft" or sys.platform != "win32":
        subprocess.run(runner, cwd=tmp_path, check=True)
        results = root / "results/smoke"
        if suite == "core":
            assert json.loads((results / "core_scaling.json").read_text())["records"][0]["atoms"] == 1000
            assert len(json.loads((results / "robustness.json").read_text())["records"]) == 7
        elif suite == "pointcloud":
            assert {
                "reya/pointcloud.py", "docs/point-clouds.rst",
                "examples/__init__.py", "examples/point_clouds.py", "examples/point_density.py",
                "examples/partial_points.py", "examples/point_sites.py",
                "benchmarks/benchmark_flywire.py", "benchmarks/benchmark_hemibrain.py",
                "benchmarks/benchmark_faust_registrations.py", "docs/_data/pointcloud.json",
                "docs/_data/flywire.json", "docs/_data/hemibrain.json",
                "docs/_data/flywire_v2.json", "docs/_data/hemibrain_v2.json",
                "reya/_point_features.py", "benchmarks/synapse_features.py",
                "benchmarks/benchmark_synapse_features.py", "benchmarks/benchmark_flywire_identity.py",
                "docs/_data/synapse_features.json", "docs/_data/flywire_identity.json",
                "benchmarks/benchmark_partial_identity.py", "docs/_data/partial_identity.json",
                "benchmarks/benchmark_partner_transfer.py", "docs/_data/partner_transfer.json",
                "benchmarks/benchmark_precision_recall.py", "docs/_data/precision_recall.json",
                "benchmarks/benchmark_cross_precision.py", "docs/_data/cross_precision.json",
                "benchmarks/benchmark_site_sharing.py", "docs/_data/site_sharing.json",
                "benchmarks/benchmark_point_density.py", "docs/_data/point_density.json",
                "benchmarks/brain_panel.py", "benchmarks/site_bootstrap.py",
                "benchmarks/flywire_lineage.py", "reya/_point_sites.py",
                "benchmarks/flywire_sites.py", "benchmarks/hemibrain_sites.py",
                "benchmarks/flywire_columns.py", "benchmarks/morphology_proxies.py",
                "benchmarks/plot_precision_recall.py", "docs/_static/precision-recall.svg",
            } <= payload.keys()
            assert not any(Path(p).suffix in {".tsv", ".csv", ".gz"} for p in payload)
            # Exercise the shared panel imports without needing the raw brain data.
            if sys.platform != "win32":
                for name in ("point_density", "site_sharing"):
                    script = root / "benchmarks" / f"benchmark_{name}.py"
                    subprocess.run([sys.executable, "-I", str(script), "--help"], cwd=tmp_path, check=True)
            smoke = json.loads((results / "pointcloud.json").read_text())
            rows = smoke["records"]
            assert [(r["profile"], r["seed"]) for r in rows] == [("permuted", 0), ("independent", 0)]
            assert all(set(r["methods"]) == {"global", "refined"} for r in rows)
            assert [r["seeds"] for r in smoke["sites"]] == [[27]]
            subprocess.run([*runner, "--full"], cwd=tmp_path, check=True)
            report = json.loads((root / "results/full/pointcloud.json").read_text())
            full = report["records"]
            assert len(full) == 16
            assert {(r["profile"], r["seed"]) for r in full} == {
                (profile, seed) for profile in ("permuted", "independent") for seed in range(8)
            }
            assert report["graph"] == smoke["graph"]
            assert report["density"]["median_error"] == pytest.approx(smoke["density"]["median_error"])
            assert [(row["source_sites"], row["target_sites"]) for row in report["sites"]] == [
                (36, 50), (12, 17),
            ]
            for row in report["sites"]:
                assert row["seeds"] == list(range(90, 100)) and row["shared"] == 3000
                assert 0 < row["wide_only_correct"] <= row["wide_only_accepted"] <= row["accepted"]
                assert row["correct"] <= row["assigned_correct"] <= row["shared"]
        else:
            summary = json.loads((results / "analytic.json").read_text())["summary"]
            assert set(summary) == {"twist", "bend"}
            for group in summary.values():
                assert group["completed"] == group["planned"] == 1
                assert "register_soft" in group["methods"]

    (root / "reya/inertia.py").write_text("# altered payload\n")
    check = subprocess.run(runner, cwd=tmp_path, capture_output=True, text=True)
    assert check.returncode != 0
    assert "Missing or altered kit file: reya/inertia.py" in check.stderr


def test_soft_kit_rejects_changes_to_frozen_inputs(tmp_path, monkeypatch):
    original = package_repro._read

    def altered(path):
        content = original(path)
        return content + b"\n" if path == "benchmarks/soft_resampling.py" else content

    monkeypatch.setattr(package_repro, "_read", altered)
    with pytest.raises(ValueError, match="frozen benchmark input differs at benchmarks/soft_resampling.py"):
        package_repro.build("soft", tmp_path)
    assert not list(tmp_path.glob("*.zip"))
