import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from benchmarks import package_repro


@pytest.mark.parametrize("suite", ["core", "soft"])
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
        "reya", "benchmarks", "docs", "CITATION.cff", "LICENSE", "README.md",
        "reproduce.py", "requirements.txt",
    } for p in payload)
    assert not any(Path(p).suffix in {".off", ".ply", ".npz", ".pyc", ".zip"} for p in payload)
    assert {"numpy", "scipy"} == {
        line.split("==")[0] for line in (root / "requirements.txt").read_text().splitlines()
    }

    runner = [sys.executable, str(root / "reproduce.py")]
    subprocess.run([sys.executable, "-S", runner[1], "--verify-only"], cwd=tmp_path, check=True)
    assert not (root / "results").exists()
    if suite == "core" or sys.platform != "win32":
        subprocess.run(runner, cwd=tmp_path, check=True)
        results = root / "results/smoke"
        if suite == "core":
            assert json.loads((results / "core_scaling.json").read_text())["records"][0]["atoms"] == 1000
            assert len(json.loads((results / "robustness.json").read_text())["records"]) == 7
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
