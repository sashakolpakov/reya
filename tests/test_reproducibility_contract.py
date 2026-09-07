from __future__ import annotations

import json
from pathlib import Path
import re

from benchmarks.make_manifest import MANIFEST, build_manifest
from benchmarks.benchmark_native_rivin_registration import reference_pairs
from benchmarks.summarize_tosca import DATA, summaries


ROOT = Path(__file__).resolve().parents[1]


def test_reference_pair_enumeration_is_deterministic(tmp_path: Path) -> None:
    for name in ("wolf2.off", "cat4.off", "wolf0.off", "cat1.off", "notes.off"):
        (tmp_path / name).touch()
    assert reference_pairs(tmp_path, ()) == (
        ("cat1", "cat4"),
        ("wolf0", "wolf2"),
    )


def test_checked_result_manifest_is_current() -> None:
    assert json.loads(MANIFEST.read_text()) == build_manifest()


def test_deleted_rivin_reconstruction_cannot_reenter_release_evidence() -> None:
    """The certified native path and checked receipts must remain Rivin-only."""
    forbidden = (
        "mass-orthogonal conformal-energy generalized eigenproblem",
        "spectral_planar_to_sphere",
        "convex_harmonic_planar_to_sphere",
        "conformal_energy_kkt_residual",
        "conformal_energy_full_residual",
        "reconstruction_pole",
    )
    paths = [ROOT / "native", ROOT / "docs" / "_data"]
    for root in paths:
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix in {".pdf", ".png"}:
                continue
            text = path.read_text(errors="ignore")
            assert not any(token in text for token in forbidden), path


def test_tosca_summary_keeps_measurements_and_ratios_separate() -> None:
    payload = json.loads(DATA.read_text())
    reya_rows, comparison_rows = summaries(payload)
    assert len(reya_rows) == len(payload["records"])
    assert len(comparison_rows) == len(payload["records"])
    for record, reya_row, comparison_row in zip(
        payload["records"], reya_rows, comparison_rows, strict=True
    ):
        assert reya_row[0] == comparison_row[0] == record["pair"]
        measured = record["methods"]["reya_density_vertex"]["normalized_euclidean"]["median"]
        reference = record["methods"]["crane_mobius_registration"]["normalized_euclidean"]["median"]
        assert float(reya_row[1]) == round(measured, 6)
        assert float(comparison_row[3]) == round(reference / measured, 2)


def test_documentation_short_forms_are_registered() -> None:
    registered = {
        "ANUGA", "API", "CC", "CFLAGS", "CMCF", "CPU", "CRC", "CRC32", "CXX",
        "DT4D", "DV", "FAU", "FAUST", "FFT", "FFTW", "FLASH", "GCC", "GNU",
        "HTTP", "ICP", "JSON", "KD", "KKT", "LFLAGS", "MB", "MR", "OFF", "PCK", "PDF", "PLY",
        "README", "REYA", "SCAPE", "SHA-256", "SHREC", "SMAL", "SO",
            "SHREC07", "TOSCA", "TUM", "URL", "W1", "ZIP",
    }
    paths = [ROOT / "README.md", ROOT / "paper" / "reya.tex"]
    paths.extend(
        path
        for path in (ROOT / "docs").iterdir()
        if path.suffix in {".rst", ".md"}
    )
    used: set[str] = set()
    for path in paths:
        used.update(re.findall(r"\b[A-Z][A-Z0-9]{1,}(?:-[A-Z0-9]+)*\b", path.read_text()))
    assert used <= registered, f"undefined short forms: {sorted(used - registered)}"
    terms = (ROOT / "docs" / "terms.rst").read_text()
    for token in registered:
        assert token in terms
