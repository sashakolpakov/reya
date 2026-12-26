#!/usr/bin/env python3
"""Build deterministic, data-free REYA benchmark kits from a source tree."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
MODULES = """
__init__ _validation completion conformal correspondence geodesic inertia mobius
parameterization registration robust sign_sync soft subsampling topology_repair transfer
""".split()
RUNNERS = {
    "core": ["core", "robustness", "failure_surface"],
    "pointcloud": [
        "pointcloud", "flywire", "hemibrain", "faust_registrations",
        "synapse_features", "flywire_identity", "partial_identity", "partner_transfer",
        "precision_recall", "cross_precision", "site_transfer", "candidate_expansion", "assignment",
        "site_coordinates", "site_prior", "site_consensus", "point_density", "site_density",
        "site_sharing",
    ],
    "soft": [
        "soft_correspondence", "soft_holdout", "soft_recovery", "soft_intrinsic",
        "soft_subsampling", "faust_registrations", "tosca_wolf",
    ],
}
PROTOCOLS = ["soft_holdout_v1", "soft_recovery_v1", "soft_intrinsic_v2", "soft_subsampling_v3"]
REFERENCES = {
    "core": ["core_scaling", "robustness", "failure_surface"],
    "pointcloud": [
        "pointcloud", "flywire", "hemibrain", "flywire_v2", "hemibrain_v2",
        "synapse_features", "flywire_identity", "partial_identity", "partner_transfer",
        "precision_recall", "cross_precision", "site_transfer", "expansion", "expansion_supplement",
        "assignment", "site_coordinates", "site_prior", "site_consensus", "point_density",
        "site_density", "site_sharing",
    ],
    "soft": ["soft_correspondence", "soft_correspondence_symmetry", *PROTOCOLS],
}


def _read(path: str) -> bytes:
    source = ROOT / path
    if source.resolve() != source:
        raise ValueError(f"unexpected link in kit input {path}")
    return source.read_bytes()


def build(suite: str, output: Path) -> Path:
    """Package only named inputs. This also works in an unpacked source distribution."""
    files = ["LICENSE", "CITATION.cff", "benchmarks/README.md"]
    files.extend(f"reya/{name}.py" for name in MODULES)
    files.extend(f"benchmarks/benchmark_{name}.py" for name in RUNNERS[suite])
    references = [f"docs/_data/{name}.json" for name in REFERENCES[suite]]
    if suite == "pointcloud":
        files.extend(["reya/pointcloud.py", "reya/_point_features.py",
                      "reya/_point_sites.py", "benchmarks/flywire_sites.py",
                      "benchmarks/hemibrain_sites.py", "docs/_static/site-transfer.svg",
                      "benchmarks/flywire_lineage.py", "docs/_static/expansion.svg",
                      "docs/_static/assignment.svg", "docs/_static/site-prior.svg",
                      "docs/_static/site-consensus.svg", "docs/_static/site-density.svg",
                      "benchmarks/synapse_features.py", "benchmarks/flywire_columns.py",
                      "benchmarks/morphology_proxies.py", "benchmarks/site_bootstrap.py",
                      "docs/point-clouds.rst",
                      "docs/_static/precision-recall.svg", "benchmarks/plot_precision_recall.py"])
    if suite == "soft":
        files.extend(["benchmarks/soft_resampling.py", "benchmarks/prepare_becos_smal_cows.py",
                      "docs/soft-benchmarks.rst"])
        files.extend(f"benchmarks/manifests/{name}.json" for name in PROTOCOLS)

    contents = {path: _read(path) for path in files + references}
    contents["benchmarks/__init__.py"] = b""
    contents["README.md"] = contents["benchmarks/README.md"]
    contents["reproduce.py"] = _read("benchmarks/reproduce.py")
    pins = _read("requirements/repro.txt").splitlines()
    contents["requirements.txt"] = b"".join(
        line + b"\n" for line in pins if line.startswith((b"numpy==", b"scipy=="))
    )

    hashes = {path: hashlib.sha256(data).hexdigest() for path, data in contents.items()}
    index = json.loads(_read("docs/_data/manifest.json"))
    registered = {r["path"]: r["sha256"] for r in index["results"]}
    for path in references:
        if registered.get(path) != hashes[path]:
            raise ValueError(f"unregistered or altered benchmark result {path}")
    if suite == "soft":
        for name in PROTOCOLS:
            protocol = f"benchmarks/manifests/{name}.json"
            report = json.loads(contents[f"docs/_data/{name}.json"])
            if hashes[protocol] != report["protocol_sha256"]:
                raise ValueError(f"altered protocol {protocol}")
            for path, expected in json.loads(contents[protocol])["code"].items():
                if hashes.get(path) != expected:
                    raise ValueError(f"frozen benchmark input differs at {path}")

    manifest = {"suite": suite, "sha256": hashes}
    contents["manifest.json"] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    output.mkdir(parents=True, exist_ok=True)
    archive = output / f"reya-{suite}-repro.zip"
    with ZipFile(archive, "w") as kit:
        for path, data in sorted(contents.items()):
            entry = ZipInfo(f"{archive.stem}/{path}")  # Constant 1980 timestamp.
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            kit.writestr(entry, data, compress_type=ZIP_DEFLATED)
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist", help="output directory")
    parser.add_argument("--suite", choices=RUNNERS, help="default: all kits")
    args = parser.parse_args()
    for suite in ([args.suite] if args.suite else RUNNERS):
        archive = build(suite, args.output)
        print(hashlib.sha256(archive.read_bytes()).hexdigest(), archive)


if __name__ == "__main__":
    main()
