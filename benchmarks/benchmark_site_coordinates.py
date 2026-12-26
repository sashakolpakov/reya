#!/usr/bin/env python3
"""Compare additional site coordinates at the same eight-candidate graph budget.

Use the nine local inputs from benchmark_site_transfer.py. See
docs/point-clouds.rst for release terms, cohorts and proxy limitations.
"""
from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_site_transfer as sites
from benchmarks import flywire_lineage
from benchmarks.benchmark_faust_registrations import _sha256, _write_json
from reya import pointcloud

WEIGHT = 2.0


def predict(x, y, f, g, left, right, source_sites, target_sites, *, cross):
    """Fit the initial maps once. Both new searches use this same alignment."""
    fit = pointcloud.register_point_clouds(
        x, y, k=sites.fw.K, orientation="either" if cross else "reflected",
    ).refine()

    def search(u, v):
        p = pointcloud.match_point_features(
            fit.aligned_source, y, u, v, source_graph=left, target_graph=right, k=sites.fw.K,
        )
        q = pointcloud.match_point_features(
            fit.aligned_target, x, v, u, source_graph=right, target_graph=left, k=sites.fw.K,
        )
        pairs, scores = pointcloud.rank_point_pairs(p, q, left, right)
        return p, q, pairs, scores

    initial = search(f, g)
    # Distances to the projected boundaries are the last 13 columns in
    # each channel. Strip those columns for the Fourier-only comparison.
    a, b = pointcloud.point_site_features(
        *initial[:2], source_sites, target_sites, spacing=sites.SPACING,
        aligned_source=fit.aligned_source, target=y,
    )

    def append(base, extra, width):
        block = extra.reshape(len(base), len(source_sites), 117)[:, :, :width]
        return np.column_stack((base, WEIGHT * block.reshape(len(base), -1)))

    return {
        "graph": initial,
        "fourier": search(append(f, a, 104), append(g, b, 104)),
        "boundary": search(append(f, a, 117), append(g, b, 117)),
    }


def evaluate(reference, predictions):
    """Score only after full-population retrieval and one-to-one assignment."""
    i, j = reference
    truth = dict(zip(i, j, strict=True))
    if not len(i) or len(truth) != len(i):
        raise ValueError("expected a nonempty reference with unique sources")

    def available(p, q, *_):
        return (np.asarray(p[i, j]).ravel() > 0) & (np.asarray(q[j, i]).ravel() > 0)

    old = available(*predictions["graph"])
    result = {"eligible": len(i)}
    for name, (p, q, pairs, scores) in predictions.items():
        forward = p.argmax(axis=1).A1[i] == j
        reverse = q.argmax(axis=1).A1[j] == i
        valid = available(p, q)
        use = np.isin(pairs[:, 0], i)
        hits = np.array([truth[s] == t for s, t in pairs[use]], dtype=bool)
        values = scores[use]
        accepted = values >= sites.pr.CUTOFF
        result[name] = {
            "forward_first": int(forward.sum()), "reverse_first": int(reverse.sum()),
            "mutual_first": int((forward & reverse).sum()),
            "reciprocal": int(valid.sum()), "gained": int((valid & ~old).sum()),
            "lost": int((old & ~valid).sum()),
            "assigned": int(hits.sum()), "proposed": len(hits),
            "added_assigned": int((hits & np.isin(pairs[use, 0], i[~old])).sum()),
            "average_precision": sites.pr.curve(values, hits, len(i))["average_precision"],
            "accepted": int(accepted.sum()), "correct": int(hits[accepted].sum()),
        }
    return result


def _split_sites(channels, n):
    """Separate the two cohorts loaded in a single pass through FlyWire."""
    left, right = [], []
    for owners, xyz in channels:
        side = owners < n
        left.append((owners[side], xyz[side]))
        right.append((owners[~side] - n, xyz[~side]))
    return left, right


def benchmark(data):
    fly, hemi, table, edges, traced = sites.panel.inputs(data, download=False)
    left, right = sites.fw.load(fly, super_class="central")
    src = sites.hb.unambiguous_types(
        sites.fw.load(fly, type_column="hemibrain_type", super_class="central")[1]
    )
    dst = sites.hb.load(hemi)
    if not np.array_equal(src.ids, right.ids):
        raise ValueError("inconsistent right FlyWire population order")
    left_sites, right_sites = _split_sites(
        sites.flywire_sites.load(data / sites.SOURCE_SITES, np.concatenate((left.ids, right.ids))),
        len(left.ids),
    )
    comparisons = {}
    for label, source, target in [("across", src, dst), ("within", left, right)]:
        cross = label == "across"
        a, b, u, v, _ = sites.syn.load_features(
            table, edges, traced, source.ids, target.ids, cross=cross,
        )
        f = sites.panel.descriptors(a, u)[1]
        g = sites.panel.descriptors(b, v)[1]
        del a, b
        channels = ((right_sites, sites.hemibrain_sites.load(data / sites.TARGET_SITES, dst.ids))
                    if cross else (left_sites, right_sites))
        print(f"Matching {label} specimens", file=sys.stderr, flush=True)
        predictions = predict(source.xyz, target.xyz, f, g, u, v, *channels, cross=cross)
        if cross:
            references = sites.references(data, hemi, src, dst)
            lineage = flywire_lineage.lineage_pairs(fly, hemi, src, dst)
            references["lineage"] = lineage
            other = ~np.isin(lineage[0], references["morphology_all"][0])
            if other.any():
                references["lineage_other_sources"] = tuple(ids[other] for ids in lineage)
        else:
            references = {"singleton": sites.fw.singleton_pairs(left, right)}
        comparisons[label] = {
            "source_count": len(source.xyz), "target_count": len(target.xyz),
            "initial_features": f.shape[1],
            "groups": {key: evaluate(ref, predictions) for key, ref in references.items()},
        }
        del channels, predictions, f, g
    return {
        "purpose": "Exploratory site coordinates in central-brain graph retrieval and assignment.",
        "files": {name: {"url": url, "sha256": sha} for name, (url, sha) in sites.FILES.items()},
        "k": sites.fw.K, "spacing_um": sites.SPACING, "feature_multiplier": WEIGHT,
        "cutoff": sites.pr.CUTOFF, "channels": ["outgoing", "incoming"],
        "added_columns": {"graph": 0, "fourier": 208, "boundary": 234},
        "comparisons": comparisons,
        "environment": {**sites.fw.environment(Path(__file__)), "pyarrow": version("pyarrow")},
        "helpers_sha256": {
            Path(mod.__file__).name: _sha256(Path(mod.__file__))
            for mod in (sites, sites.fw, sites.hb, sites.syn, sites.panel, sites.columns,
                        sites.morphology, sites.cross, sites.pr, sites.flywire_sites,
                        sites.hemibrain_sites, flywire_lineage)
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output and args.output.resolve() in {(args.data / key).resolve() for key in sites.FILES}:
        parser.error("--output cannot overwrite inputs")
    print(_write_json(args.output, benchmark(args.data)), end="")


if __name__ == "__main__":
    main()
