#!/usr/bin/env python3
"""Check whether settings for partial observations transfer across specimens.

Use the original FlyWire and hemibrain singleton proxies. See the point
cloud guide for credits and the limitations of connectivity-informed types.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_flywire as fw
from benchmarks import benchmark_hemibrain as hb
from benchmarks import benchmark_partial_identity as partial
from benchmarks import benchmark_synapse_features as panel
from benchmarks import synapse_features as syn
from benchmarks.benchmark_faust_registrations import _sha256, _write_json
from reya.pointcloud import match_point_features, register_point_clouds


def benchmark(data):
    fly, hemi, table, edges, traced = panel.inputs(data, download=False)
    src = hb.unambiguous_types(fw.load(fly, type_column="hemibrain_type", super_class="central")[1])
    dst = hb.load(hemi)
    x = register_point_clouds(src.xyz, dst.xyz, orientation="either", k=fw.K).refine().aligned_source
    a, b, left, right, _ = syn.load_features(table, edges, traced, src.ids, dst.ids, cross=True)
    f, g = panel.descriptors(a, left)[1], panel.descriptors(b, right)[1]
    comparisons = []
    for name, options in (("weighted", {}), ("partners", partial.OPTIONS)):
        mapping = match_point_features(
            x, dst.xyz, f, g, source_graph=left, target_graph=right, k=fw.K, **options,
        )
        scores = panel.score(mapping, src, dst, *fw.singleton_pairs(src, dst))
        comparisons.append({"method": name, "options": options, "scores": scores})
    return {
        "purpose": "Cross-specimen singleton type proxies with fixed identity benchmark settings.",
        "inputs_sha256": {name: sha for name, (_, sha) in panel.FILES.items()},
        "source_count": len(x), "target_count": len(dst.xyz), "k": fw.K, "records": comparisons,
        "environment": fw.environment(Path(__file__)),
        "helpers_sha256": {
            Path(mod.__file__).name: _sha256(Path(mod.__file__)) for mod in (fw, hb, syn, panel, partial)
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output and args.output.resolve() in {(args.data / key).resolve() for key in panel.FILES}:
        parser.error("--output cannot overwrite inputs")
    print(_write_json(args.output, benchmark(args.data)), end="")


if __name__ == "__main__":
    main()
