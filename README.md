# REYA

**REYA matches unordered 3D point clouds and deformed triangle meshes.**
It returns point indices and sparse weights for transferring measurements
in either direction. The two inputs can have different point counts.

[Getting started](https://github.com/sashakolpakov/reya/blob/main/docs/getting-started.rst) · [Examples](https://github.com/sashakolpakov/reya/tree/main/examples) · [Python API](https://github.com/sashakolpakov/reya/blob/main/docs/api.rst) · [Results](https://github.com/sashakolpakov/reya/blob/main/docs/results-overview.rst) · [Reproduction guide](https://github.com/sashakolpakov/reya/blob/main/benchmarks/README.md)

## Install

Python 3.10 or later is required. Installation pulls in NumPy and SciPy.

```sh
python -m pip install git+https://github.com/sashakolpakov/reya.git
```

## Match point clouds

Pass two arrays with one 3D position per row. No faces or normals are needed.
This example shuffles a cloud, moves it, and transfers a measurement back.

```python
import numpy as np
from reya.pointcloud import register_point_clouds

rng = np.random.default_rng(42)
source = rng.normal(size=(256, 3)) * [1.5, 0.8, 0.4]
order = rng.permutation(len(source))
target = 2 * source[order] + [3, 1, -2]
target_values = source[order, 0]

fit = register_point_clouds(source, target)
matches = fit.correspondence
values_on_source = matches.forward @ target_values
print("Mean absolute error", np.mean(np.abs(values_on_source - source[:, 0])))
```

Use `fit.transform(source)` for aligned positions and `fit.refine()` for
local deformations. For opposite handedness, pass `orientation="reflected"`.

| Available data | How to match | Example |
|---|---|---|
| Positions and extra measurements | Add coordinates with `match_point_features`. | [Noisy volume](https://github.com/sashakolpakov/reya/blob/main/examples/point_clouds.py) |
| Uncertain pose and partial overlap | Fit reciprocal matches with `register_point_coupling`, then call `refine_density`. | [Density](https://github.com/sashakolpakov/reya/blob/main/examples/point_density.py) |
| Directed connections | Search independently in both directions and call `rank_point_pairs` for one-to-one matches. | [Partial networks](https://github.com/sashakolpakov/reya/blob/main/examples/partial_points.py) |
| Locations attached to each point | Add `point_site_features`, then pass the maps from `expand_point_candidates` to `rank_point_sites` as `wide=`. | [Resampled sites](https://github.com/sashakolpakov/reya/blob/main/examples/point_sites.py) |

The [point cloud guide](https://github.com/sashakolpakov/reya/blob/main/docs/point-clouds.rst)
explains how to choose cutoffs and reproduce the FlyWire and hemibrain
comparisons. Those experiments measure agreement with proxy pairs across
two brains. See the [migration notes](https://github.com/sashakolpakov/reya/blob/main/CHANGELOG.md)
for older experimental interfaces.

## Match two surfaces

Each mesh needs an `(n, 3)` array of vertex coordinates and an `(m, 3)` array
of zero-based triangle indices. Both surfaces must be connected, closed,
manifold, and genus zero. Supply one value or vector per vertex for transfer.

```python
from reya.correspondence import register_soft

result = register_soft(src_vertices, src_faces, dst_vertices, dst_faces)
matches = result.correspondence
target_ids = matches.src_to_dst
values_on_source = matches.forward @ target_values
values_on_target = matches.backward @ source_values
```

The forward matrix has one row per source vertex. Its weights sum to one.
Use `landmarks=[(src_id, dst_id)]` to guide orientation on symmetric shapes.
The two maps can disagree locally and do not guarantee a one-to-one match.

REYA compares spherical alignments and tests close orientations on sampled
surface patches. If both spherical initializers fail, `register_soft` can
recover with an intrinsic map. Check `result.initial.method` for the route.
For a spherical chart and barycentric positions on target faces, use
[`reya.register_nonrigid`](https://github.com/sashakolpakov/reya/blob/main/docs/api.rst).

## Run from source

```sh
git clone https://github.com/sashakolpakov/reya.git
cd reya
python -m pip install -e ".[all]"
python examples/point_clouds.py
python examples/point_density.py
python examples/partial_points.py
python examples/point_sites.py
python examples/soft_correspondence.py
python -m pytest -q
python build_docs.py
python benchmarks/make_manifest.py --check
```

Open `docs/_build/html/index.html` for the Sphinx report.

## Reproduce the benchmarks

Build all three kits and run the point cloud checks offline from the clone
with NumPy and SciPy installed.

```sh
python benchmarks/package_repro.py --output dist
python -m zipfile -e dist/reya-pointcloud-repro.zip dist
python dist/reya-pointcloud-repro/reproduce.py --verify-only
python dist/reya-pointcloud-repro/reproduce.py --full
```

Compare `dist/reya-pointcloud-repro/results/full/pointcloud.json` with
`docs/_data/pointcloud.json`. The [benchmark guide](https://github.com/sashakolpakov/reya/blob/main/benchmarks/README.md)
covers the core and soft kits, pinned dependencies and separate external
datasets. Use Linux or macOS for the benchmark tools.

The [build workflow](https://github.com/sashakolpakov/reya/actions/workflows/checks.yml)
packages the wheel, source distribution, all three benchmark kits, and HTML report.

[Manuscript](https://github.com/sashakolpakov/reya/blob/main/paper/reya.pdf) · MIT license · Alexander Kolpakov
