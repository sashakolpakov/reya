# REYA

**REYA matches unordered 3D point clouds and deformed triangle meshes.**
It returns point indices and sparse weights for transferring measurements
in either direction. The two inputs can have different point counts.

[Examples](https://github.com/sashakolpakov/reya/tree/main/examples) · [Python API](https://github.com/sashakolpakov/reya/blob/main/docs/api.rst) · [Method](https://github.com/sashakolpakov/reya/blob/main/docs/method.rst) · [Benchmarks](https://github.com/sashakolpakov/reya/tree/main/benchmarks)

## Install

Python 3.10 or later is required. Installation pulls in NumPy and SciPy.

```sh
python -m pip install git+https://github.com/sashakolpakov/reya.git
```

## Match point clouds

Pass two arrays with one 3D position per row. No faces or normals are needed.

```python
from reya.pointcloud import register_point_clouds

fit = register_point_clouds(source, target)
aligned = fit.transform(source)
matches = fit.correspondence
values_on_source = matches.forward @ target_values
```

Use `fit.refine().correspondence` for local deformations. On dense clouds
this also tests an affine correction for stretch and shear. For opposite
handedness, pass `orientation="reflected"`.

If points carry other measurements, add them as matching coordinates.
Optional directed graphs let a point's neighbors help resolve close calls.

```python
from reya.pointcloud import match_point_features, supported_point_pairs

forward = match_point_features(
    fit.refine().aligned_source, target, source_features, target_features,
    source_graph=source_graph, target_graph=target_graph,  # optional
)
```

For unreliable edge counts, try `graph_mode="partners"`. When some points
have no counterpart, `supported_point_pairs(forward, source_graph, target_graph)`
returns the subset with strong support from both graphs.
For a ranked one-to-one subset, compute the reverse map too and use
`pairs, scores = rank_point_pairs(forward, backward, source_graph, target_graph)`
from `reya.pointcloud`. Higher scores indicate stronger agreement.

If the pose is unknown, match measurements first with `spatial_weight=0`
in both directions. `fit = register_point_coupling(source, target, forward, backward)`
fits a conformal map using the mass supported by both searches.
Call `local = fit.refine_density(source_marks, target_marks)` to let nearby
points with similar measurements guide local shifts.
Use `fit.density(points, bandwidth=0.1)` for a smooth density per unit
volume. The bandwidth is a chord length on the balanced sphere.

If each point has its own set of measured locations, such as a neuron's
synapses, `point_site_features` turns those locations into extra
coordinates for a second search at the same candidate count.
Use `expand_point_candidates` to look beyond the original lists
and `rank_point_sites` to rank the pairs.
Use `mode="occupancy"` for uneven site sampling and `prior_power=0.5`
to soften the initial search weights. For uncertain alignments, compare
positions in both directions and pass the local scales from
`fit.residual_scales(local, scale=2 * spacing)` as `position_scales`.
To combine searches on the same points, average their sparse
`point_site_weights` matrices and pass the result to `rank_site_weights`.
When one search often misses good candidates, use `return_slack=True`
in both calls and pass the results to `rank_site_consensus`. This lets
a match found by only one search earn a high score when its rivals are weak.

See the [point cloud guide](https://github.com/sashakolpakov/reya/blob/main/docs/point-clouds.rst)
for the FlyWire and hemibrain experiments and their limitations.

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
python examples/partial_points.py
python examples/point_sites.py
python examples/soft_correspondence.py
python -m pytest -q
python build_docs.py
python benchmarks/package_repro.py --output dist
```

These examples run offline. Open `docs/_build/html/index.html` for the Sphinx
report. The [benchmark guide](https://github.com/sashakolpakov/reya/tree/main/benchmarks)
covers the three reproduction archives, external datasets, and the limits
of the reported results. Use Linux or macOS for the benchmark tools.

The [build workflow](https://github.com/sashakolpakov/reya/actions/workflows/checks.yml)
packages the wheel, source distribution, all three benchmark kits, and HTML report.

[Manuscript](https://github.com/sashakolpakov/reya/blob/main/paper/reya.pdf) · MIT license · Alexander Kolpakov
