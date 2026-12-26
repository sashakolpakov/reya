# REYA

**REYA matches points between two deformed triangle meshes.** It returns target
vertex indices and sparse weights for transferring scalar fields, colors, or
other vertex data in either direction. The meshes can have different vertex
counts and triangulations.

[Examples](https://github.com/sashakolpakov/reya/tree/main/examples) · [Python API](https://github.com/sashakolpakov/reya/blob/main/docs/api.rst) · [Method](https://github.com/sashakolpakov/reya/blob/main/docs/method.rst) · [Benchmarks](https://github.com/sashakolpakov/reya/tree/main/benchmarks)

## Install

Python 3.10 or later is required. Installation pulls in NumPy and SciPy.

```sh
python -m pip install git+https://github.com/sashakolpakov/reya.git
```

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
python examples/soft_correspondence.py
python -m pytest -q
python build_docs.py
python benchmarks/package_repro.py --output dist
```

The example runs offline. Open `docs/_build/html/index.html` for the Sphinx
report. The [benchmark guide](https://github.com/sashakolpakov/reya/tree/main/benchmarks)
covers the two reproduction archives, external datasets, and the limits
of the reported results. Use Linux or macOS for the benchmark tools.

The [build workflow](https://github.com/sashakolpakov/reya/actions/workflows/checks.yml)
packages the wheel, source distribution, both benchmark kits, and HTML report.

[Manuscript](https://github.com/sashakolpakov/reya/blob/main/paper/reya.pdf) · MIT license · Alexander Kolpakov
