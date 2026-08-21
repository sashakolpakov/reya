# reya

Fast initialization for non-rigid correspondence between closed genus-zero
surfaces.

`reya` is the spherical, non-rigid analogue of E-Init. A conformal map removes
the deformation, a conformal barycenter removes the three non-compact Möbius
degrees of freedom, and an area-weighted inertia tensor reduces the remaining
rotation to four candidates. Third- and fourth-order moments select a candidate
without rasterization or an FFT over `SO(3)`.

```python
from reya import register_nonrigid

result = register_nonrigid(src_vertices, src_faces, dst_vertices, dst_faces)
target_faces = result.surface_transfer.face_indices
target_barycentric = result.surface_transfer.barycentric
target_points = result.surface_transfer.surface_points
```

The current prototype accepts oriented or unoriented triangle meshes. It
requires each input to be a connected, closed, edge-manifold genus-zero surface.
Raw point clouds will require either a surface-reconstruction adapter or a
separately validated point-cloud uniformization backend.

## The five-line idea

For the normalized surface-area measure pushed to the sphere:

1. compute a bijective spherical conformal parameterization;
2. apply damped hyperbolic translations until its weighted first moment is zero;
3. diagonalize the weighted second moment `E = sum_i w_i x_i x_i.T`;
4. score the four proper axis-sign choices with weighted moments of orders 3 and 4;
5. locate each aligned direction in the target spherical mesh and interpolate
   its target-surface position barycentrically.

Area weights are essential. They encode the conformal density directly and make
the continuum algorithm independent of vertex sampling density. Uniform vertex
weights do not have that property.

## Non-collapse policy

The bundled CMCF parameterizer is an experimental, dependency-light backend. It
does not silently return a questionable map. `reya` rejects the input or result
unless it verifies topology, finite positive input triangle area, radial-flow
convergence, positive spherical area for every face, total spherical area `4π`,
stable conformal-barycenter mass, a center strictly inside the Poincaré ball,
and centering convergence.

For a formal end-to-end bijectivity guarantee, the intended production backend
is a globally bijective discrete conformal mapper implementing the same result
contract. The alignment algorithm is independent of that choice.

## Status

This is a research prototype, not a finished state-of-the-art claim. The
same-machine residual-rotation benchmark currently measures a 52.8x speedup
over the authors' Möbius Registration executable at grid resolution 128 and
244.9x at 256. That result is deliberately narrower than complete dense shape
correspondence.

The manuscript is in [`paper/reya.tex`](paper/reya.tex). The Sphinx report
contains the assumptions, generated figures and tables, raw-data provenance,
failure cases, and exact reproduction commands.

Run the tests with:

```bash
python -m pytest -q
```

Build the full report with:

```bash
python benchmarks/make_docs_assets.py
sphinx-build -W -b html docs docs/_build/html
```

`requirements/repro.txt` pins the exact Python packages used to generate the
checked-in benchmark JSON, tables, figures, and PDF.
