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
target_vertex_ids = result.src_to_dst  # sphere position + log-density query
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

1. compute a certified spherical conformal parameterization (linear FLASH by default);
2. integrate the original-area charge with positive triangle quadrature and
   apply damped hyperbolic translations until its first moment is zero;
3. diagonalize the weighted second moment `E = sum_i w_i x_i x_i.T`;
4. score the four proper axis-sign choices with weighted moments of orders 3 and 4;
5. return both a density-aware target vertex and a smooth barycentric target-
   surface location for each source vertex.

Area weights are essential. They encode the conformal density directly and make
the continuum algorithm independent of vertex sampling density. The default
uses three positive samples per triangle; seven samples and vertex lumping are
auditable ablations. The resulting Möbius composition is evaluated at vertices
analytically. It is not re-triangulated after centering.

## Non-collapse policy

The default parameterizer is a dependency-light linear FLASH implementation
with deterministic anchor retries. It uses cotangent weights first and a
positive mean-value initializer only when the cotangent chart fails. CMCF
remains available with `parameterization_method="cmcf"` for ablation. `reya`
rejects the input or
result unless it verifies topology, finite positive input triangle area,
positive spherical area for every pre-centering face, total spherical area `4π`, stable
conformal-barycenter mass, a center strictly inside the Poincaré ball, and
centering convergence. Very small positive face areas are reported as a
conditioning warning; they are not mislabeled as topological collapse.

For a formal end-to-end bijectivity guarantee, the intended production backend
is a globally bijective discrete conformal mapper implementing the same result
contract. The alignment algorithm is independent of that choice.

## Status

This is a research prototype, not a finished state-of-the-art claim. On the two
public TOSCA wolf pairs, the density-aware vertex map reduces median normalized
Euclidean error by 5.3x and 3.3x against the authors' unmodified Möbius
Registration pipeline, while cold-pair wall time is 3.4--4.2x lower in the
checked rerun. The sphere-only ablation is much weaker, which is why both
outputs are recorded.
Separately, the residual-rotation stage is 52.8x faster at grid resolution 128
and 244.9x faster at 256. More shape classes and current baselines are required
before any state-of-the-art claim.

The reproducibility report also includes a seven-family, fourteen-pose
high-resolution TOSCA scope audit. Five families require an explicit bounded
boundary completion; none currently passes the strict spherical-face
certificate, including the two already-closed families. No correspondence
scores are reported for rejected maps. This isolates globally bijective
high-resolution uniformization as the next engineering target.

A separate hash-pinned Full REYA smoke gate now spans all four topology strata
in the assembled 551-mesh Surface Correspondence Benchmark. The current gate
is intentionally red: two of five pairs complete, three reject, and the
aggregate reports `passed: false`.

| Pair | Result | Median normalized Euclidean | PCK@0.10 | Median edge-geodesic |
|---|---|---:|---:|---:|
| TOSCA `wolf0 -> wolf1` | completed; gates pass | 0.0200826606 | 0.978360958 | 0.0464761 |
| TOSCA `wolf0 -> wolf2` | completed; gates pass | 0.0397420935 | 0.892955801 | 0.0992622 |
| SHREC07 `5 -> 6` | rejected: `compress_handles` unsupported | -- | -- | -- |
| SCAPE `mesh000 -> mesh001` | rejected: `normalize_vertex_links` unsupported | -- | -- | -- |
| TOSCA `cat0 -> cat1` | rejected: source FLASH uniformization | -- | -- | -- |

Both cat boundary caps succeed and preserve original vertex IDs before the
source uniformizer rejects. Rejected rows are retained in the denominator and
are never represented as zero error.

A checked 31-condition failure surface now sweeps resolution, elongation,
neck pinching, sampling concentration, slivers, holes, and topology corruption
for both FLASH and CMCF. Fifteen known-index pose pairs locate downstream
failure thresholds: FLASH fails between twist 0.10 and 0.25, CMCF between 0.50
and 0.75, and both fail anisotropic stretch by 1.25. These negative results are
part of the artifact.

The manuscript is in [`paper/reya.tex`](paper/reya.tex). The Sphinx report
contains the assumptions, generated figures and tables, raw-data provenance,
failure cases, and exact reproduction commands.

Run the tests with:

```bash
python -m pytest -q
```

Fetch and run the public TOSCA slice without downloading the full archive:

```bash
python benchmarks/fetch_tosca_wolf.py /tmp/reya-tosca-wolf
python benchmarks/benchmark_tosca_wolf.py /tmp/reya-tosca-wolf
```

Audit the pinned original high-resolution TOSCA meshes with:

```bash
python benchmarks/fetch_tosca_off.py /tmp/reya-tosca-off
python benchmarks/audit_tosca_off.py /tmp/reya-tosca-off
```

Acquire and audit the assembled Surface Correspondence Benchmark with:

```bash
python benchmarks/fetch_benchmarks.py /tmp/reya-benchmarks \
  surface-correspondence
python benchmarks/audit_surface_collection.py \
  /tmp/reya-benchmarks/extracted/surface-correspondence/CorrsBenchmark/Data \
  --topology-only --workers 8 \
  --output /tmp/reya-broad-topology.json \
  --strata-directory /tmp/reya-strata
```

Verify all smoke inputs, then run the checkpointed five-pair gate:

```bash
python benchmarks/benchmark_full_reya.py \
  /tmp/reya-benchmarks/extracted/surface-correspondence/CorrsBenchmark \
  --verify-only --output /tmp/full-reya-smoke-verification.json
python benchmarks/benchmark_full_reya.py \
  /tmp/reya-benchmarks/extracted/surface-correspondence/CorrsBenchmark \
  --checkpoint /tmp/full-reya-smoke-v1.jsonl \
  --output /tmp/full-reya-smoke-v1.json
```

The second command currently exits nonzero after writing its valid aggregate,
because the three rejections make this a failed Stage 3 gate. Its manifest is
`benchmarks/manifests/full_reya_smoke_v1.json`.

Reproduce the controlled failure surface with:

```bash
python benchmarks/benchmark_failure_surface.py --profile full \
  --methods flash cmcf --centering-measures vertex-lumped triangle-3 \
  --output docs/_data/failure_surface.json
```

Build the full report with:

```bash
python benchmarks/make_docs_assets.py
sphinx-build -W -b html docs docs/_build/html
```

`requirements/repro.txt` pins the exact Python packages used to generate the
checked-in benchmark JSON, tables, figures, and PDF.
