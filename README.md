# reya

Fast initialization for non-rigid correspondence between closed genus-zero
surfaces.

`reya` is the spherical, non-rigid analogue of E-Init. A conformal map removes
the deformation, a conformal barycenter removes the three non-compact Möbius
degrees of freedom, and an area-weighted inertia tensor reduces the remaining
rotation to four candidates. The native pipeline selects among those four with
a deterministic symmetric discrepancy between the continuous triangle
charges, without rasterization or a grid search over `SO(3)`.

The intended release path is the standalone native Rivin--Penner uniformizer followed by
`benchmarks/benchmark_native_rivin_registration.py`. It accepts triangulated
surfaces, records topology repairs instead of silently gating them, and emits a
machine-readable certificate for every uniformization and registration pair.
Raw point clouds still require a separately validated surface reconstruction or
point-cloud uniformization backend. The proposed front end adopts ANUGA-style
constrained adaptive sizing--local target triangle areas, preserved breaklines,
and explicit holes--on intrinsic surface charts; see
[`docs/cloud-scaffolds.rst`](docs/cloud-scaffolds.rst). ANUGA itself is planar
and is not used as a three-dimensional surface reconstructor.

## The five-line idea

For the normalized surface-area measure pushed to the sphere:

1. optimize a spherical discrete conformal metric with the native
   Rivin--Penner volume functional and deterministic Ptolemy flips;
2. integrate the original-area charge with positive triangle quadrature and
   apply damped hyperbolic translations until its first moment is zero;
3. diagonalize the weighted second moment `E = sum_i w_i x_i x_i.T`;
4. score the four proper axis-sign choices by symmetric mass coverage at 16,384
   deterministic equal-mass triangle-charge samples, with an independent 8,192
   sample stability check;
5. return a target vertex from spherical position and standardized logarithmic
   conformal density, while retaining the exact flip-factor receipt needed by a
   future dense common-refinement evaluator.

Area weights are essential. They encode the conformal density directly and make
the continuum algorithm independent of vertex sampling density. The default
uses three positive samples per triangle; seven samples and vertex lumping are
auditable ablations. The resulting Möbius composition is evaluated at vertices
analytically. It is not re-triangulated after centering.

## Non-collapse policy

The native optimizer changes intrinsic triangulations whenever the Delaunay
condition fails. Each accepted diagonal change is assigned by Ptolemy's
relation and stored as a positive projective factor. The certificate checks
optimization convergence, every stored transition, a convex inscribed
spherical reconstruction, continuous-charge centering, and finite exported
coordinates. Straight chords between final endpoint coordinates are only a
diagnostic: after an intrinsic flip they are not the factorized conformal map.

Reconstruction uses the optimized intrinsic lengths themselves: puncture at the
distinguished vertex, develop the finite flat subcomplex triangle by triangle,
verify closure and edge lengths, and apply inverse stereographic projection.
No spectral coordinate recovery or harmonic embedding is an admissible
substitute. The common-refinement evaluator remains a separately certified
stage for transferring this intrinsic map to the input triangulation.

## Status

This is a research prototype, not a finished state-of-the-art claim. On the two
public Tools for Non-rigid Shape Comparison and Analysis (TOSCA) wolf pairs,
the density-aware vertex map reduces median normalized
Euclidean error by 5.3x and 3.3x against the authors' unmodified Möbius
Registration pipeline, while cold-pair wall time is 3.4--4.2x lower in the
checked rerun. The sphere-only ablation is much weaker, which is why both
outputs are recorded.
Separately, the residual-rotation stage is 52.8x faster at grid resolution 128
and 244.9x faster at 256. More shape classes and current baselines are required
before any state-of-the-art claim.

The previous 551-mesh uniformization and 141-pair registration summaries have
been withdrawn. Their checked receipts used a reconstruction implementation
that is no longer part of the method, so retaining their pass counts would be
false evidence for the direct Rivin developer. A new broad audit will be
published only after the native regression suite accepts exact intrinsic
development without an alternate embedding. At present the regular
tetrahedron regression passes and the deliberately irregular tetrahedron
exposes an unresolved adjusted-cell/development defect; the native pipeline is
therefore not yet a release-quality uniformizer.

A checked 31-condition failure surface now sweeps resolution, elongation,
neck pinching, sampling concentration, slivers, holes, and topology corruption
for both Fast Landmark Aligned Spherical Harmonic Parameterization (FLASH) and
conformalized mean curvature flow (CMCF). Fifteen known-index pose pairs locate
downstream failure thresholds: FLASH fails between twist 0.10 and 0.25, CMCF between 0.50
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

Build and test the native optimizer with:

```bash
cmake -S native -B /tmp/reya-rivin-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/reya-rivin-build -j4
ctest --test-dir /tmp/reya-rivin-build --output-on-failure
```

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
