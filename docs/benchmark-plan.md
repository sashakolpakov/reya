# Benchmark and falsification plan

REYA is not “state of the art” until these experiments are reproducible. The
tests are ordered to kill the idea cheaply before expensive comparisons.

## 1. Core exactness and scaling

- Random stable measures on `S²`, independently transformed by arbitrary
  Möbius maps, rotations, and permutations.
- Equal and unequal quadrature refinements of the same measure.
- 10³ through 10⁶ atoms; report centering, inertia/moment scoring, and final
  nearest-neighbour time separately.
- Compare the alignment stage with Baden--Crane--Kazhdan at grid resolutions
  128, 256, and 512. Their paper reports `O(N^4)` rotational correlation; REYA
  must report wall time, peak memory, and accuracy at matched angular error.

Pass condition: machine-precision recovery in the exact generic case and linear
moment-stage scaling. Symmetric cases must be reported as ambiguous.

## 2. Controlled robustness surfaces

Status: a first deterministic failure surface is checked in. It contains 31
parameterization conditions across resolution, elongation, neck radius,
sampling concentration, sliver severity, holes, and topology corruption, plus
15 known-index deformation pairs. FLASH and CMCF are both run with vertex
lumping and continuous triangle-charge centering. It exposes sharp twist,
radial, and anisotropic failure thresholds. Independent remeshing, random
missing-area sweeps, and coordinate/normal noise remain open.

Use known correspondences and independently sweep:

- spherical-map perturbation in chordal and angular units;
- random vertex remeshing (triangle-quality degradation is now covered);
- missing surface area from 0% to 50%, both random and contiguous;
- additive coordinate noise and normal noise;
- conformal and non-conformal deformation;
- eigenvalue-gap and barycenter-stiffness stress tests.

Plot angular rotation error and geodesic correspondence error against the
predicted quantities `epsilon/(kappa*gamma)` and candidate margin `rho`.

Pass condition: empirical errors track the predicted conditioning; failures are
flagged by diagnostics before catastrophic correspondence.

## 3. Hash-pinned Full REYA smoke gate

Status: acquisition, the 551-mesh topology audit, the five-pair manifest, and
the checkpointed Full REYA runner are checked in. The manifest binds the
archive, every mesh and protocol asset, topology/repair facts, ground-truth
policy, and expected populations. The runner rehashes inputs when loading them,
retains rejected rows, and binds checkpoint recovery to the complete run
contract.

The authoritative full-panel receipt from commit `1a7103d` has five completed
pairs, zero rejected pairs, no wolf quality-gate failures, and overall
`passed: true`:

| Pair | Status | Euclidean median | PCK@0.10 | Edge-geodesic median | Elapsed (s) |
|---|---|---:|---:|---:|---:|
| TOSCA `wolf0 -> wolf1` | completed; gates pass | 0.020065975616737196 | 0.9783609576427256 | 0.023149623743413714 | 14.3885 |
| TOSCA `wolf0 -> wolf2` | completed; gates pass | 0.039699929012561225 | 0.8929558011049724 | 0.049631082608173754 | 15.0941 |
| SHREC07 `5 -> 6` | completed; coverage baseline | 0.08878519231205804 | 0.6111111111111112 | 0.102686224733952 | 71.9837 |
| SCAPE `mesh000 -> mesh001` | completed; coverage baseline | 0.22236909452427372 | 0.08976 | 0.3728872792290313 | 53.0810 |
| TOSCA `cat0 -> cat1` | completed; coverage baseline | 0.1017832276766232 | 0.4901412490141249 | 0.11289792457858389 | 132.3517 |

The total elapsed time is 302.3550 seconds including hash verification. Only
the two wolf rows have declared numeric accuracy gates. The SHREC, SCAPE, and
cat rows have empty check lists, so their metrics prove pipeline coverage but
not acceptable matching quality.

These G values use one weighted edge per unique undirected target-mesh edge.
The legacy COO graph inserted the same edge once for each incident face and
CSR conversion summed those entries. On the closed raw wolf, SHREC, and SCAPE
targets, every edge has two incident faces and the legacy G values were exactly
2x the corrected values. Cat has raw boundary edges, so the factor is not a
general cat-path guarantee, although its reported median also halves in this
rerun. E, PCK, and the wolf quality gates are unchanged.

The run key
`29cb813424e05fd73bbab946d4b4d8d04591a55c863cbab21fc8689e3db00731`
binds five canonical uncompressed NPZ sidecars checked in under
`docs/_data/query_details/`. They retain full E rows and repaired-target vertex
predictions, sampled G row positions and raw-target predictions, and the
continuous-transfer topology and spatial-conditioning arrays. The aggregate
records file, semantic, and per-array hashes. Reproduce them by passing
`--query-details-directory docs/_data/query_details` to
`benchmarks/benchmark_full_reya.py`.

All three topology adapters are deterministic and preserve the original vertex
prefix. SHREC07 `5` uses a tree-cotree cut along a selected five-edge generator
and caps the resulting two loops. Each SCAPE endpoint splits the smaller
disconnected component of vertex 419's link, appending one vertex and
reassigning three face corners. Each cat endpoint caps two boundary loops with
centroid fans. FLASH tries cotangent and then positive mean-value weights with
deterministic anchors; within each initializer it uses the registered
fixed-fraction schedule before the staged `0.7, 0.8` continuation.
The handle adapter certifies the repaired combinatorial topology, not an
embedded compression disc. The cat continuous-transfer evidence is limited to
the evaluated query set because unused spherical faces can remain severely
compressed.

A first tail review does not justify scientific gates from the same three
observed rows. SHREC has only 36 official landmarks; SCAPE and cat use
512-query graph-geodesic samples, and the density-aware result worsens their
sampled p90 geodesic tails despite improving Euclidean medians. Next, use the
checked per-query predictions, errors, and spatial diagnostics for tail labels,
repeat the pinned pairs on another runtime, and use expanded
calibration/held-out pairs plus identical-protocol baselines. Only then freeze
accuracy gates and begin Stage 8. Limit each new failure signature to three
inspect/change/verify iterations before classifying it and moving on.

## 4. Established complete-shape benchmarks

Status: the first public slice is complete. On TOSCA wolf0→wolf1 and
wolf0→wolf2, the range-fetched official meshes, identity ground truth, authors'
unmodified Möbius Registration executable, full pipeline wall time, Euclidean
error, and edge-graph geodesic error are all recorded in
`docs/_data/tosca_wolf.json`. REYA wins both pairs only when log conformal
density is used in the final vertex query; the sphere-only ablation is much
weaker.

Seven other original TOSCA families passed through the checked input-scope
audit. Five require a bounded boundary completion, and the pre-`73d30a2` audit
rejected all fourteen poses under the strict spherical-map certificate. They
are therefore not correspondence results. Re-run that scope under the staged
FLASH fallback before treating those failures as current; a globally
bijective high-resolution uniformizer remains the intended production backend.

- FAUST and SCAPE for articulated humans.
- TOSCA for multiple articulated animal classes.
- SHREC'20 for explicitly non-isometric deformation.
- SMAL/DT4D where topology and licensing permit.

Metrics: mean and median geodesic error normalized by geodesic diameter, PCK
curves, bijectivity, orientation preservation, runtime, and memory. Evaluate
REYA both alone and as initialization for a standard refinement method.

## 5. Partiality and topological noise

Use BeCoS full-to-full first, then partial-to-full and partial-to-partial. A
closed-sphere method cannot honestly consume a surface with boundary without a
hole-completion policy, so results must separate:

- oracle watertight completion;
- automatic completion;
- rejection by the topology contract.

Do not average rejected inputs into successful runs.

## 6. Baselines

At minimum:

- Möbius Registration (Baden, Crane, Kazhdan, 2018);
- automatic genus-zero alignment (Koehl and Hass, 2014);
- a strong classical functional-map pipeline with ZoomOut-style refinement;
- a current unsupervised functional-map method;
- DV-Matcher for raw non-rigid point clouds;
- a deformation-based registration baseline appropriate to each dataset.

The comparison must distinguish “fast initialization” from “fully refined dense
matching.” REYA's intended win is the Pareto frontier: CPU-only, no training,
tiny state, theoretical diagnostics, and an initialization fast enough to be
negligible.

## 7. Ablations

- unweighted versus original-area-weighted moments;
- no centering, Euclidean first-moment centering, and conformal centering;
- nearest-neighbour, third moment, `(3,4)` moments, and higher orders;
- explicit log conformal density on/off;
- CMCF versus a globally bijective discrete conformal backend;
- four sign candidates versus all 24 orientation-preserving signed
  permutations under eigenvalue crossings.

## Claims gate

“Beats Möbius Registration on TOSCA wolf” is now supported by two full-shape
pairs at grid resolution 128. A general “beats Möbius Registration” claim still
requires all public classes and matched settings. The five-pair Stage 3 receipt
demonstrates topology-stratum coverage, but its SHREC, SCAPE, and cat rows have
no accuracy gates and the broad stratum sweeps have not run.
“State of the art” requires the current benchmark suite and current baselines.
Until then, README and manuscript language stays at “proposed” and “designed to.”
