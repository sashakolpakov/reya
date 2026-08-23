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

The current full-panel receipt has two completed pairs, three rejected pairs,
no wolf quality-gate failures, and overall `passed: false`:

| Pair | Status | Euclidean median | PCK@0.10 | Edge-geodesic median | Blocker |
|---|---|---:|---:|---:|---|
| TOSCA `wolf0 -> wolf1` | completed; gates pass | 0.0200826606 | 0.978360958 | 0.0464761 | -- |
| TOSCA `wolf0 -> wolf2` | completed; gates pass | 0.0397420935 | 0.892955801 | 0.0992622 | -- |
| SHREC07 `5 -> 6` | rejected | -- | -- | -- | source `compress_handles` unsupported |
| SCAPE `mesh000 -> mesh001` | rejected | -- | -- | -- | source `normalize_vertex_links` unsupported |
| TOSCA `cat0 -> cat1` | rejected | -- | -- | -- | source FLASH uniformization after successful caps |

The cat repair preserves every original vertex ID on both endpoints. Missing
repair implementations and failed uniformization remain failures, not absent
data or zero-valued metrics. Next, implement `compress_handles`, implement
`normalize_vertex_links`, and diagnose the capped-cat map in bounded passes;
rerun this gate after each landed change and do not start a full sweep until all
five rows complete.

## 4. Established complete-shape benchmarks

Status: the first public slice is complete. On TOSCA wolf0→wolf1 and
wolf0→wolf2, the range-fetched official meshes, identity ground truth, authors'
unmodified Möbius Registration executable, full pipeline wall time, Euclidean
error, and edge-graph geodesic error are all recorded in
`docs/_data/tosca_wolf.json`. REYA wins both pairs only when log conformal
density is used in the final vertex query; the sphere-only ablation is much
weaker.

Seven other original TOSCA families have now passed through the input-scope
audit. Five require a bounded boundary completion, and all fourteen poses are
rejected by the strict spherical-map certificate. They are therefore not
correspondence results. A globally bijective high-resolution uniformizer is a
gate for the remaining classes and baselines below.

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
requires all public classes and matched settings; the checked-in scope audit
and the failed three rows of the Full REYA smoke gate show that the current
topology-repair and parameterization stack does not yet admit them.
“State of the art” requires the current benchmark suite and current baselines.
Until then, README and manuscript language stays at “proposed” and “designed to.”
