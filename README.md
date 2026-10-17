# reya

Fast initialization for non-rigid correspondence between closed genus-zero
surfaces.

`reya` is the spherical, non-rigid analogue of E-Init. A conformal map removes
the deformation, a conformal barycenter removes the three non-compact Möbius
degrees of freedom, and an area-weighted inertia tensor reduces the remaining
rotation to four candidates. The production high-level API gives the selected
branch a descriptor-consistent SO(3) update; when the initial score margin is
at most `1e-3`, it updates and re-scores all four branches with a symmetric
nearest-charge mismatch in sphere-plus-log-density space. A wider audit through
`5e-3` changes branch only for a robust median-angular improvement of at least
25%;
third- and fourth-order moment scores remain recorded diagnostics and the
backward-compatible low-level default.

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

The same repository also contains the standalone certified native
Rivin--Penner backend in `native/`. Its authoritative runner consumes
hash-bound common-refinement evaluations for both triangle-interior charge and
vertex queries; endpoint chords are used only by an explicitly marked
uncertified fast experiment. The mathematical contract and implementation are
documented in [`docs/variational-uniformizer.rst`](docs/variational-uniformizer.rst)
and [`docs/rivin.rst`](docs/rivin.rst).

## The five-line idea

For the normalized surface-area measure pushed to the sphere:

1. compute a certified spherical conformal parameterization (linear FLASH by default);
2. integrate the original-area charge with positive triangle quadrature and
   apply damped hyperbolic translations until its first moment is zero;
3. diagonalize the weighted second moment `E = sum_i w_i x_i x_i.T`;
4. give the selected axis-sign branch one descriptor-consistent SO(3)
   refinement; at margin at most `1e-3`, refine all four proper branches and
   minimize the continuous symmetric charge score; through `5e-3`, first
   require robust angular mismatch at most 75% of the initial branch's value
   and then apply the cycle criterion among eligible alternatives; on an exact
   shared sampling lattice, low coverage activates the symmetric forward/reverse
   retry and moderate coverage can activate the guarded original-surface
   conflict check;
5. return both a density-aware target vertex and a smooth barycentric target-
   surface location for each source vertex.

For a collection of at least three shapes, the optional public
`refine_registration_collection_signs` post-pass first reconciles conservative
forward/reverse evidence, then treats the three retained sign coordinates as
independent Z2 synchronization problems. If the complete pair graph is less
than 95% coherent, only a connected set of bidirectional edges on which all
six surface scores agree by at least 1% is allowed to orient the collection;
that sparse inference graph must itself be at least 99% coherent. Local
surface guards can veto a globally proposed branch. This stage consumes no
correspondence labels, but it requires all four refined rotations to have been
retained by the caller.

Area weights are essential. They encode the conformal density directly and make
the continuum algorithm independent of vertex sampling density. The default
uses three positive samples per triangle; seven samples and vertex lumping are
auditable ablations. The resulting Möbius composition is evaluated at vertices
analytically. It is not re-triangulated after centering.

## Non-collapse policy

The default parameterizer is a dependency-light linear FLASH implementation
with deterministic anchor retries. It uses cotangent weights first and a
positive mean-value initializer only when the cotangent charts fail. Within
each initializer it exhausts the registered fixed-fraction schedule before a
staged `0.7, 0.8` continuation, so the fallback cannot silently replace an
already reproducible accepted map. If every corrected positive mean-value map
fails, the underlying harmonic sphere is retained only when every face is
positive and its signed area is one complete `4π` sphere; the cotangent path
cannot bypass the positive initializer this way. CMCF remains available with
`parameterization_method="cmcf"` for ablation. `reya` rejects the input or
result unless it verifies topology, finite positive input triangle area,
positive spherical area for every pre-centering face, total spherical area
`4π`, stable conformal-barycenter mass, a center strictly inside the Poincaré
ball, and centering convergence. Very small positive face areas are reported
as a conditioning warning; they are not mislabeled as topological collapse.
An opt-in `flash_fallback_anchor_trials` budget can search additional anchors
only after the registered search returns a harmonic map. Its default is the
same eight-anchor budget, because the 32-anchor FAUST diagnostic changed all
eight harmonic charts but reduced the available ten-row BeCoS macro AUC from
89.9925 to 80.4298. A corrected FLASH chart is therefore not assumed to be a
better cross-shape correspondence chart.

The registered-SMAL stress-test runner is an explicit exception, not a change
to the library default: it searches 128 fallback anchors and records that
dataset-specific schedule in its run contract. On the eight supplied cows this
finds corrected charts for `Davis_cow_00000` and `muybridge_087_04`; the other
six retain their certified harmonic fallbacks.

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
boundary completion, and the checked pre-`73d30a2` audit rejected all fourteen
poses under the strict spherical-face certificate, including the two
already-closed families. Those failures must be re-run under the staged FLASH
fallback before they are classified as current; the old receipt does not
contain correspondence scores for rejected maps.

A separate hash-pinned Full REYA smoke gate now spans all four topology strata
in the assembled 551-mesh Surface Correspondence Benchmark. The historical v2
receipt from commit `c9dccd2` completes all five pairs, rejects none, passes all
ten declared checks, and reports `passed: true`; the table immediately below
is that historical receipt. The current-policy table follows it.

| Pair | Result | Median normalized Euclidean | PCK@0.10 | Median edge-geodesic | Elapsed (s) |
|---|---|---:|---:|---:|---:|
| TOSCA `wolf0 -> wolf1` | completed; accuracy gates pass | 0.020065975616737196 | 0.9783609576427256 | 0.023149623743413714 | 19.0505 |
| TOSCA `wolf0 -> wolf2` | completed; accuracy gates pass | 0.039699929012561225 | 0.8929558011049724 | 0.049631082608173754 | 20.7922 |
| SHREC07 `5 -> 6` | completed; software alarm passes | 0.08878519231205804 | 0.6111111111111112 | 0.102686224733952 | 78.9209 |
| SCAPE `mesh000 -> mesh001` | completed; software alarm passes | 0.031159569083622822 | 0.95544 | 0.03480985178744416 | 67.5954 |
| TOSCA `cat0 -> cat1` | completed; software alarm passes | 0.1017832276766232 | 0.4901412490141249 | 0.11289792457858389 | 284.7102 |

Only the wolf checks are registered accuracy gates. The SHREC, SCAPE, and cat
checks are explicitly post-hoc `software_no_regression` envelopes; passing
them is a rollback signal, not scientific validation of those strata.
The deterministic adapters preserve every original vertex index: SHREC uses a
tree-cotree cut-and-cap, SCAPE splits disconnected vertex-link components, and
cat uses bounded centroid boundary caps. The complete run, including input
verification, took 481.1415 seconds.

Nearest-charge sign scoring fixes the SCAPE failure: its E median changes from
0.222369 to 0.031160 and PCK@0.10 from 0.08976 to 0.95544. SHREC and cat retain
real descriptor/non-rigid limitations after bounded three-iteration reviews.
A label-free one-pass residual refinement now improves cat E median from
0.10178 to about 0.0802 and PCK@0.10 from 0.4901 to about 0.6264 without the
earlier SHREC regression. It fits one proper rotation from the 70% of
provisional pairs with the smallest standardized log-density residual. An
initial margin above `5e-3` keeps the already-selected sign. Margins at most
`1e-3` select all-four refinements by continuous original-area charge; the
intermediate audit band uses the conservative robust-angular test before a
pure-spherical cycle criterion. Cat's margin is 0.00519, just outside that
audit band, so
its improvement still comes from refining its original branch. This remains a
global gauge correction, not a local non-rigid refinement.

The current five-pair rerun completes every row and passes every existing gate:

| Pair | Median normalized Euclidean | PCK@0.10 | Median edge-geodesic |
|---|---:|---:|---:|
| TOSCA `wolf0 -> wolf1` | 0.01874049 | 0.98020258 | 0.02199975 |
| TOSCA `wolf0 -> wolf2` | 0.03554762 | 0.89111418 | 0.04240028 |
| SHREC07 `5 -> 6` | 0.08767791 | 0.63888889 | 0.10195765 |
| SCAPE `mesh000 -> mesh001` | 0.03123038 | 0.95552000 | 0.03544938 |
| TOSCA `cat0 -> cat1` | 0.08015699 | 0.62644296 | 0.09188909 |

That current aggregate is checked in as
`docs/_data/full_reya_smoke_v3.json` (SHA-256
`995ede76424b503e02ddbdb72f1038bf9c8f6a280d533e93ae105e947b79aae9`, run
key `0575c2699443b673006468080b21751e9b24d10816108c4433b2a522401e3e26`).
The frozen v2 receipt and its five query-detail sidecars remain checked in for
the earlier per-query audit; v3 is the current default-policy aggregate.
A fresh single-process validation of the same current policy on 2026-08-29
reproduced all five E/PCK rows exactly, passed every gate, and reported peak RSS
372,310,016 bytes (about 355 MiB). Benchmark commands should retain the
documented one-process and one-thread defaults; increasing workers is not an
accuracy setting.

The current edge-geodesic evaluator constructs one weighted edge for each
unique undirected target-mesh edge. The legacy COO construction inserted the
same edge once per incident face and CSR conversion summed those entries. On a
closed target every edge has two incident faces, so its legacy G values were
exactly 2x the corrected values. The boundary-bearing cat target does not admit
that general guarantee, although its reported median also halves in this rerun.
The edge-deduplication correction changes neither Euclidean errors nor PCK, and
the declared wolf gates remain unchanged; SCAPE's v2 E change instead comes
from the selector fix above.

Run key `3c46a2a053ee65bdeaf2cacc3af7ad89c76423185feefc40adfdd6e2c6c24a42`
also binds five canonical, uncompressed, checksummed NPZ sidecars under
`docs/_data/query_details/`. They retain every evaluation query's raw source
and truth IDs, repaired-target vertex predictions and E errors, the sampled G
row positions, raw-target predictions and G errors, plus continuous-transfer
faces, barycentrics, and spatial conditioning diagnostics. The aggregate
receipt records both file and semantic hashes for each sidecar.

A first tail review supports only the three post-hoc software alarms. SHREC has
36 official landmarks, while SCAPE and cat use 512-query graph-geodesic
samples. The checked per-query artifacts make the review reproducible, but
scientific thresholds still require repeated runtimes, expanded/held-out pairs,
and identical-protocol baselines.

The SHREC cut-and-cap is a combinatorial topology adapter, not a certificate of
an embedded compression disc. The cat continuous-transfer result is scoped to
the queries actually evaluated by this receipt; highly compressed unused
spherical faces are reported rather than generalized into a global transfer
claim.

A checked 31-condition failure surface now sweeps resolution, elongation,
neck pinching, sampling concentration, slivers, holes, and topology corruption
for both FLASH and CMCF. Fifteen known-index pose pairs locate downstream
failure thresholds: FLASH PCK@0.05 collapses between twist 0.25 and 0.50,
CMCF between 0.75 and 1.00, and both are below 0.01 under anisotropic stretch
1.25. These negative results are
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
  --topology-only --workers 1 \
  --output /tmp/reya-broad-topology.json \
  --strata-directory /tmp/reya-strata
python benchmarks/audit_surface_collection.py \
  /tmp/reya-benchmarks/extracted/surface-correspondence/CorrsBenchmark/Data \
  --collection SCAPE --repair-topology --workers 2 \
  --checkpoint /tmp/reya-scape.jsonl --output /tmp/reya-scape.json
```

The checked wide audit covers all 551 installed meshes. With explicit bounded
repairs and fail-closed spherical certificates, 426 parameterizations certify:
53/80 TOSCA, 71/71 SCAPE, and 302/400 SHREC. The 125 rejections and both FLASH
and targeted CMCF fallback results remain individual checked records; see
[`docs/surface-audit.rst`](docs/surface-audit.rst). This is parameterization
coverage, not correspondence accuracy. The added SHREC success is mesh 351:
five bounded legal edge flips preserve every vertex ID and the face count,
then pass the full FLASH certificate.

Verify all smoke inputs, then run the checkpointed five-pair gate:

```bash
python benchmarks/benchmark_full_reya.py \
  /tmp/reya-benchmarks/extracted/surface-correspondence/CorrsBenchmark \
  --verify-only --output /tmp/full-reya-smoke-verification.json
python benchmarks/benchmark_full_reya.py \
  /tmp/reya-benchmarks/extracted/surface-correspondence/CorrsBenchmark \
  --checkpoint /tmp/full-reya-five-pair-v2.jsonl \
  --query-details-directory docs/_data/query_details \
  --output /tmp/full-reya-five-pair-v2.json
```

The current checked aggregate exits zero with five completed pairs and zero
rejections. Its manifest is
`benchmarks/manifests/full_reya_smoke_v2.json`; `--query-details-directory`
writes schema-v1 sidecars beneath the run key when a per-query audit is wanted.
The checked v2 sidecars remain the historical detailed audit. Expanded
calibration and held-out pairs still come before scientific accuracy claims or
the declared topology-stratum sweeps.

Audit and run the official BeCoS protocol with:

```bash
python benchmarks/audit_becos_protocol.py /path/to/becos-code \
  --output /tmp/becos-protocol-audit.json
python benchmarks/prepare_becos_f2f.py /path/to/becos-code \
  /path/to/source-data /path/to/generated/becos \
  --fast-simplification-source /path/to/patched/fast-simplification-0.1.7 \
  --skip-missing
python benchmarks/benchmark_becos.py /path/to/generated/becos --split test \
  --geodesic-mode reference-matrix \
  --output /tmp/reya-becos.json
```

The exact-protocol preparation path, its deterministic correction for BeCoS's
pinned native remesher, the pinned robust-heat evaluator, and all receipts are
documented in [`docs/becos.rst`](docs/becos.rst). With the supplied MPI FAUST
and registered-SMAL cow archives, the available official panel expands from 2
to 10 of 142 rows and includes cross-dataset pairs. All ten complete without
rejection at macro AUC 89.9925. The wider sign-recovery rule raises the matched
ten-row diagnostic from 76.5356, but its thresholds were selected after
inspecting test failures, so this is explicitly post-hoc rather than a
leaderboard estimate. Each of the remaining 132 exact rows requires DT4D.

The OpenDataLab DT4D page is a catalog entry rather than a data mirror: its
file tree points to the authors' licensed request form. After the resulting
``animals/`` and ``humanoids/`` payload is extracted, materialize only the 229
DT4D endpoints actually used by the official F2F test split with:

```bash
python benchmarks/prepare_becos_dt4d.py /path/to/becos-code \
  /path/to/DeformingThings4D /path/to/source-data \
  --receipt /tmp/becos-dt4d-extraction.json
```

The supplied ``smalV1.0.tgz`` is the parametric SMAL model, not the registered
shape release consumed by BeCoS. Safely extract and validate all eight BeCoS
test endpoints from the supplied ``cows_results.tgz`` with:

```bash
python benchmarks/prepare_becos_smal_cows.py /path/to/cows_results.tgz \
  /path/to/source-data --receipt /tmp/becos-cows-extraction.json
```

That archive unlocks official pair 18, TOSCA ``cat10`` to SMAL
``cow_alph4``. Its pinned robust-heat result is AUC 89.2349, median normalized
geodesic error 0.09031, and PCK@0.10 0.56092.

The same eight registered cows also define a complete 56-direction
common-template sign stress test:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
python benchmarks/benchmark_registered_smal.py /path/to/registered/cows \
  --checkpoint /tmp/reya-smal.jsonl --output /tmp/reya-smal.json
```

With the runner's explicit 128-anchor fallback schedule, all 56 pairs complete.
The current result has mean/median pair median E 0.08755/0.06281, worst pair
0.19373, and macro PCK@0.10 0.58532. Nineteen pairs remain at or above 0.10
and six at or above 0.15, but none reaches 0.20 or 0.25. The last 0.20 case,
`cow_alph -> cow2`, is resolved by a narrow label-free charge/area guard:
the paired branch must improve continuous charge by at least 10% and local
area consistency by at least 2%, retain at least 85% of cycle coverage, and
stay within 10% mapped-edge distortion. The rule was formed post-hoc on this
SMAL panel. It triggers on exactly that direction, on none of 722 registered-
SCAPE severe-cycle controls, and is not an independent generalization result.

Audit or run all 9,900 directed correspondences among the 100 common-template
FAUST training registrations without extracting the 1.3 GB zip:

```bash
python benchmarks/benchmark_faust_registrations.py \
  /path/to/MPI-FAUST.zip --all-pairs \
  --asset-cache-size 2 \
  --cache-directory /path/to/faust-cache \
  --checkpoint /path/to/faust.jsonl --output /path/to/faust.json
```

The runner verifies the exact archive, rejects raw open scan meshes from this
closed-sphere experiment, caches each uniformization once, and supports
deterministic ``--shard-count``/``--shard-index`` execution. Pair execution
uses a receipt-bearing LRU and retains only two prepared mesh/parameterization
bundles by default; it does not replicate all 100 bundles in every shard.
The common-template-only selector experiment is explicit:
`--rotation-candidate-rescore-policy shared-sampling-cycle`. The general API
keeps continuous-charge selection. `--touching-mesh 025` selects the exact
directed union needed for a bounded parameterization-delta audit.

The current collection-level FAUST result is an exact aggregate projection of
the exhaustive retained-candidate receipts through the public label-free
collection synchronizer; it is not presented as a second materialized
9,900-pair run. A connected sparse surface graph supplies 3,908 directed
anchor observations with 1.0 inference agreement. Across all 9,900 directions,
mean/median pair median E are 0.05372/0.05288, worst pair median is 0.18061,
and macro PCK@0.10 is 0.84806. The tail counts at 0.10/0.15/0.20 are 104/5/0;
no pair reaches 0.25, 0.30, or 0.50. Every accepted proposal has an explicitly
evaluated retained branch, so these aggregate metrics contain no imputed
unknown switches.

An analogous exact guarded projection over all 4,970 directed registered-
SCAPE pairs gives mean/median pair median E 0.04938/0.04759, worst 0.16919,
macro PCK@0.10 0.90251, and tail counts 51/3/0 at 0.10/0.15/0.20. FAUST and
SCAPE both use common template indices only for evaluation, never sign
selection. The pairwise rules and collection thresholds were developed after
examining these registered datasets, so these are controlled post-exposure
sign studies rather than leaderboard or held-out state-of-the-art claims.

Build and test the certified native backend with one build worker until peak
memory has been measured on the current machine:

```bash
cmake -S native -B /tmp/reya-native-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/reya-native-build -j1
ctest --test-dir /tmp/reya-native-build --output-on-failure
```

Its checked cow-family carrier diagnostic accepts 8/8 meshes and completes 7/7
reference-to-pose registrations; worst median normalized Euclidean error is
0.0871 and macro PCK@0.10 is 0.7737. The inputs share connectivity and their
publisher/license provenance remains incomplete, so this is backend evidence,
not an independent-remeshing or state-of-the-art result. See
[`docs/_data/native_rivin_cows.json`](docs/_data/native_rivin_cows.json).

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
