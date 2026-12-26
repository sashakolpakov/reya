# REYA development and benchmark plan

This file is the restart contract for REYA development. Read it before changing
the uniformizer, registration policy, topology repair, benchmark protocol, or
branch structure.

The immediate objective is simple:

> One canonical REYA tree must carry the production correspondence pipeline,
> the certified native Rivin--Penner backend, and every reproducible benchmark
> without silently degrading correspondence quality.

The repository is `/Users/sasha/reya`, separate from `einit`. Do not implement
REYA work in `/Users/sasha/einit`.

## Repository ownership

`main` is the single canonical development and release branch. The former
`experiment/rivin-certified-v8` and
`experiment/rivin-fast-correspondence` histories were reconciled with the
latest Full REYA/FAUST/BeCoS history in October 2026. They are rollback refs,
not instructions to create persistent sibling worktrees.

Rules:

1. Production behavior, native certification, benchmarks, documentation, and
   their regression tests land together on `main`.
2. Certification receipts never substitute for correspondence accuracy, and
   correspondence scores never substitute for a native certificate.
3. Fast native output remains explicitly uncertified. It cannot become the
   default merely because it is fast.
4. Use separate build directories and content-addressed caches for distinct
   executables or option sets. A cache key must bind the executable hash,
   input hash, solver options, runner hash, and metric policy.
5. Downloaded datasets, generated maps, and caches live under the ignored
   repository-local `data/` tree; only compact reproducibility receipts belong
   in Git.
6. Temporary topic branches are acceptable, but do not create another
   long-lived checkout as a substitute for merging finished work into `main`.

Useful branch checks:

```sh
cd /Users/sasha/reya
git branch --show-current
git branch --verbose --no-abbrev
git worktree list
git status --short
```

Stale temporary worktree records may be pruned after confirming that their
branches and commits are reachable. The maintained checkout is
`/Users/sasha/reya`.

## Definitions

### Full REYA

Full REYA means the production end-to-end correspondence pipeline on `main`:

1. topology validation and the declared repair policy;
2. spherical uniformization;
3. continuous area-charge centering;
4. global alignment candidate selection;
5. density-aware correspondence query;
6. ground-truth evaluation.

The checked-in direct comparison against Crane is
`docs/_data/tosca_wolf.json`. Its important medians are:

| Pair | Full REYA Euclidean | Full REYA edge-geodesic | Euclidean PCK@0.10 | Crane Euclidean | Crane edge-geodesic |
|---|---:|---:|---:|---:|---:|
| `wolf0 -> wolf1` | 0.01906 | 0.02287 | 0.97330 | 0.10087 | 0.12390 |
| `wolf0 -> wolf2` | 0.03097 | 0.03883 | 0.91897 | 0.10207 | 0.12570 |

These are the first no-regression targets. They use the same original TOSCA
meshes, identity ground truth, normalization, evaluator, and machine as Crane.
The G medians apply the receipt's exact `0.5` closed-target correction; its
stored thresholded graph-PCK values are withdrawn.

### Certified native backend

The in-tree native Rivin--Penner backend studies exact carriers, common
refinement, and proof receipts. Its default CTest is self-contained. The Python
native-registration runner now consumes hash-bound vertex and triangle-interior
evaluations from the certified common-refinement carrier together with corrected
native conformal scales. Straight endpoint chords are retained only by the
explicit uncertified fast experiment.

Native acceptance and correspondence quality remain separate gates. A complete
certificate is required before a native map contributes an accuracy score, and
all rejected inputs remain in the benchmark denominator.

### Explicit fast experiment

The explicit fast mode runs optimizer plus one direct C++ development and skips fixed
polish, wide arithmetic, projective conditioning, common refinement, continuous
density certification, and the v8 sidecar. It must report
`experimental_fast_uncertified=true`, exactly one development call, and false
certificate/injectivity/carrier/density flags.

Fast proof metrics can look terrible while correspondence remains useful, but
the cancellation hypothesis is not universal:

| Pair | Fast `1e-6` Euclidean median | Edge-geodesic median | PCK@0.10 |
|---|---:|---:|---:|
| `wolf0 -> wolf1` | 0.04012 | 0.09894 | 0.89042 |
| `wolf0 -> wolf2` | 0.24560 | 0.69487 | 0.02141 |
| `centaur0 -> centaur1` | 0.08457 | 0.19212 | 0.57547 |

Therefore fast REYA remains an experiment until the complete benchmark matrix
shows acceptable quality.

## Dataset inventory and topology strata

The assembled Surface Correspondence Benchmark contains 551 meshes:

| Stratum | Meshes | Collection |
|---|---:|---|
| clean, closed genus zero | 357 | 341 SHREC07 + 16 TOSCA |
| positive genus requiring compression discs | 59 | SHREC07 |
| disconnected/nonmanifold vertex-link surgery | 71 | SCAPE |
| boundary surgery | 64 | TOSCA |

The expected extracted data root is:

```text
/tmp/reya-benchmarks/extracted/surface-correspondence/CorrsBenchmark/Data
```

Because `/tmp` is not durable, reacquire the data using `docs/reproduce.rst` if
that path is missing. Do not silently substitute another dataset revision.

The acquisition catalog, safe fetcher, broad topology audit, manifest helper,
mirror helper, and their tests are now committed benchmark infrastructure:

```text
benchmarks/audit_surface_collection.py
benchmarks/data_catalog.json
benchmarks/fetch_benchmarks.py
benchmarks/make_manifest.py
benchmarks/prepare_hf_mirror.py
tests/test_benchmark_acquisition.py
tests/test_surface_collection_audit.py
```

Regenerate rather than trust a stale `/tmp` receipt:

```sh
python3 benchmarks/audit_surface_collection.py \
  /tmp/reya-benchmarks/extracted/surface-correspondence/CorrsBenchmark/Data \
  --topology-only --workers 8 \
  --output /tmp/reya-broad-topology.json \
  --strata-directory /tmp/reya-strata
```

Expected counts are exactly 357, 59, 71, and 64 as listed above. Any mismatch is
a dataset/protocol failure and stops testing.

## Dedicated correspondence smoke panel

The former prose-only “38-mesh smoke set” has been replaced by the versioned
`benchmarks/manifests/full_reya_smoke_v2.json` protocol and
`benchmarks/benchmark_full_reya.py`. The manifest pins the dataset archive,
nine meshes, three protocol assets, topology facts, repair policy, ground-truth
policy, and expected populations. The runner verifies every hash again when it
loads an asset, binds checkpoints to its complete run contract, and writes
rejections into the aggregate rather than dropping them.

The minimum correspondence panel is:

| Stratum | Pair | Ground truth | Reason |
|---|---|---|---|
| clean genus zero | TOSCA `wolf0 -> wolf1` | dense identity, 4,344 vertices | direct Crane baseline |
| clean genus zero hard alignment | TOSCA `wolf0 -> wolf2` | dense identity, 4,344 vertices | catches the known fast/native-shadow failure |
| positive genus | SHREC07 `5 -> 6` | official query, 36 manual landmarks | lowest-ID genus-one source with an official outgoing query |
| vertex-link defect | SCAPE `mesh000 -> mesh001` | dense compatible numbering | deterministic first SCAPE pair; both have one bad vertex link |
| boundary repair | TOSCA `cat0 -> cat1` | dense compatible numbering | exercises a repair class distinct from SCAPE surgery |

SHREC smoke validates that `5 -> 6` appears exactly once in the pinned official
query and uses its 36 landmark rows; never invent dense identity ground truth
for SHREC.

The authoritative Stage 3 v2 receipt was produced from commit `c9dccd2`. All
five pairs complete, none reject, all ten checks pass, and `summary.passed` is
`true`. The two wolf rows retain their registered accuracy gates. The SHREC,
SCAPE, and cat bounds are explicitly `software_no_regression` alarms frozen
after observing these same pairs; they catch rollback but are not scientific
accuracy thresholds or evidence of generalization. The v1 manifest and receipt
remain historical evidence and must not be rewritten.

| Pair | Status | Euclidean median | PCK@0.10 | Edge-geodesic median | Pair elapsed (s) |
|---|---|---:|---:|---:|---:|
| `wolf0 -> wolf1` | completed; accuracy gates pass | 0.020065975616737196 | 0.9783609576427256 | 0.023149623743413714 | 19.0505 |
| `wolf0 -> wolf2` | completed; accuracy gates pass | 0.039699929012561225 | 0.8929558011049724 | 0.049631082608173754 | 20.7922 |
| SHREC07 `5 -> 6` | completed; software alarm passes | 0.08878519231205804 | 0.6111111111111112 | 0.102686224733952 | 78.9209 |
| SCAPE `mesh000 -> mesh001` | completed; software alarm passes | 0.031159569083622822 | 0.95544 | 0.03480985178744416 | 67.5954 |
| TOSCA `cat0 -> cat1` | completed; software alarm passes | 0.1017832276766232 | 0.4901412490141249 | 0.11289792457858389 | 284.7102 |

The run took 481.1415 seconds including 9.9316 seconds of hash verification.
The production high-level selector now scores the four inertia-frame sign
choices by symmetric bidirectional nearest-charge mismatch in standardized
`(sphere, log density)` space. This changes SCAPE from candidate 3 under the
moment proxy to candidate 0: E median falls from 0.222369 to 0.031160 and
PCK@0.10 rises from 0.08976 to 0.95544. The receipt retains both the nearest
and moment score vectors so the decision remains auditable. The deterministic
repair policy preserves the complete original vertex prefix: SHREC07 `5` uses
a tree-cotree generator cut followed by two caps; each SCAPE endpoint splits
the smaller disconnected component of vertex 419's link; and each cat endpoint
caps its two boundary loops with centroid fans. FLASH now tries cotangent
weights before positive mean-value weights, uses deterministic anchors and the
registered fixed-fraction schedule, and consults the staged `0.7, 0.8`
continuation only if the registered schedule produces no certified map.
The SHREC adapter certifies combinatorial sphere topology, not an embedded
geometric compression disc: its duplicated seam and coincident cap geometry
remain an explicit limitation. Likewise, the cat continuous-transfer receipt
certifies the evaluated queries, not arbitrary queries over every compressed
spherical face.

The G evaluator now deduplicates target edges before constructing the sparse
graph. The legacy COO graph inserted an edge once for each incident face and
CSR conversion summed the duplicates. For the closed raw wolf, SHREC, and
SCAPE targets, every edge has two incident faces and the legacy G values were
exactly 2x the corrected unique-edge values. Cat has raw boundary edges, so the
factor is not guaranteed for arbitrary cat paths, although its reported median
also halves in this rerun. The edge-deduplication correction itself changes no
E array, PCK value, or wolf gate definition; SCAPE's v2 E change comes from the
selector fix above.

Run key `3c46a2a053ee65bdeaf2cacc3af7ad89c76423185feefc40adfdd6e2c6c24a42`
has one checked schema-v1 NPZ sidecar per pair under
`docs/_data/query_details/`. Each canonical uncompressed artifact is bound by
file, semantic, and per-array hashes and retains full E queries, sampled G rows
and raw-target predictions, repaired-target vertex predictions, and
continuous-transfer face, barycentric, fallback, incidence, and conditioning
diagnostics.

## Testing stages

Do not skip stages. Stop at the first failed stage, preserve its receipt, and
fix or classify it before broadening the run.

### Stage 0: repository and environment

```sh
git status --short
git branch --show-current
git rev-parse HEAD
python3 --version
cmake --version
```

Create an isolated Python environment when needed:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
```

Record OS, architecture, compiler, Python, NumPy, SciPy, executable SHA256, and
dataset SHA256 in every aggregate result.

### Stage 1: unified Python and native tests

```sh
cd /Users/sasha/reya
.venv/bin/python -m pytest -q
cmake -S native -B /tmp/reya-native-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/reya-native-build -j1
ctest --test-dir /tmp/reya-native-build --output-on-failure
```

The default native tests exercise the certified path. The explicit fast test
remains an uncertified experiment in the same source tree. Keep the build
single-job until peak memory on the current machine has been measured.

### Stage 2: topology-policy smoke

For every smoke endpoint, verify before uniformization:

- exact input SHA256;
- connected components and orientability;
- boundary edges/components;
- nonmanifold edges and vertex links;
- inferred genus when defined;
- declared repair operations;
- preservation of original vertex indices after repair.

The raw-input and repaired-input receipts are separate. Never report a repaired
mesh as though its original topology was genus zero.

### Stage 3: Full REYA correspondence smoke on `main`

This is the primary gate. Run the committed five-pair manifest with no
experimental fast or certification flags.

```sh
python3 benchmarks/benchmark_full_reya.py \
  /tmp/reya-benchmarks/extracted/surface-correspondence/CorrsBenchmark \
  --checkpoint /tmp/full-reya-five-pair-v2.jsonl \
  --query-details-directory docs/_data/query_details \
  --output /tmp/full-reya-five-pair-v2.json
```

At commit `c9dccd2` this command exits zero after writing a complete receipt:
five pairs complete, zero reject, both wolf accuracy gates pass, and all three
versioned software no-regression envelopes pass. A later rejection must still
remain in the aggregate and make the gate fail; it is not permission to omit
the row.

For every pair record:

- pipeline completion/rejection and exact stage;
- source and target uniformization times;
- registration time and peak memory;
- mean, median, p75, p90, p95, and p99 normalized Euclidean error;
- mean/median edge-geodesic error;
- PCK@0.05 and PCK@0.10;
- exact-vertex fraction where meaningful;
- selected alignment candidate, candidate margin, and all candidate scores;
- topology repair counts;
- orientation, injectivity, and coverage diagnostics;
- checksummed query-detail sidecars with exact E rows, sampled G rows, target
  index spaces, and continuous-transfer spatial diagnostics.

Initial no-regression gates for the two direct wolf pairs:

- `wolf0 -> wolf1`: Euclidean median <= 0.025 and PCK@0.10 >= 0.95;
- `wolf0 -> wolf2`: Euclidean median <= 0.040 and PCK@0.10 >= 0.88.

These allow normal implementation noise while catching the observed 0.246
failure. Do not weaken these gates to accommodate an experimental map.

The v2 manifest also freezes post-hoc software rollback alarms: SHREC E median
<= 0.10 and PCK@0.10 >= 0.60; SCAPE <= 0.05 and >= 0.90; cat <= 0.12 and >=
0.45. Their receipt scope is `software_no_regression`, distinct from the wolf
`registered_accuracy` scope. Do not cite these three single-pair envelopes as
scientific quality validation. Expanded and held-out pairs plus comparable
baselines are required for that claim.

### Stage 4: direct Crane comparison

Use the authors' unmodified `SphereMap` and `Register` binaries and the same
mesh files, ground truth, normalization, and evaluator.

Crane is directly comparable on raw closed genus-zero inputs. For positive
genus, boundary, or vertex-link defects, report raw rejection as such. A run in
which REYA first repairs the mesh for Crane is an **assisted Crane** baseline and
must be labeled separately; it is not the raw method.

Required direct rows initially are `wolf0 -> wolf1` and `wolf0 -> wolf2` at the
checked grid resolution 128. Preserve stdout, executable hashes, and separate
parameterization/registration timing.

### Stage 5: certified native smoke

The native runner must request the factorized map, validate the hash-bound
common-refinement samples, and evaluate the same triangle-interior charge and
vertex queries through that carrier. Its regression fails closed if a claimed
authoritative run falls back to endpoint chords or emits
`dense_surface_map_certified: false`.

Run the certified backend on the five smoke pairs and the prepared FAUST
registrations with one uniformization worker, a persistent content-addressed
cache, pair checkpoints, and hard timeouts. Compare final correspondences to
Full REYA; proof receipts are necessary but secondary to the same quality
metrics.

### Stage 6: fast smoke and tolerance matrix

Run `1e-6`, `1e-5`, and `1e-4` only on the smoke panel. Select a tolerance from
correspondence quality and runtime, not seam residual alone.

Every row must confirm explicit uncertified mode, one development call, finite
unit vertices, and false certificate flags. Preserve reversed/collapsed counts
as diagnostics but do not mistake them for final correspondence quality.

Fast cannot advance if either wolf pair violates the Full REYA-relative quality
budget. The current `wolf0 -> wolf2` result fails by a wide margin.

### Stage 7: modern baselines

Published numbers are context, not a head-to-head comparison. The closest
modern TOSCA result uses remeshed TOSCA_r, different pairs, and mean Princeton
geodesic error. Do not compare it as though it used the original wolf protocol.

The fair order is:

1. exact-input DiffuMatch outputs scored by the REYA evaluator;
2. ZoomOut and BCICP with a declared identical initializer;
3. BeCoS full-to-full for the broad mixed-topology benchmark;
4. appropriate nonmanifold/partial baselines for defect strata.

Until those runs exist, the only direct local baseline is Crane. Do not claim
state of the art.

### Stage 8: stratum sweeps

After all smoke rows complete, the wolf gates pass, and the three coverage rows
have reviewed accuracy gates, run Full REYA by topology stratum in this order:

1. clean closed genus zero;
2. positive genus with compression discs;
3. boundary surgery;
4. vertex-link/nonmanifold surgery.

Use deterministic waves, checkpoints, and a hard per-mesh timeout. Stop at a
timeout, process failure, schema failure, nonfinite output, or the second
repetition of the same `(collection, family, status, failure_stage)` signature.
At most one wave may be beyond the stop decision.

Do not average rejected or timed-out inputs into successful accuracy rows.
Report success fraction over the entire declared population.

### Stage 9: full benchmark

The complete target is:

- 551 topology/uniformization inputs;
- 71 dense TOSCA reference-to-pose pairs;
- 70 dense SCAPE reference-to-pose pairs;
- 218 official sparse SHREC directed queries;
- 359 correspondence pairs total.

Only ten official SHREC queries touch a positive-genus endpoint. Uniformizer
coverage therefore includes all 59 positive-genus meshes, while correspondence
accuracy is limited to available official ground truth. State that limitation
explicitly.

Final acceptance requires:

- every intended input represented exactly once;
- no missing schema fields or nonfinite values;
- source hashes matching the manifest;
- deterministic checkpoint recovery;
- all failures and timeouts included in the denominator;
- per-stratum and per-family quality tables;
- Full REYA wolf no-regression gates still passing;
- exact commands, branch SHA, executable SHA, dataset SHA, runtime, and memory;
- before/after hash equality for every frozen executable.

Native certification and fast-path changes may land on `main` only when the
unified Python and native suites pass and the registered correspondence gates
remain unchanged.

## Artifact and cache policy

Never reuse anonymous files such as `result.json`. Use names containing branch,
Git SHA, method, dataset slice, and policy, for example:

```text
results/full-reya-58d2746-smoke.json
results/cert-v8-c002aa3-smoke.json
results/fast-386c56d-tol1e-6-smoke.json
```

Each aggregate JSON must carry its run contract and each checkpoint line must
carry the run key. A changed executable, runner, option, schema, or dataset hash
invalidates cache recovery.

Do not commit large generated maps, downloaded datasets, or caches. Commit
small manifests, schemas, summaries, and scripts needed to reproduce them.

## Optional soft correspondence diagnostic

Run `python3 benchmarks/benchmark_soft_correspondence.py` on the prepared
registered OFF files under `data/benchmarks/prepared/{faust_registered_off,cows_off}`.
Use `--pair faust000:faust001` for a single pair. This compares default
pairwise registration with the optional bidirectional refinement. The
shared indexed topology check validates the evaluation labels. The refinement
does not use that check. Keep hard vertex errors separate from soft position
errors because averaging can move a prediction off the surface.

The near-symmetric resampling regression is now exercised by
`test_asymmetry_resolves_independent_resampling` in
`tests/test_soft_correspondence.py`. The original level 3 to 4 case
produced a half-turn and a mean position error of 1.877 after undoing the
2.5 scale. The area-integrated cubic moments bring this down to 0.080.
Run `python3 -m pytest -q tests/test_soft_correspondence.py` for both
resolution directions, exact symmetry with a supplied landmark, and
invariance of the moment calculation under planar triangle subdivision.

The two nine-pair reports compare the original and symmetry-aware soft
refinements. Both use zero landmarks. Keep them separate from the frozen
production gates. A near-symmetric shape can lose its distinguishing
features under deformation. Neither a small score nor a wide margin
certifies that the chosen orientation is semantically correct.

### Frozen independent sampling comparisons

Run from the repository root with the prepared meshes. The recovery runner
reads the checked first report and verifies the replay mesh and truth hashes.
Write reruns to `data/` so timing changes cannot overwrite checked evidence.

```sh
python3 benchmarks/benchmark_soft_holdout.py --output data/soft-holdout-v1-rerun.json
python3 benchmarks/benchmark_soft_recovery.py --output data/soft-recovery-v1-rerun.json
python3 benchmarks/benchmark_soft_intrinsic.py --output data/soft-intrinsic-v2-rerun.json
python3 benchmarks/benchmark_soft_subsampling.py --output data/soft-subsampling-v3-rerun.json
```

The manifests in `benchmarks/manifests/soft_{holdout,recovery}_v1.json`
bind the code, seeds, pairs, resolutions and raw inputs. The first comparison
tests twists and bends on new analytic surfaces with independent sampling.
Each source point has a known deformed position. The same coarse candidates
and update schedule are used with and without the moment penalty. When
the selected candidate is identical the final refinement is reused.

For registered meshes the two inputs undergo independent local edge
collapses, vertex and face permutations, and movement inside original
incident triangles. Applying the source barycentric weights to the raw
target gives point truth even when all three supporting vertices have
been removed from the target sampling. Only evaluation receives those
weights. The local checks do not rule out global self-intersections.
The nearest sampled target vertex provides a lower bound for vertex error
only. Position averages can be off-surface.

Preserve the original FLASH rejections. The recovery replay uses exposed
failures and is diagnostic. The six additional resamplings were selected
before running recovery on them. Neither registered group establishes
performance on a previously unseen real collection.

The initial recovery replay completed 12/12, including nine intrinsic
recoveries, with no pair median at or above 0.20. All six additional
resamplings used intrinsic recovery. Five had median vertex error below
0.03 and FAUST `051 -> 057` had median 0.24959 and PCK@0.10 of 0.0635.
The failing input is seed 94521 at 2300 to 1800 vertices, with mesh and
truth digest in `docs/_data/soft_recovery_v1.json`. Reproduce it with the
second runner above. The eight initial sign choices did not yield a reliable
map. Exploratory wider sign and axis permutation searches still gave poor
coarse matches, so the v1 solver retains the original eight candidates.
That pair is now exposed and must stay in the historical six-pair denominator.

### Geodesic refinement

The v2 experiment is a separate final step. On the exposed failure, the
correct four extremities were present despite the wrong spectral signs.
Distance-only initialization still yielded a reflection. The oriented
functional map uses the sign of the surface derivative to distinguish
reflections and compares full-resolution fits. See `reya/geodesic.py`
and the method notes. Keep the v1 runner and its hashed inputs intact.

`benchmarks/manifests/soft_intrinsic_v2.json` freezes the code and input
selection. The third command above verifies all 18 historical resampling
hashes and v1 measurements, then uses 24 disjoint FAUST meshes for 12
additional pairs. These include six within-subject pairs, three
same-pose cross-subject pairs and three different-pose cross-subject
pairs. Both methods receive the same inputs without landmarks. The 5%
improvement requirement is a heuristic on the solver's own score.
Evaluate error and PCK separately. A decline in cost or in the area with
nonpositive normal agreement cannot establish a correct semantic match.

The checked v2 run completed both groups. `051 -> 057` was the only replay
change. Its median dropped from 0.24959 to 0.02567. On the 12 additional
pairs, three changes reduced mean normalized vertex error from 0.10232 to
0.05658 and increased PCK@0.10 from 0.6938 to 0.8907. These 12 pairs are
now exposed. Preserve their full denominator, including `096 -> 024`.

The remaining major miss was a selection failure. On `096 -> 024`, seed
112024, the initial score was 0.6770. Two competing alternatives scored
0.6758 and 0.6761. The initialized map was retained at median error 0.31853.
Post-run inspection found median 0.02712 on the first alternative. A
smaller score threshold would need independent evaluation. On `034 -> 038`
the first alternative was worse than the initial map.

For a separate assisted diagnostic, load the last case in
`benchmark_soft_intrinsic.fresh_cases`. Select the source vertex farthest
from the unweighted source centroid, then simulate a known landmark by
taking the target vertex closest to that point's reference position.
Passing the resulting `landmarks=[(2267, 83)]` to both calls in the README
gave median error 0.02505. This test uses ground truth and is excluded
from automatic comparisons. These indices only apply to that exact sampling.

### Subsampling for orientation selection

`reya.subsampling.refine_with_subsampling` takes the original registration's
soft map and computes the v2 decision while retaining the competing maps.
The fourth command above reproduces the paired evaluation. It verifies
mesh and truth digests and v2 scores on all 30 historical cases. It then
runs ten new independent resamplings from twenty disjoint FAUST meshes.
The raw collection was previously studied. Keep both groups separate.

The patch check compares local proper rotations and center normals in
both directions. Each draw samples a continuous area measure on each
input. The vote is paired across candidates and uses no registered
vertex identity. See `docs/method.rst` for the formula and
`benchmarks/manifests/soft_subsampling_v3.json` for hashes and settings.
Keep the default sampler seed fixed for the registered comparison.
Any follow-up seed study should report all attempted seeds. Repeated
draws assess stability of the selection on the same inputs, and cannot
replace new shapes or new independent trials.

The v3 patch vote alone changed five replays and none of the ten new
resamplings. It increased mean error on `cow4 -> cow5` despite winning
all nine draws. The public `reya.correspondence.register_soft` therefore
adds a post-hoc majority-area test. Re-evaluating all five proposals
kept only `034 -> 038` and `096 -> 024`. It also discarded an improvement
on `063 -> 090`, whose raw vote was sensitive to the sampling seed.
Combining the five rechecks with the other 25 unchanged rows gives mean
vertex error 0.02866 and PCK@0.10 of 0.98472 on the historical 30.
Do not report this as an independently validated selection policy.

Reproduce the post-hoc comparison from the repository root. The ten
additional resamplings had no proposals, so all five are in the replay
section. The positions used for evaluation never enter registration.

```python
import json
from benchmarks import benchmark_soft_subsampling as panel
from reya.correspondence import register_soft

data = panel.ROOT / "data/benchmarks/prepared"
report = json.loads((panel.HISTORY.parent / "soft_subsampling_v3.json").read_text())
for row, case in zip(report["replay"]["records"], panel.replay_cases(), strict=True):
    if row["changed"]:
        pair, seed, counts, assets, _ = case
        x, f, y, g, truth, scale = panel.v2.registered(data, pair, seed, counts, assets)
        out = register_soft(x, f, y, g)
        print(pair, out.source_disagreement, out.target_disagreement, out.changed,
              panel.v2._score(out.correspondence, y, truth, scale)["vertex"])
```

## Current open work

1. The current FAUST, SCAPE, and registered-SMAL sign rules were developed
   post-exposure. Preserve their frozen external gates and move evaluation to
   genuinely held-out independently remeshed data.
2. Only ten official BeCoS full-to-full rows are locally constructible. The
   remaining 132 rows require the missing DeformingThings4D inputs; do not
   convert the ten-row post-hoc receipt into a complete-benchmark claim.
3. The certified native backend passes its authoritative unit fixtures and the
   eight-mesh cow diagnostic, but a full current native run across the broad
   collection is still required. Keep one worker until peak memory is measured,
   retain timeouts and rejections, and checkpoint every accepted map and pair.
4. Current external baselines beyond the checked Möbius Registration and
   partial BeCoS evidence remain incomplete. A state-of-the-art claim is still
   prohibited.

Keep held-out correspondence validation and the native breadth audit ahead of
proof-latency optimization.

## Three-iteration development discipline

Do not spend more than three inspect/change/verify iterations on one task or
failure signature in a session. At the third unsuccessful iteration, preserve
the command and receipt, classify the remaining blocker, update this restart
contract, and move to the next independent task. A new iteration budget starts
only when new evidence changes the failure signature; repeating a parameter
sweep or cosmetic variant does not reset it.

## Session restart checklist

At the start of a new session:

1. `cd /Users/sasha/reya` and read this file completely.
2. Confirm that `main` is checked out, inspect dirty files, and do not reset
   user work.
3. Prune only stale temporary worktree records; do not create persistent
   sibling checkouts for routine development.
4. Verify the native executable, benchmark runner, and checked receipts all
   come from the same Git revision.
5. Run Stage 1 on the branch being changed.
6. Confirm or reacquire the dataset and regenerate the topology receipt.
7. Resume at the first incomplete stage, preserving all prior valid receipts.

The next concrete task is to run the certified native backend on the prepared
FAUST registrations under a measured memory cap, then expand calibration with
independently remeshed held-out pairs before defining scientific accuracy
gates. Use checkpoints and the declared stop rules. Apply the three-iteration
discipline independently to each new failure signature; checked historical
receipts remain immutable rollback evidence rather than current claims.
