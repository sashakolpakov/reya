# REYA development and benchmark plan

This file is the restart contract for REYA development. Read it before changing
the uniformizer, registration policy, topology repair, benchmark protocol, or
branch structure.

The immediate objective is simple:

> Full REYA must complete the assembled benchmark without silently degrading
> correspondence quality. Certification and fast-kernel experiments remain
> isolated until the Full REYA baseline is established.

The repository is `/Users/sasha/reya`, separate from `einit`. Do not implement
REYA work in `/Users/sasha/einit`.

## Branch ownership

Three long-lived branches have deliberately different jobs.

| Branch | Purpose | Algorithm baseline before this document |
|---|---|---|
| `main` | Full REYA: production correspondence pipeline and authoritative quality baseline | `58d2746` |
| `experiment/rivin-certified-v8` | Native binary512/certificate experiment | `c002aa3` |
| `experiment/rivin-fast-correspondence` | Uncertified C++ fast uniformizer and downstream alignment experiments | `386c56d` |

Rules:

1. Full REYA behavior changes land on `main` first.
2. Never merge either experiment branch wholesale into `main`.
3. Shared fixes move by small reviewed commits or cherry-picks, followed by the
   complete target-branch test stage.
4. Certification receipts never substitute for correspondence accuracy.
5. Fast output is explicitly uncertified. It cannot become the default merely
   because it is fast.
6. Use separate build directories and caches for every branch. A cache key must
   bind the executable hash, input hash, solver options, runner hash, and metric
   policy.
7. Do not stage unrelated documentation, paper, or benchmark-assembly work when
   committing a branch-specific algorithm change.

Useful branch checks:

```sh
cd /Users/sasha/reya
git branch --show-current
git branch --verbose --no-abbrev
git worktree list
git status --short
```

If a recorded worktree disappeared after a reboot, run `git worktree prune`
and recreate it from the branch. Prefer persistent sibling worktrees:

```sh
git worktree add /Users/sasha/reya-main main
git worktree add /Users/sasha/reya-certified-v8 experiment/rivin-certified-v8
```

The original `/Users/sasha/reya` worktree currently carries the fast branch and
also contains preserved, unrelated dirty documentation/benchmark work. Do not
delete, reset, or accidentally commit that work.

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

### Certified-v8 experiment

The certification branch studies the native Rivin/Penner path, exact carriers,
common refinement, and proof receipts. Its native CTest is self-contained.

Do **not** call the current Python native-registration output “Full REYA.” The
adapter requests only exported sphere vertices, a certificate, and scale
factors. It does not consume the authoritative factorized map/common-refinement
carrier or call native `evaluate`. It then constructs straight endpoint
triangle charges. A result with `dense_surface_map_certified: false` is a
vertex/scale-shadow diagnostic, not an authoritative Full REYA correspondence.

The certification branch's older Python registration adapter also expects the
newer inertia/scoring API that is committed on the fast branch. Until that
dependency is deliberately resolved on the certification branch, only its
native build and CTest are release gates.

### Fast experiment

The fast branch runs optimizer plus one direct C++ development and skips fixed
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

The former prose-only “38-mesh smoke set” has been replaced by
`benchmarks/manifests/full_reya_smoke_v1.json` and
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

The authoritative Stage 3 receipt was produced from commit `1a7103d`. All five
pairs complete, none reject, both wolf rows pass all four declared quality
checks, and
`summary.passed` is `true`. The SHREC, SCAPE, and cat rows have no declared
accuracy gates yet: they establish measured pipeline coverage, not acceptable
correspondence quality.

| Pair | Status | Euclidean median | PCK@0.10 | Edge-geodesic median | Pair elapsed (s) |
|---|---|---:|---:|---:|---:|
| `wolf0 -> wolf1` | completed; gates pass | 0.020065975616737196 | 0.9783609576427256 | 0.023149623743413714 | 14.3885 |
| `wolf0 -> wolf2` | completed; gates pass | 0.039699929012561225 | 0.8929558011049724 | 0.049631082608173754 | 15.0941 |
| SHREC07 `5 -> 6` | completed; coverage baseline | 0.08878519231205804 | 0.6111111111111112 | 0.102686224733952 | 71.9837 |
| SCAPE `mesh000 -> mesh001` | completed; coverage baseline | 0.22236909452427372 | 0.08976 | 0.3728872792290313 | 53.0810 |
| TOSCA `cat0 -> cat1` | completed; coverage baseline | 0.1017832276766232 | 0.4901412490141249 | 0.11289792457858389 | 132.3517 |

The run took 302.3550 seconds including hash verification. The deterministic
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
also halves in this rerun. The E arrays, PCK values, and wolf gate definitions
are unchanged.

Run key `29cb813424e05fd73bbab946d4b4d8d04591a55c863cbab21fc8689e3db00731`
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

### Stage 1: branch-local unit and native tests

Main / Full REYA:

```sh
cd /Users/sasha/reya-main
.venv/bin/python -m pytest -q
```

Expected current baseline after landing deterministic topology repairs and the
staged FLASH fallback: 59 tests pass.

Certified-v8:

```sh
cd /Users/sasha/reya-certified-v8
cmake -S native -B /tmp/reya-certified-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/reya-certified-build -j4
ctest --test-dir /tmp/reya-certified-build --output-on-failure
```

Fast:

```sh
cd /Users/sasha/reya
cmake -S native -B /tmp/reya-fast-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/reya-fast-build -j4
ctest --test-dir /tmp/reya-fast-build --output-on-failure
.venv/bin/python -m pytest -q tests/test_inertia.py
```

Expected current baselines: certified CTest 1/1; fast CTest 1/1 and ten committed
inertia tests.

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
  --checkpoint /tmp/full-reya-five-pair-1a7103d-details.jsonl \
  --query-details-directory docs/_data/query_details \
  --output /tmp/full-reya-five-pair-1a7103d-details.json
```

At commit `1a7103d` this command exits zero after writing a complete receipt:
five pairs complete, zero reject, and both declared wolf gates pass. A later
rejection must still remain in the aggregate and make the gate fail; it is not
permission to omit the row.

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

The receipt establishes the first SHREC, SCAPE, and cat coverage baselines. It
does not establish acceptable accuracy for them. Inspect correspondence plots
and error tails, define and justify explicit gates, and freeze those gates
before treating the rows as quality validations or starting the full suite.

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

### Stage 5: certified-v8 smoke

First fix the registration boundary: request the factorized map, parse the
authoritative carrier, and evaluate the same triangle-interior charge and query
points through native `evaluate`. Add a regression that fails if the runner
falls back to exported vertex triangles or emits
`dense_surface_map_certified: false` for a claimed authoritative run.

Also make the certification branch's Python scoring dependency self-contained
and add a single-official-pair filter to the SHREC adapter.

Only after those fixes should the certified branch run the five smoke pairs.
Compare its final correspondences to Full REYA; proof receipts are secondary to
the same quality metrics.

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

Only after Full REYA passes the full suite may certification or fast-path
changes be considered for `main`.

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

## Current open work

1. A first tail review of the SHREC, SCAPE, and cat coverage rows is complete.
   Do not freeze scientific accuracy gates from these same three observations.
   SHREC has only 36 landmarks and a small alignment margin; SCAPE and cat use
   512-query graph-geodesic samples, and their density-aware outputs have worse
   p90 graph-geodesic tails than both ablations despite better Euclidean
   medians. The checked sidecars now retain per-query predictions, E/G errors,
   spatial diagnostics, and repair-index provenance. Use them for spatial tail
   labels, repeat the pinned pairs on a second runtime, add reverse/additional
   poses, and set thresholds from held-out pair distributions plus
   identical-protocol baselines. Any interim bounds must be labeled post-hoc
   software-regression alarms, not accuracy passes.
2. Stage 8 stratum sweeps and the 359-pair Stage 9 benchmark have not run under
   commit `1a7103d`. Begin with the clean closed-genus-zero stratum after the
   smoke-gate review, preserve all rejections and timeouts, and advance in the
   declared stratum order.
3. The previously checked fourteen-pose high-resolution TOSCA scope audit
   predates the staged FLASH fallback. Re-run it before classifying any of those
   parameterization failures as current.
4. Certified-v8 Python registration does not consume the authoritative carrier.
5. Certified-v8's Python runner has an unresolved scoring API dependency.
6. Fast `wolf0 -> wolf2` correspondence is unacceptable; all 24 signed-axis
   candidates do not fix selection or reach Crane quality.
7. ZoomOut, BCICP, DiffuMatch, and BeCoS have no exact-protocol local receipts.

Keep Full REYA quality review and the stratum sweeps ahead of wide-carrier
redesign or proof-latency optimization.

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
2. Inspect branches, worktrees, and dirty files; do not reset them.
3. Recreate missing persistent worktrees for `main` and certification.
4. Verify the algorithm baseline commits listed above remain ancestors of their
   branches.
5. Run Stage 1 on the branch being changed.
6. Confirm or reacquire the dataset and regenerate the topology receipt.
7. Resume at the first incomplete stage, preserving all prior valid receipts.

The next concrete task is to use the checked query-detail artifacts for spatial
tail labels, then expand calibration and held-out pairs before freezing
accuracy gates. Start the Stage 8 clean closed-genus-zero sweep only under that
reviewed measurement contract, with checkpoints and the declared stop rules.
Apply the three-iteration discipline independently to each new failure
signature; the passing `1a7103d` Stage 3 receipt remains the rollback baseline.
