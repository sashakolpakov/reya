Complete registered-FAUST audit
===============================

Scope and protocol
------------------

The complete campaign evaluates all ``100 * 99 = 9,900`` directed,
nonidentity pairs among the 100 registered MPI FAUST training meshes. Each
registration has 6,890 vertices on one common template, so the dense reference
map is the identity vertex index. The runner verifies the supplied archive
digest, rejects the raw open scans from this closed-sphere experiment, and
checks every selected registration before parameterization.

This scope is intentionally narrow. It is a controlled stress test for REYA's
global sign selection on registered meshes; it is not an evaluation on the raw
FAUST scans and must not be compared with published FAUST leaderboard numbers.

The initial full campaign ran in eight deterministic shards. Each process used
a receipt-bearing least-recently-used store with capacity two, rather than
retaining all 100 parameterizations. All 9,900 rows completed without
rejection. The largest process peak was 128,679,936 bytes. The 100 cached
parameterizations occupy about 400 MiB on disk and are validated by cache key
before reuse.

The 516-pair tail
-----------------

The then-current mixed selector produced the following complete aggregate:

.. list-table:: Complete registered-FAUST mixed-policy baseline
   :header-rows: 1
   :widths: 38 22

   * - Metric
     - Value
   * - completed / rejected
     - 9,900 / 0
   * - mean pair-median normalized E
     - 0.123629
   * - median of pair medians
     - 0.058497
   * - macro PCK@0.10
     - 0.650052
   * - pair median E at least 0.50
     - 516 (5.212%)
   * - worst pair median E
     - 0.963058

The 516 failures are not random numerical crashes. They form a specific
sign-selection tail:

* 494 lie in the wider initial-score ambiguity band
  ``0.001 < margin <= 0.005``; 18 lie in the tight band and four above it.
* 489 occur among the 838 rows on which the frozen aggressive selector changes
  the refined sign branch. Only 27 catastrophes occur among the other 9,062
  rows.
* Their median unique-target fraction is 0.2754, versus 0.3929 outside the
  tail. This is consistent with a wrong global half-turn followed by a
  many-to-one nearest-vertex map.
* Of 4,950 unordered mesh pairs, 164 fail in both directions and 188 in exactly
  one direction. Directional asymmetry therefore matters.
* Deep harmonic FLASH fallback is associated with higher risk, but is not a
  sufficient cause. Preparation scalar correlations with failure rate are
  weak, and several meshes using the same fallback do not fail.

The audit reports associations rather than causal effects. Numeric ID decades
and ones digits are archive partitions; it does not infer semantic subject or
pose labels from filenames.

The 516 count is historical mixed-policy evidence, not the result of silently
running the current general API default. An exact 9,900-row replay of the
production policy with tight-band continuous-charge selection has mean/median pair median
0.238691/0.075374, macro PCK@0.10 0.479578, and 2,157 catastrophic rows. It
resolves two of the historical 516, retains 514, and creates 1,643. This severe
registered-FAUST regression is why the common-template cycle policy is exposed
only as an explicit benchmark option. Conversely, that option is not promoted
to the general API because it fails the heterogeneous external gates below.
Neither policy is allowed to borrow ground-truth errors during inference.

Frozen selector experiment
--------------------------

Before inspecting source IDs 050--099, the repository froze one candidate:
inside the already-audited 0.005 margin, select the refined branch with maximum
pure-spherical bidirectional cycle coverage and use continuous charge only as
the deterministic tie-break. The development and holdout source sets each
contain 4,950 directed rows.

On the frozen holdout, every acceptance check passes:

.. list-table:: Frozen FAUST holdout, baseline to candidate
   :header-rows: 1
   :widths: 38 20 20

   * - Metric
     - Baseline
     - Candidate
   * - completed rows
     - 4,950
     - 4,950
   * - macro PCK@0.10
     - 0.678904
     - 0.719965
   * - median of pair medians
     - 0.057383
     - 0.056586
   * - catastrophic pairs
     - 213
     - 10

Across all 9,900 rows, the candidate changes 838 branches. It lowers median E
on 785, raises it on 53, resolves 485 catastrophes, creates none, and leaves 31
catastrophes. Macro PCK rises from 0.650052 to 0.693048.

External rejection
------------------

The FAUST holdout is not the final gate. The same aggressive selector fails
both available external regression panels:

.. list-table:: External selector gates
   :header-rows: 1
   :widths: 30 22 22 26

   * - Panel
     - Production result
     - Aggressive candidate
     - Failure
   * - SHREC07 5 to 6
     - median E 0.08768; PCK 0.63889
     - median E 0.19418; PCK 0.11111
     - smoke quality gate fails
   * - BeCoS available 10/142
     - macro AUC 89.9925
     - macro AUC 82.6033
     - IDs 67 and 135 lose 38.70 and 35.19 AUC points

The candidate is therefore rejected for production. Its 516-to-31 result is a
useful, reproducible FAUST ablation, not evidence that the wider cycle rule
generalizes.

The domain shift has a concrete geometric explanation. Registered FAUST uses
the same 6,890 template samples on both sides, so vertex-level cycle coverage
contains information about whether a sign branch preserves that shared
sampling. SHREC and the available BeCoS rows compare independently sampled or
remeshed surfaces. There, nearest-vertex cycle coverage also measures the two
sampling patterns, and can prefer a geometrically wrong half-turn. In the
SHREC 5-to-6 regression, for example, the cycle-selected branch has better
vertex-cycle coverage than the production branch while its median error more
than doubles. Cycle selection is therefore a registered-template diagnostic,
not a generally valid correspondence selector.

The residual 31
---------------

Under the rejected FAUST candidate, only three unordered pairs fail in both
directions and 25 fail in one direction. Registration 025 is the source of 14
of the 31 rows; over all 99 targets it has median pair error 0.2530 and macro
PCK 0.1873. Twenty-seven residual rows already select the audited maximum-cycle
branch, but their mean cycle score is 0.1482 versus 0.2213 outside the tail,
and their mean unique-target fraction is 0.2809 versus 0.3961. Four residual
rows lie above the audit margin: both directions of ``003``--``009`` and
``003``--``096``.

The final map's unique-target fraction is also an effective *post-hoc warning
signal*: its ROC AUC for separating these 31 rows from the other 9,869 is
0.9859. A threshold fitted for 90% recall on sources 000--049 transfers to 80%
recall with a 1.60% false-positive rate on sources 050--099. This does not make
it a validated selector or repair rule: the signal is measured after mapping,
and both the threshold family and this report were developed while inspecting
FAUST failures. It can support an ``uncertain`` receipt, but not silently
replace the returned map.

An exact all-branch replay sharpens that diagnosis. For every one of the 31
rows, at least one of the four forward-refined branches has median E below
0.5; the post-hoc branch oracle has mean/median pair median 0.08134/0.07548
and zero catastrophes. Candidate generation therefore still contains a usable
global rotation in every residual case: the tail is selection, not absence of
a viable sign branch. Inverse-reverse cycle refinement leaves only two
catastrophes, but a rule formed from that observation creates 14 new failures
on the full 314-row collision-warning population. Thirteen map to registration
025. That tempting repair is rejected.

A second post-hoc label-free statistic is more promising: among the four
forward refinements, choose the final density-aware map with the largest number
of unique target vertices. It resolves all 31 residuals. On the 314-row
collision-warning population it changes 152 branches, resolves all 27 included
catastrophes, and creates none; 103 rows improve, 49 worsen, and 162 are
unchanged. This remains a hypothesis rather than a production selector. Both
the rule and warning cohort were formed after inspecting FAUST, and target
coverage is explicitly sampling-dependent.

The concentration around registration 025 also has an upstream cause. With
eight anchors its mean-value FLASH path retains a certified harmonic chart;
with 32 it finds a corrected fixed-fraction-0.5 chart. Holding every target's
original chart fixed while replacing only source 025 repairs all 14 of its
residual source rows. Expanding the fallback-only search finds corrected charts
for all eight registered-FAUST harmonic maps. The checked affected-endpoint
materialization recomputes exactly 1,528 directed rows and proves the remaining
8,372 invariant from their parameterization receipts. It lowers the residual
31 to eight, resolving 23 and creating none. Across all 9,900 rows, mean/median
pair median become 0.082944/0.055354 and macro PCK@0.10 becomes 0.719818. The
eight persistent pairs are ``003-to-009``, ``003-to-057``, ``009-to-003``,
``011-to-074``, ``054-to-003``, ``054-to-076``, ``058-to-076``, and
``069-to-007``. The option is not promoted to the general default:
on the ten available BeCoS rows it lowers macro AUC from 89.9925 to 80.4298,
with losses of 59.81 and 37.35 points on IDs 67 and 73. Ground-truth errors are
used only for these post-inference audits; they never enter registration.

Guarded symmetric-cycle resolution
----------------------------------

After fallback-32, all four sign branches contain a noncatastrophic solution
for every remaining failure: candidate generation is complete and selection is
the problem. A threshold frozen on source IDs 000--049 flags all four
development catastrophes at unique-target fraction 0.332801 or below. The
rounded, frozen rule ``coverage <= 1/3`` adds five pairs. On held-out
sources 050--099 it retains 100% recall on the other four catastrophes with a
2.77% false-positive rate.

For a flagged pair, the final rule retains the best 70% descriptor-consistent
pairs independently in both directions, normalizes their covariance terms
separately, and fits one symmetric proper Procrustes rotation for each of the
four inertia signs. It then chooses maximum dense spherical two-cycle coverage
with angular median as tie-break. “Cycle” means source nearest target nearest
source, and the reverse trip, on the centered sphere point sets; it is not a
walk along mesh edges. The rule can run only when the two meshes have the same
vertex count and the same unordered indexed triangles. Connectivity decides
eligibility but never supplies a correspondence or sign label.

The complete 426-pair trigger audit reports zero catastrophic choices for the
symmetric rule. Forward-only cycle selection leaves six; independently fitted
inverse-reverse selection leaves one. Applied to the full panel, the guarded
rule changes 424 pair medians: 223 decrease, 201 increase, and two selected
pairs are unchanged. It resolves all eight catastrophes and creates none.

.. list-table:: Complete registered-FAUST guarded result
   :header-rows: 1
   :widths: 38 22 22

   * - Metric
     - fallback-32
     - guarded symmetric
   * - mean pair-median normalized E
     - 0.082944
     - 0.082235
   * - median of pair medians
     - 0.055354
     - 0.055342
   * - macro PCK@0.10
     - 0.719818
     - 0.721101
   * - pair median E at least 0.50
     - 8
     - 0
   * - worst pair median E
     - 0.931006
     - 0.318415

Sparsification does not survive controls. A 64-landmark geometry/descriptor
cycle rule clears the eight residuals but creates 53 catastrophic selections
on a 117-pair difficult control, consistent with bilateral symmetry making
sparse unordered subsets ambiguous.

The connectivity guard is essential. Without it, SHREC07 5--6 regresses from
median/PCK 0.08768/0.63889 to 0.19020/0.11111. Under the final guard, a fresh
five-pair smoke run passes all gates unchanged. Every available BeCoS row is
independently remeshed and ineligible; a fresh 10/10 robust-heat run reproduces
every evaluation object and 100-threshold curve exactly at macro AUC 89.9925.
The result therefore supports a registered-template sign selector with
external no-regression, not a general remeshing improvement.

Current collection-level result
-------------------------------

The guarded-symmetric table above is the historical pairwise endpoint. The
current selector also uses original-surface branch checks, conservative
forward/reverse consensus, and spectral synchronization of the three binary
sign coordinates. Because the complete FAUST sign graph is below the required
95% coherence, a connected sparse graph of 3,908 directed surface-consensus
anchors orients the collection; its inference agreement is 1.0. Every accepted
proposal has an explicitly evaluated retained branch.

The resulting exact aggregate projection covers all 9,900 directions:

.. list-table:: Current registered-FAUST projection
   :header-rows: 1
   :widths: 48 24

   * - Metric
     - Value
   * - mean pair-median normalized E
     - 0.053716
   * - median of pair medians
     - 0.052884
   * - macro PCK@0.10
     - 0.848062
   * - worst pair median E
     - 0.180607
   * - pair median E at least 0.10 / 0.15 / 0.20
     - 104 / 5 / 0

This is an exact projection through the public collection API from exhaustive
candidate receipts, not a second monolithic 9,900-pair materialization. The
pairwise and collection rules were developed after inspecting registered
FAUST/SCAPE, so the result is post-exposure and cannot be used as a held-out
leaderboard claim.

Checked artifacts
-----------------

The documentation bundle retains compact summaries rather than the two
40-plus-MiB full aggregates:

* ``faust_mixed_baseline_summary.json``
* ``faust_cycle005_summary.json``
* ``faust_cycle005_fallback32_summary.json``
* ``faust_cycle_selector_holdout_v1.json``
* ``faust_failure_modes.json``
* ``faust_cycle005_post_failure_modes.json``
* ``faust_cycle005_fallback32_failure_modes.json``
* ``faust_density_coverage_branch_audit.json``
* ``faust_selector_external_gates.json``
* ``faust_fallback32_external_gates.json``
* ``faust_symmetric_cycle_guarded_summary.json``
* ``faust_symmetric_cycle_guarded_external_gates.json``

Every compact artifact binds the full source aggregate by byte count, SHA-256,
and run key. The failure analyzer rejects incomplete or reordered pair spaces
and recomputes the aggregate summary before reporting a taxonomy.
