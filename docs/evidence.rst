Measured evidence
=================

All plots and tables on this page are generated from JSON and checksummed NPZ
files in ``docs/_data``. Run ``python benchmarks/make_docs_assets.py`` to
regenerate them.

Hash-pinned five-pair Full REYA smoke
-------------------------------------

The broad smoke runner binds its manifest, every selected input mesh and
ground-truth asset, the transitive algorithm source tree, and the runtime
versions into one run key. It then runs the production Python correspondence
pipeline on five predeclared pairs spanning clean, positive-genus,
vertex-link-defect, and boundary-repair strata. Rejected pairs would remain
explicit rejections; they are never converted to zero-valued measurements.

.. image:: _static/full_reya_smoke.svg
   :alt: Reached, passed, failed, and not-reached stages in the five-pair Full REYA smoke panel
   :width: 100%

.. include:: generated/full_reya_smoke_status_table.rst

The checked v2 receipt reports 5 completed and 0 rejected pairs, no gate
failure, and aggregate ``passed=true``. TOSCA wolf0--wolf1 has normalized
Euclidean median 0.0200659756, PCK@.10 0.978360958, and edge-geodesic median
0.0231496237. The harder wolf0--wolf2 pair has 0.0396999290, 0.892955801, and
0.0496310826, respectively. Both meet their pair-specific Euclidean-median and
PCK gates.

.. include:: generated/full_reya_smoke_wolf_table.rst

The complete gate table makes the two scopes explicit:

.. include:: generated/full_reya_smoke_gate_table.rst

Only the two wolf rows declare registered accuracy gates. The v2 manifest gives
SHREC07, SCAPE, and cat post-hoc ``software_no_regression`` envelopes. Passing
them is a versioned rollback result, not scientific validation of the three
topology strata.

The stage-resolved pair timings are:

.. include:: generated/full_reya_runtime_table.rst

The complete checked process took 481.1415 seconds, including 9.9316 seconds of
dataset verification, and reached 254,623,744 bytes process peak RSS. These are
one-machine measurements, not hardware-independent constants. Cat is not
dominated by uniformization: exact full-charge candidate scoring makes its
registration stage materially longer than either spherical map or sampled G.

.. include:: generated/full_reya_smoke_coverage_tail_table.rst

This tail review is deliberately descriptive. Nearest-charge candidate scoring
selects SCAPE candidate 0 rather than the moment proxy's candidate 3. The
candidate objectives and the matched v1/v2 outcomes are retained separately:

.. include:: generated/full_reya_scape_candidate_table.rst

.. include:: generated/full_reya_scape_selector_table.rst

The density-aware output is also substantially better than both
ablations on SHREC's central E and G metrics. Cat retains a warning at sampled
G p90, 0.5399 versus 0.3686 for both ablations. SHREC contains only 36
landmarks, while SCAPE and cat use registered 512-query samples for G. These
results do not justify scientific accuracy thresholds from these same pairs.

Every current G value above is computed on a symmetric graph built after
sorting and deduplicating undirected target edges. Thus a closed triangle mesh
contributes one edge weight, not one copy from each incident face.

.. image:: _static/full_reya_query_error_cdf.svg
   :alt: Per-query normalized Euclidean error for the three software-alarm Full REYA rows
   :width: 100%

.. include:: generated/full_reya_query_detail_table.rst

.. include:: generated/full_reya_transfer_conditioning_table.rst

The checked sidecars live at ``docs/_data/query_details`` beneath run key
``3c46a2a053ee65bdeaf2cacc3af7ad89c76423185feefc40adfdd6e2c6c24a42``.
They retain ordered raw source and truth IDs, repaired-vertex predictions,
per-query normalized E values, deterministic G sample positions, raw-target G
predictions and values, and the full continuous transfer as target faces and
barycentric coordinates with locator diagnostics. File, semantic, and
per-array hashes bind each deterministic uncompressed NPZ to the pair, run key,
and JSON record. The runner enforces the version-1 array names, dtypes, shapes,
index ranges, barycentric constraints, and recomputed metric summaries both
when writing and when recovering a completed checkpoint. These sidecars make
the observed distributions auditable; they do not turn the three software
alarms into scientific accuracy passes.

The earlier bounded review did not find a safe local warp: fixed HKS,
multiscale descriptors, reciprocal matching, mutual anchors, and a weighted-
residual excision all failed to dominate their controls. A different global
correction does. The current production path retains the 70% of provisional
pairs with the lowest standardized log-density residual and fits one proper
Procrustes rotation. When the initial candidate margin is at most ``1e-3``, it
applies that rule to all four branches and minimizes the continuous symmetric
original-area charge score. A wider audit through ``5e-3`` admits a branch
only when its robust median angular mismatch is at most 75% of the initial
branch's, then applies the cycle criterion among eligible alternatives.
In the current full smoke rerun, cat E
median/PCK@0.10 improve from 0.10178/0.4901 to 0.08016/0.62644; SHREC improves
to 0.08768/0.63889 rather than regressing. This is still a global spherical
gauge correction, not evidence that an excluded patch's semantics were
reconstructed. The current aggregate is ``full_reya_smoke_v3.json``
(SHA-256 prefix ``995ede76424b``, run key prefix ``0575c2699443``). It has no
query-detail sidecars; the frozen v2 receipt remains the auditable per-query
distribution used by the generated tables above.

A separate registered-template stress test exercises the sign ambiguity far
more deeply than this five-pair panel. The historical guarded symmetric retry
selected 426/9,900 fallback-32 FAUST rows and removed the last eight medians at
or above 0.5. The compact receipt
``faust_symmetric_cycle_guarded_summary.json`` binds that 43-MiB materialized
aggregate and 22-MiB all-branch audit by SHA-256.

The current post-exposure method adds pairwise surface checks, conservative
forward/reverse consensus, and sparse Z2 collection synchronization. Its exact
projection from exhaustively evaluated retained branches has mean/median pair
median 0.05372/0.05288, macro PCK@.10 0.84806, worst 0.18061, and zero of 9,900
at or above 0.20. The analogous 4,970-pair registered-SCAPE projection has
macro PCK 0.90251, worst 0.16919, and zero at or above 0.20. A complete fresh
56-direction registered-SMAL run has macro PCK 0.58532, worst 0.19373, and zero
at or above 0.20 under its explicit 128-anchor schedule; the compact checked
receipt is ``registered_smal_full_v7.json``. These are inspected-
dataset software results, not held-out leaderboard estimates.

This retry is not applied merely because coverage is low. The parameterized
meshes must have equal vertex counts and identical canonical unoriented
triangle sets. SHREC and cat, the two low-coverage smoke rows, fail that
eligibility test and retain the exact current metrics above. All ten available
BeCoS pairs are independently remeshed and likewise remain unchanged down to
their stored 100-threshold PCK curves. The external receipt is
``faust_symmetric_cycle_guarded_external_gates.json``.

The SHREC07 source is converted from genus one by a deterministic tree--cotree
generator cut and two recorded caps. Each SCAPE endpoint is normalized by
splitting the two cyclic link components at raw vertex 419. Each cat endpoint
receives two bounded centroid-fan caps. All three smoke adapters retain the raw
vertex array as an exact prefix and append any duplicate, seam, or cap vertices,
so raw ground-truth indices remain valid. They certify the requested
combinatorial topology transition; they do not prove that coincident seams or
caps form an embedded geometric reconstruction of the unobserved surface.

FLASH now tries its registered fixed fractions first and uses fractions 0.7 and
0.8 only as a deterministic last-resort continuation, preserving any map
accepted by the earlier schedule. The cat maps pass through the mean-value
initializer but remain severely compressed (minimum positive spherical face
areas about :math:`3.4\times10^{-24}` and :math:`7.1\times10^{-24}`). For cat,
the transfer locates all 27,896 repaired source vertices, while correspondence
metrics are evaluated only on the 27,894 original ground-truth queries. Added
cap vertices therefore do not enlarge the judged population.

Complete TOSCA wolf correspondence
----------------------------------

This is the first end-to-end public dataset result. TUM's official archive
supplies full wolf0, wolf1, and wolf2 meshes. The range fetcher verifies that
their topology files are byte-identical and that all three ground-truth files
contain exactly vertex :math:`i\mapsto i`. It records the source URL, ZIP CRC
values, and SHA-256 hashes; no dataset files are checked into REYA.

The comparison runs REYA and the authors' unmodified ``SphereMap`` plus
``Register`` executables from raw mesh to correspondence on the same machine.
Crane's grid resolution is 128. ``REYA + density`` is the pointwise output that
queries sphere position together with standardized log conformal density.
``REYA sphere only`` is the required ablation. ``REYA smooth`` is the
barycentric map, which deliberately does not use the discrete density
tie-breaker.

.. image:: _static/tosca_wolf.svg
   :alt: TOSCA wolf correspondence error and full-pipeline runtime against Möbius Registration
   :width: 100%

.. include:: generated/tosca_wolf_table.rst

``E`` denotes Euclidean target-surface error and ``G`` shortest-path distance
on target mesh edges; both are divided by the square root of target area. For
continuous outputs (REYA barycentric transfer and the reference program's
surface points), the graph metric first assigns the output to its nearest
target vertex. That approximation is stated in the JSON and should not be
confused with an exact polyhedral geodesic.

The archived direct-TOSCA run predates unique-edge graph construction. Its COO
matrix summed the two face incidences of each undirected edge on these closed
targets, making every stored G distance exactly twice the intended value. The
artifact therefore declares a post-hoc factor of ``0.5``. After applying it,
the REYA/Möbius Registration median G values are 0.0228655/0.123903 for
wolf0--wolf1 and 0.0388286/0.125702 for wolf0--wolf2. Ratios are unchanged
because the same factor applies to every method. Thresholded graph-geodesic
PCK from that legacy run is withdrawn: aggregate summaries cannot reconstruct
the corrected threshold counts. Euclidean PCK and all metrics in the newer
five-pair receipt are unaffected.

The density-aware map cuts median Euclidean error by 5.3x and 3.3x on the two
pairs, and cuts median edge-geodesic error by 5.4x and 3.2x. In this rerun,
cold-pair wall time is 3.4--4.2x lower. The sphere-only and smooth ablations lose on the harder
wolf0--wolf2 Euclidean metric; the density feature is therefore causal, not a
decorative extra.

.. include:: generated/tosca_conditioning_table.rst

The very small positive face areas expose severe conformal compression. No
face is flipped and total area remains :math:`4\pi`, but this diagnostic rules
out describing the chart as uniformly well-conditioned. These two pairs
support a narrow claim—better and faster than Möbius Registration on TOSCA
wolf—not a broad state-of-the-art claim.

High-resolution TOSCA scope audit
---------------------------------

We also ran the registered parameterization contract on seven original TOSCA
families from the pinned `BeCoS artifact
<https://github.com/NafieAmrani/becos-code>`_. This is a scope audit, not a
correspondence benchmark: a pair enters the latter only if both spherical maps
pass. Cat, dog, David, Michael, and Victoria contain boundary loops; centaur
and horse are already closed. The opt-in completion adapter accepts all five
punctured families under its predeclared size limits, then rechecks closed
genus-zero topology.

.. image:: _static/tosca_scope_audit.svg
   :alt: Raw topology, explicit completion, and spherical-map certification on high-resolution TOSCA
   :width: 92%

.. include:: generated/tosca_scope_table.rst

The checked scope-audit artifact predates the staged fixed-fraction continuation
used by the Full REYA runner. Under that older registered schedule, none of the
fourteen poses passed the final facewise spherical certificate: cotangent FLASH
and its positive mean-value fallback either collapsed a pole-chart face
numerically or returned an orientation reversal. That historical result is not
silently reinterpreted. The new pinned cat0--cat1 receipt above is the current
positive result; the other scope-audit families have not been rerun under the
new contract. The certificate remains stricter than accepting a finite array:
on centaur0, for example, the unmodified
Möbius Registration ``SphereMap`` writes a unit-sphere array with 1,329
nonpositive spherical faces (minimum signed area
:math:`-7.39\times10^{-9}`), despite its summary reporting zero overlaps.

The official TUM ``null`` challenge remeshes were audited separately. They
provide canonical labels but are not interchangeable with the originals:
their triangulations differ and their labels map to the high-resolution
meshes. The sampled cat remesh has 60 boundary and 12 non-manifold edges, so
REYA rejects it before completion. These historical negative results still
motivate a construction-level globally bijective high-resolution uniformizer,
but they do not override the newer hash-pinned cat receipt.

Certified native Rivin--Penner status
-------------------------------------

The earlier native breadth tables remain withdrawn because they used an
indirect spherical reconstruction that is no longer part of the method. The
accepted native path punctures at the distinguished vertex, develops the
optimized finite metric from exact triangle lengths, verifies closure and path
independence, adds the puncture at infinity, and applies inverse stereographic
projection. The default CTest suite exercises that path on regular and
deliberately irregular tetrahedra, boundary capping, and torus handle
compression. It also checks the common-refinement evaluator, injectivity, and
continuous-charge certificate.

A separate cow-family diagnostic exercises larger flipped meshes. All eight
3,889-vertex, 7,774-face inputs pass the certified native route, totaling
23,474 certified flip transitions and 135,268 common-refinement cells. Native
evaluation and the exported sphere agree at every tested vertex to at most
:math:`3.56\times10^{-16}`. All seven reference-to-pose registrations complete;
their worst median normalized Euclidean error is 0.0871 and macro PCK@0.10 is
0.7737.

.. list-table:: Certified native cow-family diagnostic
   :header-rows: 1
   :widths: 22 20 18 22 18

   * - Pair
     - Median Euclidean
     - PCK@0.10
     - Median edge geodesic
     - Geodesic PCK@0.10
   * - cow0--cow1
     - 0.0512
     - 0.7215
     - 0.1276
     - 0.3680
   * - cow0--cow2
     - 0.0871
     - 0.5600
     - 0.2060
     - 0.2448
   * - cow0--cow3
     - 0.0499
     - 0.8902
     - 0.1238
     - 0.3849
   * - cow0--cow4
     - 0.0509
     - 0.9041
     - 0.1253
     - 0.3592
   * - cow0--cow5
     - 0.0775
     - 0.5634
     - 0.1903
     - 0.1684
   * - cow0--cow6
     - 0.0430
     - 0.9828
     - 0.1084
     - 0.4474
   * - cow0--cow7
     - 0.0622
     - 0.7940
     - 0.1579
     - 0.2402

The hash-bound receipt is ``native_rivin_cows.json``. These meshes share
connectivity and compatible vertex numbering, while the supplied archive did
not establish publisher or license provenance. The result validates native
carrier and registration plumbing; it is not independent-remeshing, BeCoS, or
state-of-the-art evidence.

Core scaling
------------

.. image:: _static/core_scaling.svg
   :alt: Runtime of centering, moment alignment, lookup, and complete spherical registration
   :width: 85%

.. include:: generated/core_table.rst

Residual rotation against Möbius Registration
----------------------------------------------

This comparison starts after spherical maps have been produced. REYA receives
the quadrature-weighted positive density induced by the analytic test signal.
The authors' executable receives that signal on its native ``.sgrid``. Source
and target are identical, so both methods have identity ground truth. The
authors' C++ implementation is unmodified; process startup is included, and its
OpenMP support remains enabled. REYA uses one Python process.

.. image:: _static/crane_speedup.svg
   :alt: Same-machine speedup of REYA moment alignment over SO(3) correlation
   :width: 82%

.. include:: generated/crane_table.rst

This experiment isolates the design difference and does not establish superior
dense correspondence on articulated benchmarks. It does establish that the
four-candidate replacement is substantially faster on this controlled residual
rotation problem.

Controlled spherical perturbations
-----------------------------------

.. image:: _static/robustness.svg
   :alt: Rotation and paired angular error versus injected tangent noise
   :width: 85%

.. image:: _static/conditioning.svg
   :alt: Observed rotation error against the conservative conditioned-noise predictor
   :width: 85%

.. include:: generated/robustness_table.rst

The bound is intentionally conservative. Its job is to expose bad conditioning,
not to fit the mean error with a tuned constant.

Controlled failure surface
--------------------------

The wolf result is one operating point. This sweep instead varies one known
input condition at a time on deterministic genus-zero meshes: subdivision
level, axis elongation, dumbbell neck radius, Möbius sampling concentration,
one-edge sliver severity, boundary size, and non-manifold corruption. Every run
records triangle quality, axis ratio, area-distribution statistics, runtime,
and the first gate that rejected it. Both FLASH and CMCF are run with the same
80-iteration budget.

.. image:: _static/failure_surface.svg
   :alt: Parameterization pass-fail phase diagram and known-index synthetic correspondence errors
   :width: 100%

.. include:: generated/failure_surface_table.rst

``triangle quality`` is :math:`4\sqrt{3}A/(a^2+b^2+c^2)`; one is equilateral
and zero is collapsed. Accepted values are the literal sweep parameters, not
scores. The open and non-manifold controls are supposed to fail. Under the
registered boundary policy only the smallest polar hole is completed.

FLASH certifies 26 of 31 operating points; CMCF certifies 15. FLASH certifies
every closed, completed genus-zero case in the declared sweep; its five
rejections are the open and non-manifold controls plus three holes outside the
cap policy. CMCF additionally rejects the coarsest mesh and cases under
elongation, neck pinching, and sampling concentration. These are synthetic
boundaries, not a claim that passing them predicts semantic correspondence.

Continuous charge versus vertex lumping
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Vertex-lumped centering treats each vertex area as an atom. ``triangle-3``
instead applies a positive three-point quadrature rule on every original
triangle, solves once for the conformal barycenter of that area charge, and
evaluates the resulting analytic Möbius composition at mesh vertices. The
certified pre-centering mesh is retained for inverse surface lookup; transformed
curved edges are never replaced by straight great-circle edges.

.. include:: generated/charge_ablation_table.rst

The pass counts are identical. This is expected but important: a Möbius
diffeomorphism cannot remove a fold that already exists. Before the analytic
composition fix, re-triangulating transformed endpoints produced two spurious
failures at sampling concentrations 0.95 and 0.99. Continuous evaluation removes
those representation artifacts, while leaving true pre-centering failures
unchanged.

Known-index deformation tests
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The second half of the experiment uses fifteen identical-connectivity pairs and declares
vertex :math:`i\mapsto i` as ground truth. ``exact`` is the fraction assigned
that exact vertex. ``E med`` is median 3D target error divided by the square root
of target area. ``PCK@.05`` is the fraction with that normalized error at most
0.05. A completed run is not automatically a good correspondence.

.. include:: generated/failure_correspondence_table.rst

Both backends recover the rigid control exactly. The sweeps expose sharp
boundaries. FLASH drops from 0.903 PCK at twist 0.10 to 0.004 at 0.25; CMCF
stays at 0.829 through 0.50 and drops to zero at 0.75. Radial deformation
degrades progressively through 0.25 and becomes a global failure at 0.50.
Anisotropic stretch is already partial at 1.10 and globally wrong at 1.25.
Thus the current bottleneck is not only spherical injectivity. Approximate
conformality and the four-candidate decision also need explicit diagnostics or
refinement. In particular, :math:`\rho` measures stability *within* the
four-rotation model; it does not test that the source and target charges are
actually related by a rotation. FLASH at twist 0.25 is wrong despite
:math:`\rho=0.353`.

Evidence ledger
---------------

.. list-table:: Claim-to-artifact traceability
   :header-rows: 1
   :widths: 34 30 18 18

   * - Statement
     - Artifact
     - Status
     - Required next evidence
   * - Exact generic Möbius/rotation recovery
     - ``tests/test_inertia.py``
     - Passing
     - Independent implementation
   * - Tessellation-independent transfer
     - ``tests/test_parameterization.py``
     - Passing
     - Real remeshed datasets
   * - Better complete-shape correspondence on TOSCA wolf
     - ``tosca_wolf.json``
     - Two-pair pass
     - Globally bijective backend, then remaining classes
   * - Hash-pinned Full REYA production smoke panel
     - ``full_reya_smoke_v3.json``; v2 ``query_details/<run-key>/*.npz``
     - 5 completed; wolf accuracy gates and three software alarms pass
     - Held-out scientific gates and geometric repair validation for SHREC07, SCAPE, and cat
   * - High-resolution TOSCA input scope
     - ``tosca_scope_audit.json``
     - Seven-family fail-closed audit
     - Certified high-resolution uniformizer
   * - Controlled parameterization operating envelope
     - ``failure_surface.json``
     - 31 conditions x 2 backends x 2 charge rules
     - More mesh generators and independent uniformizers
   * - Known-index non-rigid synthetic correspondence
     - ``failure_surface.json``
     - Rigid pass; deformation-dependent failures exposed
     - Near-isometric articulation families and refinement
   * - Linear moment-stage scaling
     - ``core_scaling.json``
     - Preliminary pass
     - More machines and :math:`10^6` atoms
   * - Faster residual rotation than Möbius Registration
     - ``crane_same_machine.json``
     - Controlled pass
     - Rotated and author-model inputs
   * - Robustness follows conditioning
     - ``robustness.json``
     - Initial pass
     - Eigengap and missing-area stress surfaces
   * - State of the art
     - None yet
     - Not claimed
     - Current baselines and full benchmark protocol
