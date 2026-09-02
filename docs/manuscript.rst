Manuscript
==========

The paper source is ``paper/reya.tex`` and its bibliography is
``paper/references.bib``. Its organization deliberately parallels the useful
logic of E-Init—algorithm, exact case, perturbation analysis, practical
modifications, and numerical tests—while the prose and claims are specific to
non-rigid spherical correspondence.

.. list-table:: Paper section and reproducible support
   :header-rows: 1
   :widths: 28 36 36

   * - Paper component
     - Mathematical object
     - Artifact
   * - Canonicalization
     - Stable conformal barycenter
     - ``reya/mobius.py`` and centering tests
   * - Exact recovery
     - Equivariance of weighted inertia and moments
     - ``tests/test_inertia.py``
   * - Stability
     - :math:`W_1`, :math:`\kappa`, :math:`\gamma`, :math:`\rho`
     - ``benchmark_robustness.py``
   * - Discretization
     - FLASH, area quadrature, and spherical face certificates
     - ``reya/conformal.py`` and ``reya/parameterization.py``
   * - Dense transfer
     - Spherical face location and barycentric interpolation
     - ``reya/transfer.py``
   * - Explicit topology adapters
     - Exact-prefix boundary caps, bounded degenerate-face flips, link splits, and tree--cotree handle compression
     - ``reya/completion.py`` and ``reya/topology_repair.py``
   * - Efficiency
     - Four candidates, exact nearest-charge scoring, and moment diagnostics
     - ``benchmark_core.py`` and ``benchmark_crane.py``
   * - Complete-shape result
     - Density-aware pointwise map and smooth transfer
     - ``benchmark_tosca_wolf.py`` and ``tosca_wolf.json``
   * - Broad production smoke protocol
     - Hash-pinned preprocessing, uniformization, registration, and gated evaluation
     - ``benchmark_full_reya.py`` and ``full_reya_smoke_v3.json`` (v2 sidecars retained)
   * - Per-query audit layer
     - Ordered predictions, E/G errors, and continuous face/barycentric transfer
     - ``query_details/<run-key>/*.query-details-v1.npz``
   * - Official BeCoS F2F subset
     - Ten pinned full-to-full rows with robust-heat target geodesics
     - ``becos_available_f2f_reference.json`` and unified preparation/geodesic receipts
   * - Complete registered-FAUST sign audit
     - 9,900 shared-template pairs, pairwise surface guards, and sparse Z2 collection synchronization
     - exhaustive candidate audits, ``reya/sign_sync.py``, and external-gate receipts
   * - Complete registered-SMAL sign audit
     - 56 shared-template cow directions under an explicit 128-anchor schedule
     - ``benchmark_registered_smal.py``, ``registered_smal_full_v7.json``, and the four-branch audit receipt
   * - Wide parameterization scope
     - Complete 551-mesh topology strata, bounded geometry/topology repairs, and fail-closed maps
     - ``surface_collection_*`` receipts and ``audit_surface_collection.py``

The checked broad receipt completes all five production-smoke rows and reports
``passed=true``. Its meaning is deliberately narrow: the two wolf accuracy
gates pass, while SHREC07, SCAPE, and cat pass post-hoc versioned software
no-regression alarms rather than scientific accuracy gates. Nearest-charge
sign scoring fixes the prior SCAPE candidate error. Exact-prefix adapters
preserve raw evaluation IDs but certify a topology transition rather than an
embedded reconstruction. For cat, the continuous transfer covers all 27,896
repaired vertices while reported metrics use the 27,894 original queries. The
authoritative commit-``c9dccd2`` receipt uses unique undirected edge weights,
takes 481.1415 seconds including input verification, and binds five
schema-validated sidecars beneath run key
``3c46a2a053ee65bdeaf2cacc3af7ad89c76423185feefc40adfdd6e2c6c24a42``.
The current default-policy aggregate is ``full_reya_smoke_v3.json`` under run
key ``0575c2699443b673006468080b21751e9b24d10816108c4433b2a522401e3e26``;
it completes the same five rows and retains all ten passing gates after the
label-free refinement update.

The wide collection audit now certifies 426/551 installed meshes. The added
case is SHREC shape 351: five bounded local edge flips remove its five
scale-aware collapsed triangles while preserving every vertex ID and the face
count, after which FLASH passes its full spherical certificate. The 125
remaining rejections are 67 chart/certificate failures and 58 positive-genus
meshes outside the registered repair policy; this is coverage, not a
correspondence score.

The manuscript now also records the complete registered-FAUST failure study.
The cycle selector is not “nearest neighbours back and forth” in mesh
connectivity: it computes dense source--target--source and reverse nearest-
neighbour cycles on the centered spherical point sets. When canonical
unoriented connectivity proves a shared sampling lattice and provisional
coverage is at most one third, each of the four signs receives a 70%-trimmed
forward/reverse Procrustes fit. That pairwise rule removed the historical last
eight medians above 0.5. The current method then reconciles forward/reverse
surface evidence and synchronizes the three Z2 sign coordinates over a
connected sparse surface-consensus graph. Its exact exhaustive-candidate
projection has mean/median pair median 0.05372/0.05288, worst 0.18061, macro
PCK@0.10 0.84806, and zero of 9,900 at or above 0.20. The analogous 4,970-pair
registered-SCAPE projection also has zero at or above 0.20. These thresholds
were developed after inspecting the registered datasets and are not holdout
leaderboard evidence.

On the eight registered-SMAL cows, the explicit 128-anchor schedule changes
only two harmonic charts. A complete 56-direction rerun has mean/median pair
median 0.08755/0.06281, worst 0.19373, macro PCK@0.10 0.58532, and zero pairs
at or above 0.20. The final charge/area guard was formed post-hoc on this panel;
it switches one direction and none of 722 severe-cycle registered-SCAPE
controls. Smoke and BeCoS remain unchanged because their low-coverage
comparisons are independently remeshed.

The separate direct-TOSCA artifact is older. Its graph construction summed two
face incidences per closed-mesh edge, so the declared exact ``0.5`` correction
must be applied to its distance summaries. Relative G improvements remain
valid, but its thresholded graph-PCK values are withdrawn because aggregate
summaries cannot recover corrected counts. This caveat does not apply to
Euclidean PCK or to the newer five-pair receipt. The PDF may be built with
``latexmk`` as shown on the reproduction page; unavailable benchmark claims
remain visibly pending rather than being filled with illustrative numbers.
