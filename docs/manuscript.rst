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
     - Exact-prefix boundary caps, link splits, and tree--cotree handle compression
     - ``reya/completion.py`` and ``reya/topology_repair.py``
   * - Efficiency
     - Four candidates and 25 independent moment entries
     - ``benchmark_core.py`` and ``benchmark_crane.py``
   * - Complete-shape result
     - Density-aware pointwise map and smooth transfer
     - ``benchmark_tosca_wolf.py`` and ``tosca_wolf.json``
   * - Broad production smoke protocol
     - Hash-pinned preprocessing, uniformization, registration, and gated evaluation
     - ``benchmark_full_reya.py`` and ``full_reya_smoke_v1.json``
   * - Per-query audit layer
     - Ordered predictions, E/G errors, and continuous face/barycentric transfer
     - ``query_details/<run-key>/*.query-details-v1.npz``

The checked broad receipt completes all five production-smoke rows and reports
``passed=true``. Its meaning is deliberately narrow: the two wolf accuracy
gates pass, while SHREC07, SCAPE, and cat contribute ungated coverage
measurements. Exact-prefix adapters preserve raw evaluation IDs but certify a
topology transition rather than an embedded reconstruction. For cat, the
continuous transfer covers all 27,896 repaired vertices while reported metrics
use the 27,894 original queries. The authoritative commit-``1a7103d`` receipt
uses unique undirected edge weights, takes 302.3550 seconds including input
verification, and binds five schema-validated sidecars beneath run key
``29cb813424e05fd73bbab946d4b4d8d04591a55c863cbab21fc8689e3db00731``.

The separate direct-TOSCA artifact is older. Its graph construction summed two
face incidences per closed-mesh edge, so the declared exact ``0.5`` correction
must be applied to its distance summaries. Relative G improvements remain
valid, but its thresholded graph-PCK values are withdrawn because aggregate
summaries cannot recover corrected counts. This caveat does not apply to
Euclidean PCK or to the newer five-pair receipt. The PDF may be built with
``latexmk`` as shown on the reproduction page; unavailable benchmark claims
remain visibly pending rather than being filled with illustrative numbers.
