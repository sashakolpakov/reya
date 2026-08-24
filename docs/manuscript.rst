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

The checked broad receipt completes all five production-smoke rows and reports
``passed=true``. Its meaning is deliberately narrow: the two wolf accuracy
gates pass, while SHREC07, SCAPE, and cat contribute ungated coverage
measurements. Exact-prefix adapters preserve raw evaluation IDs but certify a
topology transition rather than an embedded reconstruction. For cat, the
continuous transfer covers all 27,896 repaired vertices while reported metrics
use the 27,894 original queries. The PDF may be built with ``latexmk`` as shown
on the reproduction page; unavailable benchmark claims remain visibly pending
rather than being filled with illustrative numbers.
