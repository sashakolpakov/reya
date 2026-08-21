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
     - Area quadrature and spherical face certificates
     - ``reya/parameterization.py``
   * - Dense transfer
     - Spherical face location and barycentric interpolation
     - ``reya/transfer.py``
   * - Efficiency
     - Four candidates and 25 independent moment entries
     - ``benchmark_core.py`` and ``benchmark_crane.py``

The PDF may be built with ``latexmk`` as shown on the reproduction page. Tables
whose complete benchmark data are not yet available remain visibly marked as
pending; they are not filled with illustrative numbers.

