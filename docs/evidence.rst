Measured evidence
=================

All plots and tables on this page are generated from JSON files in ``docs/_data``.
Run ``python benchmarks/make_docs_assets.py`` to regenerate them.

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

The density-aware map cuts median Euclidean error by 5.2x and 3.3x on the two
pairs, and cuts median edge-geodesic error by 5.4x and 3.3x. In this rerun,
cold-pair wall time is 4.2--4.3x lower. The sphere-only and smooth ablations lose on the harder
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

None of the fourteen high-resolution poses passes the final facewise spherical
certificate. Cotangent FLASH and its positive mean-value fallback either
collapse a pole-chart face numerically or return an orientation reversal. We
therefore report no correspondence numbers for these pairs. This is stricter
than accepting a finite array: on centaur0, for example, the unmodified
Möbius Registration ``SphereMap`` writes a unit-sphere array with 1,329
nonpositive spherical faces (minimum signed area
:math:`-7.39\times10^{-9}`), despite its summary reporting zero overlaps.

The official TUM ``null`` challenge remeshes were audited separately. They
provide canonical labels but are not interchangeable with the originals:
their triangulations differ and their labels map to the high-resolution
meshes. The sampled cat remesh has 60 boundary and 12 non-manifold edges, so
REYA rejects it before completion. These negative results identify the present
bottleneck—a globally bijective high-resolution spherical uniformizer—without
contaminating the valid wolf comparison.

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
   * - High-resolution TOSCA input scope
     - ``tosca_scope_audit.json``
     - Seven-family fail-closed audit
     - Certified high-resolution uniformizer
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
