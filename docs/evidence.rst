Measured evidence
=================

All plots and tables on this page are generated from JSON files in ``docs/_data``.
Run ``python benchmarks/make_docs_assets.py`` to regenerate them.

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
   * - Better complete-shape correspondence
     - None yet
     - Open
     - FAUST, SCAPE, TOSCA, SHREC'20
   * - State of the art
     - None yet
     - Not claimed
     - Current baselines and full benchmark protocol

