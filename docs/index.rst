REYA
====

Fast non-rigid correspondence is useful only when one can tell *why* it worked,
when it is about to fail, and what was included in a timing number. This site is
the assessment record for REYA. It contains the algorithm, assumptions,
stability argument, executable experiments, raw measurements, and known gaps.

The central calculation is small: balance each spherical area measure, compute
its weighted ``3 x 3`` inertia, and compare four proper rotations. The
production high-level path uses symmetric nearest-charge mismatch in
sphere-plus-log-density space; 25 independent third- and fourth-order moments
remain auditable diagnostics. No rotational grid search is performed.

.. important::

   A hash-pinned five-pair Full REYA smoke panel now exercises the production
   Python pipeline on TOSCA, SHREC07, and SCAPE inputs. The checked Stage 3
   receipt completes all five pairs with no rejection and reports
   ``passed=true``. The two wolf rows pass registered accuracy gates. SHREC07,
   SCAPE, and cat pass versioned post-hoc software no-regression alarms; those
   checks catch rollback but are not scientific accuracy claims. Nearest-charge
   sign selection fixes the prior SCAPE mismatch. Deterministic, exact-prefix
   topology adapters make every repair explicit and auditable. The checked run
   also retains one schema-validated, checksummed query sidecar per pair under
   its run key.

   The current label-free residual-rotation pass has also completed the same
   five-pair gate: cat median E/PCK@.10 improve from 0.10178/0.49014 to
   0.08016/0.62644, SHREC improves to 0.08768/0.63889, and all existing gates
   remain passing. The current aggregate is ``full_reya_smoke_v3.json`` under
   run key ``0575c2699443``; the frozen v2 sidecars remain the detailed
   per-query audit. A margin at most ``1e-3`` activates all-four continuous-
   charge selection; a wider audit through ``5e-3`` first requires a robust
   angular improvement of at least 25% and then applies the pure-spherical
   cycle criterion among eligible alternatives.

.. important::

   The complete 9,900-pair registered-FAUST failure study now closes the sign
   tail. After the shared-template fallback-32 chart search, an observable
   common-connectivity guard activates symmetric forward/reverse Procrustes
   refinement only when provisional target coverage is at most one third.
   Dense two-cycle selection resolves the final 8 catastrophic pairs, creates
   none among all 426 triggered controls, lowers worst pair median from 0.9310
   to 0.3184, and raises macro PCK@.10 from 0.71982 to 0.72110. A fresh smoke
   run passes unchanged; all 10 available BeCoS remeshes are ineligible and
   reproduce their full PCK curves exactly. This is a registered-template
   result, not a general state-of-the-art claim.

.. important::

   The official BeCoS F2F protocol now has a checked reference-matrix receipt
   for all ten test rows constructible from installed TOSCA, SCAPE, KIDS, and
   supplied FAUST and registered-SMAL cow inputs. All 10/10 complete without
   rejection at macro AUC 89.9925. The wider branch audit raises the
   corresponding diagnostic from 76.5356, but its thresholds were chosen after
   inspecting test rows.
   The result is therefore post-hoc, not a ranking against the paper's complete
   split. All remaining 132 official rows require missing DT4D inputs.

.. important::

   REYA now beats the authors' unmodified Möbius Registration pipeline on both
   public TOSCA wolf pairs tested: lower Euclidean and edge-geodesic error and
   3.4--4.2 times lower cold-pair wall time. This is a real complete-shape
   result, but it is one class with two targets—not a state-of-the-art claim.
   Current graph distances use one copy of each undirected target edge. The
   legacy direct-TOSCA artifact predates that deduplication, so its declared
   exact factor ``0.5`` is applied to distance summaries and its unrecoverable
   thresholded graph-PCK values are withdrawn.

.. important::

   The checked engineering campaign now contains 124 controlled
   parameterization runs and 60 known-index correspondence runs. It locates
   backend and deformation breakpoints, and it verifies that continuous charge
   centering removes representation artifacts but cannot repair a fold that
   precedes centering.

.. important::

   A separate wide audit now inventories all 551 installed TOSCA, SCAPE, and
   SHREC'07 meshes. Under the explicit repair and certificate policy, 425
   obtain certified spherical maps: 53/80 TOSCA, 71/71 SCAPE, and 301/400
   SHREC. Every failure remains a checked record; this is parameterization
   coverage, not correspondence accuracy.

.. toctree::
   :maxdepth: 2
   :caption: Method

   method
   theory
   failure-modes

.. toctree::
   :maxdepth: 2
   :caption: Evidence

   evidence
   faust
   surface-audit
   becos
   reproduce
   benchmark-plan

.. toctree::
   :maxdepth: 2
   :caption: Software and paper

   api
   manuscript
