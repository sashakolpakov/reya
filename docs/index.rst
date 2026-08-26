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
   remain passing. Ambiguous sign branches are re-scored only when the initial
   nearest-charge margin is at most ``1e-3``.

.. important::

   The official BeCoS F2F protocol is now executable and has a checked
   reference-matrix receipt for its two fully public test pairs. Both complete
   without rejection; robust-heat AUC is 92.4717 and 92.2996 (macro 92.3856).
   The matched no-refinement macro is 68.0578 because pair 120 selects the
   wrong sign branch before ambiguity-triggered re-scoring.
   This is 2 of 142, both same-family Victoria pairs, so it is evidence that
   the pipeline runs—not a ranking against the paper's full aggregate.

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
   becos
   reproduce
   benchmark-plan

.. toctree::
   :maxdepth: 2
   :caption: Software and paper

   api
   manuscript
