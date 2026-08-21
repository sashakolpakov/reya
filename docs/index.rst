REYA
====

Fast non-rigid correspondence is useful only when one can tell *why* it worked,
when it is about to fail, and what was included in a timing number. This site is
the assessment record for REYA. It contains the algorithm, assumptions,
stability argument, executable experiments, raw measurements, and known gaps.

The central calculation is small: balance each spherical area measure, compute
its weighted ``3 x 3`` inertia, and compare four proper rotations using 25
independent third- and fourth-order moment entries. No rotational grid search is
performed.

.. important::

   REYA now beats the authors' unmodified Möbius Registration pipeline on both
   public TOSCA wolf pairs tested: lower Euclidean and edge-geodesic error and
   about five times lower cold-pair wall time. This is a real complete-shape
   result, but it is one class with two targets—not a state-of-the-art claim.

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
   reproduce
   benchmark-plan

.. toctree::
   :maxdepth: 2
   :caption: Software and paper

   api
   manuscript
