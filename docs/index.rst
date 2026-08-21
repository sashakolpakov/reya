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

   The same-machine residual-rotation benchmark is a real positive result. The
   complete-shape benchmark campaign is not finished, so this package does not
   yet claim state of the art dense correspondence.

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

