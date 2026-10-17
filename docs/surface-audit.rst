Wide surface audit
==================

The public Surface Correspondence Benchmark installation contains 551 meshes
that can be read directly by REYA: 80 TOSCA, 71 SCAPE, and 400 SHREC'07
shapes.  ``audit_surface_collection.py`` inventories every mesh before any
repair or parameterization and checkpoints one checksum-bound record per
shape.  This is a coverage and failure-surface experiment.  It does not turn
same-collection meshes into correspondence pairs or claim accuracy without a
declared ground truth.

Topology inventory
------------------

The complete, non-overlapping raw-topology strata are:

.. list-table:: Raw topology of all 551 meshes
   :header-rows: 1

   * - Stratum
     - Meshes
     - Registered action
   * - Clean, closed genus zero
     - 357
     - Parameterize directly
   * - Disconnected vertex link or non-manifold surgery
     - 71
     - Prefix-preserving vertex-link split
   * - Boundary surgery
     - 64
     - Bounded centroid-fan completion
   * - Positive genus
     - 59
     - Genus-one cut-and-cap only when its registered limits pass
   * - Residual malformed
     - 0
     - Reject

All 71 vertex-link cases are SCAPE.  All 64 boundary cases are TOSCA.  SHREC
contains the 59 positive-genus shapes: 46 of genus one, four each of genus two
and three, three of genus four, and one each of genus five and six.  The full
receipt is ``surface_collection_topology_551.json``.

Certified parameterizations
---------------------------

The tested default path uses FLASH with eight deterministic anchor trials,
the registered 25% boundary-completion limit, and the topology adapters only
for their declared strata.

.. list-table:: Wide parameterization results
   :header-rows: 1

   * - Collection / stratum
     - Audited
     - Certified
     - Rejected
   * - TOSCA, all shapes
     - 80
     - 53
     - 27
   * - SCAPE, all shapes after link normalization
     - 71
     - 71
     - 0
   * - SHREC, complete initial pass
     - 400
     - 300
     - 100
   * - SHREC genus-one repair stratum
     - 46
     - 1
     - 45
   * - SHREC mesh 351 degenerate-face repair
     - 1
     - 1
     - 0

The TOSCA successes cover every cat (11/11), centaur (6/6), dog (9/9),
gorilla (4/4), horse (8/8), Victoria (12/12), and wolf (3/3).  David (0/7)
and Michael (0/20) pass bounded boundary completion but fail the spherical
face certificate.  CMCF also rejects all 27 at triangle collapse, so it is not
silently counted as a successful fallback.

The SCAPE result corrects an earlier audit-runner omission: the old pass
classified the disconnected links but never invoked REYA's existing repair.
The repaired run applies exactly one link normalization to every shape.  All
71 post-repair complexes are closed genus zero, preserve original coordinates
and indices as a prefix, and obtain certified FLASH maps.

In the initial SHREC pass, 300 shapes certify, 40 clean genus-zero shapes fail
the FLASH spherical-face certificate, 59 positive-genus shapes are rejected
before parameterization, and mesh 351 is rejected for five scale-aware
zero-area triangles.
CMCF also collapses on all 40 clean FLASH failures.  A separate bounded repair
run covers all 46 genus-one shapes: shape 5 passes; 41 exceed the 64-edge
generator-cycle limit and four exceed the 10% cut-boundary limit.  Raising
only the resolution-dependent cycle cap to 256 does not rescue them: all 45
still require a cut boundary larger than 10% of :math:`\sqrt{A}`.  Their
required fractions range from 0.457 to 5.081, with median 2.579, so the
geometric safety bound is retained.  Genus two and higher are outside the
registered adapter and remain explicit rejections.

Mesh 351 is a distinct geometric-degeneracy case, not a topology failure.  A
deterministic local adapter flips one incident edge for each of its five
collapsed triangles.  Every alternative diagonal is absent from the original
edge set, both replacement triangles must clear the same scale-aware area
gate as the parameterizer, and the new-to-old diagonal ratio is capped at
2.5.  The checked run preserves all 5,192 vertex coordinates and indices and
all 10,380 face rows; its five observed ratios range from 1.227 to 2.081.
FLASH then certifies the repaired sphere.  The adapter fails closed when more
than eight flips are required or no bounded legal flip exists.

Combining the non-overlapping successful paths gives 426 certified spherical
maps out of 551 meshes (77.3%).  That composite count consists of 53 TOSCA,
71 SCAPE, and 302 SHREC shapes; it is not a correspondence-accuracy score.
The 125 remaining rejections comprise 67 spherical-chart/certificate failures
and 58 positive-genus meshes outside the registered geometric safety policy.
The checked receipts preserve every individual pass, repair, and rejection:

* ``surface_collection_tosca_flash_80.json``
* ``surface_collection_tosca_cmcf_failures_27.json``
* ``surface_collection_scape_repaired_flash_71.json``
* ``surface_collection_shrec_flash_400.json``
* ``surface_collection_shrec_cmcf_failures_40.json``
* ``surface_collection_shrec_genus1_repair_46.json``
* ``surface_collection_shrec_genus1_cycle256_46.json``
* ``surface_collection_shrec351_degenerate_repair.json``

Memory policy
-------------

Parameterization runs use at most two worker processes, with BLAS, OpenMP,
Accelerate, and NumExpr each pinned to one numerical thread.  The JSONL
checkpoint is flushed after every mesh and can recover a truncated final row.
No surface family overlaps another heavy benchmark family.  During these runs
macOS reported zero swap-ins, zero swap-outs, and zero throttled pages.
