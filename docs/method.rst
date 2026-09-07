Method in one page
==================

.. image:: _static/pipeline.svg
   :alt: REYA pipeline from a surface pair through certified spherical maps to a vertex correspondence
   :width: 100%

Inputs and output
-----------------

The native benchmark implementation accepts triangle meshes, warns about raw
topology defects, and attempts deterministic link normalization, boundary
completion, and compression-disc repair when requested. It returns a
density-aware target vertex for each original source vertex. Matching vertex
counts or connectivity are not required by the algorithm. The native optimizer
stores the exact sequence of projective flip factors, but the software does not
yet materialize their common refinement. Consequently the release benchmark is
a vertex-correspondence pipeline, not a certified map for every point inside
every original triangle.

Algorithm
---------

#. Compute a spherical discrete conformal map with the native Rivin--Penner
   optimizer. Vertex scale factors are optimized across intrinsic Delaunay
   cells; deterministic Ptolemy flips move every trial metric to its correct
   cell. Store every accepted flip factor and certify convergence, factor
   validity, convex spherical reconstruction, and finite exported coordinates.
#. Push normalized original surface area to the sphere as a continuous charge,
   approximated by a positive three-point rule on each triangle. This does not
   treat mesh vertices as equal-mass observations.
#. Move the conformal barycenter of each charge to the origin with a sequence
   of open-ball Möbius transformations. Retain that sequence analytically and
   evaluate it at vertices only after solving for the charge transform.
#. Diagonalize the weighted spherical inertia
   :math:`E=\int_{S^2}xx^\mathsf{T}\,d\mu(x)`.
#. Ordered eigenvectors leave four determinant-positive sign choices. Compare
   the four choices by symmetric mass coverage using 16,384 deterministic
   equal-mass samples of each triangle charge. An independent 8,192-sample
   evaluation detects quadrature instability. Third- and fourth-order moments
   provide a constant-size fallback when the fine coverage gap is at most
   0.04 and the moment gap is at least 0.009.
#. When the two charge resolutions disagree, an intrinsic edge-length
   diagnostic may choose between their two candidates only if at least one
   provisional vertex map has median absolute logarithmic edge distortion no
   greater than :math:`\log 2`. The preferred candidate must also improve that
   diagnostic by at least 0.01. Beyond the factor-of-two ceiling, or below the
   0.01 separation, a vertex map is too unreliable to overrule the finer
   continuous-charge integral.
#. Rotate the source spherical coordinates once. Query a k-d tree in sphere
   position plus one quarter of the standardized logarithmic conformal-density
   coordinate. This last operation produces the evaluated target vertex; it is
   not used to optimize a separate transform for each point.

Work and stored state
---------------------

.. list-table:: Cost by stage
   :header-rows: 1
   :widths: 24 20 20 36

   * - Stage
     - Time
     - Extra state
     - Dominant operation
   * - Möbius centering
     - :math:`O(qfI)`
     - :math:`O(qf)`
     - A few weighted first and second moments
   * - Inertia frame
     - :math:`O(n)`
     - :math:`O(1)`
     - One ``3 x 3`` symmetric eigendecomposition
   * - Four-candidate score
     - :math:`O(L\log L)` for fixed :math:`L`
     - :math:`O(L)`
     - Four symmetric charge-coverage queries at two fixed resolutions
   * - Vertex nearest-neighbour diagnostic
     - :math:`O(n\log m)`
     - :math:`O(m)`
     - Four sphere coordinates plus density features in a KD tree
   * - Factor receipt
     - Linear in the accepted flip sequence
     - Linear in the accepted flip sequence
     - Ptolemy factors and terminal intrinsic triangulation; no dense evaluator yet

What is genuinely new here
---------------------------

Möbius centering, Rivin--Penner discrete conformal maps, and spherical inertia
frames are established tools. REYA's contribution is their density-consistent
composition: continuous triangle-area charge fixes the Möbius gauge, a weighted
inertia frame replaces global :math:`SO(3)` correlation by four rotations, and
a deterministic charge comparison selects among them. The same conformal
density supplies a scalar coordinate for the final vertex query. Sphere-only
and density-aware vertex outputs are always reported separately. A dense,
tessellation-independent output remains future work until the stored factor
sequence has a common-refinement evaluator.
