Method in one page
==================

.. image:: _static/pipeline.svg
   :alt: REYA pipeline from a surface pair through spherical maps to a dense transfer
   :width: 100%

Inputs and output
-----------------

The current implementation accepts two connected, closed, genus-zero triangle
meshes. It returns two complementary outputs: a density-aware target vertex for
each source vertex, and a smooth target-surface location represented by a face
and barycentric coordinates. Matching vertex counts or connectivity are not
required by the algorithm.

Benchmark preprocessing boundary
--------------------------------

The hash-pinned Full REYA smoke runner may receive raw benchmark meshes outside
that core domain, but it does not silently relax the domain contract. Its
manifest declares the exact preprocessing operation required for each stratum,
records topology before and after any operation, and preserves original vertex
IDs needed by ground truth. On current main, only ``cap_boundaries`` is
implemented. ``compress_handles`` and ``normalize_vertex_links`` fail closed as
unsupported operations. A successful cap is only a topology transition, not a
parameterization certificate: the high-resolution cat pair caps both endpoints
and still stops when source FLASH uniformization fails.

Algorithm
---------

#. Compute a spherical conformal map. The default is the linear FLASH
   construction with deterministic anchor retries. It tries cotangent weights,
   then a positive mean-value initializer only if the first chart fails; CMCF
   remains available for ablation. Reject any result with a flipped,
   collapsed, uncovered, or multiply covered spherical triangle.
#. Push normalized original surface area to the sphere as a continuous charge,
   approximated by a positive three-point rule on each triangle. This does not
   treat mesh vertices as equal-mass observations.
#. Move the conformal barycenter of each charge to the origin with a sequence
   of open-ball Möbius transformations. Retain that sequence analytically and
   evaluate it at vertices only after solving for the charge transform.
#. Diagonalize the weighted spherical inertia
   :math:`E=\int_{S^2}xx^\mathsf{T}\,d\mu(x)`.
#. Ordered eigenvectors leave four determinant-positive sign choices. Compare
   those four choices using weighted moments of orders three and four.
#. Rotate the source spherical map. For a pointwise map, query a KD tree in
   ``(sphere position, standardized log conformal density)``. In parallel,
   apply the inverse target Möbius composition, then locate every direction in
   the certified pre-centering target triangulation to obtain a smooth
   barycentric transfer. This avoids replacing curved Möbius-image edges by
   straight great-circle edges.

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
     - :math:`O(n)`
     - :math:`O(1)` after reduction
     - 10 cubic and 15 quartic symmetric moments
   * - Vertex nearest-neighbour diagnostic
     - :math:`O(n\log m)`
     - :math:`O(m)`
     - Four sphere coordinates plus density features in a KD tree
   * - Surface transfer
     - Expected :math:`O(n\log m)`
     - :math:`O(m)`
     - Face-center tree plus adjacency walks

What is genuinely new here
---------------------------

Möbius centering, FLASH, and spherical conformal maps are established tools.
REYA's contribution is the E-Init-style replacement of global :math:`SO(3)`
correlation by a weighted inertia frame and four constant-size signatures. The
same pushed-forward area measure supplies a scalar log-density coordinate for
the final pointwise query. Both the sphere-only and density-aware outputs are
reported in the ablations, alongside the smooth tessellation-independent map.
