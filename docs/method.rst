Method in one page
==================

.. image:: _static/pipeline.svg
   :alt: REYA pipeline from a surface pair through spherical maps to a dense transfer
   :width: 100%

Inputs and output
-----------------

The current implementation accepts two connected, closed, genus-zero triangle
meshes. It returns a source-vertex location on the target *surface*: a target
face and three barycentric coordinates. Matching vertex counts or connectivity
are not required.

Algorithm
---------

#. Uniformize each surface on the sphere and reject a map with a flipped,
   collapsed, uncovered, or multiply covered spherical triangle.
#. Push normalized original surface area to the sphere. This keeps the method
   invariant to sampling density in the continuum limit.
#. Move the conformal barycenter of each measure to the origin with an
   open-ball Möbius transformation.
#. Diagonalize the weighted spherical inertia
   :math:`E=\int_{S^2}xx^\mathsf{T}\,d\mu(x)`.
#. Ordered eigenvectors leave four determinant-positive sign choices. Compare
   those four choices using weighted moments of orders three and four.
#. Rotate the source spherical map, locate every direction in the target
   spherical triangulation, and transfer it with barycentric coordinates.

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
     - :math:`O(nI)`
     - :math:`O(n)`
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
     - Optional KD tree
   * - Surface transfer
     - Expected :math:`O(n\log m)`
     - :math:`O(m)`
     - Face-center tree plus adjacency walks

What is genuinely new here
---------------------------

Möbius centering and spherical conformal maps are established tools. REYA's
contribution is the E-Init-style replacement of global :math:`SO(3)`
correlation by a weighted inertia frame and four constant-size signatures,
together with observable conditioning quantities and tessellation-independent
surface transfer.

