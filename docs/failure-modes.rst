Failure modes are part of the result
====================================

REYA does not turn every closed mesh pair into a trustworthy correspondence.
It returns diagnostics for the assumptions the analysis needs and raises an
error when the discrete map violates its safety contract.

.. list-table:: Observable conditions
   :header-rows: 1
   :widths: 18 23 27 32

   * - Quantity
     - Meaning
     - Warning sign
     - Consequence
   * - :math:`\kappa`
     - Smallest centering-Jacobian eigenvalue
     - Close to zero
     - Möbius center is sensitive to mass perturbation
   * - :math:`\gamma`
     - Smallest relative inertia eigengap
     - Close to zero
     - Principal axes are unstable or non-identifiable
   * - :math:`\rho`
     - Best-to-second candidate score margin
     - Comparable to score perturbation
     - The sign choice can change
   * - Minimum spherical face area
     - Local injectivity certificate
     - Zero or negative
     - Collapsed or flipped parameterization
   * - Total spherical area
     - Degree-one coverage check
     - Not :math:`4\pi`
     - Hole, overlap, or repeated coverage

.. list-table:: Scope decisions
   :header-rows: 1
   :widths: 25 22 53

   * - Input condition
     - Current behavior
     - Reason
   * - Boundary or partial surface
     - Reject
     - Sphere uniformization needs an explicit completion policy
   * - Nonzero genus
     - Reject
     - The residual conformal group and canonical domain change
   * - Exact bilateral or rotational symmetry
     - Report ambiguity
     - No intrinsic method can select an unmarked symmetric copy
   * - Near-isotropic inertia
     - Reject by default
     - Four sign candidates no longer cover axis permutations reliably
   * - Point cloud without connectivity
     - Not accepted yet
     - A topology-preserving spherical map must first be constructed

The practical CMCF backend checks its output but does not prove global
injectivity before computation. A CEPS-style discrete conformal backend is the
planned route to a construction-level bijectivity guarantee.

