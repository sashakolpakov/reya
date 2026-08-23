Failure modes are part of the result
====================================

REYA does not turn every closed mesh pair into a trustworthy correspondence.
It returns diagnostics for the assumptions the analysis needs and raises an
error when the discrete map violates its safety contract.

The spherical triangulation is certified *before* hyperbolic centering.
Centering is stored as an analytic composition of Möbius diffeomorphisms and
evaluated at requested points. REYA does not connect the transformed endpoints
with new great-circle edges: a Möbius map sends a great circle to a circle, not
generally to another great circle. The inverse analytic composition maps
surface-transfer queries back to the certified pre-centering triangulation.
This distinction removes representation-induced flips without weakening the
pre-centering face certificate.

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
     - Local injectivity and compression diagnostic
     - Zero/negative, or extremely small positive values
     - Collapse/flip, or an ill-conditioned but still injective chart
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
     - Reject by default; opt-in small-loop cap
     - Completion changes the domain and must be bounded, recorded, and certified
   * - Nonzero genus
     - Core rejects; smoke runner records ``compress_handles`` as unsupported
     - The residual conformal group and canonical domain change, so repair must be explicit
   * - Vertex-link or non-manifold defect
     - Core rejects; smoke runner records ``normalize_vertex_links`` as unsupported
     - Changing connectivity must preserve and report the benchmark label map
   * - Exact bilateral or rotational symmetry
     - Report ambiguity
     - No intrinsic method can select an unmarked symmetric copy
   * - Near-isotropic inertia
     - Reject by default
     - Four sign candidates no longer cover axis permutations reliably
   * - Point cloud without connectivity
     - Not accepted yet
     - A topology-preserving spherical map must first be constructed

The default FLASH backend first uses the standard cotangent initializer and
retries well-shaped anchor faces deterministically. If that chart collapses,
it makes one registered retry with positive mean-value weights, whose discrete
maximum principle avoids negative harmonic weights. The fallback does not
weaken the output contract. The CMCF backend is retained as an explicit
ablation. Neither proves global
injectivity before computation. REYA therefore accepts only a facewise
orientation-consistent map with total signed area :math:`4\pi`. TOSCA wolf is
an important edge case: all faces remain positive, but the minimum area is only
about :math:`3\times10^{-16}`. The package records this severe compression
instead of calling it either a collapse or a healthy chart. A globally
bijective discrete conformal backend remains the route to a construction-level
guarantee.

The default conformal centroid uses three positive quadrature points per
triangle, weighted by original triangle area. Seven-point quadrature is an
available convergence check and vertex lumping is retained as an ablation.
All determine one global transform and then evaluate it at vertices; none can
unfold an invalid pre-centering parameterization.

``cap_boundary_loops`` is deliberately separate from parameterization. It
refuses non-manifold edges, accepts only disjoint oriented loops, bounds total
boundary length by :math:`\sqrt{A}` and edge count, adds one recorded centroid
fan per loop, and reruns the closed-genus-zero check. Passing this topology gate
does not imply the subsequent spherical map will pass; the high-resolution
TOSCA audit demonstrates that distinction.

The hash-pinned five-pair production smoke receipt makes the current blockers
concrete. SHREC07 5--6 rejects at source topology repair because
``compress_handles`` is unavailable, and SCAPE mesh000--mesh001 rejects because
``normalize_vertex_links`` is unavailable. TOSCA cat0--cat1 successfully caps
both endpoints without renumbering original vertices, but source FLASH then
rejects both the cotangent and positive mean-value initializers. Consequently
only the two wolf pairs complete, even though both of those completed rows pass
their quality gates; the aggregate panel remains ``passed=false``.
