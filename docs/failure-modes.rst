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
     - Core rejects; opt-in runner compresses one bounded, recorded handle
     - The residual conformal group and canonical domain change, so the tree--cotree cut and caps must be explicit
   * - Vertex-link or non-manifold defect
     - Core rejects; opt-in runner splits bounded disconnected cyclic links
     - Changing connectivity must retain raw IDs and report the repaired-to-raw map
   * - Isolated zero-area input triangle
     - Core rejects; opt-in collection runner tries at most eight bounded legal edge flips
     - Every replacement must clear the same area gate, preserve all vertex IDs and face count, and rerun the topology certificate
   * - Exact bilateral or rotational symmetry
     - Report ambiguity
     - No intrinsic method can select an unmarked symmetric copy
   * - Near-isotropic inertia
     - Reject by default
     - Four sign candidates no longer cover axis permutations reliably
   * - Point cloud without connectivity
     - Use :doc:`point-clouds`
     - Ambient alignment needs no surface. It provides no surface topology certificate.

The default FLASH backend first uses the standard cotangent initializer and
retries well-shaped anchor faces deterministically. It searches registered
fixed fractions 0.1, 0.2, 0.5, and 0.6 first; fractions 0.7 and 0.8 are a
separate last-resort stage and cannot replace a result accepted by the earlier
schedule. If the cotangent chart fails, the same staged search uses positive
mean-value weights, whose discrete maximum principle avoids negative harmonic
weights. A translated triple-product predicate avoids cancellation when
certifying nearly coincident spherical vertices. These fallbacks do not weaken
the output contract. An opt-in ``flash_fallback_anchor_trials`` budget searches
additional mean-value anchors only after the eight-anchor result is harmonic;
the production default remains eight. In the registered-FAUST diagnostic,
32 anchors replace all eight harmonic charts by corrected charts, but the same
setting lowers available-ten-row BeCoS macro AUC from 89.9925 to 80.4298.
Correction status alone is therefore not a safe cross-dataset quality rule.
The registered-FAUST runner combines the 32-anchor schedule with a strict
shared-connectivity dispatch rule. A provisional map covering at most one
third of target vertices activates equal forward/reverse Procrustes refinement
and dense two-cycle selection over all four signs. That guarded pairwise rule
was the first stage to remove the historical final 8/9,900 medians above 0.5.
The current pairwise surface checks, conservative forward/reverse consensus,
and sparse collection synchronization go further. An exact projection of all
exhaustively evaluated retained branches through the public API has mean/
median pair median 0.05372/0.05288, worst 0.18061, macro PCK@0.10 0.84806,
and zero of 9,900 pairs at or above 0.20. Registered SCAPE likewise has zero of
4,970 at or above 0.20 (worst 0.16919). These are post-exposure common-template
stress tests, not remeshing or leaderboard evidence.

The registered-SMAL runner explicitly searches 128 fallback anchors and is not
the library default. It finds corrected charts for two of eight cows. After
the narrow post-hoc charge/area sign guard, all 56 directions complete with
worst pair median 0.19373 and zero at or above 0.20; 19 remain at or above 0.10
and six at or above 0.15. SHREC smoke and all ten available BeCoS rows have
independently remeshed triangulations and remain exactly on the eight-anchor
continuous-charge path. Their fresh metrics are unchanged.
The CMCF backend is retained as an explicit ablation.
Neither proves global
injectivity before computation. REYA therefore accepts only a facewise
orientation-consistent map with total signed area :math:`4\pi`. TOSCA wolf is
an important edge case: all faces remain positive, but the minimum area is only
about :math:`2\times10^{-16}`. The cat receipt is more extreme, with minima of
order :math:`10^{-24}`. The package records this severe compression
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
does not imply the subsequent spherical map will pass. The handle and
vertex-link adapters follow the same boundary: they preserve every raw vertex
as an exact array prefix, append duplicates or cap centers, and rerun topology
checks, but coincident cut seams and synthetic disks are not certificates of an
embedded geometric reconstruction.

The hash-pinned five-pair v2 production receipt completes all five rows and
reports ``passed=true``. SHREC07 uses the bounded handle adapter, both SCAPE
meshes use the vertex-link split, and both cat meshes use boundary caps before
certified FLASH maps. That aggregate statement has narrow semantics: the two
wolf rows have registered accuracy gates, while SHREC07, SCAPE, and cat have
post-hoc ``software_no_regression`` alarms. Passing the latter catches rollback
but is not a scientific accuracy success. Cat's continuous transfer locates all
27,896 repaired queries, but metrics use only the 27,894 original ground-truth
queries; appended cap centers cannot improve the reported population by adding
unevaluated cases.

The earlier three-iteration review's weighted-residual excision was not safe:
it improved cat but regressed SHREC. The production replacement is narrower
and label-free. It retains the 70% of provisional vertex pairs with the lowest
standardized log-density residual, and fits one proper rotation. Only an
initial candidate margin at or below ``1e-3`` triggers four-branch refinement
and continuous original-area charge selection. A wider four-branch audit
through ``5e-3`` first requires a robust angular ratio at most 0.75, then
applies the pure-spherical cycle criterion among eligible alternatives.
In the current five-pair rerun
it improves cat median E/PCK@0.10 from
0.10178/0.4901 to 0.08016/0.62644 without the SHREC regression. This corrects a
global spherical gauge; it still cannot infer a locally missing semantic match.
