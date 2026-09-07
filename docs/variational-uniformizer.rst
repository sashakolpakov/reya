The production spherical uniformizer
=====================================

This page is the implementation contract for the uniformizer that REYA needs.
It replaces the pole-chart construction as the intended production method.
The pole-chart and conformalized mean-curvature-flow implementations remain
available only as measured baselines.

What is continuous and what is discrete
---------------------------------------

The mathematical input is an oriented genus-zero surface with metric ``g`` and
a positive density ``rho dA``. A triangle mesh is a numerical representation
of that surface. Its vertices are neither charges nor correspondence samples.

The computation has two logically separate parts.

#. **Uniformization.** Construct an orientation-preserving discrete conformal
   homeomorphism ``f`` from the input surface to a convex polyhedron inscribed
   in the unit sphere. The surface metric fixes this map up to a Möbius
   transformation.
#. **Density gauge.** Push the continuous charge forward,

   .. math::

      \mu=f_{\#}(\rho\,dA),

   and choose the unique hyperbolic translation ``T_a`` satisfying

   .. math::

      \int_{S^2} T_a(x)\,d\mu(x)=0.

The first part prevents folds. The second part selects a canonical member of
the Möbius family. Hyperbolic centering cannot repair a fold introduced by a
failed uniformizer.

Rivin--Springborn variational construction
------------------------------------------

Let ``l_ij`` be an intrinsic edge length and let ``u_i`` be a logarithmic
vertex scale factor. The conformally changed length is

.. math::

   \widetilde l_{ij}=\exp((u_i+u_j)/2)l_{ij}.

Scaled lengths are allowed to cross a Euclidean triangle inequality during
optimization. They remain valid Penner coordinates of a decorated hyperbolic
surface. Whenever an edge ceases to be intrinsically Delaunay, it is flipped
and the other diagonal is assigned by Ptolemy's relation

.. math::

   l_e l_f=l_a l_c+l_b l_d.

This is not optional mesh cleanup. It is what makes the objective a globally
defined convex function across changing triangulations.

.. image:: _static/penner_flip.svg
   :alt: A quadrilateral whose fourth vertex lies inside the neighboring circumcircle, followed by the forced Delaunay diagonal flip and Ptolemy relation
   :width: 96%

The left panel is the ordinary Euclidean picture behind the test. The old
diagonal joins ``A`` to ``C``. Because ``D`` lies inside the circle through
``A``, ``B``, and ``C``, the two angles opposite that diagonal sum to more than
:math:`\pi`. The diagonal is therefore illegal in the Delaunay cell. There is
only one alternative diagonal, ``B`` to ``D``; Ptolemy's relation gives its
positive coordinate. No random proposal, acceptance temperature, or search
tree is involved.

For a Euclidean triangle with logarithmic side lengths ``x_1, x_2, x_3`` and
opposite angles ``alpha_1, alpha_2, alpha_3``, define

.. math::

   F(x_1,x_2,x_3)=\sum_{j=1}^3
   \left(\alpha_jx_j+\Lambda(\alpha_j)\right),
   \qquad
   \Lambda(\alpha)=-\int_0^\alpha\log|2\sin t|\,dt.

Milnor's Lobachevsky function ``Lambda`` is the ideal-tetrahedron volume term.
Its derivative makes the gradient of the complete objective an angle defect;
its Hessian is the intrinsic cotangent Laplacian. Springborn's spherical
construction distinguishes one vertex at infinity and minimizes the resulting
convex, bound-constrained objective in the remaining ``n-1`` scale variables.
The bounds keep finite horocycles disjoint from the distinguished horocycle.

.. image:: _static/penner_cells.svg
   :alt: One convex Rivin-Springborn energy crossing several Penner triangulation cells through deterministic Ptolemy walls
   :width: 92%

Each labeled interval is a coordinate chart in which one triangulation is
intrinsically Delaunay. A Newton trial determines a metric first. The signs of
the Delaunay predicates then determine which walls that metric has crossed and
which diagonals must be replaced. Thus the optimizer follows one convex energy
through an atlas of Penner cells. It is not solving a separate nonconvex
optimization problem for every combinatorial triangulation.

At every objective, gradient, or Hessian evaluation the implementation must:

#. apply the proposed scale factors to the current Penner coordinates;
#. perform Ptolemy flips until the intrinsic Delaunay inequalities hold;
#. evaluate the ideal-simplex volume objective on that Delaunay cell;
#. return angle-defect gradients and the positive semidefinite cotangent
   Hessian; and
#. retain enough transition information to evaluate the final projective map
   inside every original triangle.

The final item is essential. Merely joining the final positions of original
vertices does not reproduce the discrete conformal map after edge flips.

The native output now records that map as a version-8 factorization. Its receipt
contains the normalized input mesh, every accepted diagonal change, the five
neighboring logarithmic lambda lengths for each change, corrected final
logarithmic vertex scales, the terminal intrinsic mesh, the common-refinement
cells, a hash-bound binary512 universal carrier, and the canonical Möbius
translation. The dense evaluator locates barycentric input points in those
cells and evaluates the paired target rays. Straight endpoint chords remain a
diagnostic and are not substituted for that map.

Native optimizer corrections
----------------------------

The all-mesh audit found independent numerical defects in the first
native implementation. They are recorded here because a final pass count
without the mechanisms would not be reproducible.

* The Penner--Rivin Delaunay predicate was evaluated as six ordinary
  exponentials. It is now evaluated by signed logarithmic summation and
  normalized to ``[-1,1]``. Only its sign determines the diagonal.
* A predicate query formerly trial-flipped an edge and then flipped it back.
  Repeated nominally read-only queries accumulated coordinate drift. The
  implementation now uses the theorem that the predicate changes sign under
  the Ptolemy transition and performs only accepted flips.
* The default queue limit of one hundred times the edge count was not a
  mathematical failure condition. Shape Retrieval Contest mesh 10 requires
  7,047,940 deterministic flips in its puncture-bound construction. The
  expanded guard is only protection against a programming loop; the actual
  flip count remains in the certificate.
* The cotangent Hessian was smaller than the numerical derivative of the
  angle-defect gradient by exactly a factor of two. With
  ``l_ij(u)=exp((u_i+u_j)/2)l_ij``, the off-diagonal edge weight is one half of
  the sum of the two opposite cotangents. A diagnostic finite-difference mode
  checks this identity on five unconstrained variables.
* The final puncture cleanup could bypass the degree-one-edge guard in the
  Delaunay queue and create a collapsed self-edge transition. The guard now
  belongs to the flip primitive, so every caller enforces it.
* The puncture-bound constructor incorrectly required every incident lambda
  length at a vertex to be equal within a fixed tolerance. Penner coordinates
  impose no such equality. The admissible vertex bound is governed by the
  smallest incident horocycle distance, so the implementation now uses that
  minimum and does not reject an irregular but valid star. This correction
  turns the formerly rejected Shape Retrieval Contest mesh 143 into a fully
  certified run with 6,026 valid flip transitions and maximum
  Karush--Kuhn--Tucker residual :math:`1.42\times10^{-14}`.
* Expanding ``old quantity - flipped quantity`` into twelve signed terms was
  tested and rejected: it slowed convergence through cancellation. The
  Ptolemy identity makes the flipped quantity exactly the negative of the old
  one, so the stable six-term sign is already the complete deterministic
  decision.

The continuous center had a separate cancellation defect. Evaluating the
boundary action through ``p+c`` loses precision when a concentrated charge
puts ``c`` near the antipode of ``p``. REYA now evaluates the equivalent form

.. math::

   \eta_c(p)=\frac{(1-\lVert c\rVert^2)p+
   2(1+\langle p,c\rangle)c}
   {1+2\langle p,c\rangle+\lVert c\rVert^2}

with extended-precision intermediates. On Shape Retrieval Contest mesh 10,
the former iteration stalled at ``2.65e-8``; the corrected action reaches
``7.60e-13`` for the same three-point charge.

Compression-disc topology repair
--------------------------------

Positive genus is not silently declared eligible for a sphere. With
``--compress-handles``, REYA computes a deterministic tree--cotree homology
basis, chooses the shortest nonseparating generator, cuts it by a corner-level
union--find, duplicates the seam vertices, and caps the two resulting boundary
loops. Each cut raises Euler characteristic by exactly two. The construction
is repeated until the repaired mesh has Euler characteristic two.

The cut changes topology and is therefore recorded separately from ordinary
uniformizer success. No physical triangle is deleted or counted twice: seam
copies retain the same positions, while artificial compression caps are
excluded from the continuous density. The authoritative native regression
exercises both boundary capping and torus handle compression end to end. The
former 38-mesh pass counts belonged to a withdrawn reconstruction route and are
not evidence for this implementation.

Continuous charge evaluation
----------------------------

Once the convex inscribed polyhedron has been reconstructed, REYA evaluates
the map at positive quadrature points in every original triangle. A quadrature
weight is the original triangle-area contribution multiplied by the supplied
density. It does not depend on how many mesh vertices happen to lie nearby.

The native implementation constructs the center with an adaptive positive
seven-point rule, rebuilds the partition after every accepted Möbius move, and
audits the final first and second moments independently on refined
microtriangles. The certificate records both estimates, their discrepancies,
maximum depth, and the final centroid residual. The registration alignment
uses a separate fixed positive three-point rule evaluated through the same
common-refinement map.

Required certificates
---------------------

A run may enter a dense continuous-correspondence table only when all of the
following are recorded and pass. The native uniformizer now records the exact
factorized map, materialized common refinement, universal target carrier, and
independent continuous-charge audit. Its registration output is evidence for
the stated sampled alignment and target-vertex query; it is not evidence that
the final nearest-neighbour correspondence is smooth or bijective.

* valid closed genus-zero input topology, or an explicitly accepted completion;
* convergence of the bound-constrained convex optimization;
* satisfaction of every intrinsic Delaunay inequality;
* positive orientation and single coverage of the reconstructed sphere;
* a globally convex inscribed output polyhedron;
* successful projective evaluation for every requested original-surface point;
* agreement of nested continuous-density quadrature rules; and
* hyperbolic-centering residual below the registered tolerance.

The certificate reports the number of Newton steps, Ptolemy flips, active
bounds, maximum angle defect, smallest convexity margin, quadrature discrepancy,
and wall time. A rejected map remains a rejection; it is never converted into a
correspondence error.

The planar straight-triangle counts are diagnostics, not an injectivity gate.
After legal intrinsic flips, an input edge is represented by the recorded
projective factors rather than by a new segment joining its final endpoint
coordinates. Factorized injectivity is certified from valid positive flip
factors and the convex optimizer theorem; an orientation-consistent,
single-coverage terminal sphere is checked separately. The
``intrinsic_map_injective`` field is the theorem-level factor-composition
certificate. ``spherical_coordinates_usable`` is a separate numerical gate for
exporting the present vertex-coordinate sphere; end-to-end vertex registration
requires both. ``reconstruction_edge_residual`` is the largest relative
mismatch between an edge of the deterministically developed punctured metric
and its optimized Rivin--Penner length. The release path accepts no spectral
reconstruction and no convex harmonic substitute.

Scope of the conformal assumption
---------------------------------

REYA assumes the physical deformation is conformal. Under that assumption,
independent uniformizations differ by one Möbius transformation. Continuous
density centering removes its three noncompact degrees of freedom, and the
remaining transformation is a rotation. This is the setting in which the
four-candidate moment calculation is intended to be analyzed.

For deliberately nonconformal stress tests, a valid spherical map can still be
constructed, but a large registration error tests violation of the model rather
than failure of the uniformizer.
