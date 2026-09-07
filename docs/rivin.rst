What Rivin's construction contributes
=====================================

The relevant source is Igor Rivin's 48 slide lecture `Conformal Maps between
Surfaces and Other Stories
<https://www.slideshare.net/slideshow/conformal-matching/10820513>`_, uploaded
in January 2012. The biological example is protein **docking**, not protein
folding. That distinction matters: the lecture asks how to align molecular
surfaces, not how a chain reaches its folded state.

What the lecture actually says
------------------------------

Rivin makes four moves that bear directly on REYA.

#. Slides 14 through 19 map each genus zero surface to a round sphere and note
   that the result is unique only up to a Möbius transformation. Circle packing
   is his proposed numerical uniformizer.
#. Slide 33 treats the two conformal densities as functions on the sphere. The
   objects to align are therefore measures, not vertex lists.
#. Slides 43 through 46 define a conformal barycenter by minimizing the
   integral of a Busemann function. Rivin then proposes computing the two
   barycenters, using a hyperbolic translation to center them, and solving only
   for a residual rotation.
#. Slide 47 states the unresolved computational issue honestly. In three
   dimensions, a direct correlation uses spherical harmonics and Wigner
   rotation matrices, and the favorable one dimensional convexity argument was
   not established in the lecture.

The lecture's circle-packing remark is not the end of the uniformization
story. Rivin's ideal-polyhedron realization theorem, and Springborn's later
constructive proof, give the production route used in REYA's specification.
The latter is a convex problem in vertex scale factors, evaluated across
intrinsic Delaunay cells joined by Ptolemy flips. Its objective is assembled
from ideal-hyperbolic-tetrahedron volumes. See :doc:`variational-uniformizer`
for the exact separation between this metric construction and the subsequent
continuous-density gauge.

The later analysis of Cantarella and Schumacher, `Computing the Conformal
Barycenter <https://doi.org/10.1137/21M1449282>`_, supplies convergence results
for intrinsic Newton iterations. Under their Newton--Kantorovich conditions,
fixed step Newton iteration converges quadratically and has cost linear in the
number of atoms for a fixed requested accuracy. Their regularized method with a
line search converges for every measure with a unique conformal barycenter.

The useful consequence for REYA
-------------------------------

This is almost exactly the structural simplification used by REYA, and it
predates both the Koehl--Hass alignment paper and Möbius Registration. REYA
adds two decisions that make the construction an executable registration
method:

* The spherical area charge is integrated per triangle. The default rule uses
  three positive quadrature atoms in every triangle. Mesh vertices do not
  become the mathematical measure merely because a mesh was supplied.
* After centering, the second moment reduces the remaining rotation to four
  orientation-preserving candidates. The native pipeline chooses among those
  four with a deterministic symmetric discrepancy between equal-mass samples
  of the continuous triangle charges instead of sampling a three-dimensional
  rotation grid. Third- and fourth-order moment scoring remains an ablation.

This yields a clean decomposition. The conformal barycenter removes the
noncompact hyperbolic translation. The moment frame removes the remaining
rotation, subject to explicit spectral and candidate separation conditions.
That is the simple idea around which a robustness theorem can be written.

What bijectivity does and does not prove
----------------------------------------

A Möbius transformation of the sphere is a smooth bijection with a smooth
inverse. Applying one analytic transform separately to every query point
cannot fold the sphere. This supports the user's central objection to a
vertex matching formulation.

Three different failures must nevertheless be kept separate:

#. A spherical parameterization may already contain a fold before centering.
   No later Möbius transformation can repair it.
#. Connecting transformed vertices by new great circle edges is not the exact
   image of the original edges. A Möbius transformation sends circles to
   circles, but generally does not send a great circle to a great circle. A
   straight spherical retriangulation can therefore report a false local
   orientation reversal even when the analytic map is bijective.
#. A nearest vertex query is not itself one to one. Several source points may
   select the same target vertex even though the continuous sphere map is a
   bijection. This is quantization, not folding of the Möbius transformation.

The production design avoids the second error by retaining a factorization
between the original and final intrinsic triangulations, storing the analytic
center transform, and evaluating each query in the corresponding projective
chart. The native implementation now serializes every flip factor, its Penner
lengths, the final scale factors, and the Möbius factors. It does **not** yet
materialize the induced common refinement or expose a dense triangle-interior
evaluator. Consequently its certified vertex-registration result must not be
renamed a certified dense surface correspondence.

What remains to test
--------------------

Rivin's reduction is a theorem about the transformation family, not proof that
two arbitrary non-rigid shapes differ by one Möbius transformation after
uniformization. The next tests must therefore measure four separate facts:

* convergence of the triangle charge as mesh resolution increases;
* consistency of the barycenter under analytic Möbius pushforward;
* injectivity of the continuous surface transfer, independently of nearest
  vertex accuracy;
* residual model error after optimal centering and rotation.

The last quantity is missing from a rotation candidate margin. A large margin
only says that one candidate is better than the other three. It does not say
that a rotation explains the deformation. The current twist experiment shows
this sharply: one REYA configuration selects a wrong map with a comfortable
candidate margin. A charge residual or a Möbius invariant discrepancy is
needed as a model adequacy test.
