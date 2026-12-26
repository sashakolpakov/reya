Adaptive scaffolds for clouds
=============================

For direct matching of 3D positions, use :doc:`point-clouds`. This page
describes a separate proposed route for reconstructing a surface when
a topology certificate is required.

The surface method matches continuous surface charge.  It does not require the source and
target meshes to share vertices, faces, or resolution.  A raw point cloud,
however, supplies samples rather than a surface measure: it does not by itself
specify triangle interiors, topology, boundary, or quadrature weights.  Those
quantities must be reconstructed and audited before spherical uniformization.

What ANUGA contributes
----------------------

The `ANUGA hydrodynamic modelling package
<https://github.com/GeoscienceAustralia/anuga_core>`_ contains a particularly
clear adaptive *planar* mesh interface.  Its domain constructor accepts an
outer polygon, constrained interior segments or breaklines, holes, and
spatially varying maximum triangle areas.  A global minimum-angle request is
also exposed.  The `official domain-construction documentation
<https://anuga.readthedocs.io/en/latest/setup_anuga_script/domain.html>`_
shows both regional area constraints and pointwise area tags.

Those controls are exactly the right policy vocabulary for a REYA cloud
front end:

* preserve reliable feature curves as constrained segments;
* represent genuine missing regions as boundaries or holes;
* choose a local target triangle area from sampling spacing, curvature, and
  normal variation;
* refine only where that target demands it; and
* record angle and area quality rather than treating every triangulation as
  equally trustworthy.

ANUGA itself does not solve the three-dimensional problem.  Its mesher operates
in a plane.  Applying an unconstrained planar Delaunay triangulation to a
folded human or animal cloud would connect nearby points across arms, legs, or
opposing surface sheets.  REYA therefore adopts the sizing-and-constraints
design, not ANUGA's planar geometry unchanged.

Proposed certified cloud path
-----------------------------

For a sufficiently sampled orientable surface, the front end should:

1. estimate a sampling radius, tangent plane, and consistently oriented normal
   at every retained sample;
2. build overlapping local tangent charts and a restricted intrinsic Delaunay
   scaffold, respecting declared feature curves and observed boundaries;
3. refine or coarsen against a metric-derived target triangle area, in the
   style of ANUGA's regional and pointwise area controls;
4. reject or explicitly repair cross-sheet edges, disconnected vertex links,
   slivers, and small spectral bridges;
5. attach positive Voronoi or triangle quadrature weights representing the
   observed charge; and
6. pass the resulting scaffold through the same topology, orientation,
   Rivin--Penner, common-refinement, and continuous-centering certificates as
   an input mesh.

The scaffold is not the correspondence.  Its job is to approximate the
continuous metric and charge.  After one global spherical map and one global
charge alignment have been found, that map is evaluated independently at
each requested sample.  Source and target scaffolds may consequently be
non-isomorphic and have very different densities.

Receipt and ablation requirements
---------------------------------

Every cloud run must report the estimated sampling radius, local target-area
range, minimum and quantile triangle angles, preserved feature segments,
boundary loops, cross-sheet edges removed, non-manifold links split, mass
added or removed by repair, and all downstream certificates.  The benchmark
must sweep reconstruction scale and target-area multipliers.  Stability of
the resulting correspondence under those sweeps is evidence that REYA is
matching charge rather than exploiting one accidental tessellation.

Partial clouds require a separate protocol.  A boundary-aware conformal domain
or a recorded completion may be valid; silently capping a large missing region
and calling it a closed-surface result is not.  Both the observed-mass fraction
and the completion mass must therefore remain visible in the receipt.
