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
records topology before and after every operation, and preserves the raw vertex
array as an exact prefix. ``cap_boundaries`` adds bounded centroid fans;
``normalize_vertex_links`` duplicates vertices to separate disconnected cyclic
links; and ``compress_handles`` chooses a deterministic tree--cotree generator,
cuts it, and caps the two boundary loops. Registered size and geometry limits
remain fail-closed.

The exact-prefix guarantee preserves original ground-truth IDs; the link and
handle result objects also expose ``repaired_to_original`` maps for duplicated
vertices. It is not an embedding guarantee: a duplicated handle seam or
synthetic cap may coincide in space and does not reconstruct unobserved
geometry. Every repaired mesh must still pass the closed-genus-zero topology
check and the independent spherical-map certificate.

Certified native alternative
----------------------------

The in-tree native backend replaces FLASH with a Rivin--Penner convex
uniformizer over intrinsic Delaunay cells. Deterministic Ptolemy flips preserve
an exact projective factorization, and the accepted reconstruction develops the
optimized intrinsic metric directly. Its certificate validates convergence,
flip transitions, injectivity, the universal carrier, common-refinement
round trips, and continuous-charge centering.

For an authoritative native registration, both the positive triangle
quadrature and every vertex query come from hash-bound common-refinement
samples. Straight endpoint chords are not substituted after intrinsic flips.
The native backend implements the same four-candidate alignment contract as the
Python path, while additionally exposing coverage, field, kernel, and explicit
24-axis diagnostic modes. See :doc:`variational-uniformizer` and :doc:`rivin`.

Algorithm
---------

#. Compute a spherical conformal map. The default is the linear FLASH
   construction with deterministic anchor retries. Each initializer first uses
   the registered fixed fractions 0.1, 0.2, 0.5, and 0.6; only if none certifies
   does it try the last-resort continuation 0.7 and 0.8. Cotangent weights are
   tried first, then a positive mean-value initializer only if the cotangent
   chart fails; CMCF remains available for ablation. Reject any result with a
   flipped, collapsed, uncovered, or multiply covered spherical triangle.
   The default stops after eight anchors. An explicit larger
   ``flash_fallback_anchor_trials`` value searches extra anchors only when that
   result is harmonic; external correspondence gates, not correction status,
   decide whether such a dataset-specific chart experiment is acceptable.
#. Push normalized original surface area to the sphere as a continuous charge,
   approximated by a positive three-point rule on each triangle. This does not
   treat mesh vertices as equal-mass observations.
#. Move the conformal barycenter of each charge to the origin with a sequence
   of open-ball Möbius transformations. Retain that sequence analytically and
   evaluate it at vertices only after solving for the charge transform.
#. Diagonalize the weighted spherical inertia
   :math:`E=\int_{S^2}xx^\mathsf{T}\,d\mu(x)`.
#. Ordered eigenvectors leave four determinant-positive sign choices. The
   production high-level path compares them by symmetric bidirectional nearest-
   charge mismatch in standardized ``(sphere, log density)`` space. Weighted
   moments of orders three and four are retained as diagnostics, and remain the
   backward-compatible low-level scoring mode.
#. Fit one proper Procrustes rotation from the 70% of provisional vertex pairs
   with the smallest standardized log-density residual. Inside the registered
   ambiguity band, fit all four sign branches. For each refined branch build
   pure-spherical forward and reverse nearest-vertex maps :math:`f,g` and score

   .. math::

      B={1\over3}\left({|\operatorname{im}f|\over n}+
      {|\operatorname{im}g|\over m}+{1\over2n}\sum_i[,g(f(i))=i,]+
      {1\over2m}\sum_j[,f(g(j))=j,]\right).

   At the tight margin, the minimum continuous symmetric charge score wins.
   In the wider band, a branch must first improve the descriptor-augmented
   angular median by at least 25%; maximum :math:`B` then wins among eligible
   branches. The density coordinate is excluded from :math:`B`, so it cannot
   conceal geometric many-to-one collapse.
   ``rotation_candidate_rescore_policy="shared-sampling-cycle"`` exposes the
   cycle rule only for equal-cardinality, common-sampling experiments such as
   registered FAUST. The general default remains continuous-charge selection.
#. For an exact shared sampling lattice, canonicalize each triangle as three
   unordered vertex IDs and compare the sorted triangle sets. If connectivity
   matches and the provisional density-aware map covers at most one third of
   target vertices, retry all four signs. Each retry fits one Procrustes
   covariance from the best 70% forward pairs plus an independently normalized
   covariance from the best 70% reverse pairs. Maximum dense bidirectional
   cycle coverage wins, with descriptor-augmented angular median as tie-break.
   Connectivity is an eligibility check only; vertex IDs and benchmark labels
   never choose the sign. Independently remeshed inputs skip this rule. Point
   clouds have no connectivity certificate, so their retry remains disabled
   unless the caller explicitly sets the threshold; equal cardinality is then
   only a caller-accepted proxy for shared sampling.
#. A second, moderate-coverage check is available only under that same exact
   shared-connectivity certificate and only after the ordinary ambiguity audit
   has produced all four refined branches. For coverage in ``(1/3, 0.48]``,
   propose the branch with the smallest bidirectional 70%-trimmed residual in
   scale-normalized mean incident-edge length. The proposal may replace the
   incumbent through either of two frozen conservative paths:

   * a descriptor-conflict path requires at least a 1% intrinsic-edge gain,
     at least 20% worse descriptor residual, no smaller angular median, and
     at most 4% worse mapped surface-edge distortion;
   * a surface-consensus path requires at least a 3% intrinsic-edge gain,
     no better descriptor residual, at least 90% of the incumbent angular
     median, no worse mapped edge distortion, and both 30%- and 70%-trimmed
     proper surface-Procrustes residuals within 20% of the incumbent.

   The deliberately counter-directional descriptor/angular conditions detect
   a sign for which spherical density looks attractive while measured original-
   surface geometry disagrees. The proposal, guards, and thresholds use no
   ground-truth correspondence. Independently remeshed inputs remain
   ineligible.
#. When original surface geometry is available in the severe ``u <= 1/3``
   retry, maximum cycle coverage is itself guarded. Mapped-edge distortion,
   30%- and 70%-trimmed proper surface-Procrustes residuals, and local-area
   consistency can override it only through recorded conjunctions. Two final
   algebraically paired-sign checks inspect ``3 - incumbent``:

   * the rigid-core check requires at least 19% better sparse Procrustes and
     35% better dense Procrustes, while bounding edge, area, and cycle loss;
   * only if that check declines and four continuous-charge scores exist, the
     charge/area check requires at least 10% better charge score and 2% better
     local-area consistency, no more than 10% edge degradation, and at least
     85% retained cycle coverage.

   The charge/area rule was formed post-hoc on registered SMAL. It resolves
   the sole remaining 0.20 SMAL direction and triggers on none of 722 severe-
   cycle registered-SCAPE controls. This is a software stress-test result, not
   independent validation.
#. If the caller retains both directions and all four refined rotations for a
   collection of at least three shapes, ``refine_registration_collection_signs``
   performs an optional label-free collection post-pass. It first requires
   conservative forward/reverse agreement. It then interprets the three sign
   coordinates independently in :math:`\mathbb Z_2`, forms one signed
   observation matrix per coordinate, and takes the sign of each leading
   eigenvector as the node state. Relative node states project back to one of
   the four legal pair candidates.

   A complete pair graph is accepted only at 95% observed agreement. Below
   that coherence, a sparse graph may orient the collection only if it is
   connected, forward and reverse choose the same branch, all six surface
   scores prefer it by at least 1%, and the sparse inference graph is at least
   99% coherent. Local guards veto a proposal that materially worsens
   intrinsic edges and target utilization without improving dense surface fit,
   as well as unanimous low-coverage surface degradation. Candidate signs and
   label-free scores are the only inputs; benchmark correspondences and vertex
   identities are not accepted by the API.
#. Rotate the source spherical map. For a pointwise map, query a KD tree in
   ``(sphere position, standardized log conformal density)``. In parallel,
   apply the inverse target Möbius composition, then locate every direction in
   the certified pre-centering target triangulation to obtain a smooth
   barycentric transfer. This avoids replacing curved Möbius-image edges by
   straight great-circle edges.

Benchmark evaluation remains restricted to the declared raw ground-truth
queries even when registration also produces values for appended vertices. In
the checked cat row, for example, transfer succeeds for 27,896 repaired source
vertices, while the metrics cover the 27,894 original queries.

Optional soft correspondence
----------------------------

For fixed-rotation interpolation, ``result.soft_correspondence(k=8)`` uses
inverse-square distances among the nearest neighbors in the same spherical
and standardized feature coordinates as the original vertex query. Coincident
neighbors share all weight when the minimum distance is zero. With one
neighbor the original vertex match wins ties.

For mesh pairs, ``refine_soft_correspondence(result, src_vertices, dst_vertices)``
can also change the matches. It starts with the registration, the retained
spherical inertia rotations and a second E-Init on the original surfaces.
The latter centers each mesh at its lumped area centroid, divides lengths by
the square root of total area and tests all four proper principal-axis signs.
This is an area-weighted implementation in REYA and requires no external
E-Init package.

Each candidate starts with forward and reverse sparse interpolation matrices
:math:`P,Q`. The algorithm alternates two operations.

#. Fit a proper rotation in surface coordinates and an orthogonal change of
   basis in the nonconstant cotangent Laplace–Beltrami eigenfunctions.
   For either coordinate pair :math:`X,Y`, use the singular vectors of
   :math:`X^T M_s P Y + (Q X)^T M_t Y`, with diagonal probability masses
   :math:`M_s,M_t`. Independent spectral bases can differ by reflections.
#. Rebuild both neighbor maps in the concatenated coordinates. Multiply the
   spatial coordinates by the ratio of spectral to spatial residuals, using
   a denominator floor of :math:`10^{-12}`. A residual averages the
   area-weighted lengths of :math:`X - P Y` and :math:`Y - Q X` after fitting.
   This reduces the weight of the rigid fit for large pose changes.

Compare candidates after updates at 8, 12 and 16 modes. The geometric
score adds the spectral residual divided by the square root of the mode count
to the spatial residual with lengths capped at 0.1 and divided by 0.3.
Two additional terms can resolve competing orientations.

**Surface asymmetry.** Integrate the area covariance on each input using
seven-point triangle quadrature. In its eigenframe, standardize each
coordinate to unit variance. For these coordinates :math:`q`, compute
:math:`H_{ij}=\mathbb{E}[q_i^2 q_j]` using the same quadrature. This rule
integrates the cubic polynomial exactly up to roundoff on each planar face.
Flipping axis :math:`j` changes only column :math:`j`. For each column pair
:math:`u_j,v_j` from the two surfaces, measure agreement by

.. math::

   c_j = \frac{u_j^T v_j}{\max(\|u_j\|^2+\|v_j\|^2,10^{-12})}.

This normalization limits the influence of an axis whose skew grows sharply
under bending. Among the four proper signs :math:`s`, support is :math:`s^T c`.
Classify each coarse map by the principal-axis rotation closest to its proper
spatial fit in Frobenius norm. Add one third of its loss of support relative
to the best sign, discounted by :math:`\max(0,1-2d/g)`. Here :math:`d` is the
largest absolute change in the ordered trace-normalized eigenvalues and
:math:`g` is the smaller of the two minimum adjacent gaps. Disable this term
when :math:`g\leq 10^{-6}`. The discount is a heuristic for axis stability.

**Optional landmarks.** Supply distinct zero-based source and target vertex
pairs in ``landmarks``. Their mean forward and reverse position errors in
area-normalized coordinates add a third term. An off-axis pair can distinguish
copies that have identical geometry. Landmarks guide only the coarse choice.
They cannot introduce a missing orientation or force exact vertex matches.

Refine the lowest total score at 20, 24, 32, 40 and 48 modes. Coarse meshes
limit the basis to one mode per eight vertices of the smaller mesh, with a
minimum of three. Each output row has at most eight entries by default.
The largest entry supplies the discrete correspondence.

This optional step assumes approximate local isometry. It can still select
the wrong side on nearly symmetric shapes, especially under independent
resampling. Scores measure fit and give no calibrated confidence. The two
maps preserve constant fields but need not conserve area or invert one
another. They have no surface injectivity certificate. The original chart
and its barycentric transfer are unchanged.

Intrinsic recovery after chart failure
--------------------------------------

The separate entry point ``reya.robust.register_soft_nonrigid`` first tries
the ordinary registration without barycentric transfer, followed by soft
refinement. If both FLASH initializers fail, it records their error in
``flash_failure`` and validates both input surfaces again. This second check
matters when the first input failed before the other input was examined.
Invalid input, centering errors and refinement errors still propagate.

Recovery compares all eight signs of the first three nonconstant eigenfunctions
of the area-normalized cotangent Laplacian. Eigenfunction signs have no
physical handedness. To penalize a reflection, take each source triangle's
normal after mapping its vertices by the soft matrix. Compare the normalized
cross product to the interpolated target normals by a dot product. Average
over triangles by original area and over both directions. A collapsed mapped
triangle contributes no alignment evidence.

The first update includes a proper spatial fit in addition to the spectral
coordinates. Subsequent updates use only spectral coordinates, so a rigid
pose cannot keep pulling articulated limbs back. The coarse cost sums the
normalized spectral residual, proper spatial residual divided by the pooled
root mean square radius, and half of one minus the normal agreement.
Optional landmark distances also use this radius. The winning candidate
continues up to 48 modes. The result has ``method="intrinsic"`` and
``registration=None``. It supplies vertex matches and interpolation matrices
without claiming a conformal map, a certificate, or a point on a target face.
Near-repeated eigenvalues can mix eigenfunctions beyond a sign change.

.. _geodesic-orientation:

Testing orientation with geodesic distances
-------------------------------------------

After either route, ``reya.geodesic.refine_with_geodesics`` can test new
orientations using only the two meshes and the existing soft map. It
evaluates every candidate at the final resolution, including the input map.
The original matrices remain available if an alternative wins.

On each mesh, start at the vertex farthest from the area centroid and
choose 24 farthest-point samples using shortest paths along mesh edges.
Weight their distances by the area of each sample's Voronoi cell
to approximate the mean distance from each vertex to the surface. Choose
four local maxima, in decreasing order, separated by at least 16% of
the estimated diameter. If either surface has fewer than four such points
or fewer than 192 vertices, retain the initial map.

Of the 24 assignments between the extrema, keep the four with the smallest
squared differences between corresponding pairwise distances. Also test
matching the extrema in order of mean distance if the first four assignments
missed this possibility. This helps when sampling noise perturbs a single
shortest path. The extrema are proposals and need no vertex labels.

For each assignment, center and standardize the four distance fields by
area. Smooth them in the available basis of up to 48 nonconstant modes.
Fit a map :math:`C` from target to source functions in the first 24 modes
by minimizing

.. math::

   \|C F_t - F_s\|_F^2 +
   \sum_{(X,Y)} w_{X,Y}\|X C - C Y\|_F^2 + 10^{-6}\|C\|_F^2.

The columns of :math:`F_s,F_t` contain the projected fields. The operator
pairs are the Laplacians scaled by their respective 24th eigenvalues,
multiplication by each field, and the oriented derivative for each field.
The Laplacian term has weight one and each field term has weight one
quarter. For a field :math:`f`, the derivative has entries
:math:`\int \phi_i\, df \wedge d\phi_j` on the outward-oriented mesh.
The four derivative matrices share a scale giving them mean squared
Frobenius norm 24. A reflection reverses the sign of the oriented
derivative even when distance measurements alone agree.

Split the singular values of :math:`C` equally between both embeddings
and build sparse maps with the original maximum row size. Refit in 20, 24,
32, 40 and 48 modes as available. For each final map, add the normalized
spectral residual, the proper spatial fit residual in area-normalized
coordinates, half of one minus normal agreement, and any mean landmark
error in the same coordinates. Change the map only for a score reduction
greater than 5%. The threshold is a development heuristic.

``nonpositive_area`` averages the fraction of original face area with
nonpositive normal agreement in both directions, including collapsed
images. It is a warning about local consistency. Neither this statistic
nor the total score guarantees the correct semantic orientation. In
particular, a symmetry can preserve all local orientations.

Breaking close ties with sampled patches
----------------------------------------

``reya.subsampling.refine_with_subsampling`` includes the geodesic comparison
and keeps the candidate matrices for a second check. It compares the
geodesic choice with alternatives whose final cost is at most 5% higher.
An alternative with a larger landmark error is ineligible. The two meshes
can have different vertex counts, poses and triangulations.

For each of nine draws, independently sample 256 points per mesh. Choose
faces in proportion to their areas and draw uniform barycentric coordinates
inside each chosen face. Use the same points for all maps in this draw.
For each sampled center, choose twelve neighbors from the same sample
using the first 24 nonconstant Laplace modes, with mode :math:`j` weighted
by :math:`j^{-0.7}`. This helps separate limbs that touch in space.

Interpolate the soft positions and outward normals at these sample points.
Fit a proper rotation :math:`R` from the twelve center-to-neighbor vectors
:math:`u_i` to their mapped counterparts :math:`v_i`. Each patch gets its own
rotation, allowing different parts of the shape to bend. Measure

.. math::

   \frac{\sum_i \lVert u_i R - v_i \rVert}
        {\sum_i (\lVert u_i \rVert + \lVert v_i \rVert)}
   + \tfrac12 \lVert n R - n' \rVert .

The second term tests whether the same rotation carries the center normal
to the interpolated target normal. The fit itself uses only the vectors.
Reversing orientation can preserve chord lengths while changing this term.

Average over centers and compare each candidate directly against the
geodesic choice in each direction. A vote requires lower error in both
directions on a single draw. Only the lowest mean error across all draws
and directions can win. It must reduce the mean by more than 3% and
receive at least eight votes. The winning matrix still covers the entire
mesh. The samples only choose the orientation. Votes describe stability
under sampling of the same surfaces and give no confidence guarantee.

The end-to-end function ``reya.correspondence.register_soft`` applies one
additional check. The proposed and geodesic maps must disagree by more
than 0.10 on a majority of each surface, weighted by lumped vertex area.
In each direction, compare the two interpolated positions and divide by
the square root of the receiving mesh's area. A small region can move to
the wrong part while average patch distortion improves. This post-hoc
rule limits changes to large orientation differences and can also block
a useful local correction. Inspect ``run.refinement.changed`` for the raw
vote and ``run.changed`` for the final decision.

Evaluation and audit record
---------------------------

Normalized ``E`` is target-surface Euclidean error divided by the square root
of raw target area. ``G`` is shortest-path distance on the raw target edge
graph with the same normalization. The graph builder first sorts every face
edge and deduplicates the resulting undirected pairs, then inserts one weight in
each direction. Continuous outputs and predictions that exist only on repaired
vertices are assigned to their nearest raw target vertex before G is measured;
this is an edge-graph diagnostic, not exact polyhedral geodesic distance.

The Full REYA runner can additionally write one deterministic uncompressed NPZ
per pair with ``--query-details-directory``. Version 1 stores ordered raw
source/truth IDs, the two vertex predictions and all normalized E arrays,
deterministic G sample positions with raw-target predictions and errors, and
the continuous face/barycentric transfer plus locator-conditioning arrays for
every repaired source vertex. Fixed little-endian dtypes and shapes, embedded
schema/run/pair identity, file and semantic hashes, and per-array hashes make
the files relocatable but record-bound. Write-time and checkpoint-recovery
validation recompute the published summaries and reject schema, identity,
range, sampling, or barycentric inconsistencies.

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
   * - Four-candidate proposal score
     - :math:`O((n+m)\log\max(n,m))`
     - :math:`O(n+m)`
     - Exact bidirectional nearest-charge queries for four sign choices
   * - Descriptor-consistent candidate refinement
     - :math:`O((n_v+m_v)\log\max(n_v,m_v))`
     - :math:`O(n_v+m_v)`
     - One trimmed-pair ``3 x 3`` Procrustes solve; four solves plus pure-spherical cycle, charge, and angular audits inside the registered margin band
   * - Moment-score diagnostic
     - :math:`O(n+m)`
     - :math:`O(1)` after reduction
     - 10 cubic and 15 quartic symmetric moments per charge
   * - Final vertex nearest-neighbour query
     - :math:`O(n\log m)`
     - :math:`O(m)`
     - Four sphere coordinates plus density features in a KD tree
   * - Surface transfer
     - Expected :math:`O(n\log m)`
     - :math:`O(m)`
     - Face-center tree plus adjacency walks
   * - Sampled edge-geodesic evaluation
     - :math:`O(s(e+n\log n))`
     - :math:`O(e+sn)`
     - Dijkstra from :math:`s` truth vertices on unique undirected edges

What is genuinely new here
---------------------------

Möbius centering, FLASH, and spherical conformal maps are established tools.
REYA's contribution is the E-Init-style replacement of global :math:`SO(3)`
correlation by a weighted inertia frame and four constant-size signatures. The
same pushed-forward area measure supplies a scalar log-density coordinate for
the final pointwise query. Both the sphere-only and density-aware outputs are
reported in the ablations, alongside the smooth tessellation-independent map.
