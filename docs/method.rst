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
