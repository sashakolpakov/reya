Mesh-free point clouds
======================

Pass two arrays of 3D positions in physical units. Each row is one sample.
The clouds may have different sizes and orders. REYA needs no faces, normals,
voxel grid or surface reconstruction. It can align samples throughout a volume.

.. code-block:: python

   from reya.pointcloud import register_point_clouds

   fit = register_point_clouds(source, target, k=8)
   aligned = fit.transform(source)
   restored = fit.transform(aligned, inverse=True)

   matches = fit.correspondence
   target_indices = matches.src_to_dst
   values_on_source = matches.forward @ target_values
   values_on_target = matches.backward @ source_values

Run ``python examples/point_clouds.py`` from an installed checkout for a
complete example. Convert anisotropic voxel coordinates to physical units
before fitting. Each input must contain at least four finite positions.
By default each row has equal mass. Supply positive ``source_weights``
and ``target_weights`` to represent different sampling densities. Repeated
positions count together for the stability check. Each distinct location
must carry less than half the total mass of its cloud.

Choosing an alignment
---------------------

* Use the default ``orientation="proper"`` to preserve handedness.
  Use ``"reflected"`` for opposite handedness, or ``"either"`` to search
  both. The sign of ``numpy.linalg.det(fit.rotation)`` gives the choice.
* Use ``landmarks=[(i, j), ...]`` to guide the fit with distinct pairs of
  known point indices. This adds a penalty for disagreement. Exact symmetries
  can remain ambiguous, especially with few samples or repeated eigenvalues.
* Call ``fit.refine()`` for a local deformation after global alignment.
  Inspect ``local.method`` to see which method ran. Select
  ``fit.refine(method="local")`` for the original neighborhood averaging
  or ``fit.refine(method="robust")`` for an affine correction followed by
  robust local fitting. The two clouds should cover similar regions.
  A missing region can pull points into the wrong neighborhood.

.. code-block:: python

   local = fit.refine()
   source_in_target_frame = local.aligned_source
   target_in_source_frame = local.aligned_target
   refined_values = local.correspondence.forward @ target_values

The global transform also accepts new query points. Local refinement
estimates positions only for the supplied points. Its two directions are
independent and can disagree. In both stages, each sparse row interpolates
up to ``k`` Euclidean neighbors with normalized inverse-square weights.
Several source points may choose the same target. The weights measure
geometric proximity and carry no probability of biological identity.

Extra measurements and connections
----------------------------------

When nearby points are hard to distinguish, add measurements to the
matching vectors. Supply one row per point in the original order. Each
column must mean the same thing on both sides. Scale the columns before
matching so that a meaningful difference has a comparable size in each
cloud. For example, counts across regions can be converted to fractions
and square rooted so the vector has unit length.

.. code-block:: python

   import numpy as np
   from reya.pointcloud import match_point_features

   forward = match_point_features(
       local.aligned_source, target, source_features, target_features, k=8,
   )
   first_choice = np.asarray(forward.argmax(axis=1)).ravel()
   transferred = forward @ target_values

This step leaves the fitted positions untouched. It considers every
target point, including points outside the original spatial neighborhood.
The squared distance for a source row :math:`i` and target row :math:`j`
uses the target root mean square radius :math:`r` and two weights
``spatial_weight`` and ``feature_weight``, both one by default.

.. math::

   D_{ij} = w_s^2 \lVert x_i-y_j\rVert^2 / r^2
          + w_f^2 \lVert f_i-g_j\rVert^2.

By default, the result is a sparse forward matrix with inverse-square
weights on the closest points. To go in reverse, use
``local.aligned_target`` with the original source positions and swap the
measurements. The two maps need not agree.

If both clouds also have directed connections, provide a square matrix
per cloud. Entry :math:`(i,j)` is a nonnegative weight from point
:math:`i` to point :math:`j`. Use sparse matrices for large graphs.

.. code-block:: python

   forward = match_point_features(
       local.aligned_source, target, source_features, target_features,
       source_graph=source_graph, target_graph=target_graph,
   )

The graph option rewards pairs whose incoming and outgoing neighbors
also match. With high-dimensional measurements or graphs, REYA scores
the full Cartesian product in blocks. Runtime grows with both cloud
sizes. Supply all rows for graph matching, even if you want predictions
for only a subset. Use ``graph_weight=0`` to disable this step.

How graph matching works
~~~~~~~~~~~~~~~~~~~~~~~~

In the default weighted mode, each point gets separate unit vectors of
square-root incoming and outgoing weights. Concatenate and normalize them, keeping empty rows at
zero. Form a provisional map from the eight lowest costs per row using a
softmax of negative costs at temperature 0.15. To reduce competition
for popular destinations, cap each column sum at one by proportional
scaling, normalize rows, then cap the columns again.

The provisional map sends each half of a source profile into target
coordinates. Compare it with the target profile by cosine similarity.
Repeat in reverse using the transposed map and average the two cosines
to obtain :math:`C`. With graph weight :math:`w=16`, the first updated
cost is :math:`E=D-wC`. Rebuild the provisional map from these costs
at temperature one and compute new similarities :math:`C'`.
A target with a strong first match needs more evidence to attract
additional matches. Its discount is :math:`p_j=\max(0,-\min_i E_{ij})/2`.
The final cost is :math:`D_{ij}-\max(0,wC'_{ij}-p_j)`.
A softmax of negative final costs at temperature one over the best
``k`` targets gives the returned interpolation weights. They sum to one
in each row. They are uncalibrated and several sources may still choose
the same target.

Missing points and unreliable counts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If the presence of a link is more repeatable than its measured weight,
use ``graph_mode="partners"``. This mode treats every positive entry in
the graph as a link. It downweights neighbors shared by many points.
For example, a connection to a point with :math:`d` distinct senders
contributes :math:`(1+d)^{-0.15}` to the outgoing profile. The incoming
profile uses each sender's number of recipients. Normalize the two
directions together. Run one additional update of the provisional map
at temperature one, applying the competition discount only in the final
round. Separate feature columns can still contain measured counts.

When a point has no counterpart, the forward matrix still assigns it
weights. Use ``supported_point_pairs`` to select a subset of first choices
for which the neighbors agree. Run ``python examples/partial_points.py``
for a complete example.

.. code-block:: python

   from reya.pointcloud import supported_point_pairs

   forward = match_point_features(
       local.aligned_source, target, source_features, target_features,
       source_graph=source_graph, target_graph=target_graph,
       graph_mode="partners", k=8,
   )
   pairs = supported_point_pairs(forward, source_graph, target_graph)
   source_ids, target_ids = pairs.T

For a proposed pair, map the source's neighbors through their unique
first choices. Count how many distinct targets also occur among the
proposed target's neighbors, respecting direction. If :math:`c` are
shared and :math:`a,b` are the total incoming and outgoing degrees on
each side, the overlap is :math:`2c/(a+b+2)`. The extra two terms in
the denominator reduce the score for sparse evidence. Self-loops and
tied first choices supply no votes.

The defaults require weight at least 0.9 and overlap at least 0.5. If
several eligible sources choose one target, only a unique maximum of
weight times overlap survives. An exact tie leaves the target unassigned.
The result can be empty. The filter does not modify the forward matrix.
Use several candidates per row because a single candidate always has
weight one.

Ranking pairs in both directions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When you can afford a second feature search, compute the reverse
weights independently. The reverse search compares the locally aligned
target with the original source. Transposing the forward map would
reuse the same evidence and generally breaks row normalization.

.. code-block:: python

   from reya.pointcloud import rank_point_pairs

   options = dict(k=8, graph_mode="partners", spatial_weight=4, graph_weight=32)
   forward = match_point_features(
       local.aligned_source, target, source_features, target_features,
       source_graph=source_graph, target_graph=target_graph, **options,
   )
   backward = match_point_features(
       local.aligned_target, source, target_features, source_features,
       source_graph=target_graph, target_graph=source_graph, **options,
   )
   pairs, scores = rank_point_pairs(forward, backward, source_graph, target_graph)
   selected = pairs[scores >= 18]

The score measures agreement on a scale specific to the inputs. The
example uses a cutoff chosen for the independent-count simulation below.
Check the tradeoff on representative data before choosing a cutoff.
Higher cutoffs retain a shorter prefix of the same one-to-one assignment.

Only pairs with positive weights in both maps compete. For forward
weight :math:`u` and reverse weight :math:`v`, the reciprocal weight is
:math:`M_{ij}=\sqrt{uv}`. For each direction (outgoing and incoming),
let :math:`a_k` and :math:`b_l` be the partner weights of points
:math:`i` and :math:`j`, using the popularity discount above and zero
for missing links and self-loops. Compute the overlap and score as

.. math::

   O_{ij} = \frac{2\sum_{d,k,l} M_{kl} a^{(d)}_k b^{(d)}_l}
                    {1+\sum_{d,k,l} M_{kl}
                     ((a^{(d)}_k)^2+(b^{(d)}_l)^2)},\qquad
   S_{ij} = \log\frac{u}{1.01-u} + \log\frac{v}{1.01-v} + 24 O_{ij}.

Here :math:`d` indexes direction. A neighbor without a reciprocal
candidate contributes no penalty. A plausible second choice can still
support a match. The added constants limit the influence of sparse
evidence and weights near one. Process pairs in descending score order,
skipping used endpoints. An exact tie for the same available endpoint
leaves all endpoints in that conflict unassigned. This greedy procedure
can leave points unmatched even with no cutoff.

Fitting a point measure from reciprocal matches
-----------------------------------------------

When the orientation is uncertain, measurements can tell us which
parts of the two populations likely overlap. Start with two independent
searches. Setting ``spatial_weight=0`` excludes positions from their
costs, so neither search needs an initial pose. Supply the graphs if
available, or omit them from both searches.

.. code-block:: python

   from reya.pointcloud import match_point_features, register_point_coupling

   p = match_point_features(
       source, target, f, g, spatial_weight=0, k=8,
       source_graph=source_graph, target_graph=target_graph,
   )
   q = match_point_features(
       target, source, g, f, spatial_weight=0, k=8,
       source_graph=target_graph, target_graph=source_graph,
   )
   fit = register_point_coupling(source, target, p, q, orientation="either")
   aligned = fit.transform(source)
   local = fit.refine_density(source_marks, target_marks)

Run ``python examples/point_density.py`` to try the method on two
partial views of interleaved populations with different displacements.

**Mass for the conformal fit.** Set :math:`W_{ij}=P_{ij}Q_{ji}`
and :math:`T=\sum_{ij}W_{ij}`. For a uniform background fraction
:math:`\epsilon`, use the point masses

.. math::

   a_i = \frac{\epsilon}{n}+(1-\epsilon)\frac{\sum_j W_{ij}}{T},
   \qquad
   b_j = \frac{\epsilon}{m}+(1-\epsilon)\frac{\sum_i W_{ij}}{T}.

The default ``background=0.05`` keeps positive mass even on observations
with no reciprocal evidence. Each side sums to one. Setting it to one
gives uniform marginals while retaining the same pair evidence for the
rotation. This provides a control for the effect of the mass distribution.

Balance the two point measures as in the global fit below. With balanced
lifts :math:`U,V`, compute the orthogonal matrix :math:`R` that maximizes
:math:`\mathrm{tr}(R^\top U^\top W V)` subject to the requested orientation.
This minimizes the weighted sum of squared chord distances between
:math:`U_i R` and :math:`V_j`. It requires reciprocal support and enough
independent directions to identify the rotation. If all matches are
uniform, the cross moment vanishes and the fit raises an error. A
systematic error shared by both searches can still bias the fitted map.

**Local displacement.** Give each point a vector of nonnegative measurements
called its marks. For example, take the square roots of regional frequencies
of incoming and outgoing contacts. Cosine similarity between two such rows
weights the extent to which nearby cells should move together. To compare
with spatial smoothing alone, call ``fit.refine_density()`` without marks.

Let :math:`F` be the fitted map and :math:`e_{lj}=y_j-F(x_l)`.
Discount a pair's contribution to the local fit using

.. math::

   C_{lj}=\frac{W_{lj}}{1+\lVert e_{lj}\rVert^2/(1.5L)^2},

where :math:`L` is the weighted median residual length under :math:`W`.
If it is zero, keep the global positions. Within the source cloud take
the nearest 128 other cells by default. Weight neighbor :math:`l` by
:math:`K_{il}=(1-d_{il}/r_i)^2`, where :math:`r_i` is the outer
neighbor distance. Give equal spatial weights when all distances tie.
If marks are supplied, multiply by their cosine similarity, using zero
for a zero row. Add the shift

.. math::

   \Delta_i = \frac{\sum_{l\ne i,j} K_{il} C_{lj} e_{lj}}
                         {0.1+\sum_{l\ne i,j} K_{il} C_{lj}}.

The constant shrinks poorly supported shifts toward zero. Excluding the
point's own matches prevents it from directly copying its predicted
target. Its evidence still enters the global pose and the residual
scale. Repeat in reverse for the target cloud. Only the global map
has the conformal guarantee.

**Using the query's own matches.** For position prediction, try
``fit.refine_density(source_marks, target_marks, query_fraction=0.5)``.
This adds a second, bounded step. Leave the fraction at zero when
evaluating how well neighboring cells predict the query's position.

For each reciprocal pair, compute forward and reverse residual lengths
from the neighbor estimates. Divide each by its own direction's
:math:`W`-weighted median and call the results :math:`u,v`. Give
the pair weight :math:`W_{ij}/(1+(u^2+v^2)/(2\cdot 1.5^2))`.
Skip the step if either median is zero. In each direction take the
weighted mean of the query's own residual vectors, including a unit
of weight at zero. Limit its length to the chosen fraction of the
distance to the nearest other prediction in that cloud.

At a fraction of one half, two predictions can move apart by at most
their original separation. Coincident predictions stay fixed. This
bound applies to the extra step alone. It permits points to move
closer together and gives no guarantee of a one-to-one map.

Evaluating a continuous density
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The fit uses discrete masses. For queries between observations,
``fit.density`` smooths those same masses on the unit three-sphere.

.. code-block:: python

   rho_x = fit.density(source, bandwidth=0.1)
   rho_y = fit.density(target, bandwidth=0.1, side="target")
   spherical = fit.density(source, bandwidth=0.1, spherical=True)

Query each side in its native frame. With lift :math:`u`, frame center
:math:`c` and scale :math:`s`, the source density is

.. math::

   p_h(u) &= \frac{1}{Z_h}\sum_i a_i
            \exp\!\left(-\frac{\lVert u-U_i\rVert^2}{2h^2}\right), \\
   \rho_h(x) &= p_h(u(x))\left(\frac{2s}{s^2+\lVert x-c\rVert^2}\right)^3.

The bandwidth :math:`h` is a chord length on the unit sphere. The
normalizer is :math:`Z_h=4\pi^2 e^{-\kappa}I_1(\kappa)/\kappa` with
:math:`\kappa=h^{-2}` and the modified Bessel function :math:`I_1`.
The cubed length factor converts spherical surface measure to physical
volume. Each density integrates to one in its own frame. Multiplying
an observation's mass by the density again would count local sampling
concentration twice.

For exactly corresponding weighted clouds related by a Möbius map
:math:`F`, the lifted distributions agree up to rotation or reflection.
Let :math:`\lambda(x)` denote the local length scale of :math:`F`.
Then :math:`\rho_X(x)=\rho_Y(F(x))\,\lambda(x)^3` away from the pole.
Real brains can have different coverage and cell populations.
``spherical=True`` returns :math:`p_h`, which removes the frame's volume
factor for comparisons. At an observed point its own mass contributes
to either estimate. A density value gives no probability of identity.

Six position coordinates for ranking
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When both frames use micrometers, encode forward and reverse error with
six columns. The example uses a 20 µm scale for both directions.

.. code-block:: python

   import numpy as np
   from reya.pointcloud import rank_point_pairs

   scale = np.sqrt(2) * 20
   a = np.column_stack((local.aligned_source, source)) / scale
   b = np.column_stack((target, local.aligned_target)) / scale
   pairs, scores = rank_point_pairs(
       p, q, source_graph, target_graph, source_features=a, target_features=b,
   )

The squared distance :math:`D` between rows is the mean of the two
squared physical errors divided by :math:`20^2`. If the units differ,
convert each block separately. The ranking subtracts
:math:`2\log(1+D)` from the graph score before choosing pairs.
The logarithm limits the influence of large displacements. The
candidate lists stay fixed. Recheck score cutoffs after adding columns.

Point clouds attached to observations
-------------------------------------

Two neurons can have similar cell body positions and different
distributions of synapses. Use ``rank_point_sites`` to compare
groups of measured locations. Each channel supplies an integer vector
of owner indices and an array of positions with three columns. Each
owner indexes a row of the original cloud. Repeat the index for every
site belonging to that point. The clouds can have different numbers
of sites per owner, including zero. Run ``python examples/point_sites.py``
in an installed checkout for a synthetic example with shared centers.

.. code-block:: python

   from reya.pointcloud import rank_point_sites

   source_sites = [(src_senders, src_outputs), (src_receivers, src_inputs)]
   target_sites = [(dst_senders, dst_outputs), (dst_receivers, dst_inputs)]
   pairs, scores = rank_point_sites(
       forward, backward, source_sites, target_sites, spacing=10.0,
       aligned_source=local.aligned_source, target=target,
   )

Use independent forward and reverse maps as above. To use incoming
sites alone, pass ``source_sites[1:]`` and ``target_sites[1:]``.
The cross-specimen comparison below uses these slices and computes
both maps with the default weighted graph settings and ``k=8``.
Keep each side's site positions in one physical frame.
Choose ``spacing`` in target units to reflect the scale of the spatial
patterns you want to distinguish. The fly experiment uses micrometers.

**Aligning the sites.** For each channel, take centroid pairs whose
owners have at least eight sites each and whose forward and reverse
weights are both at least 0.5. At least four noncoplanar pairs are
needed. REYA fits one affine map across channels, iteratively
downweighting large residuals. It smooths the remaining displacements
at three scales and interpolates them at each source site. This
additional map can reflect and locally deform the site cloud. Use
``align=False`` for site coordinates already in the same frame.

**Scoring the sites.** Distribute each site over the eight nearest
corners of its grid cell by trilinear interpolation. For each owner,
normalize the square roots of the accumulated counts to unit length.
An empty distribution contributes a zero vector. The inner product
measures overlap. Average it across channels to obtain :math:`H`.
This keeps input and output sites separate and allows different
sampling densities on the two sides.

For a reciprocal candidate with forward and reverse weights
:math:`u,v`, use affinity
:math:`\sqrt{uv}\exp(16(H-0.25))/(1+(d/(2h))^2)`. Here :math:`h`
is the grid spacing and :math:`d` is the distance between aligned
primary points. Omitting both primary position arrays sets :math:`d=0`.

**Position uncertainty.** When both clouds use the same physical units,
you can compare a candidate in both frames. The two residuals have
different local scales where the reciprocal matches are inconsistent.

.. code-block:: python

   from reya.pointcloud import point_site_weights, rank_site_weights

   spacing = 10.0
   scales = fit.residual_scales(local, scale=2 * spacing)
   weights = point_site_weights(
       forward, backward, source_sites, target_sites,
       spacing=spacing, mode="occupancy",
       source=source, aligned_source=local.aligned_source,
       target=target, aligned_target=local.aligned_target,
       position_scales=scales,
   )
   pairs, scores = rank_site_weights(weights, mode="occupancy")

Here ``fit`` and ``local`` come from the reciprocal fit above.
The candidate maps ``forward`` and ``backward`` may come from a
different search on the same points in the same order. With
:math:`s_i,t_j` the two scale multipliers, replace :math:`d^2` by

.. math::

   \frac12\left(\frac{\lVert \hat x_i-y_j\rVert^2}{s_i^2}
              + \frac{\lVert x_i-\hat y_j\rVert^2}{t_j^2}\right).

Omitting ``position_scales`` sets both multipliers to one. To estimate
them, use reciprocal weights :math:`W` from the fit. In each direction
compute squared residuals :math:`z` in units of ``scale`` and weights
:math:`w=W/(1+z)`. For each point compute the local mean :math:`V_i`
of :math:`z` using :math:`w` times the spatial kernel on neighboring
points, without marks. Include one vote at the global weighted mean.
Return :math:`s_i=\sqrt{(1+V_i/\operatorname{median}(V))/2}`
and repeat in reverse for :math:`t_j`. An exact fit uses unit scales.
These multipliers vary the position penalty before assignment. The
synapse grid and site alignment stay fixed.

**Balancing.** To reduce competition, start with row and column factors of one. For
24 rounds, simultaneously update the two factors for affinity matrix
:math:`A` by

.. math::

   a \leftarrow \sqrt{a/(1 + A b)}, \qquad
   b \leftarrow \sqrt{b/(1 + A^\top a)}.

The added one leaves room for unmatched observations. Apply the same
greedy one-to-one selection as above to :math:`a_i A_{ij} b_j`.
Site scores are uncalibrated and use a different scale from
``rank_point_pairs``. Neither method can recover a candidate missing
from either input map.

**Uneven sampling.** If a few dense clusters dominate the mass comparison,
try ``mode="occupancy"``. REYA also compares the space covered by sites
on a second grid with spacing :math:`h/2`. It fits the alignment again
at this scale using the same anchors. With ``align=False`` neither grid
requires a fit. Each occupied cell marks all eight corners. A corner
shared by several cells counts once per owner and channel.

Normalize these binary vectors to unit length. Call the mean of their
channel inner products :math:`B`. Replace the exponent in the affinity
with :math:`8(H-0.25)+16(B-0.25)` and use the same primary distances,
balancing and greedy selection. This lets a thin branch distinguish
otherwise similar clouds even when it carries little of their mass.
Grid boundaries can still affect the result.

For each selected edge with balanced weight :math:`s`, let :math:`r`
and :math:`c` be the largest other balanced weights in its row and
column, respectively. Use zero if there is no alternative. The reported
score is :math:`2s/(1+s+\sqrt{rc})`. This discounts pairs with strong
competitors at both endpoints relative to pairs with the same weight
and little competition. Sorting by this score leaves the assignments
unchanged. Choose cutoffs separately for each mode.

**Softening the initial weights.** A candidate can be a poor graph
match and still have strong support from its attached sites. If the
initial search gives alternatives very little weight, try
``prior_power=0.5`` with either site ranking. REYA takes square roots
of positive weights and normalizes each row of each map separately.
All positive entries count in the normalization, including those
without a reciprocal edge. Only reciprocal pairs compete for assignment.

The default power of one leaves both maps unchanged. A power of zero
gives each positive entry in a row the same weight. The original maps
always determine the alignment anchors, even at zero power. Changing
the power can change both the selected pairs and the score scale.

Adding site coordinates to a feature search
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To give each point a description of its attached sites, run
``point_site_features`` on the initial maps. Append the columns to the
original features and search both full populations again. The maps
provide anchors for alignment. The second search can replace any of
the original candidates while keeping the same number per row.

.. code-block:: python

   from reya.pointcloud import point_site_features

   a, b = point_site_features(
       forward, backward, source_sites, target_sites, spacing=10.0,
       aligned_source=local.aligned_source, target=target,
   )
   f = np.column_stack((source_features, 2 * a))
   g = np.column_stack((target_features, 2 * b))
   p = match_point_features(
       local.aligned_source, target, f, g, k=8,
       source_graph=source_graph, target_graph=target_graph,
   )
   q = match_point_features(
       local.aligned_target, source, g, f, k=8,
       source_graph=target_graph, target_graph=source_graph,
   )
   pairs, scores = rank_point_pairs(p, q, source_graph, target_graph)

To use the incoming sites again at assignment time, keep the same
two maps and change the scoring step.

.. code-block:: python

   pairs, scores = rank_point_sites(
       p, q, source_sites[1:], target_sites[1:], spacing=10.0,
       aligned_source=local.aligned_source, target=target,
       mode="occupancy", prior_power=0.5,
   )

For each channel, project the aligned sites onto 13 directions along
the axes, face diagonals and body diagonals of a cube. Sort each
projection and sample the middle rank of 32 equal-mass intervals.
For projected values :math:`t`, average the sine and cosine of
:math:`t/s` over the samples at scales :math:`s=h/2,h,2h,4h`, where
:math:`h` is the spacing. Normalize the resulting 104 coordinates
to unit length. An owner with no sites gets zeros for that channel.

If both primary point arrays are in the target site's frame, supply
them as above. For each direction, let :math:`d` be the distance from
the projected primary point to the nearer of the two outer sampled
values. Append :math:`\operatorname{asinh}(d/h)/\sqrt{104}` for each
of the 13 directions. Omit both arrays when the instrument measuring
sites uses a separate frame or to use only the Fourier coordinates.
The spacing and multiplier above were
chosen for the fly comparison. Check their scale against your own
features and physical units.

Finding candidates beyond the original maps
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``expand_point_candidates`` before one-to-one selection if a
plausible pair can be missing from either map. Each direction searches
the complete opposite cloud using the attached sites. A pair can enter
both maps even when neither original map included it.

.. code-block:: python

   from reya.pointcloud import expand_point_candidates

   options = dict(spacing=10.0, aligned_source=local.aligned_source, target=target)
   expanded, reverse = expand_point_candidates(
       forward, backward, source_sites, target_sites, k=256, **options,
   )
   pairs, scores = rank_point_sites(
       expanded, reverse, source_sites[1:], target_sites[1:], **options,
   )

Here the first channel contains outgoing sites and the second contains
incoming sites. The search uses both. The ranking uses incoming sites
and fits its alignment again with anchors from the expanded maps.
With just one channel, pass the complete lists to both calls.

**Retrieval.** Fit the site transformation with the original anchors.
Calculate the mean channel overlap :math:`H` for every pair in blocks.
In the forward search, subtract half the target's maximum overlap from
each overlap. This discounts targets with stronger matches elsewhere.
The reverse search uses the source maximum. Each row proposes up to
``k`` pairs with positive raw overlap in descending order of the
adjusted score. If a tie crosses the boundary, omit the tied group.

When a row has no positive overlap and both primary position arrays
are available, propose up to ``k`` nearest primary points. For these
pairs use :math:`0.25/(1+(d/(2h))^2)` in place of the zero overlap.
This also covers owners with no sites. The usual anchor requirements
apply when ``align=True``.

**Weights.** Keep the union of these proposals and every pair from
either original map. Use the larger of the two overlap estimates
where they differ. Each direction applies a row-wise softmax to 32
times the unadjusted overlap on the union. Mix three parts of that
distribution with one part of the original row. The two returned
matrices have identical support after transposing one of them. A row
can have more than ``k`` entries because other rows can nominate it.

This step trades more computation and storage for higher coverage.
With :math:`n` and :math:`m` observations, it compares all
:math:`nm` pairs and adds at most :math:`k(n+m)` distinct edges to
the original union. A recovered candidate still has to win the
assignment and pass any score cutoff.

**Combining searches.** An additional search can recover candidates with
little site overlap. For the cross-specimen experiment, use the same
features and weighted graphs as the initial search and request more
neighbors in both directions.

.. code-block:: python

   from reya.pointcloud import supplement_point_candidates

   wide = match_point_features(
       local.aligned_source, target, source_features, target_features,
       source_graph=source_graph, target_graph=target_graph, k=256,
   )
   wide_reverse = match_point_features(
       local.aligned_target, source, target_features, source_features,
       source_graph=target_graph, target_graph=source_graph, k=256,
   )
   combined = supplement_point_candidates(expanded, reverse, wide, wide_reverse)
   pairs, scores = rank_point_sites(
       *combined, source_sites[1:], target_sites[1:], **options,
   )

Each new edge must have positive weights in both supplemental maps.
Its weight is their geometric mean. Add it only in directions where
the pair was missing, then normalize each row. This preserves the odds
between previous entries in a row.

To test occupancy while holding these candidates fixed, use

.. code-block:: python

   pairs, scores = rank_point_sites(
       *combined, source_sites[1:], target_sites[1:], mode="occupancy", **options,
   )

Combining balanced site weights
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two searches can favor different candidates for the same point.
To keep both sets of alternatives available during assignment, call
``point_site_weights`` for each search. It takes the same arguments as
``rank_point_sites`` and returns the sparse matrix of balanced weights
:math:`a_i A_{ij} b_j`. Source and target ordering must agree across
the searches. The sets of candidate edges can differ.

The example below uses the eight-candidate maps ``p, q`` from the search
with extra coordinates and the expanded maps ``combined`` above.

.. code-block:: python

   from reya.pointcloud import point_site_weights, rank_site_weights

   incoming = source_sites[1:], target_sites[1:]
   short = point_site_weights(
       p, q, *incoming, mode="occupancy", prior_power=0.5, **options,
   )
   broad = point_site_weights(*combined, *incoming, mode="occupancy", **options)
   pairs, scores = rank_site_weights((short + broad) * 0.5, mode="occupancy")

Each search fits its own alignment and balances its own candidates.
Keep the unmatched mass from each search by leaving the row sums
unchanged. An absent edge contributes zero. The example averages
weights before one-to-one selection, so a pair that lost to different
rivals in the two searches can still win. An edge found by only one
search receives half its weight. This can suppress a good match at
a high cutoff.

Sharing evidence for a missing candidate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If the searches have very different widths, a missing edge can mean
that a search has no good match for either endpoint. To distinguish
this case from a strong vote for another match, retain the two slack
vectors from each search.

.. code-block:: python

   from reya.pointcloud import rank_site_consensus

   short = point_site_weights(
       p, q, *incoming, mode="occupancy", prior_power=0.5,
       return_slack=True, **options,
   )
   broad = point_site_weights(
       *combined, *incoming, mode="occupancy", return_slack=True, **options,
   )
   pairs, scores = rank_site_consensus(short, broad)

Each result contains the same balanced matrix in ``weights`` and
the scaling factors in ``source_slack`` and ``target_slack``. The
24 balancing steps can leave some sums above one. Subtracting a
marginal from one can therefore give a negative estimate of slack.

For an edge present in both searches, assignment uses the mean weight.
Every such pair that still wins keeps its original occupancy score,
including the original mean weights of its rivals. For an edge present
in just one search, let :math:`w=A_{ij}a_i b_j` be its balanced
weight. Define :math:`h=\sqrt{a_i b_j}` in that search and let
:math:`g` be the corresponding geometric mean in the other search.

* Assign the candidate weight :math:`t=w(1+g)/2`. When both endpoints
  are free in the other search, :math:`g=1` and the pair competes at
  full weight. Strong alternatives there reduce the extra vote.
* For a winner, let :math:`r` be the largest competing assignment
  weight at either endpoint, zero if none exists. Score the pair by

  .. math::

     \min\left(\frac{wg}{wg+h},\ \frac{t^2}{t^2+r^2}\right).

The first term compares the evidence for matching with the slack for
leaving the endpoints unmatched. Its odds are :math:`g\sqrt{A_{ij}w}`.
Tiny slack can also arise when many candidates look equally good. The
second term limits the score to about one half in a near tie. The square
is a heuristic. Exact contested ties still abstain. Neither operation
adds new candidate edges. Scores are uncalibrated.

For a check with known identities, run
``python examples/point_sites.py --resample`` in a source checkout.
The example creates pairs of objects with the same center and
different directions of spread. Ten seeds give 3,000 matches per
sampling level. With 12 source and 17 target sites per object, mean
weights accepted 2,859 true matches and six errors at 0.775.
Sharing accepted 2,961 true matches and six errors. With 36 and 50
sites, the counts rose from 2,976 to 2,991 true matches with no errors
in either ranking. These are synthetic observations of the same objects.

How the fit works
-----------------

REYA lifts a point :math:`p` to the unit three-sphere in four dimensions.
For each cloud it solves for a center :math:`c` and scale :math:`s>0`
that make the weighted mean of the lifted samples zero.

.. math::

   q = (p-c)/s, \qquad
   u(q) = \frac{(2q,\ \lVert q\rVert^2 - 1)}{1+\lVert q\rVert^2}.

The lift retains radial information. ``register_point_clouds`` aligns
the balanced measures by
testing principal axes, signs and plausible axis permutations in three and
four dimensions. The initial score averages squared nearest-neighbor chord
distances in both directions and adds any landmark penalty. Above 2,048
points per cloud, the search samples queries by mass against the full trees.
The best four candidates undergo orthogonal closest-point refinement.
REYA refines the winner on all points. The ``seed`` controls sampling.

Projecting back yields one ambient Möbius map. It is conformal away from its
pole, where evaluation raises an error. The surface uniformization and
mesh certification steps do not apply. Refinement can bend the data
and has no conformality or injectivity guarantee.

Refinement and spacing
~~~~~~~~~~~~~~~~~~~~~~

The default ``auto`` mode checks each input independently. It measures
the median nearest-neighbor distance between distinct positions. When
this spacing is at most 8% of the cloud's root mean square spread per
coordinate on **both** sides, REYA uses robust fitting. This empirical
threshold is also the initial width of the robust loss. With sparse
samples, a genuine neighbor can be farther away than that width, so
the default instead averages closest-point displacements locally.

The robust fit starts with a weighted affine approximation to the
global transform. It then adjusts translation, stretch, rotation and
shear by minimizing a symmetric nearest-neighbor loss. A residual of
length :math:`d` contributes :math:`\log(1 + (d/h)^2)` at width
:math:`h`. Distant points have less influence than with squared
distance. Explicit landmarks retain a quadratic penalty.

REYA accepts the affine proposal only if it lowers the loss over both
complete clouds, preserves the selected handedness and keeps the
singular values between 0.5 and 2 in normalized coordinates. It then
fits local translations over overlapping neighborhoods at up to three
scales. A penalty on the control displacements limits local distortion.
For large inputs the fit samples queries while keeping all points
eligible as neighbors.

Synthetic checks
----------------

Run the following command from the source root or the extracted
``reya-pointcloud-repro`` kit. The kit's ``python reproduce.py --full``
runs the same 16 trials.

.. code-block:: sh

   python benchmarks/benchmark_pointcloud.py --full --output data/pointcloud.json

On eight shuffled 512-point clouds transformed by inversion, reflection
and a similarity, both stages recovered all 4,096 indices. A second test
independently drew 512 and 704 points from an asymmetric mixture and
deformed the target. We evaluated positions using the known warp of the
source, in units of the target root mean square radius. The median of
eight per-trial median errors fell from 0.1038 to 0.0748 for the fitted
positions and from 0.1040 to 0.0891 for interpolated target positions.
Refinement improved the former in seven trials and the latter in five.

Fruit fly brain experiments
---------------------------

These are development measurements on cell-body coordinates. The fitting
code sees independently shuffled positions. Cell type names are reserved
for scoring. A type occurring once in each selected population supplies a
**proxy pair**. Matching such a pair is a test of spatial agreement.
It cannot establish neuron identity.

* **Within FlyWire v783** we selected intrinsic neurons with complete
  soma coordinates and an annotated side. We aligned 57,867 left somata
  to 58,648 right somata using reflected orientation. The baseline reflects
  the first axis and aligns centroids. We scored 3,573 unique shared
  ``cell_type`` names.
* **Across specimens** we aligned 16,159 right central intrinsic FlyWire
  somata to 14,217 right somata in Janelia hemibrain v1.2.1. REYA searched
  both orientations and selected a reflection. The baseline aligns
  centroids and chooses among 48 signed axis permutations by symmetric
  mean nearest distance. We scored 1,440 unique shared names between
  ``hemibrain_type`` and ``type``, excluding composite and numeric FlyWire
  labels. The hemibrain covers a smaller region.

All target cells remain eligible, including those without a type label.
Distance is the median Euclidean distance from the fitted source position
to its proxy. The last two columns count proxies ranked first or included
in the support of up to eight neighbors.

.. list-table::
   :header-rows: 1

   * - Population
     - Method
     - Distance (µm)
     - First
     - In eight
   * - Within
     - Mirror
     - 27.42
     - 20
     - 147
   * - Within
     - Global
     - 27.42
     - 20
     - 108
   * - Within
     - Local
     - 19.68
     - 33
     - 192
   * - Within
     - Robust
     - 17.74
     - 48
     - 291
   * - Across
     - Signed axes
     - 31.85
     - 7
     - 27
   * - Across
     - Global
     - 31.83
     - 8
     - 49
   * - Across
     - Local
     - 29.02
     - 8
     - 47
   * - Across
     - Robust
     - 21.62
     - 22
     - 98

Automatic selection chose robust fitting for both comparisons. The local
rows use the original averaging method. Across specimens, nearest-cell
type agreement on 10,637 labeled source cells rose from 4.41% with local
averaging to 6.77% with robust fitting. The signed-axis baseline scored
5.68%. Even with robust fitting, fewer than 2% of the unique proxy pairs
were first choices. Positions alone provide weak evidence for identifying
individual neurons.

Stability under subsampling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We reran each comparison after reshuffling all rows (seed 1), then
independently retained 80% of each cloud in three more trials (seeds
2 through 4). Each trial also changed the registration seed. We scored
only original proxy pairs whose two members survived. Both methods used
the same global fit, clouds and evaluation pairs in each trial.

In all eight reruns robust fitting reduced the median distance and
increased the number of first and top-eight matches. Robust medians
ranged from 17.30 to 17.88 µm within FlyWire and 21.70 to 22.14 µm
across specimens. We developed the method on these two comparisons.
Resampling tests sensitivity to the input and seed. Validation on new
specimens is still open.

Ranking cells with connectivity
--------------------------------

We reranked the same two populations without changing their fitted
positions. These experiments use additional measurements. A correct
first choice means that the highest-weight target has the same unique
type name. No target was excluded based on its type, distance or missing
measurements.

.. list-table:: Recovery of the 3,573 within-specimen and 1,440 cross-specimen proxies
   :header-rows: 1

   * - Method
     - Within, first
     - Within, in eight
     - Across, first
     - Across, in eight
   * - Positions alone
     - 1.34%
     - 8.14%
     - 1.53%
     - 6.81%
   * - Add regional counts
     - 68.54%
     - 88.08%
     - 62.36%
     - 84.86%
   * - Add neighbor profiles
     - 78.34%
     - 92.70%
     - 70.14%
     - 89.24%
   * - Add graph matching
     - **93.76%**
     - **98.80%**
     - **96.39%**
     - **99.17%**
   * - Connectivity without positions
     - 93.67%
     - 98.66%
     - 95.56%
     - 99.03%

The combined method ranked 3,350 hemisphere pairs and 1,388
cross-specimen pairs first. The final row reruns the full matching
procedure with zero spatial weight. Most of the gain comes from
connectivity. The spatial fit still has the same median distances
reported above.

Outside the singleton pairs, we also checked the type of the first
choice for every remaining labeled source. Agreement rose from
10.67% to 91.34% within FlyWire and from 7.59% to 70.68%
across specimens. Any target of the same type counts here, even when
several cells share it. An untyped prediction counts as a miss.

What the extra coordinates measure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Regions.** For each point collect input synapses, input partners,
  output synapses and output partners by brain region. In each of the
  four blocks take the square root of the fraction in each region.
  Leave an empty block at zero. Add four log totals, each computed as
  :math:`0.15\log(1+n)` and centered at its own cloud's median.
* **Neighbors.** Sum the input and output synapse profiles of downstream
  cells with edge weights, normalize the resulting vector to unit length
  and multiply by 1.5. Repeat for upstream cells. These are four more
  blocks of regional coordinates. The two clouds use 78 shared regions
  within FlyWire and 55 across specimens, giving 628 and 444 extra
  coordinates per cell respectively.
* **Graph matching.** Use the directed connections between cells in
  each cloud to compare individual partners through the provisional
  soft map. Edge weights sum all contacts for a directed pair across
  regions. Retain edges with at least five contacts. Regional measurements
  also include connections outside the respective cloud.

We mirrored region names on the left for the hemisphere comparison.
Both anatomical sides are right in the comparison across specimens.
We matched common region names, pooled the two sides of the inferior
bridge and grouped mushroom body subdivisions to match the FlyWire
regions. Merging sums per-region counts, so a partner can count in
several subdivisions. Both comparisons omit the unassigned region from
the profiles. The loader in ``benchmarks/synapse_features.py`` gives the
exact mapping.

The method uses cell identifiers only to join measurements within each
dataset. Type labels are excluded from the vectors, graphs and fitting.
**Connectivity also informed the reference types**, as described by
`Schlegel et al. on cell typing <https://www.nature.com/articles/s41586-024-07686-5>`_.
The scores describe agreement with those annotations. They cannot
establish individual identity across animals.

The report includes the development half used to compare graph settings
and the remaining pairs. For each comparison, shuffle the name-sorted
pairs with seed 2026 and take the first half, rounded down, for development.
The earlier spatial work and exploratory regional comparisons used
these datasets. The two comparisons also share 1,407 FlyWire proxy cells.
Neither split is independent validation.

Known identities under simulated changes
-----------------------------------------

To test individual matches, we created two noisy views of the **same**
16,159 right central FlyWire cells. For each directed pair and region,
we randomly split the synapse count between the two views with a
binomial draw at probability one half. We independently retained 80%
of the cells in each view, shuffled them and added independent Gaussian
noise of standard deviation 10 µm per axis. We rebuilt each view's
measurements and graph using only its retained cells and contacts.

Each trial searched all 12,927 targets. We scored only cells present
in both views. A match to a different cell of the right type counted
as a miss. The last two columns restrict scoring to queries with at
least one other target of the same nonempty type.

.. list-table::
   :header-rows: 1

   * - Method
     - First
     - In eight
     - First, repeated type
     - In eight, repeated type
   * - Geometry
     - 0.76%
     - 6.10%
     - 0.74%
     - 5.63%
   * - Add regions and neighbors
     - 53.01%
     - 73.54%
     - 42.79%
     - 66.81%
   * - Add graph matching
     - **64.17%**
     - **83.09%**
     - **55.15%**
     - **78.25%**

The table pools 31,023 queries over three trials with seeds 0, 1 and 2,
including 22,519 queries with repeated target types. A cell can occur
in multiple trials. First-choice recovery ranged from 63.22% to 65.31%.
These simulated observations share the underlying anatomy and reconstruction
errors. They test robustness to missing cells, split counts and position
noise within one animal.

Matching repeated types with fewer observations
-----------------------------------------------

A five-contact cutoff can remove real partners after splitting the
counts. We compared three methods on the same observations in each
trial. Each method searches every target. Evaluation uses the original
cell indices. A repeated type has at least two cells with that nonempty
type in the target. Type names only define the subgroup being scored.

* **Five contacts** replays the weighted graph method above. It keeps
  connections with at least five observed contacts in a view.
* **All contacts** keeps every positive connection for the neighbor
  coordinates and graph matching. It uses the same weighted matcher.
* **Partners** uses the same measurements as all contacts. It switches
  to ``graph_mode="partners"`` with ``spatial_weight=4`` and
  ``graph_weight=32``. We chose these settings using the first split
  trial and a version of that trial with randomly missing links.

**Split counts** reuses seeds 0, 1 and 2. All 331,428 directed pairs
in the input graph have at least five contacts before splitting. If
one view sees one to four contacts for a pair of shared cells, the
other view must also see that link. This makes the split favorable
to methods that use the presence of partners.

**Independent counts** uses seeds 11, 12 and 13. Each view independently
loses 20% of directed connections in expectation. A lost connection
disappears from every region. For each remaining connection and region
we draw a Poisson count with mean half the original count, independently
in each view. We keep the same cell sampling rate and positional noise.
The two sets of counts need not add up to the original counts.

.. list-table:: Exact identity among all 12,927 candidates per trial
   :header-rows: 1

   * - Observations
     - Method
     - First, all
     - In eight, all
     - First, repeated
     - In eight, repeated
   * - Split
     - Five contacts
     - 64.17%
     - 83.09%
     - 55.15%
     - 78.25%
   * - Split
     - All contacts
     - 94.65%
     - 98.11%
     - 93.12%
     - 97.63%
   * - Split
     - Partners
     - **96.84%**
     - **98.88%**
     - **96.04%**
     - **98.67%**
   * - Independent
     - Five contacts
     - 55.32%
     - 75.27%
     - 44.63%
     - 68.39%
   * - Independent
     - All contacts
     - 77.27%
     - 88.09%
     - 70.23%
     - 84.15%
   * - Independent
     - Partners
     - **87.48%**
     - **94.55%**
     - **83.50%**
     - **92.89%**

The first three trials include 22,519 queries with repeated target types.
The three independent trials include 22,431 such queries out of 31,067
shared cells, counting each trial separately. Among directed source
links between shared cells, 99.12% were also present in the target
after splitting, compared with 77.99% under independent observation.

**Allowing unmatched points.** We also applied ``supported_point_pairs``
with its default thresholds to every source in partner mode, including
those with no true target. Precision counts correct pairs among accepted
pairs. Recall counts accepted correct pairs among all shared cells.
The last column counts false acceptances among sources with no target.

.. list-table::
   :header-rows: 1

   * - Observations
     - Correct / accepted
     - Precision
     - Recall
     - Accepted without a target
   * - Split
     - 28,614 / 28,996
     - 98.68%
     - 92.23%
     - 352 / 7,758
   * - Independent
     - 21,722 / 22,171
     - 97.97%
     - 69.92%
     - 226 / 7,714

**Transfer to the cross-specimen task.** With the same 1,440 singleton
type proxies, the default weighted settings ranked 1,388 first.
The partner settings ranked 1,384 first. Type agreement on all 10,637
labeled sources fell from 74.16% to 71.02%.

These trials measure recovery under simulated observation errors.
Both views come from the same underlying reconstruction. They give no
independent evidence of individual identity across specimens. The
weighted mode remains the default for aligning different datasets.

Precision and recall for exact matches
---------------------------------------

We replayed the three independent-count trials and repeated them with
fresh seeds 21, 22 and 23. We chose the reciprocal score and the two
cutoffs on the original trials. The fresh trials resample the same
reconstruction. They test sensitivity to the observation noise and
sampling, with no new specimens. Both methods see identical inputs
within each trial. Original cell indices enter only during scoring.

.. image:: _static/precision-recall.svg
   :alt: Reciprocal and one-way rankings on the original and fresh trials, zoomed to high precision.

The orange dot shows the previous filter with both thresholds in place.
For the blue curve we removed the two thresholds and ranked one-way
winners by the filter's collision score, weight times overlap. The
green curve ranks reciprocal pairs. Its ring marks score 18.
Average precision sums each increase in recall times the precision
after accepting all pairs tied at that score. All shared cells enter
the recall denominator, even if neither map proposes the true pair.

.. list-table::
   :header-rows: 1

   * - Trials
     - Selection
     - Correct / accepted
     - Precision
     - Recall
     - Accepted without a target
   * - Original
     - Previous filter
     - 21,722 / 22,171
     - 97.97%
     - 69.92%
     - 226 / 7,714
   * - Original
     - Score ≥ 18
     - 24,155 / 24,629
     - 98.08%
     - 77.75%
     - 320 / 7,714
   * - Original
     - Score ≥ 20
     - 22,664 / 22,913
     - 98.91%
     - 72.95%
     - 170 / 7,714
   * - Fresh
     - Previous filter
     - 21,587 / 22,045
     - 97.92%
     - 69.50%
     - 244 / 7,719
   * - Fresh
     - Score ≥ 18
     - 24,078 / 24,570
     - 98.00%
     - 77.52%
     - 327 / 7,719
   * - Fresh
     - Score ≥ 20
     - 22,541 / 22,794
     - 98.89%
     - 72.57%
     - 169 / 7,719

Average precision rose from 84.54% to 87.49% on the original trials
and from 83.85% to 86.78% on the fresh trials. Cutoff 18 recovers more
pairs but accepts more sources with no target. Cutoff 20 reduces
these errors while still recovering more pairs than the previous filter.
On the fresh trials, score 18 gave 97.69% to 98.30% precision. In
trial 23, precision fell from 98.65% to 98.00% while recall rose
from 67.66% to 77.75%. Score 20 improved both metrics on each
fresh trial.

On the original trials, the reciprocal curve reached **78.10% recall**
at or above the previous filter's precision and **99.22% precision**
at or above its recall. These are two separate thresholds selected
after scoring. At a 99% precision floor, recall reached 46.99% for
the one-way ranking and 72.18% for reciprocal ranking.
On the fresh trials the reciprocal curve reached 71.69% recall at
the same 99% precision floor.

Checking a different specimen
-------------------------------

We matched 16,159 right central FlyWire cells to 14,217 hemibrain
targets with the default weighted graph settings in both directions.
All points competed before we selected the sources with reference
annotations. The table gives **agreements / proposed pairs** among
those sources. Eligible counts include sources left unmatched.

.. list-table::
   :header-rows: 1

   * - Reference
     - Eligible
     - Previous filter
     - Score ≥ 18
     - No cutoff
   * - Singleton type
     - 1,440
     - 591 / 592
     - 1,075 / 1,076
     - 1,379 / 1,405
   * - Type and glomerulus
     - 19
     - 0 / 0
     - 1 / 1
     - 16 / 18
   * - Type and morphology
     - 2,135
     - 80 / 88
     - 122 / 136
     - 1,016 / 1,804

On the morphology reference, score 18 increased recall from 3.75%
to 5.71% while precision fell from 90.91% to 89.71%. The cutoff
selected on simulated observations misses most of these pairs.

* Singleton types occur once on each side.
* For repeated types, a unique combination of type and right
  protocerebral bridge glomerulus identifies a small anatomical
  reference set. We used the FlyWire community labels by Dustin
  Garner (Sung Soo Kim Lab) dated 12 October 2023 and the hemibrain
  instance names. The previous filter made no proposals on this set.
* For morphology we used the mirrored FlyWire similarity scores for
  anatomical right-to-right comparison. See the
  `note on anatomical sides <https://gist.github.com/schlegelp/b52b3af9645fcaa49cbf21d379c1d064>`_.
  We took strictly positive, unique mutual best scores across all
  covered cells, then required the same nonempty type repeated in
  both cohorts.

These checks measure proxy agreement. The matcher uses neither the
reference labels nor the morphology scores. Cell typing itself can
use connectivity and morphology, and the reference sets favor
distinctive cells. They cannot establish individual identity across
brains. Do not pool their counts.

Synapse locations across specimens
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Adding incoming synapse locations doubled agreements with the 2,135
morphology proxies at the selected cutoffs. Precision rose by 2.02
percentage points overall and fell by about one point on reserved types.

We split the proxies by type before developing the site ranking.
We hashed each type name prefixed with ``reya-cross-v1/`` using
SHA-256 and ``utf-8`` encoding. An even digest put the entire type
in development (590 types). Odd digests put 595 types in reserve.
We used development results to choose incoming sites, 10 µm grid
spacing and the 0.85 cutoff. Both rankings used the same two
population-wide maps. All cells competed before evaluation.
Average precision uses the full ranking and counts unproposed
references as misses.

.. list-table::
   :header-rows: 1

   * - Proxy set
     - Selection
     - Agreements / accepted
     - Precision
     - Recall
     - Average precision
   * - Development (1,125)
     - Graph ≥ 18
     - 59 / 67
     - 88.06%
     - 5.24%
     - 31.50%
   * - Development (1,125)
     - Incoming ≥ 0.85
     - 123 / 132
     - 93.18%
     - 10.93%
     - 39.77%
   * - Reserved (1,010)
     - Graph ≥ 18
     - 63 / 69
     - 91.30%
     - 6.24%
     - 39.26%
   * - Reserved (1,010)
     - Incoming ≥ 0.85
     - 121 / 134
     - 90.30%
     - 11.98%
     - 47.24%
   * - All (2,135)
     - Graph ≥ 18
     - 122 / 136
     - 89.71%
     - 5.71%
     - 35.17%
   * - All (2,135)
     - Incoming ≥ 0.85
     - 244 / 266
     - 91.73%
     - 11.43%
     - 43.29%

.. image:: _static/site-transfer.svg
   :alt: Graph and incoming site precision versus recall on development and reserved types.

**At a common precision floor.** At 90% precision or better, pooled
recall reached 6.04% for the graph (129 agreements) and 13.16% for
incoming sites (281). On reserved types the corresponding recalls
were 6.83% and 13.56%. These thresholds were selected after scoring.
The fixed cutoffs in the table show what transferred from development.

For a stricter setting, a score of at least 0.90 gave 174 agreements
in 182 proposals (95.60% precision, 8.15% recall). On reserved types
it gave 85 in 90 (94.44% precision, 8.42% recall). This additional
comparison is descriptive. A score of 0.90 is not a probability.

**Where matches are lost.** Only 1,763 of the 2,135 proxy pairs
appeared among the eight candidates in both directions. This caps
recall at 82.58% before ranking. With incoming sites, one-to-one
selection retained 1,117 agreements before thresholding. Of these,
244 passed the cutoff.

**Which locations help.** For development types, average precision
was 35.30% for outgoing sites, 38.84% for both channels and 39.77%
for incoming sites. On reserved types the same choices gave 45.30%,
47.96% and 47.24%. On the separate singleton check, incoming sites
gave 1,217 agreements in 1,218 proposals. On the 19 glomerulus
proxies they gave 4 in 5, and average precision fell from 80.46%
to 76.21%.

The split tests transfer across types within the same two brains.
The earlier graph benchmark already reported their pooled results.
Synapse locations reflect neuronal shape, so agreement with morphology
is only a proxy for correspondence. Validation on additional specimens
with independent references remains open.

Recovering missing candidates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Of the 2,135 cross-specimen morphology proxies, 81 appeared in just
one direction of the original graph search and 291 in neither.
We used the same maps with eight candidates per row to align the
incoming and outgoing site distributions. Each row could propose
up to 256 neighbors by site overlap, with the primary position
fallback described above. We retained every pair proposed in
either direction. The separate wider graph control requested 256
neighbors from the original feature matcher in each direction.

The table counts distinct pairs supported in both directions before
one-to-one selection. Population edges include all cells, including
those with no reference. The two searches have the same per-direction
budget but different total edge counts because site expansion takes
the union and the graph control requires reciprocity.

.. list-table::
   :header-rows: 1

   * - Candidate search
     - Population edges
     - Available proxies
     - Missing proxies
   * - Original graph, 8 neighbors
     - 54,823
     - 1,763
     - 372
   * - Wider graph, 256 neighbors
     - 2,012,706
     - 2,002
     - 133
   * - Site expansion
     - 5,396,505
     - 2,134
     - 1
   * - Combined
     - 6,321,080
     - 2,135
     - 0

The site search recovered **371 of 372**. The remaining pair appeared
in both directions of the wider graph search. After inspecting this
result, we combined the two searches. The combined search retained
2.75% of all possible pairs, including every reference pair.
This last comparison is exploratory. The reserved types informed
the decision to combine searches.

.. list-table::
   :header-rows: 1

   * - Ranking
     - Cutoff
     - Agreements / accepted
     - Precision
     - Recall
     - Average precision
   * - Original
     - 0.85
     - 244 / 266
     - 91.73%
     - 11.43%
     - 43.29%
   * - Original
     - 0.775
     - 373 / 427
     - 87.35%
     - 17.47%
     - 43.29%
   * - Site expansion
     - 0.85
     - 184 / 190
     - 96.84%
     - 8.62%
     - 46.13%
   * - Site expansion
     - 0.775
     - 284 / 303
     - 93.73%
     - 13.30%
     - 46.13%
   * - Combined
     - 0.85
     - 181 / 187
     - 96.79%
     - 8.48%
     - 45.98%
   * - Combined
     - 0.775
     - 277 / 298
     - 92.95%
     - 12.97%
     - 45.98%

**From retrieval to acceptance.** Of the 371 recovered by site expansion,
61 won an assignment and four passed the 0.775 cutoff. Of the 372
recovered by the combined search, 58 won and four passed. The cutoff
also changes how many previously available pairs pass. Counting all
2,135 sources before thresholding, the original ranking agreed with 1,117,
site expansion with 1,166 and the combined search with 1,162.

.. image:: _static/expansion.svg
   :alt: Precision versus recall for the original and site-expanded candidate lists.

**Which search to use.** Site expansion alone gave the highest average
precision on these proxies. The combined search maximized coverage.
The numerical score scale changed when we mixed the candidate weights.
We chose 0.775 using development results and kept the original 0.85
for comparison. On reserved types, the site search at 0.775 gave
140 agreements in 149 proposals. The combined search gave 138 in 148.
At a 90% precision floor, pooled recall reached 13.16% originally,
20.28% after site expansion and 20.05% with both searches. These
three thresholds were selected after scoring.

**Checks with other annotations.** From the two pinned annotation
tables we selected repeated types for which a type and an
``ito_lee_hemilineage`` value together identify a unique cell on each
side. We excluded blank and ``putative_primary`` values. This gave
125 pairs across 40 types. We also checked the 74 whose source
cells were absent from the morphology set. Average precision on
these 74 fell from 48.75% to 41.22% with site expansion and 40.97%
with both searches. On all 125 it fell from 59.37% to 51.87% and
50.90%, respectively. On 19 glomerulus proxies it fell from 76.21%
to 71.32% and 70.85%. These checks share the same two brains.
The morphology gains do not establish improved individual identity
or transfer to a new specimen.

Assignment on fixed candidates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We kept the **6,321,080 combined candidates** and their input weights
fixed. Both rankings use incoming sites. The default mass comparison
uses a 10 µm grid. Occupancy adds a 5 µm grid and adjusts confidence
for competition after selection. We used 0.775 for both to track the
same numerical cutoff. The two score scales differ.

Among the **372 recovered pairs**, occupancy retained 48 of the
58 earlier agreements, lost 10 and gained 15. All four that previously
passed the cutoff still passed, along with two more. On the development
types the number assigned rose from 38 to 43. On the reserved types
it stayed at 20. Most recovered pairs still lose during assignment.

We also checked whether preserving strong earlier matches helps with
hemilineage. The benchmark's ``protect_prior`` restores any displaced
pair that scored at least 0.5 in the original eight-neighbor site ranking.
It removes occupancy pairs that claim either endpoint. An undisplaced
pair keeps its occupancy score and a restored pair uses its original
score. The benchmark leaves newly freed endpoints unmatched.

.. list-table::
   :header-rows: 1

   * - Method
     - Assigned among 372
     - Passed among 372
     - Assigned among 2,135
     - Agreements / accepted
     - Precision
     - Recall
     - Average precision
   * - Mass
     - 58
     - 4
     - 1,162
     - 277 / 298
     - 92.95%
     - 12.97%
     - 45.98%
   * - Occupancy
     - 63
     - 6
     - 1,193
     - 396 / 436
     - 90.83%
     - 18.55%
     - 47.28%
   * - Protected
     - 56
     - 4
     - 1,172
     - 399 / 442
     - 90.27%
     - 18.69%
     - 46.23%

.. image:: _static/assignment.svg
   :alt: Precision and recall for mass and occupancy on the same combined candidate pairs.

**Comparing at equal precision floors.** The curves cross. At 85%
precision or better, mass, occupancy and protection reached 551, 573
and 549 agreements. At 90% they reached 428, 409 and 406. At 95% they
reached 254, 232 and 250. These are the largest counts after inspecting
each curve. Occupancy improved average precision while mass retained
an advantage at the 90% and 95% floors.

**Other annotations.** On the 125 hemilineage proxies, average precision
went from 50.90% with mass to 49.08% with occupancy and 53.66% with
protection. On the 74 other sources it went from 40.97% to 39.85%
and 43.44%. Protection only partly recovered the original 59.37%
and 48.75%. On the 19 glomerulus proxies, occupancy and protection
both fell to 66.08% from 70.85%. On the 1,440 singletons, average
precision was 96.06%, 96.13% and 96.41%, respectively.

We explored assignment and scoring rules on development types and
tested protection after seeing the hemilineage regression. This
comparison reuses two specimens and previously inspected proxy sets.
Neither the reserved types nor the annotation checks provide independent
validation. Matching uses no morphology scores or hemilineage labels.

Site coordinates at eight candidates per row
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Can a short list recover more repeated types? We used the same
16,159 FlyWire and 14,217 hemibrain cells as above. We added site
coordinates to the 444 regional and partner features, then repeated
the weighted graph search in both directions. Each search retained
eight candidates per row. Both variants used the original maps for
site alignment, a spacing of 10 µm and a multiplier of two for the
new columns. We kept the primary alignment fixed.

The 208 Fourier coordinates describe outgoing and incoming synapses
separately. The full set adds 26 distances from the soma to projected
boundaries. The table counts agreements with the 2,135 morphology
proxies. The first choice is the forward map's largest weight.
Reciprocal means that the pair occurs in both lists. We used
``rank_point_pairs`` for one-to-one assignment and a cutoff of 18.

.. list-table::
   :header-rows: 1

   * - Added coordinates
     - First choice
     - Reciprocal
     - Assigned
     - Average precision
     - Agreements / accepted
     - Precision
   * - None
     - 1,072
     - 1,763
     - 1,016
     - 35.17%
     - 122 / 136
     - 89.71%
   * - Fourier
     - 1,125
     - 1,803
     - 1,069
     - 39.09%
     - 194 / 215
     - 90.23%
   * - Fourier and boundaries
     - 1,138
     - 1,811
     - 1,080
     - 39.55%
     - 201 / 227
     - 88.55%

**Where the gains came from.** The full set recovered 64 of the 372
missing pairs and lost 16 previously available pairs. Only 14 of the
64 won assignment. The other 50 net additional agreements came from
changes among pairs that were already available. Average precision
rose from 31.50% to 36.60% on development types and from 39.26% to
42.83% on reserved types. Fourier alone reached 42.92% on reserved
types and gave the highest pooled precision at the fixed cutoff.

**Other annotations.** Adding all 234 coordinates raised average
precision from 62.78% to 67.06% on the 125 hemilineage proxies and
from 52.48% to 54.04% on the 74 other sources. It rose from 80.46%
to 88.87% on the 19 glomerulus proxies and fell from 95.68% to
95.45% on the 1,440 singletons.

**Left and right in FlyWire.** We also matched 16,130 left and 16,159
right intrinsic central neurons using a reflected alignment. This
comparison starts with 628 regional and partner features. Of 3,315
type labels unique on both sides, the graph assignment recovered
3,113. Fourier alone recovered 3,138 and the full set recovered 3,133.
Average precision was 93.51%, 94.35% and 94.21%, respectively.
These central populations are smaller than those in the original
whole-hemisphere comparison.

**Wider search.** In a separate exploratory check we mixed the maps
before occupancy ranking. For each direction we took 75% of the
combined map from the assignment experiment and 25% of the new
eight-candidate map with all 234 columns. We ran ``rank_point_sites``
on incoming sites with the same 10 µm spacing and ``mode="occupancy"``.
Average precision on the morphology proxies fell from 47.28% to
46.99%. The number of agreements at a 90% precision floor fell from
409 to 396. The gains in the short lists did not carry over to this
combination.

These are exploratory comparisons on previously inspected brains.
We tried several encodings on development types. Synapse locations
also describe morphology, which limits what agreement with a
morphology proxy can establish about individual cell identity.

Assignment after adding synapse coordinates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Of the **64 recovered pairs**, 14 won graph assignment. Among the
other 50, a stronger graph match took only the source in 19 cases,
only the target in 11 and both in 20. Even before one-to-one
selection, none of the 64 scored at least 18. Changing the solver
alone could not bring those pairs above that cutoff.

We kept the **58,956 reciprocal candidates** from the eight-candidate
search with all 234 extra coordinates. We compared graph scoring
with two occupancy rankings using incoming sites at 10 and 5 µm.
The two occupancy rankings used identical alignment anchors. The
second softened each map with a power of 0.5 before computing the
affinity. All three used the same greedy one-to-one selection.

.. list-table::
   :header-rows: 1

   * - Scoring
     - Assigned among 64
     - Assigned among 2,135
     - Average precision
     - Hits at ≥90% precision
     - Hits at ≥95% precision
   * - Graph
     - 14
     - 1,080
     - 39.55%
     - 192
     - 105
   * - Occupancy
     - 29
     - 1,150
     - 45.00%
     - 364
     - 216
   * - Softened occupancy
     - 31
     - 1,158
     - 45.77%
     - 397
     - 231

Precision floors use the largest number of agreements reached after
inspecting each full curve. At the 90% floor, only two of the 397
softened agreements came from the 64 recovered pairs. The earlier
wide occupancy search still reached 409 agreements at that floor
and 47.28% average precision across 6,321,080 candidates.

.. image:: _static/site-prior.svg
   :alt: Precision and recall for graph scoring and softened occupancy on the same short lists.

**Fixed cutoffs.** The graph score of 18 retained 201 agreements in
227 accepted pairs. At 0.775, ordinary occupancy retained 538 in 631
(85.26% precision), including four of the 64. Softening retained
374 in 416 (89.90%), including one of the 64. A common numerical
cutoff selected different parts of the curves.

**Scope of the gain.** We explored weight transformations on development
types. Softening raised occupancy average precision from 42.02% to
43.52% there. On the previously inspected reserved types it went from
48.32% to 48.29%. On 125 hemilineage proxies, graph, occupancy and
softened occupancy scored 67.06%, 64.87% and 62.40%, respectively.
On 19 glomerulus proxies the same scores were 88.87%, 88.19% and
82.17%. This is an optional setting for ambiguous candidate lists.
These two brains provide no independent validation.

Consensus across short and wide searches
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We balanced each search separately and gave the two matrices equal
weight before assignment. The short search used all 234 extra
coordinates and a prior power of 0.5. The wide search used the
expanded and supplemented maps with power one. Both used incoming
sites for occupancy scoring. The union added just ten edges to the
6,321,080 in the wide search.

For an exploratory check, we also **rescored the same winners**.
The peak score replaces the winner's mean weight :math:`s` with its
larger weight in the two searches. The rival weights :math:`r,c`
still come from the mean matrix. This lets a strong match proposed
by only one search clear a high cutoff. The benchmark computes this
variant in ``peak_scores``.

.. list-table:: Agreements with 2,135 reciprocal morphology proxies
   :header-rows: 1

   * - Ranking
     - Assigned
     - Average precision
     - At 90%
     - At 95%
     - At 0.775
   * - Short
     - 1,158
     - 45.77%
     - 397
     - 231
     - 374 / 416
   * - Wide
     - 1,193
     - 47.28%
     - 409
     - 232
     - 396 / 436
   * - Consensus
     - 1,199
     - 47.85%
     - 415
     - 291
     - 378 / 413
   * - Consensus with peak scores
     - 1,199
     - 47.62%
     - 447
     - 261
     - 437 / 485

The precision floors use the last qualifying point on each complete
curve. The last column gives agreements / accepted pairs at a fixed
score. At that cutoff consensus had 91.53% precision and peak scoring
had 90.10%. Peak scoring accepted 59 more agreements and 13 more
disagreements. On the 125 hemilineage proxies its precision fell from
51 / 55 (92.73%) to 58 / 69 (84.06%).

**Equal review budget.** The wide cutoff accepted 436 pairs. At the
same count in each ``morphology_all`` threshold table, short, wide,
consensus and peak scoring reached 392, 396, 394 and 399 agreements.
Most of the gain from peak scoring at 0.775 came from accepting more
pairs.

.. image:: _static/site-consensus.svg
   :alt: Wide and consensus rankings for development and reserved types, with fixed cutoffs marked.

**Which pairs benefited?** Of the 64 proxies recovered by adding site
coordinates, the short search assigned 31, the wide search 23 and
consensus 33. At 0.775, consensus retained three and peak scoring
retained five. Over the larger set of 372 originally missing pairs,
the wide search assigned 63 and consensus assigned 54. At 0.775 the
wide, consensus and peak rankings retained six, three and six.

**Variation across cell types.** Compared with the wide search,
consensus raised average precision from 44.81% to 45.58% on development
types and from 50.04% to 50.38% on previously inspected reserved types.
At the 90% precision floor, agreements fell from 209 to 208 and from
218 to 206 in the separate groups. The pooled curve uses a common
threshold for both groups, so its counts can move differently.

We resampled the 1,185 cell types with replacement 2,000 times, using
the same draw for each ranking. Each type brought along all of its
eligible sources, including unassigned ones. The middle 95% of paired
differences in average precision ranged from −0.44 to +1.57 percentage
points against the wide search and from +1.06 to +3.08 against the
short search. On the hemilineage check, consensus reached 57.50%
average precision, between wide (49.08%) and short (62.40%). The
resampling holds assignments fixed. These exploratory comparisons
cannot establish performance on another brain.

Reciprocal mass and soma alignment
-----------------------------------

We used the central populations from the coordinate experiment. The
left–right comparison here covers 16,130 and 16,159 FlyWire cells,
with 3,315 singleton proxies. Across specimens the comparison covers
16,159 and 14,217 cells with 1,440 singleton proxies.

First, match regional measurements and graph profiles in both
directions with position weight zero and eight candidates per row.
Use these two maps to orient the lifted points. The second and third
rows use the same pair evidence for orientation. Only the point
masses change. The next two rows apply local shifts to the reciprocal
fit. The marks are square roots of separately normalized regional
distributions of incoming synapses, incoming partners, outgoing
synapses and outgoing partners.

.. list-table:: Median distance to a singleton type proxy in µm
   :header-rows: 1

   * - Fit
     - Across specimens
     - Left–right
   * - Global, positions alone
     - 31.83
     - 19.54
   * - Global, uniform mass with pair evidence
     - 28.55
     - 20.06
   * - Global, reciprocal mass
     - 23.76
     - 19.46
   * - Local, spatial neighbors
     - 18.80
     - 15.41
   * - Local, neighbors weighted by marks
     - **18.48**
     - **14.75**
   * - Local, query rows excluded from pair evidence
     - 18.55
     - 14.79
   * - Earlier robust fit using positions alone
     - 21.62
     - 17.07

Across specimens, 51,912 reciprocal pairs contributed to the fit.
The effective sample size :math:`1/\sum_i a_i^2` was about 7,587
on the source side and 7,320 on the target side. Strong reciprocal
evidence concentrates the mass on fewer cells.

**Query exclusion.** We divided shuffled source indices into five
groups by their remainder modulo five. For each group we zeroed its
rows of :math:`W` before computing both marginals, orientation and
local shifts. We reported each source only when its rows were absent.
The complete graphs, regional measurements, uniform background and
point locations remain available. This checks sensitivity to each
query's own proposed matches. Both populations had already been
inspected during development.

**Proximity and identification.** Among 1,440 cross-specimen proxies,
the marked fit placed 129 proxies among the nearest eight cells,
up from 98 for robust geometry. The number ranked first stayed at
22. Within the central FlyWire populations, top-eight agreement
rose from 296 to 380 and first choices stayed at 60.
On the 2,135 repeated-type morphology proxies, median distance
fell from 20.32 to 15.64 µm, or 15.72 µm with query exclusion.
Top-eight agreement rose from 116 to 191. First choices rose
from 24 to 26.

**Ranking with position coordinates.** We also compared one-to-one
graph assignments on identical reciprocal candidates, without site
histograms. For 2,135 repeated-type morphology proxies the graph alone
reached 32.36% average precision. Six position coordinates from robust
geometry raised this to 34.04%. Using the marked fit instead reached
34.61%. At score 18 the graph alone retained 104 agreements in 115
accepted pairs. With the marked coordinates it retained 80 in 83.
The cutoff selects fewer pairs because the distance term only
subtracts from the score.

Compared with the six columns from robust geometry, the marked
coordinates improved average precision from 30.60% to 32.13% on
development types but slipped from 37.91% to 37.46% on the previously
inspected reserved types. On the 125 hemilineage proxies, average
precision rose from 34.79% to 38.59%. The small set of 19 glomerulus
proxies showed a loss in spatial accuracy. Median distance rose
from 23.38 to 30.26 µm. The site consensus comparison above uses
additional synapse locations and much wider candidate lists.

**Should density itself be a matching coordinate?** We appended three
columns to the six position coordinates. Each was the log of the
spherical density at the observed point, divided by :math:`\sqrt{3}`,
at chord bandwidths 0.05, 0.10 and 0.20. Average precision fell from
34.61% to 34.23% on the morphology proxies. It also fell separately
on development and reserved types. For these data we use reciprocal
mass to guide alignment and keep the six position coordinates for
ranking. The extra log-density columns remain a benchmark comparison.

Position prediction with the query's own matches
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``query_fraction=0.5``, median distance on singleton proxies
fell from 18.48 to 16.99 µm across specimens and from 14.75 to
13.48 µm across hemispheres. The number of proxies found among the
eight nearest target positions rose from 129 to 198 and from 380 to
562 respectively. First choices rose from 22 to 54 and from 60 to
171. These predictions reuse evidence from the query. The row-exclusion
comparison above tests how well other observations predict its position.

On the 2,135 morphology proxies, median error fell from 15.64 to
14.83 µm and top-eight agreement rose from 191 to 229. Using these
positions to rank the graph candidates reduced average precision
from 34.61% to 34.55%. For the site assignment below we therefore
kept the neighbor estimate without the extra step.

Position uncertainty in site assignment
-----------------------------------------

We held the 6,321,090 reciprocal candidates in the union fixed.
Consensus used the original forward geometry. The two-way fit changed
both the registration and the direction of comparison. It used the
marked reciprocal fit without the query step and averaged squared
distances in both frames. Scaling then used the same residuals with
128 neighbors and a scale of 20 µm. Both searches used the same
position penalty before balancing.

.. list-table:: Agreement on 2,135 repeated-type morphology proxies
   :header-rows: 1

   * - Scoring
     - Assigned
     - Average precision
     - At 90%
     - At 95%
     - At 0.775
   * - Consensus
     - 1,199
     - 47.85%
     - 415
     - 291
     - 378 / 413
   * - Consensus with partners
     - 1,199
     - 47.85%
     - 434
     - 317
     - 384 / 418
   * - Two-way density fit
     - 1,215
     - 48.43%
     - 413
     - 287
     - 383 / 420
   * - Locally scaled
     - 1,221
     - 48.63%
     - 414
     - 286
     - 381 / 418
   * - Scaled with partners
     - 1,221
     - 48.70%
     - 416
     - 306
     - 398 / 438

**Partner comparison.** The benchmark also rescored each selected pair
using the overlap of its outgoing partners. Weight a connection of
strength :math:`c` to a cell receiving edges from :math:`n` cells by
:math:`\sqrt{c}(1+n)^{-0.15}`, ignoring self-loops. For the resulting
rows :math:`a,b`, use the original short search weights
:math:`M_{kl}=\sqrt{P_{kl}Q_{lk}}` before softening and compute

.. math::

   O = \frac{2\sum_{k,l} M_{kl}a_k b_l}
            {10+\sum_{k,l}M_{kl}(a_k^2+b_l^2)}.

Multiply the odds of the site score by :math:`\exp(O-0.5)`.
This reuses the graph and changes the score cutoff's meaning.
A pair with no partner overlap now needs a site score of about
0.8503 to clear 0.775. At the same review budget of 413 pairs,
consensus and the scaled ranking with partners both reached 378
agreements. At 438 pairs the counts were 396 and 398.

.. image:: _static/site-density.svg
   :alt: Precision versus recall for consensus and locally scaled assignment with partner scoring.

**Where the gain occurred.** Of the original 372 misses, consensus
assigned 54 and local scaling assigned 60. Both assigned 33 of the
64 retrieved by adding site coordinates. Only three of the 372
cleared 0.775 in either ranking, even with partner scoring.
Consensus with partners gave the most agreements at the 95%
precision floor in this comparison. That floor uses the full curve
to choose a threshold after evaluation.

**Why most newly retrieved pairs cannot clear 0.775.** Of the
372 misses, 308 were absent from the short search even after adding
site coordinates. Of these, consensus assigned 21 and scaling assigned
27. An edge present in only one search has mean weight at most
:math:`1/2`, since each individual balanced weight is at most one.
Even with no competitors its occupancy score is at most
:math:`2/3`. Partner overlap is at most one, so multiplying the odds
by at most :math:`\exp(0.5)` brings the score to at most
:math:`2\exp(0.5)/(1+2\exp(0.5))\approx 0.7673`.
Moving the endpoints cannot lift this ceiling on fixed search lists.
Use the full precision–recall curves when comparing coverage.
The earlier peak comparison uses a different numerator.

The scaled ranking with partners raised average precision from
45.58% to 46.29% on development types and from 50.38% to 51.34% on
previously inspected reserved types. On 125 hemilineage proxies it
fell from 57.50% to 57.41%. The paired cell-type bootstrap gave a
95% interval of +0.11 to +1.63 percentage points for the pooled
morphology change against consensus. For scaling alone versus the
two-way fit it spanned −0.05 to +0.48 points. The first interval
covers the combined changes. The second leaves the benefit of
local scaling uncertain. Both keep the fitted rankings fixed and
reuse the same brains used to develop the methods.

**Glomerulus check.** Fitting the reciprocal mass from the short
search with site coordinates gave a median distance of 21.63 µm on
the 19 glomerulus proxies, compared with 30.26 µm for the fit from
graph measurements and 23.38 µm for geometry. This alternative fit
uses site features and an initial pose. It is reported separately
as ``short_coupling`` and does not enter the site rankings.

Sharing evidence between the short and wide searches
------------------------------------------------------

We kept the 6,321,090 candidates, two-way position penalty, local
scales and 0.775 cutoff fixed. Every row below uses the same outgoing
partner adjustment. The scores-only comparison applies the new
confidence rule to the mean assignment. Full sharing also uses the
slack factors before one-to-one selection.

.. list-table:: Of the 372 originally missing morphology pairs
   :header-rows: 1

   * - Method
     - Assigned of 64 found by short
     - Assigned of 308 found only by wide
     - Accepted of 308
     - Accepted of 372
   * - Mean
     - 33
     - 27
     - 0
     - 3
   * - Scores only
     - 33
     - 27
     - 2
     - 5
   * - Full sharing
     - 29
     - 32
     - 2
     - 5

**What crossed the cutoff.** The two newly accepted agreements scored
0.7960 and 0.7857. Both already won under mean assignment. The
strongest agreement among the 308 previously scored 0.3779. Using
the larger of the two balanced weights for every winner
(``peak_support``) still accepted none of the 308. At 0.8 neither
new agreement survived.

**What still limits recovery.** Partner agreement can multiply the
odds by at most :math:`\exp(0.5)`. A site score therefore needs odds
of at least :math:`(0.775/0.225)\exp(-0.5)\approx 2.089`, or a score
of at least 0.6763 after rounding. This requires both
:math:`wg/h\geq 2.089` and a winning weight at least 1.445 times
the strongest rival. Only two of the 308 cleared the required site
score. The third highest was 0.5457. To check this, read the rows
where ``wide_only`` increases in
``tables/morphology_all-sharing-exclusive.csv`` before partner scoring.

**What changed in assignment.** Sharing gained five agreements on
the 308 and lost four on the other 64, a net gain of one among
the original misses. Across the whole panel, eight new assignments
agreed with the reference and six previous agreements were lost.

.. list-table:: Agreement on all 2,135 morphology proxies
   :header-rows: 1

   * - Method
     - Assigned
     - Average precision
     - At 90%
     - At 95%
     - At 0.775
   * - Mean
     - 1,221
     - 48.70%
     - 416
     - 306
     - 398 / 438
   * - Scores only
     - 1,221
     - 48.80%
     - 419
     - 307
     - 401 / 441
   * - Full sharing
     - 1,223
     - 48.87%
     - 419
     - 307
     - 401 / 441

At 0.775 the full method retained every accepted pair and added three
agreements. One had appeared in the original search before the extra
coordinates changed the short list. Across the entire population,
22 accepted pairs came from the wide search alone. Only three had
a morphology proxy. At a fixed budget of 438 reviews, agreements rose
from 398 to 399. The 90% and 95% columns count agreements at thresholds
chosen from the full curves.

The library returns site scores before the benchmark's partner adjustment.
Without that adjustment, mean and full sharing accepted 381 of 418 and
385 of 422 respectively, with zero and one agreements among the 308.

Full sharing raised average precision from 46.29% to 46.56% on development
types and from 51.34% to 51.39% on previously inspected reserved types.
On the 125 hemilineage proxies it fell from 57.41% to 56.70%, with
54 agreements in 59 acceptances in both rankings. The paired cell-type
bootstrap gave a 95% interval of −0.11 to +0.43 percentage points for
the pooled morphology change. Both splits informed development and
share the same two brains. Independent validation is still needed.

Reproduce with external tables
-------------------------------

The kit omits the data. Review the
`FlyWire public release terms and citation guidelines <https://home.flywire.ai/guidelines>`_
and the `annotation credits <https://github.com/flyconnectome/flywire_annotations/tree/a83b2776d60d5764cef36b927f5f9679c16c47a2#how-to-cite>`_.
The following commands fetch the two pinned tables. The runners verify
each file's SHA-256 digest. Use Linux or macOS.

.. code-block:: sh

   mkdir -p data/flywire data/secondbrain
   base=https://raw.githubusercontent.com/flyconnectome/flywire_annotations/a83b2776d60d5764cef36b927f5f9679c16c47a2/supplemental_files
   curl -fL "$base/Supplemental_file1_neuron_annotations.tsv" -o data/flywire/annotations.tsv
   curl -fL "$base/Supplemental_file5_hemibrain_meta.csv" -o data/secondbrain/hemibrain.csv
   python benchmarks/benchmark_flywire.py --stability --output data/flywire/result-v2.json
   python benchmarks/benchmark_hemibrain.py --stability --output data/secondbrain/result-v2.json

Omit ``--stability`` to evaluate just the original clouds. Compare the
full results to ``docs/_data/flywire_v2.json`` and
``docs/_data/hemibrain_v2.json``. The unversioned reports retain the local
results from commit ``f99c424``.

The `FlyWire coordinate definitions <https://github.com/flyconnectome/flywire_annotations/blob/a83b2776d60d5764cef36b927f5f9679c16c47a2/supplemental_files/README.md>`_
give voxel dimensions of 4 × 4 × 40 nm. Hemibrain voxels measure 8 nm per
side. See `Schlegel et al. <https://doi.org/10.1038/s41586-024-07686-5>`_
for cell typing, `Dorkenwald et al. <https://doi.org/10.1038/s41586-024-07558-y>`_
for FlyWire and `Scheffer et al. <https://doi.org/10.7554/eLife.57443>`_
for hemibrain. The annotation release also credits Matsliah et al. (2024),
Berg et al. (2026) and Tastekin et al. (2026).

To reproduce the feature comparisons, review the FlyWire terms above
and the
`hemibrain release notes <https://dvid.io/blog/release-v1.2/>`_.
The first command below downloads missing tables, verifies SHA-256
digests and runs both comparisons. Omit ``--download`` to use existing
files. The reference run of both comparisons, including the controls,
took about seven minutes and peaked at 2.75 GB of resident memory.
The next two commands use only the FlyWire annotations and directed
connections. The last command compares the two graph modes across
specimens. All four accept ``--data /path/to/data`` to change the data root.

.. code-block:: sh

   python benchmarks/benchmark_synapse_features.py --download --output data/connectivity/report.json
   python benchmarks/benchmark_flywire_identity.py --output data/connectivity/identity.json
   python benchmarks/benchmark_partial_identity.py --output data/repeat/result.json
   python benchmarks/benchmark_partner_transfer.py --output data/repeat/transfer.json

In addition to the two annotation tables, this uses FlyWire v783
`regional counts <https://storage.googleapis.com/flywire-data/codex/data/fafb/783/neuropil_synapse_table.csv.gz?generation=1733428447136436>`_
and
`connections <https://storage.googleapis.com/flywire-data/codex/data/fafb/783/connections.csv.gz?generation=1733428416885848>`_,
plus
`hemibrain v1.2 traced edges <https://storage.googleapis.com/hemibrain/v1.2/hemibrain-v1.2-all-traced-adjacencies.tar.gz?generation=1698291414127264>`_.
We joined the latter to v1.2.1 annotations by body ID. Two hemibrain
targets with no matching record remain eligible with zero counts.
See ``docs/_data/synapse_features.json``, ``docs/_data/flywire_identity.json``,
``docs/_data/partial_identity.json`` and ``docs/_data/partner_transfer.json``
for counts and file hashes.

For precision and recall on simulated observations, use the same
FlyWire annotations and directed connections. Save all pooled
thresholds and generate the interactive chart with

.. code-block:: sh

   python benchmarks/benchmark_precision_recall.py --curves data/pr/tables --output data/pr/precision_recall.json
   python benchmarks/plot_precision_recall.py data/pr

Open ``data/pr/curve.html`` locally. The slider shows how many errors
involve an absent target. The aggregate reference results are in
``docs/_data/precision_recall.json``.

For the cross-specimen check, prepare the five inputs for the feature
comparison above. The two extra files are for evaluation only. Follow the
FlyWire terms for the community labels. The
`morphology release by Schlegel and Jefferis <https://doi.org/10.5281/zenodo.10877326>`_
uses the Creative Commons Attribution 4.0 license. Both cross-specimen
comparisons below require PyArrow. The reference runs used version 24.0.0.

.. code-block:: sh

   python -m pip install pyarrow==24.0.0
   mkdir -p data/cross_anatomy data/cross
   curl -fL 'https://storage.googleapis.com/flywire-data/codex/data/fafb/783/labels.csv.gz?generation=1750685673369295' -o data/cross_anatomy/labels.csv.gz
   curl -fL 'https://zenodo.org/api/records/10877326/files/nblast_flywire_mirrored_hemibrain_min_comp.feather/content' -o data/cross/mirrored.feather
   python benchmarks/benchmark_cross_precision.py --output data/pr/cross.json

Compare with ``docs/_data/cross_precision.json``. The runner verifies
the SHA-256 digests of all seven inputs.

To reproduce the density and six-coordinate comparisons with the same
seven files, run

.. code-block:: sh

   python benchmarks/benchmark_point_density.py --output data/density/point_density.json

Compare with ``docs/_data/point_density.json``. The ``positions`` results
use physical nearest neighbors. The ``rankings`` results use one-to-one
assignments on the reciprocal graph candidates.

The site comparison uses those same seven inputs and two additional
tables. The FlyWire file gives a single location per contact in
nanometers. The loader assigns that position to the sender's output
channel and the receiver's input channel whenever the respective cell
is present. Hemibrain supplies separate presynaptic and postsynaptic
positions in the
`8 nm voxel frame <https://natverse.org/nat.flybrains/reference/JRCFIB2018F.html>`_.
We keep both kinds of location. Each channel includes contacts with
partners outside the selected population.
These releases differ in sampling and spatial coverage.

.. code-block:: sh

   mkdir -p data/transfer
   curl -fL 'https://storage.googleapis.com/flywire-data/codex/data/fafb/783/synapse_coordinates.csv.gz?generation=1733428450553759' -o data/transfer/synapse_coordinates.csv.gz
   curl -fL 'https://storage.googleapis.com/hemibrain/v1.2/hemibrain-v1.2-synapse-points-with-body-roi-type-status.feather?generation=1695349336013692' -o data/transfer/hemibrain-sites.feather
   python benchmarks/benchmark_site_transfer.py --curves data/transfer/tables --output data/transfer/site_transfer.json
   python benchmarks/plot_precision_recall.py data/transfer --sites

Open ``data/transfer/sites.html`` for the interactive curves. The
reference results in ``docs/_data/site_transfer.json`` include site
coverage and SHA-256 digests. The two additional tables together
require about 2.16 GB of storage. The kit contains no raw coordinates.

To reproduce candidate expansion, reuse the same nine inputs.

.. code-block:: sh

   python benchmarks/benchmark_candidate_expansion.py --curves data/expand/tables --output data/expand/expansion.json
   python benchmarks/plot_precision_recall.py data/expand --expansion
   python benchmarks/benchmark_candidate_expansion.py --supplement --curves data/expand/combined/tables --output data/expand/combined/expansion.json
   python benchmarks/plot_precision_recall.py data/expand/combined --expansion

Compare the recovered counts and input digests with
``docs/_data/expansion.json`` and ``docs/_data/expansion_supplement.json``.
Open ``expansion.html`` in each output directory to vary the cutoff.
The threshold tables include whole ties and the same recall
denominators as the site comparison.

To compare assignments on the same combined candidates, run

.. code-block:: sh

   python benchmarks/benchmark_assignment.py --curves data/assign/tables --output data/assign/assignment.json
   python benchmarks/plot_precision_recall.py data/assign --assignment

Open ``data/assign/assignment.html`` to vary the threshold. Compare the
counts and precision floors with ``docs/_data/assignment.json``.

To test whether site coordinates improve the original eight-candidate
search, reuse the nine inputs and run

.. code-block:: sh

   python benchmarks/benchmark_site_coordinates.py --output data/coords/site_coordinates.json

Compare both central-brain tasks with ``docs/_data/site_coordinates.json``.

To trace those candidates through assignment, reuse the same inputs.

.. code-block:: sh

   python benchmarks/benchmark_site_prior.py --curves data/prior/tables --output data/prior/site_prior.json
   python benchmarks/plot_precision_recall.py data/prior --site-prior

Compare with ``docs/_data/site_prior.json``. Open
``data/prior/site-prior.html`` to vary the cutoff for both occupancy
rankings while holding the graph cutoff fixed.

To combine the short and wide searches, use the same nine files.

.. code-block:: sh

   python benchmarks/benchmark_site_consensus.py --curves data/consensus/tables --output data/consensus/site_consensus.json
   python benchmarks/plot_precision_recall.py data/consensus --site-consensus

Compare with ``docs/_data/site_consensus.json``. Open
``data/consensus/site-consensus.html`` to vary the cutoff for the
short, consensus and peak rankings. The wide comparison stays fixed.

To keep both searches fixed while testing position and partner evidence,
use the same nine files.

.. code-block:: sh

   python benchmarks/benchmark_site_density.py --curves data/propagate/tables --output data/propagate/site_density.json
   python benchmarks/plot_precision_recall.py data/propagate --site-density

Compare with ``docs/_data/site_density.json``. Open
``data/propagate/site-density.html`` to compare score thresholds and
check the overlap between the two curves. The original consensus
point stays fixed at 0.775.

To vary the cutoff on the mean, scores-only and full sharing rankings,
use the same nine files.

.. code-block:: sh

   python benchmarks/benchmark_site_sharing.py --curves data/sharing/tables --output data/sharing/site_sharing.json
   python benchmarks/plot_precision_recall.py data/sharing --site-sharing

Compare with ``docs/_data/site_sharing.json``. Open
``data/sharing/site-sharing.html`` to inspect accepted predictions
from the wide search alone. The last column tracks agreements among
the fixed subset of original misses still absent from the short search.
The preceding column counts all wide-only decisions on labeled sources,
including mistakes where the correct target was in the short list.
