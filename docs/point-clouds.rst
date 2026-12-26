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

Run ``python -m examples.point_clouds`` from a checkout or an extracted
point cloud kit for a complete example. Convert anisotropic voxel coordinates to physical units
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

When a point has no counterpart, the forward map still assigns it
weights. Use the reciprocal ranking below to select pairs when the
clouds overlap only partly. Run ``python -m examples.partial_points``
for a complete example.

Ranking pairs in both directions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Compute the reverse weights independently. The reverse search compares
the locally aligned target with the original source. Transposing the
forward map would reuse the same evidence and generally breaks row
normalization.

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

Run ``python -m examples.point_density`` to try the method on two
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
:math:`U_i R` and :math:`V_j`. The cross moment :math:`U^\top W V/T`
must have rank four for ``orientation="either"`` or at least three for
known handedness. Uniform all-to-all matches give zero rank. A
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

   \Delta_i = \frac{\sum_{l\ne i}\sum_j K_{il} C_{lj} e_{lj}}
                         {0.1+\sum_{l\ne i}\sum_j K_{il} C_{lj}}.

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

At a fraction of one half, the distance between two predictions can
at most double. Coincident predictions stay fixed. This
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
of sites per owner, including zero. Run ``python -m examples.point_sites``
for a synthetic example with shared centers.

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

At half the grid spacing, fit the site transformation again. Mark all
eight corners of each occupied cell, even for sites on grid planes.
Count each corner once per owner and normalize to unit length. Call
the resulting overlap :math:`B`. For a reciprocal
pair with forward and reverse weights :math:`u,v` and spacing
:math:`h`, the affinity is

.. math::

   A_{ij} = \frac{\sqrt{uv}\,\exp\{8(H-0.25)+16(B-0.25)\}}
                  {1+(d/(2h))^2}.

The distance :math:`d` is the separation of the aligned primary points.
Omitting both position arrays sets it to zero. For two-way distances,
use the positions in both frames and local scales from the reciprocal fit.

.. code-block:: python

   spacing = 10.0
   scales = fit.residual_scales(local, scale=2 * spacing)
   positions = dict(
       source=source, aligned_source=local.aligned_source,
       target=target, aligned_target=local.aligned_target,
       position_scales=scales,
   )
   pairs, scores = rank_point_sites(
       forward, backward, source_sites, target_sites, spacing=spacing, **positions,
   )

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

For each selected edge with balanced weight :math:`s`, let :math:`r`
and :math:`c` be the largest other balanced weights in its row and
column, respectively. Use zero if there is no alternative. The reported
score is :math:`2s/(1+s+\sqrt{rc})`. This discounts pairs with strong
competitors at both endpoints relative to pairs with the same weight
and little competition. Sorting by this score leaves the assignments
unchanged. Site scores and graph scores use different scales. Choose
cutoffs separately for each dataset.

Adding site coordinates to a feature search
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To give each point a description of its attached sites, run
``point_site_features`` on the initial maps. Append the columns to the
original features and search both full populations again. The maps
provide anchors for alignment. The fly benchmark uses the geometric
fit for both candidate searches. The separate reciprocal fit supplies
``positions`` for the final ranking.

.. code-block:: python

   import numpy as np
   from reya.pointcloud import match_point_features, point_site_features, register_point_clouds

   geometry = register_point_clouds(source, target, orientation="either").refine()

   def graph_maps(f, g, k=8):
       p = match_point_features(
           geometry.aligned_source, target, f, g, k=k,
           source_graph=source_graph, target_graph=target_graph,
       )
       q = match_point_features(
           geometry.aligned_target, source, g, f, k=k,
           source_graph=target_graph, target_graph=source_graph,
       )
       return p, q

   forward, backward = graph_maps(source_features, target_features)
   a, b = point_site_features(
       forward, backward, source_sites, target_sites, spacing=spacing,
       aligned_source=geometry.aligned_source, target=target,
   )
   f = np.column_stack((source_features, 2 * a))
   g = np.column_stack((target_features, 2 * b))
   p, q = graph_maps(f, g)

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

Sharing candidates between two searches
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The short search above uses the extra coordinates. A wider search
starting from the original maps can find pairs missed by both directions.
Use the same point ordering throughout. Here both channels guide
retrieval, and incoming sites decide the ranking.

.. code-block:: python

   from reya.pointcloud import expand_point_candidates

   wide = expand_point_candidates(
       forward, backward, source_sites, target_sites, k=256, spacing=spacing,
       aligned_source=geometry.aligned_source, target=target,
       supplement=graph_maps(source_features, target_features, k=256),
   )
   pairs, scores = rank_point_sites(
       p, q, source_sites[1:], target_sites[1:], spacing=spacing,
       wide=wide, **positions,
   )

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

The optional ``supplement`` above repeats the original graph search
with ``k=256`` in each direction. For each reciprocal proposal, add the
geometric mean of the two weights wherever a direction is missing from
the expanded maps, then normalize each row.

**Assignment.** Each search fits its own site alignment at each scale.
When given both searches, ``rank_point_sites`` takes square roots of
the short map weights and renormalizes each row after selecting
alignment anchors. It keeps the wide prior unchanged. Balance each
search independently. For pairs in both searches, use the mean of
the two balanced weights for assignment and the single-search score
on the mean matrix, including the original mean weights of its rivals.
For an edge present in just one search, let :math:`w=A_{ij}a_i b_j`
be its balanced weight. Define :math:`z=\sqrt{a_i b_j}` in that search and let
:math:`g` be the corresponding geometric mean in the other search.

* Assign the candidate weight :math:`t=w(1+g)/2`. When both endpoints
  are free in the other search, :math:`g=1` and the pair competes at
  full weight. Strong alternatives there reduce the extra vote.
* For a winner, let :math:`r` be the largest competing assignment
  weight at either endpoint, zero if none exists. Score the pair by

  .. math::

     \min\left(\frac{wg}{wg+z},\ \frac{t^2}{t^2+r^2}\right).

The first term compares the evidence for matching with the slack for
leaving the endpoints unmatched. Its odds are :math:`g\sqrt{A_{ij}w}`.
Tiny slack can also arise when many candidates look equally good. The
second term limits the score to about one half in a near tie. The square
is a heuristic. Exact contested ties still abstain. Neither operation
adds new candidate edges. Scores are uncalibrated.

For a check with known identities, run
``python -m examples.point_sites --resample`` from a checkout or the kit.
The example creates pairs of objects with the same center and
different directions of spread. Ten seeds give 3,000 matches per
sampling level. At a cutoff of 0.775, with 12 and 17 sites per object,
2,961 of 2,967 accepted pairs were correct, including all 102 accepted
pairs found only by the wide search. With 36 and 50 sites, all 2,991
accepted pairs were correct, including 15 from the wide search alone.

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
runs the same synthetic checks and writes ``results/full/pointcloud.json``.

.. code-block:: sh

   python benchmarks/benchmark_pointcloud.py --full --output data/pointcloud.json

Compare the output with ``docs/_data/pointcloud.json``. The
``density`` and ``graph`` results use a partial overlap with known
point identities. The ``sites`` results pool ten trials at each sampling
level and count both overall and wide-only matches. The ``records``
array contains 16 geometry trials.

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

**One-way comparison.** As a benchmark control, we kept first choices
with forward weight at least 0.9 and partner overlap at least 0.5.
We applied this filter to all sources in partner mode, including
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

**Checks with other annotations.** From the two pinned annotation
tables we selected repeated types for which a type and an
``ito_lee_hemilineage`` value together identify a unique cell on each
side. We excluded blank and ``putative_primary`` values. This gave
125 pairs across 40 types. Of these, 74 source cells were absent from
the morphology set. All these checks share the same two brains.

Reciprocal mass and soma alignment
-----------------------------------

We used the central populations from the graph comparison. The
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

**Ranking with position coordinates.** We kept the candidates from
the two graph searches with ``spatial_weight=0`` fixed and varied the
coordinates used for one-to-one assignment. On 2,135 morphology proxies
the graph alone reached 32.36% average precision. Six coordinates from robust
geometry raised this to 34.04%. Using the marked fit instead reached
34.61%. At score 18 the graph alone retained 104 agreements in 115
accepted pairs. With the marked coordinates it retained 80 in 83.
The cutoff selects fewer pairs because the distance term only
subtracts from the score.

Compared with the six columns from robust geometry, the marked
coordinates improved average precision from 30.60% to 32.13% on
development types but slipped from 37.91% to 37.46% on the previously
inspected reserved types. On the 125 hemilineage proxies, average
precision was 24.49% for graph ranking alone, 34.79% with robust geometry
and 38.59% with the marked fit. The small set of 19 glomerulus
proxies showed a loss in spatial accuracy. Median distance rose
from 23.38 to 30.26 µm. The site comparison below uses
additional synapse locations and much wider candidate lists.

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
14.83 µm and top-eight agreement rose from 191 to 229. The site
comparison uses the marked fit with the default ``query_fraction=0``.

Sharing evidence between the short and wide searches
------------------------------------------------------

We compared the same 16,159 FlyWire and 14,217 hemibrain cells.
Every cell competed before evaluation. The reference labels entered
only during evaluation. Average precision includes unproposed
references as misses.

We split the proxies by type before developing the site ranking.
We hashed each type name prefixed with ``reya-cross-v1/`` using
SHA-256 and ``utf-8`` encoding. An even digest put the entire type
in development (590 types). Odd digests put 595 types in reserve.
We inspected both groups during development.

* The original graph search used the robust geometric fit and
  ``spatial_weight=1``. It proposed eight targets per row in each
  direction. Its reciprocal candidates missed 372 of 2,135 morphology
  proxies.
* For the short search, we appended 117 coordinates each for incoming
  and outgoing sites, multiplied by two. The eight-candidate search
  yielded 58,956 reciprocal pairs and recovered 64 of the 372 misses.
* For the wide search we expanded the original maps by site overlap and
  added reciprocal proposals from a second graph search, both with
  ``k=256``. The wide search yielded 6,321,080 pairs and found the
  remaining 308 misses.
* We ranked the union using incoming sites at 10 and 5 µm. The local
  fit and residual scales used 128 neighbors. The two-way position
  penalty used a base scale of 20 µm.

**Why these choices.** The
`earlier comparisons <https://github.com/sashakolpakov/reya/blob/9b3d50b/docs/point-clouds.rst>`_
used the same morphology proxies. Appending site coordinates raised
average precision for graph ranking from 35.17% to 39.55%. On the
wide candidates, adding the finer occupancy grid raised average
precision from 45.98% to 47.28%, though the single grid retained
more agreements at 95% precision. On the short candidates, softening
the prior raised average precision from 45.00% to 45.77%. These
comparisons guided the design of the two searches.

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
0.8503 to clear 0.775.

**Why sharing matters.** Taking the mean with a missing weight set
to zero caps an exclusive pair's assignment weight at one half and
its site score at two thirds. Even the largest partner adjustment
leaves its score below the cutoff, since
:math:`2\exp(0.5)/(1+2\exp(0.5))\approx 0.7673`.

We kept the 6,321,090 candidates, two-way position penalty, local
scales and 0.775 cutoff fixed. Every row below uses the same outgoing
partner adjustment. The scores-only comparison applies the sharing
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
strongest agreement among the 308 previously scored 0.3779.
At 0.8 neither new agreement survived.

**What still limits recovery.** Partner agreement can multiply the
odds by at most :math:`\exp(0.5)`. A site score therefore needs odds
of at least :math:`(0.775/0.225)\exp(-0.5)\approx 2.089`, or a score
of at least 0.6763 after rounding. This requires both
:math:`wg/z\geq 2.089` and a winning weight at least 1.445 times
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
On those scores, mean and full sharing reached 48.63% and 48.77% average
precision. At 0.775 they gave 381 agreements in 418 accepted pairs and
385 in 422, respectively, with zero and one agreements among the 308.

Full sharing raised average precision from 46.29% to 46.56% on development
types and from 51.34% to 51.39% on previously inspected reserved types.
On the 125 hemilineage proxies it fell from 57.41% to 56.70%, with
54 agreements in 59 acceptances in both rankings. The paired cell-type
bootstrap gave a 95% interval of −0.11 to +0.43 percentage points for
the pooled morphology change. Both splits informed development and
share the same two brains. Independent validation is still needed.

.. _fly-brain-inputs:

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
   python benchmarks/benchmark_site_sharing.py --curves data/sharing/tables --output data/sharing/site_sharing.json
   python benchmarks/plot_precision_recall.py data/sharing --site-sharing

Compare with ``docs/_data/site_sharing.json``. Open
``data/sharing/site-sharing.html`` to inspect accepted predictions
from the wide search alone. The last column tracks agreements among
the fixed subset of original misses still absent from the short search.
The preceding column counts all wide-only decisions on labeled sources,
including mistakes where the correct target was in the short list.

The two site tables require about 2.16 GB of storage. The kit contains
no raw coordinates. The
`earlier source snapshot <https://github.com/sashakolpakov/reya/tree/9b3d50b>`_
retains the individual experiments, runners and results.
