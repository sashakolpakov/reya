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

How the fit works
-----------------

REYA lifts a point :math:`p` to the unit three-sphere in four dimensions.
For each cloud it solves for a center :math:`c` and scale :math:`s>0`
that make the weighted mean of the lifted samples zero.

.. math::

   q = (p-c)/s, \qquad
   u(q) = \frac{(2q,\ \lVert q\rVert^2 - 1)}{1+\lVert q\rVert^2}.

The lift retains radial information. REYA aligns the balanced measures by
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
