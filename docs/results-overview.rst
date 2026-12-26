Benchmark results at a glance
=============================

Point clouds
------------

The :doc:`offline point cloud kit <reproduce>` tests known synthetic
correspondences. On eight permuted clouds REYA recovered all 4,096
indices. With independently sampled positions, local refinement reduced
the median normalized position error from 0.1038 to 0.0748.

The site example gives different objects identical centers. With 12
source and 17 target sites per object, the two searches together
accepted 2,967 of 3,000 pairs at 0.775. Of these, 2,961 were correct.
All 102 accepted pairs found only by the wider search were correct.

**Across fly brains**, the reference set comprises 2,135 morphology
proxies. At 0.775, the site ranker agreed with 385 of 422 accepted
pairs. The benchmark's outgoing-partner adjustment gave 401 agreements
in 441 accepted pairs. These are development results from two brains.
See :doc:`point-clouds` for the other proxy sets, including a drop in
average precision on the hemilineage check.

Triangle meshes
---------------

See :doc:`soft-benchmarks`
for the independently sampled meshes, including the limits of the patch
vote and the subsequent majority-area check. An earlier nine-pair
development panel included known orientation failures on registered
FAUST and cow meshes. Comparing the original pairwise registration with
soft refinement reduced mean normalized vertex error from 0.2645 to
0.0307. Those nine cases informed development and do not establish
performance on new shapes.

Five-pair smoke test
--------------------

The five-pair test exercises the production Python pipeline on TOSCA,
SHREC07 and SCAPE. Both the v2 and v3 runs completed all five pairs.
The two wolf pairs pass predeclared accuracy checks. The remaining three
pairs use thresholds chosen after observing the data. They help detect
software regressions.

The v3 run added a residual rotation correction. On the cat pair, the
median error fell from 0.10178 to 0.08016 and PCK at 0.10 rose from
0.49014 to 0.62644. On SHREC07, the corresponding v3 results were
0.08768 and 0.63889. The aggregate is ``full_reya_smoke_v3.json`` under
run key prefix ``0575c2699443``. The detailed per-query records in
:doc:`evidence` come from v2. See :doc:`method` for the alignment policy.

Shared templates
----------------

The :doc:`common-template study <faust>` combines pairwise surface
evidence, forward and reverse estimates, and agreement across a collection.
None of the evaluated directions had median error at or above 0.20.

.. list-table::
   :header-rows: 1

   * - Registered collection
     - Directions
     - Worst median error
     - Mean PCK at 0.10
   * - FAUST
     - 9,900
     - 0.18061
     - 0.84806
   * - SCAPE
     - 4,970
     - 0.16919
     - 0.90251
   * - SMAL cows
     - 56
     - 0.19373
     - 0.58532

The mean and median of the pair medians were 0.05372 and 0.05288 for
FAUST and 0.08755 and 0.06281 for the cows. The cow runner used 128
anchor trials. The decision rules were developed after examining these
collections. Independently remeshed BeCoS pairs are ineligible for the
common-template rules. All ten available BeCoS curves were unchanged.

External comparisons
--------------------

The :doc:`BeCoS comparison <becos>` covered the ten available test rows.
The wider search increased mean AUC from 76.5356 to 89.9925. Its
thresholds were chosen after examining those rows. The other 132 rows
require unavailable DT4D inputs, precluding a ranking on the full split.

On two TOSCA wolf pairs, REYA had lower Euclidean and edge-geodesic
errors than the unmodified Möbius Registration programs, with a cold
start wall-time speedup of 3.4 to 4.2 on the test machine. Both targets
belong to one shape class. The historical direct comparison counted each
closed target edge twice. Its distance summaries use the exact 0.5
correction. Its thresholded graph PCK values have been withdrawn.
See :doc:`reproduce` for the reference executables and evaluator.

Coverage and failure modes
--------------------------

The :doc:`failure experiments <failure-modes>` include 124 controlled
parameterizations and 60 correspondence runs with known vertex indices.
Continuous charge centering removes representation artifacts, but a
fold in the input chart survives centering.

The :doc:`surface audit <surface-audit>` obtained 426 certified spherical
maps from 551 inputs under the specified repair policy, including 53/80
TOSCA, 71/71 SCAPE and 302/400 SHREC07. These are counts of successful
parameterizations. The :doc:`native backend <rivin>` also separates chart
certification from correspondence accuracy. Its fast mode is uncertified.
