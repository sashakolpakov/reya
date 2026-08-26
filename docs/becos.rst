BeCoS protocol
==============

BeCoS is now an executable protocol in this repository, not merely a future
benchmark-plan item. The integration is deliberately split into three pieces:

``audit_becos_protocol.py``
   Verifies the official code commit, the exact general configuration and
   three pairing pickles, their train/test/validation counts, and every source
   shape required by those pairings. Pickles are deserialized only after their
   byte count and SHA-256 match the registered artifact.

``prepare_becos_tosca_f2f_slice.py``
   Reconstructs the two public TOSCA-to-TOSCA pairs in the official
   full-to-full test split, including the official requested face counts and
   composed remesh correspondence.

``benchmark_becos.py``
   Consumes generated BeCoS pair folders and the official
   ``corres_01.npy`` direction. It reports target-area-normalized unique-edge
   graph geodesics, a PCK curve on ``[0, 1]``, the `public downstream
   consumer's <https://github.com/TWeissberg/chirality/blob/main/chi_3dv.py>`_
   mean matching accuracy across 100 evenly spaced thresholds times 100, a
   separate trapezoidal integral, Euclidean diagnostics, topology receipts,
   and timing. The reference consumer's `geodesic generator
   <https://github.com/TWeissberg/chirality/blob/main/generate_geodesic.py>`_
   uses robust heat-method matrices; the in-repository unique-edge calculation
   is explicitly a bounded-memory proxy, not the same distance asset.

The protocol is pinned to the `official BeCoS repository
<https://github.com/NafieAmrani/becos-code>`_ at commit
``56985518904251bb0da84288516c24b5078d9854`` and to the pairing artifacts
used by the `BeCoS paper <https://onlinelibrary.wiley.com/doi/10.1111/cgf.70186>`_.
The full-to-full split contains 10,185 training, 142 test, and 137 validation
pairs. Partial-to-full contains 19,742/284/269, and partial-to-partial contains
10,185/142/137.

Why the complete benchmark was missing
--------------------------------------

The earlier benchmark plan named BeCoS but provided neither a pairing audit nor
a consumer. That omission is now fixed. A complete official generation still
cannot be honestly claimed from the public checkout alone: its pairings depend
on FAUST, SCAPE, KIDS, DT4D humanoids, TOSCA, SHREC20, SMAL, and DT4D animals.
Several require accounts, forms, email approval, or manual placement. Run the
read-only audit to see the exact missing-file inventory rather than inferring
readiness from directory names::

   python benchmarks/audit_becos_protocol.py /path/to/becos-code \
       --generated-root /path/to/generated/becos \
       --output /tmp/becos-protocol-audit.json

The audit can verify the protocol while reporting ``generation_ready=false``.
It does not turn unavailable datasets into a smaller, mislabeled 142-pair test.

Pinned remesher correction
--------------------------

BeCoS pins ``fast_simplification==0.1.7``. Its native mesh records leave scalar
fields uninitialized; on the same machine, identical input arrays in fresh
processes produced different collapse arrays, vertex counts, face counts, and
ground truth. The preparation command therefore refuses an ordinary wheel.
It requires the exact v0.1.7 source with the checked initialization-only patch
``benchmarks/patches/fast-simplification-0.1.7-initialize-records.patch`` and
an in-place rebuild. The script verifies every relevant source hash, the patch
hash, extension freshness, and a two-fresh-process byte-equality witness.

One reproducible setup is::

   git clone --depth 1 --branch v0.1.7 \
       https://github.com/pyvista/fast-simplification.git \
       /tmp/fast-simplification-0.1.7
   patch -d /tmp/fast-simplification-0.1.7 -p1 \
       -i "$PWD/benchmarks/patches/fast-simplification-0.1.7-initialize-records.patch"
   cd /tmp/fast-simplification-0.1.7
   /path/to/becos-python setup.py build_ext --inplace --force
   cd -

The BeCoS Python environment must expose the official remesh versions checked
by the preparer: NumPy 1.24.4, libigl 2.5.1, fast-simplification 0.1.7, and
trimesh 4.4.0.

Public official F2F slice
-------------------------

Only two of the 142 official F2F test pairs have public inputs at both ends in
the bundled TOSCA family: pair 114, ``victoria4`` to ``victoria24``; and pair
120, ``victoria1`` to ``victoria0``. There is no TOSCA cat-to-cat pair in the
official F2F test split. Fetch the four exact inputs, prepare the slice, and run
it as follows::

   python benchmarks/fetch_tosca_off.py /tmp/becos-tosca \
       --commit 56985518904251bb0da84288516c24b5078d9854 \
       --pair victoria4:victoria24 --pair victoria1:victoria0
   /path/to/becos-python benchmarks/prepare_becos_tosca_f2f_slice.py \
       /path/to/becos-code /tmp/becos-generated \
       --tosca-data-root /tmp/becos-tosca \
       --fast-simplification-source /tmp/fast-simplification-0.1.7
   python benchmarks/benchmark_becos.py /tmp/becos-generated \
       --split test --output /tmp/reya-becos-tosca-f2f.json

That command deliberately uses the bounded-memory ``edge-graph`` distance
mode for a quick local check. The checked result instead uses the public
downstream evaluator's robust heat matrices. Pin that evaluator and generate
the matrices before the final run::

   git clone https://github.com/TWeissberg/chirality.git /tmp/chirality
   git -C /tmp/chirality checkout 6a86eb09af8805e030fcd77d46e1788daf0b5e43
   /path/to/chirality-python /tmp/chirality/generate_geodesic.py \
       /tmp/becos-generated test 114
   /path/to/chirality-python /tmp/chirality/generate_geodesic.py \
       /tmp/becos-generated test 120
   python benchmarks/benchmark_becos.py /tmp/becos-generated \
       --split test --geodesic-mode reference-matrix \
       --output docs/_data/becos_tosca_f2f_reference.json

The public generator writes source and target matrices; REYA consumes only
``1_geodesics.pt``. Reference mode reads tensors with ``weights_only=True``,
verifies their dimensions, and hash-records them. It fails closed when an
asset or a sufficiently recent PyTorch is unavailable. The checked target
matrix SHA-256 values are recorded in the result receipt, as is the exact
consumer commit.

The official remesher leaves three small boundary loops in each of these F2F
meshes. The runner records and bounds an index-preserving centroid-fan
completion (33--35 boundary edges and less than 19% boundary-length fraction
in the checked realization). ``--no-cap-full-shape-boundaries`` makes this a
hard rejection. Partial BeCoS settings remain out of scope; they are never
silently completed as full shapes.

The checked deterministic reference-matrix realization completes both pairs
with no rejection:

.. list-table:: Public BeCoS F2F slice under the pinned robust-heat metric
   :header-rows: 1

   * - Pair
     - AUC
     - Trap. AUC
     - Median G
     - PCK@0.10
   * - 114: Victoria4 to Victoria24
     - 92.4717
     - 92.8951
     - 0.06133
     - 0.75060
   * - 120: Victoria1 to Victoria0
     - 92.2996
     - 92.7169
     - 0.05900
     - 0.76007

The two-pair macro mean-threshold AUC is 92.3856 and the query-weighted value
is 92.3815. The complete receipt is
``docs/_data/becos_tosca_f2f_reference.json`` (SHA-256 prefix
``bee0e8983ec0``). Pair 120 also exercises the refined-candidate rescue: the
initial charge score selected sign candidate 2 by only 0.000186, while
post-refinement continuous-charge scoring selects candidate 1. In the matched
reference-matrix ablation, disabling the refinement gives pair-120 AUC/median/
PCK@0.10 of 43.7039/0.49985/0.07805; enabling it gives
92.2996/0.05900/0.76007. Pair 114 changes only slightly, from AUC 92.4117 to
92.4717. The corresponding two-pair macro AUC changes from 68.0578 to 92.3856.
The no-refinement receipt is
``docs/_data/becos_tosca_f2f_no_refinement.json`` (SHA-256 prefix
``985bf8d8d9e4``).

Comparison boundary
-------------------

The paper's full 142-pair F2F aggregate AUC values are 88.75 for unsupervised
DPFM, 88.72 for supervised GeomFmaps, 87.45 for ULRSSM, and 73.23 for Smooth
Shells. Its supervised-DPFM number is internally inconsistent: Figure 6 says
90.02 while Table 4 says 90.20. REYA's two-pair value is not a head-to-head win
regardless of which paper value is used: these are the only publicly available
same-family Victoria pairs, whereas the paper averages all 142 predominantly
cross-dataset test pairs. The distance generator and mean-threshold convention
are now matched, but the query population is not. A valid ranking requires
acquiring all eight source components and running the entire pinned split.

The Baden--Crane--Kazhdan Möbius Registration executable is not one of that
published BeCoS table's rows. This repository's matched Crane comparison is on
the two complete TOSCA wolf pairs, not cat or Victoria, so it cannot supply the
missing same-protocol cat baseline by relabeling a wolf result.

Likewise, the separate cat smoke row must not be compared numerically to those
aggregate BeCoS baselines. The protocols use different query populations and
metrics, and the official F2F test contains no cat-to-cat row. The new adapter
exists so that comparison can be completed when the gated datasets are
available, without changing the split after seeing results.
