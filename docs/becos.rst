BeCoS protocol
==============

BeCoS is an executable, hash-pinned protocol in this repository. The
integration is split into five auditable programs:

``audit_becos_protocol.py``
   Verifies the official code commit, the exact configuration and pairing
   pickles, their train/test/validation counts, and every source shape required
   by those pairings. Pickles are deserialized only after their byte count and
   SHA-256 match the registered artifact.

``prepare_becos_f2f.py``
   Materializes any available rows from the unchanged 142-pair full-to-full
   test split. It follows the official correspondence graph, composes both
   remeshing maps inside that graph, preserves official pair IDs, and records
   every unavailable endpoint. ``--skip-missing`` changes failure policy, not
   split membership or numbering.

``prepare_becos_tosca_f2f_slice.py``
   Retains the smaller standalone reproducer for the two TOSCA-to-TOSCA test
   rows. It is useful when no account-gated datasets are installed.

``prepare_becos_reference_geodesics.py``
   Generates target-only robust heat matrices through a hash-verified checkout
   of the public downstream consumer. It records the actual imported NumPy and
   PyTorch versions and refuses to overwrite an existing matrix.

``benchmark_becos.py``
   Consumes generated pair folders in the official ``corres_01.npy``
   direction. It reports target-area-normalized PCK, the public consumer's
   mean accuracy at 100 evenly spaced thresholds times 100, a separate
   trapezoidal AUC, Euclidean diagnostics, topology receipts, and timing. Its
   bounded-memory unique-edge distance is explicitly a smoke proxy; final
   results use the consumer's robust heat matrices.

The protocol is pinned to the `official BeCoS repository
<https://github.com/NafieAmrani/becos-code>`_ at commit
``56985518904251bb0da84288516c24b5078d9854`` and to the pairing artifacts
used by the `BeCoS paper
<https://onlinelibrary.wiley.com/doi/10.1111/cgf.70186>`_. The full-to-full
split contains 10,185 training, 142 test, and 137 validation pairs. The
partial-to-full counts are 19,742/284/269 and the partial-to-partial counts are
10,185/142/137; this adapter intentionally handles only full-to-full.

Available official coverage
---------------------------

The supplied MPI FAUST and registered-SMAL cow archives, together with the
installed TOSCA, SCAPE, and KIDS assets, make ten exact official test rows
constructible. The original ``MPI-FAUST.zip`` passed ``unzip -t`` and has SHA-256
``38bedf32cf50e0e3a7e37e607739ff75d24c118c84b727378a6cdf6986c28929``;
the preparation receipt independently records hashes for the four consumed
registrations (090, 095, 097, and 098). The cow archive has SHA-256
``4e2f0db8355f186d4763ed2f8cbf3e9ba601783e2dc1b7c0506899d32fe1d43a``
and contains all eight expected 3,889-vertex registered meshes. The available
official IDs are ``18, 27, 46, 54, 67, 73, 83, 114, 120, 135``. They include
TOSCA--SMAL, TOSCA--FAUST, SCAPE--KIDS, and SCAPE--TOSCA rows as well as
same-dataset FAUST, SCAPE, and TOSCA rows.

The other 132 rows are not silently dropped or renumbered. Every one requires
at least one missing DT4D endpoint: 90 DT4D-animal self pairs, 10
DT4D-animal--TOSCA, 7 DT4D-animal--SMAL, 2 DT4D-animal--SHREC'20, 7
DT4D-human self pairs, 6 DT4D-human--FAUST, 5 DT4D-human--TOSCA, 3
DT4D-human--SCAPE, and 2 DT4D-human--KIDS. The base
``becos_f2f_preparation_receipt.json`` and supplemental
``becos_cow_f2f_preparation_receipt.json`` preserve the official IDs, labels,
input hashes, and correspondence paths. Removing newly available ID 18 from
the base inventory leaves exactly those 132 DT4D-dependent rows. Thus FAUST
and SMAL are no longer independent blockers; DT4D is the sole remaining one.

Licensed DT4D and supplied SMAL inputs
---------------------------------------

`OpenDataLab's DeformingThings4D entry
<https://opendatalab.com/OpenDataLab/DeformingThings4D>`_ is a catalog record,
not a payload mirror. Its public file API currently exposes only ``README.md``
and ``metafile.yaml`` and directs download requests to the `authors' DT4D
repository <https://github.com/rabbityl/DeformingThings4D>`_. The authors
provide the 1,972 ``.anime`` sequences after acceptance of their linked terms
and request form. This repository does not bypass that license gate.

Once the extracted payload contains ``animals/`` and ``humanoids/``, the
targeted adapter verifies the pinned BeCoS pairing and inventory hashes and
extracts the exact 229 distinct DT4D endpoints used by the 142 F2F test rows:
199 animal meshes and 30 human meshes from 116 animation sequences. It applies
the official largest-connected-component rule and writes a source/frame/hash
receipt::

   /path/to/becos-python benchmarks/prepare_becos_dt4d.py \
       /path/to/becos-code /path/to/DeformingThings4D \
       /path/to/source-data \
       --receipt /tmp/becos-dt4d-extraction.json

``--dry-run`` emits the complete acquisition plan without reading animation
payloads. It is useful for checking archive layout before extraction.

The file ``smalV1.0.tgz`` is the SMAL parametric model distribution. It does
not contain BeCoS's registered animal meshes. The official BeCoS acquisition
instructions instead require the SMAL result archives; this F2F test split
uses eight PLY files from ``cows_results.tgz``: ``Davis_cow_00000``, ``cow2``,
``cow_alph``, ``cow_alph4``, ``cow_alph5``, ``muybridge_076_04``,
``muybridge_087_04``, and ``timthumb``. The targeted extractor reads no pickle
payload, verifies all PLY headers and hashes, and writes only those endpoints
under ``data/smal/cows/``::

   python benchmarks/prepare_becos_smal_cows.py \
       /path/to/cows_results.tgz /path/to/source-data \
       --receipt /tmp/becos-cows-extraction.json

The official correspondence graph routes pair 18 through an unavailable SMAL
horse only to obtain an identity-array length. The preparer now verifies the
common count from the supplied cow endpoint and records that geometry-free
adapter; no horse geometry enters the composed correspondence.

Run the read-only audit at any time to recompute the inventory::

   python benchmarks/audit_becos_protocol.py /path/to/becos-code \
       --generated-root /path/to/generated/becos \
       --output /tmp/becos-protocol-audit.json

Pinned remeshing and topology adapters
---------------------------------------

BeCoS pins ``fast_simplification==0.1.7``. Its native mesh records leave
scalar fields uninitialized; identical input arrays in fresh processes can
therefore produce different collapses. The preparer refuses an ordinary wheel
and requires the exact v0.1.7 source with the checked initialization-only patch
``benchmarks/patches/fast-simplification-0.1.7-initialize-records.patch``.
It verifies the relevant source hashes, patch hash, extension freshness, and a
two-fresh-process byte-equality witness. The remeshing environment must expose
NumPy 1.24.4, libigl 2.5.1, fast-simplification 0.1.7, and trimesh 4.4.0.

One reproducible build is::

   git clone --depth 1 --branch v0.1.7 \
       https://github.com/pyvista/fast-simplification.git \
       /tmp/fast-simplification-0.1.7
   patch -d /tmp/fast-simplification-0.1.7 -p1 \
       -i "$PWD/benchmarks/patches/fast-simplification-0.1.7-initialize-records.patch"
   cd /tmp/fast-simplification-0.1.7
   /path/to/becos-python setup.py build_ext --inplace --force
   cd -

The native remesher also produces a few bounded defects in this realization.
The runner records three explicit, prefix-preserving adapters: small boundary
loops receive centroid-fan caps; an exact opposite-winding face pair whose
isolated apex lies near its base edge is normalized into two edge splits while
preserving vertex and face counts; and a disconnected cyclic vertex link is
split by appending coincident vertices while retaining every raw ID as an exact
prefix. Pair 54 exercises canceling-face normalization plus caps, pair 67
exercises vertex-link splitting, and pair 83 exercises both singularity
repairs. All limits are command-line options, all repairs are in the receipt,
and either repair family can be disabled to obtain a hard rejection. These are
auditable domain changes, not claims that the raw meshes were already spheres.

Reproduction
------------

Place datasets under one root using the paths declared in the official pairing
pickle, then prepare every available official row::

   /path/to/becos-python benchmarks/prepare_becos_f2f.py \
       /path/to/becos-code /path/to/source-data /tmp/becos-generated \
       --fast-simplification-source /tmp/fast-simplification-0.1.7 \
       --skip-missing

For a quick bounded-memory check, omit reference matrices and run the default
edge-graph mode. For the matched metric, pin the downstream consumer and
generate only the target matrices::

   git clone https://github.com/TWeissberg/chirality.git /tmp/chirality
   git -C /tmp/chirality checkout 6a86eb09af8805e030fcd77d46e1788daf0b5e43
   python benchmarks/prepare_becos_reference_geodesics.py \
       /tmp/becos-generated /tmp/chirality \
       --dependency-root /path/to/pinned/geodesic-dependencies \
       --split test --receipt /tmp/becos-geodesics.json
   python benchmarks/benchmark_becos.py /tmp/becos-generated \
       --split test --geodesic-mode reference-matrix \
       --pair 18 --pair 27 --pair 46 --pair 54 --pair 67 --pair 73 \
       --pair 83 --pair 114 --pair 120 --pair 135 \
       --output docs/_data/becos_available_f2f_reference.json

The unified receipt contains all ten target matrices, including freshly
generated matrices for pairs 114 and 120. The generator verifies four core
files from consumer commit
``6a86eb09af8805e030fcd77d46e1788daf0b5e43``. As an independent check, a
freshly generated pair-114 tensor was element-for-element identical to the
legacy matrix: 94,887,081 float32 entries with zero differing entries.

Ten-pair result
---------------

All ten available rows complete without rejection under the pinned robust
heat metric:

.. list-table:: Available official BeCoS F2F rows
   :header-rows: 1

   * - ID and pair
     - AUC
     - Median G
     - PCK@0.10
   * - 18: TOSCA cat10 to SMAL cow_alph4
     - 89.2349
     - 0.09031
     - 0.56092
   * - 27: Victoria25 to FAUST 090
     - 90.8239
     - 0.06915
     - 0.68013
   * - 46: FAUST 097 to FAUST 098
     - 92.6764
     - 0.05960
     - 0.76939
   * - 54: SCAPE 065 to KIDS 0002.9
     - 83.3043
     - 0.11720
     - 0.39240
   * - 67: KIDS 0002.7 to SCAPE 071
     - 86.3318
     - 0.11289
     - 0.43503
   * - 73: Victoria10 to FAUST 095
     - 91.4883
     - 0.06531
     - 0.72616
   * - 83: SCAPE 067 to SCAPE 069
     - 91.7479
     - 0.06487
     - 0.71063
   * - 114: Victoria4 to Victoria24
     - 92.4717
     - 0.06133
     - 0.75060
   * - 120: Victoria1 to Victoria0
     - 92.2996
     - 0.05900
     - 0.76007
   * - 135: SCAPE 066 to Victoria21
     - 89.5465
     - 0.08480
     - 0.59267

The macro mean-threshold AUC is ``89.9925186615`` and the query-weighted value
is ``89.9617494889``. Each row was executed in a fresh process and the full
receipt was generated by checksum-verifying, sorting, and aggregating the ten
protocol-identical one-row results with
``benchmarks/aggregate_becos_results.py``. It is
``docs/_data/becos_available_f2f_reference.json`` (SHA-256 prefix
``8a8a87c5c622``). Unified preparation and geodesic receipts contain all ten
IDs; the older split receipts remain checked historical provenance for the cow
acquisition.

Post-hoc branch-recovery ablation
---------------------------------

The correct branches for IDs 27 and 73 were present among the four inertia
sign candidates but the initial nearest-charge score chose the wrong
half-turn. In a wider initial-margin audit band (``0.001 < margin <= 0.005``),
the implementation refines all four candidates and admits a different branch
only when its descriptor-augmented median spherical mismatch is at most 75%
of the initial branch's value. Among admitted candidates it maximizes a
pure-spherical bidirectional cycle score: the mean of forward unique coverage,
reverse unique coverage, and the symmetric exact two-cycle fraction. The
density coordinate is deliberately absent from this diagnostic. Angular
mismatch ratios are 0.5113 and 0.3096 for IDs 27 and 73, while cycle scores
rise from 0.17909 to 0.20872 and from 0.16857 to 0.22375. The other eight
available rows retain their prior winner.

With that recovery disabled, IDs 27 and 73 obtain AUC 23.9973 and 23.7460;
with it they obtain 90.8239 and 91.4883. Combining the disabled-recovery rows
with the unchanged eight gives a ten-row macro of 76.5356, versus 89.9925
after recovery. The two-row control is
``docs/_data/becos_faust_branch_recovery_ablation.json`` (SHA-256 prefix
``b54af947585c``).

The rule is label-free when executed, but its audit band, 75% threshold, and
cycle selector were finalized after inspecting failures on the original
nine-row BeCoS panel. The cow row was added later and retains its initial
branch, but the aggregate remains test-informed. Consequently 89.9925 is a
post-hoc diagnostic/software-repair result, not an unbiased held-out estimate.

Comparison boundary
-------------------

The BeCoS paper's Table 4 full-split AUC values are 90.20 for supervised DPFM,
88.75 for unsupervised DPFM, 88.72 for supervised GeomFmaps, 87.45 for
ULRSSM, and 73.23 for Smooth Shells. The ten-row value is numerically 0.21
below supervised DPFM and 1.24 above unsupervised DPFM, but that juxtaposition
is not a ranking: REYA covers 10/142 selected-by-availability rows, while the
paper aggregates the complete test split, and REYA's recovery parameters are
test-informed. A valid head-to-head result requires the 132 DT4D-gated
rows with the already pinned IDs and metric.

The Baden--Crane--Kazhdan Möbius Registration executable is not a row in the
published BeCoS table. This repository's matched Crane comparison uses two
complete TOSCA wolf pairs, so it cannot provide a same-protocol BeCoS or cat
baseline by relabeling those wolf results. Likewise, the separate cat smoke
row uses a different query population and edge-geodesic metric; the official
F2F test contains no cat-to-cat row.
