Reproducing the benchmarks
==========================

Start with the synthetic kits for a quick offline run. Use
:ref:`the fly brain instructions <fly-brain-inputs>` for external neuron
tables and :doc:`soft-benchmarks` for registered meshes.
The :doc:`results overview <results-overview>` explains what each study
measures.

Set up the source checkout
--------------------------

Use Python 3.10 or later and a shell on Linux or macOS. From the
repository root, run

.. code-block:: sh

   python -m venv .venv
   . .venv/bin/activate
   python -m pip install -e '.[all]'
   python -m pytest -q
   python benchmarks/make_manifest.py --check

The last command checks the result files and per-query data against
``docs/_data/manifest.json``. Keep the checked files intact. The examples
write new measurements under ``data/`` or to temporary directories.

To match the versions used by the soft benchmarks, use Python 3.14
and install the pinned dependencies in a fresh virtual environment.

.. code-block:: sh

   python -m pip install -r requirements/repro.txt
   python -m pip install --no-deps -e .

Build and run the offline kits
------------------------------

Build the three archives and extract them into ``dist/``. The core kit
exercises spherical alignment, the point cloud kit tests unordered
3D samples and the soft kit tests independently sampled surfaces.
See :doc:`point-clouds` for the external annotation and connectivity tables.

.. code-block:: sh

   python benchmarks/package_repro.py --output dist
   python -m zipfile -e dist/reya-core-repro.zip dist
   python -m zipfile -e dist/reya-pointcloud-repro.zip dist
   python -m zipfile -e dist/reya-soft-repro.zip dist

From any extracted kit directory, run the following commands.
Only the installation step needs network access if the dependencies
are missing. Skip it if the pinned packages are already installed.

.. code-block:: sh

   python reproduce.py --verify-only
   python -m pip install -r requirements.txt
   python reproduce.py
   python reproduce.py --full

The launcher checks hashes and writes to ``results/smoke`` or
``results/full``. Verification checks the packaged files. Compare the
new measurements separately with the files under ``docs/_data/`` in
the kit. Floating-point results and timings can vary by platform.

* **Core** measures scaling, noise sensitivity and controlled failures.
* **Point cloud** writes ``pointcloud.json``. The full run includes
  16 registration trials in ``records``, one density fit with known
  correspondences in ``density``, a partial network in ``graph`` and
  ten trials at each of two sampling levels in ``sites``.
* **Soft** writes ``analytic.json`` with results for two shape families.
  The full run covers 24 analytic pairs. The original protocol includes
  additional registered meshes that require external data.

The remaining commands run from a source checkout.

Scaling and noise
-----------------

.. code-block:: sh

   python benchmarks/benchmark_core.py \
       --sizes 1000 10000 100000 --repeats 7 \
       --output data/results/core_scaling.json
   python benchmarks/benchmark_robustness.py \
       --atoms 20000 --sigma 0 0.0001 0.0003 0.001 0.003 0.01 0.03 \
       --trials 20 --output data/results/robustness.json

Run the controlled failure experiments with known vertex indices.

.. code-block:: sh

   python benchmarks/benchmark_failure_surface.py \
       --profile full --methods flash cmcf \
       --centering-measures vertex-lumped triangle-3 \
       --output data/results/failure_surface.json

This produces 124 parameterization runs and 60 correspondence runs. The JSON
defines every metric and records the first rejecting gate.

Hash-pinned Full REYA smoke panel
---------------------------------

Acquire and hash-check the public surface-correspondence archive. Downloads,
extracted data, and acquisition provenance remain outside the repository.

.. code-block:: sh

   python benchmarks/fetch_benchmarks.py \
       /tmp/reya-benchmarks surface-correspondence

Verify all mesh and protocol-asset hashes in the five-pair manifest before
running any solver.

.. code-block:: sh

   python benchmarks/benchmark_full_reya.py \
       /tmp/reya-benchmarks/extracted/surface-correspondence/CorrsBenchmark \
       --verify-only \
       --output /tmp/full-reya-smoke-verification.json

Run the complete panel with resumable, checksummed JSON-lines checkpoints and
versioned per-query sidecars.

.. code-block:: sh

   python benchmarks/benchmark_full_reya.py \
       /tmp/reya-benchmarks/extracted/surface-correspondence/CorrsBenchmark \
       --checkpoint /tmp/full-reya-smoke-v2.jsonl \
       --query-details-directory /tmp/reya-query-details \
       --output /tmp/full-reya-smoke-v2.json

The historical v2 command completed all five pairs and passed all ten
checks. The two wolf pairs have ``registered_accuracy`` Euclidean-median
and PCK gates. SHREC07, SCAPE, and cat carry post-hoc
``software_no_regression`` checks to detect rollback. Choose a new
checkpoint when changing the run contract. The runner rejects records
with a different run key, pair identity, checksum or finite-value contract.

The current default-policy aggregate is
``docs/_data/full_reya_smoke_v3.json``. That run omitted query details.
The generated diagnostic tables use the five checksummed per-query
files from v2. The current runner uses the selected checkout and
environment, so its run key can differ from the historical one.

The checked sidecar root is ``docs/_data/query_details``. Its authoritative
run-key directory is
``3c46a2a053ee65bdeaf2cacc3af7ad89c76423185feefc40adfdd6e2c6c24a42``.
The five files and their metadata are bound to source commit ``c9dccd2``, the
manifest and input hashes, runtime versions, and the enabled sidecar schema.
The root path itself is intentionally absent from the run key so that the
bundle can be relocated.

After the panel has populated the checkpoint, run the same contract
again with a separate output path to exercise checkpoint recovery and sidecar
validation.

.. code-block:: sh

   python benchmarks/benchmark_full_reya.py \
       /tmp/reya-benchmarks/extracted/surface-correspondence/CorrsBenchmark \
       --checkpoint /tmp/full-reya-smoke-v2.jsonl \
       --query-details-directory /tmp/reya-query-details \
       --output /tmp/full-reya-smoke-recovered.json

Before accepting any completed record, recovery checks the canonical sidecar
filename, file and semantic digests, fixed array schema, embedded run and pair
identity, cross-array counts and ranges, transfer barycentrics, deterministic G
sample, and recomputed E/G summaries. A missing, moved-within-the-root,
truncated, or inconsistent sidecar makes recovery fail closed. Output and
checkpoint paths may not overlap the active sidecar directory.

The historical v2 run took 481.1415 seconds including 9.9316 seconds of input
verification. Pair elapsed times in manifest order were 19.0505, 20.7922,
78.9209, 67.5954, and 284.7102 seconds. The timing environment is recorded in
the JSON. Cat's 284.7102-second pair is dominated by 174.1988 seconds of exact
full-charge registration scoring. Its two uniformizations take 36.3258 and
38.2873 seconds and sampled G takes 5.4169 seconds.

The repair manifest is part of that run contract. It bounds and records the
tree--cotree handle compression, disconnected-link split, and boundary caps.
Each operation preserves raw vertices as an exact prefix, so evaluation remains
on the declared raw query indices. Appended caps and coincident cut seams
repair the topology. They cannot recover missing geometry.

Public TOSCA wolf benchmark
---------------------------

The wolf fetcher reads nine members from TUM's official 295 MB ZIP with HTTP byte
ranges. It downloads about one megabyte, verifies ZIP CRC values, and records
SHA-256 hashes and the source URL. Dataset files remain outside the repository.

.. code-block:: sh

   python benchmarks/fetch_tosca_wolf.py /tmp/reya-tosca-wolf

After building the reference executable below, reproduce the complete pipeline
comparison, including the graph-geodesic matrices.

.. code-block:: sh

   python benchmarks/benchmark_tosca_wolf.py \
       /tmp/reya-tosca-wolf \
       --crane-bin /path/to/MoebiusRegistration/Bin/Linux \
       --resolution 128 \
       --output data/results/tosca_wolf.json

Use ``--skip-geodesic`` for a quick smoke run. The checked JSON stores every
downloaded member hash, metric definition, conditioning diagnostic, and the
reference program's captured timing output.

The current evaluator sorts and deduplicates undirected target edges before
building its symmetric shortest-path graph. The checked direct-TOSCA JSON was
produced by the earlier COO construction, which summed the two face incidences
of every edge on these closed meshes. Its
``geodesic_posthoc_correction.factor`` is therefore exactly ``0.5`` for all
stored G distance summaries. The stored thresholded graph-PCK
values are withdrawn because they cannot be corrected from aggregates.
Euclidean PCK, distance ratios, and timing remain supported.

High-resolution TOSCA scope audit
---------------------------------

Fetch fourteen original OFF meshes from a pinned commit of the public BeCoS
artifact, then reproduce the topology/completion/parameterization audit.

.. code-block:: sh

   python benchmarks/fetch_tosca_off.py /tmp/reya-tosca-off
   python benchmarks/audit_tosca_off.py \
       /tmp/reya-tosca-off \
       --output /tmp/reya-tosca-off-audit.json

The fetch manifest records the commit, URL, byte count, mesh dimensions, and
SHA-256 of every OFF file. The audit records both poses independently. Its
checked-in compact summary is ``docs/_data/tosca_scope_audit.json``. The full
JSON remains an external run artifact because it repeats all fourteen download
records and exact solver exception strings.

Wide 551-mesh surface audit
---------------------------

After installing the complete Surface Correspondence Benchmark, first write a
topology-only inventory, then parameterize one collection at a time. Keep
numerical libraries single-threaded and use no more than two workers for the
parameterization runs.

.. code-block:: sh

   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
   NUMEXPR_NUM_THREADS=1 python benchmarks/audit_surface_collection.py \
       /tmp/reya-benchmarks/extracted/surface-correspondence/CorrsBenchmark/Data \
       --topology-only --workers 1 \
       --output /tmp/reya-surface-topology.json

   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
   NUMEXPR_NUM_THREADS=1 python benchmarks/audit_surface_collection.py \
       /tmp/reya-benchmarks/extracted/surface-correspondence/CorrsBenchmark/Data \
       --collection SCAPE --repair-topology --workers 2 \
       --checkpoint /tmp/reya-scape.jsonl \
       --output /tmp/reya-scape.json

   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
   NUMEXPR_NUM_THREADS=1 python benchmarks/audit_surface_collection.py \
       /tmp/reya-benchmarks/extracted/surface-correspondence/CorrsBenchmark/Data \
       --collection SHREC07 --shape 351 --repair-topology --workers 1 \
       --output /tmp/reya-shrec351-repair.json

``--shape`` may repeat to run a topology stratum or fallback panel.
``--parameterization-method cmcf`` selects the alternative backend. The exact
checked commands and full receipts are registered in
``docs/_data/manifest.json`` and summarized on :doc:`surface-audit`.

Complete MPI-FAUST registrations
--------------------------------

The runner reads the official zip directly. Prepare every immutable spherical
map in one process.

.. code-block:: sh

   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
   NUMEXPR_NUM_THREADS=1 python \
       benchmarks/benchmark_faust_registrations.py MPI-FAUST.zip \
       --all-pairs --prepare-only --asset-cache-size 2 \
       --cache-directory /tmp/reya-faust-cache \
       --output /tmp/reya-faust-preparation.json

Then run each index from 0 through 7 as an independent process, changing all
three ``INDEX`` occurrences together.

.. code-block:: sh

   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
   NUMEXPR_NUM_THREADS=1 python \
       benchmarks/benchmark_faust_registrations.py MPI-FAUST.zip \
       --all-pairs --shard-count 8 --shard-index INDEX \
       --asset-cache-size 2 --cache-directory /tmp/reya-faust-cache \
       --checkpoint /tmp/reya-faust-INDEX.jsonl \
       --output /tmp/reya-faust-INDEX.json

Finally pass the eight result JSONs to
``benchmarks/aggregate_faust_results.py``. The aggregator verifies each run
key, deterministic modulo assignment, parameterization inventory, asset-cache
capacity, all shard indices, and all 9,900 directed pairs before marking the
campaign complete. Raw FAUST scans are not admitted to this closed-surface
experiment.

Complete registered-SMAL cows
-----------------------------

The registered cow archive contains eight common-template meshes. Run all 56
directions in one process. The runner records the
dataset-specific 128-anchor fallback schedule.

.. code-block:: sh

   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
   NUMEXPR_NUM_THREADS=1 python \
       benchmarks/benchmark_registered_smal.py /path/to/registered/cows \
       --cache-directory /tmp/reya-smal-cache \
       --checkpoint /tmp/reya-smal.jsonl \
       --output /tmp/reya-smal.json

Keep one BLAS thread and one process to limit memory use while reusing
parameterizations from disk. The checked run reported 56 completed pairs, zero pair medians at or above 0.20,
and one ``surface_collapse_charge_area_switched`` activation.
The hash-pinned compact receipt is
``docs/_data/registered_smal_full_v7.json``.

Certified native Rivin--Penner backend
--------------------------------------

Build and test the standalone C++ optimizer with one build worker until peak
memory has been measured on the current machine.

.. code-block:: sh

   cmake -S native -B /tmp/reya-native-build -DCMAKE_BUILD_TYPE=Release
   cmake --build /tmp/reya-native-build -j1
   ctest --test-dir /tmp/reya-native-build --output-on-failure

Audit a topology inventory without hiding failures or timeouts.

.. code-block:: sh

   python benchmarks/audit_native_rivin.py \
       /path/to/broad_topology.json \
       /tmp/reya-native-build/reya-rivin \
       --collection SCAPE --collection SHREC07 --collection TOSCA \
       --workers 1 --timeout-seconds 600 \
       --solver-argument=--normalize-vertex-links \
       --solver-argument=--cap-boundaries \
       --output /tmp/reya-native-audit.json

Run the registered FAUST meshes prepared under the ignored local data root with
a persistent map cache and pair checkpoint.

.. code-block:: sh

   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
   python benchmarks/benchmark_native_rivin_registration.py \
       data/benchmarks/prepared/faust_registered_off \
       /tmp/reya-native-build/reya-rivin \
       --reference-all --family faust --skip-geodesic \
       --uniformization-workers 1 \
       --uniformization-cache data/benchmarks/cache/native-faust \
       --checkpoint data/benchmarks/results/native-faust.jsonl \
       --output data/benchmarks/results/native-faust.json

Certified mode validates the factorized carrier and obtains both alignment
quadrature and vertex queries from its hash-bound common-refinement samples.
Only ``--fast-uncertified`` permits endpoint-chord output. The compact checked
cow receipt in ``docs/_data/native_rivin_cows.json`` measures performance
on meshes that share a template.

Authors' Möbius Registration executable
---------------------------------------

The exact reference checkout used here is ``mkazhdan/MoebiusRegistration``.
Build it on Apple Silicon with Homebrew GCC and FFTW.

.. code-block:: sh

   git clone https://github.com/mkazhdan/MoebiusRegistration.git
   cd MoebiusRegistration
   make -j4 CXX=/opt/homebrew/bin/g++-16 CC=/opt/homebrew/bin/gcc-16 \
       'CFLAGS=-fpermissive -fopenmp -Wno-deprecated -std=c++11 -I/opt/homebrew/opt/fftw/include' \
       'LFLAGS=-L/opt/homebrew/opt/fftw/lib -lgomp -lfftw3 -lfftw3f'

Return to the REYA root before running the benchmark.

.. code-block:: sh

   python benchmarks/benchmark_crane.py \
       --crane-register /path/to/MoebiusRegistration/Bin/Linux/Register \
       --resolutions 32 64 128 256 --repeats 3 \
       --output data/results/crane_same_machine.json

The TOSCA command above uses the same ``SphereMap`` and ``Register`` binaries
without source changes. ``benchmark_tosca_wolf.py`` writes temporary PLY files,
runs both full pipelines, and removes the temporary files afterward.

Documentation and manuscript
----------------------------

The checked tables and figures are included in the repository. To build
the documentation without regenerating them, run ``python build_docs.py``.
For a full rebuild with regenerated assets and a local LaTeX toolchain, run

.. code-block:: sh

   python benchmarks/make_docs_assets.py
   python build_docs.py
   cd paper
   latexmk -pdf -interaction=nonstopmode -halt-on-error reya.tex

The JSON files record the operating system and library versions. The current
timings come from one Apple Silicon machine and should not be presented as
hardware-independent constants.
