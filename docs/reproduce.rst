Reproduce every current number
==============================

Environment
-----------

From the repository root::

   python -m venv .venv
   .venv/bin/pip install -e '.[test,docs]'
   .venv/bin/pytest -q

To recreate the exact Python package versions used for the checked-in
measurements::

   .venv/bin/pip install -r requirements/repro.txt
   .venv/bin/pip install --no-deps -e .

REYA measurements
-----------------

::

   .venv/bin/python benchmarks/benchmark_core.py \
       --sizes 1000 10000 100000 --repeats 7 \
       --output docs/_data/core_scaling.json
   .venv/bin/python benchmarks/benchmark_robustness.py \
       --atoms 20000 --sigma 0 0.0001 0.0003 0.001 0.003 0.01 0.03 \
       --trials 20 --output docs/_data/robustness.json

The deterministic parameterization and known-index correspondence failure
surface is::

   .venv/bin/python benchmarks/benchmark_failure_surface.py \
       --profile full --methods flash cmcf \
       --centering-measures vertex-lumped triangle-3 \
       --output docs/_data/failure_surface.json

This produces 124 parameterization runs and 60 correspondence runs. The JSON
defines every metric and records the first rejecting gate.

Public TOSCA wolf benchmark
---------------------------

The fetcher reads nine members from TUM's official 295 MB ZIP with HTTP byte
ranges. It downloads about one megabyte, verifies ZIP CRC values, and records
SHA-256 hashes and the source URL. Dataset files remain outside the repository::

   .venv/bin/python benchmarks/fetch_tosca_wolf.py /tmp/reya-tosca-wolf

After building the reference executable below, reproduce the complete pipeline
comparison, including the graph-geodesic matrices::

   .venv/bin/python benchmarks/benchmark_tosca_wolf.py \
       /tmp/reya-tosca-wolf \
       --crane-bin /path/to/MoebiusRegistration/Bin/Linux \
       --resolution 128 \
       --output docs/_data/tosca_wolf.json

Use ``--skip-geodesic`` for a quick smoke run. The checked JSON stores every
downloaded member hash, metric definition, conditioning diagnostic, and the
reference program's captured timing output.

High-resolution TOSCA scope audit
---------------------------------

Fetch fourteen original OFF meshes from a pinned commit of the public BeCoS
artifact, then reproduce the topology/completion/parameterization audit::

   .venv/bin/python benchmarks/fetch_tosca_off.py /tmp/reya-tosca-off
   .venv/bin/python benchmarks/audit_tosca_off.py \
       /tmp/reya-tosca-off \
       --output /tmp/reya-tosca-off-audit.json

The fetch manifest records the commit, URL, byte count, mesh dimensions, and
SHA-256 of every OFF file. The audit records both poses independently. Its
checked-in compact summary is ``docs/_data/tosca_scope_audit.json``; the full
JSON remains an external run artifact because it repeats all fourteen download
records and exact solver exception strings.

Native Rivin--Penner audit
---------------------------

Acquire the 184,438,709-byte Surface Correspondence Benchmark package and
verify its Secure Hash Algorithm 256 digest before extraction::

   .venv/bin/python benchmarks/fetch_benchmarks.py \
       /tmp/reya-benchmarks surface-correspondence

The fetcher resumes partial downloads, tries each ``--mirror`` before the
published address, accepts a hash-checked local archive through
``--local-archive surface-correspondence=/path/to/archive.zip``, and writes
``acquisition.json`` with every failed source. The package contains 71 Shape
Completion and Animation of People meshes, 80 Tools for Non-rigid Shape
Comparison and Analysis meshes, and 400 Shape Retrieval Contest 2007 meshes.

Redistribution is not silently assumed. The Shape Completion and Animation of
People read-me prohibits redistribution and commercial use, so the prepared
Hugging Face preservation bundle contains a verified pointer rather than that
archive. The Stanford dragon can be copied because its source gives explicit
research redistribution terms, but it is never placed in a correspondence
accuracy table because it has no pose ground truth::

   .venv/bin/python benchmarks/prepare_hf_mirror.py \
       /tmp/reya-benchmarks/acquisition.json /tmp/reya-hf-bundle

This command prepares files locally; it does not upload them or claim rights
that the original source did not grant.

Build and test the standalone C++ optimizer::

   cmake -S native -B /tmp/reya-rivin-build -DCMAKE_BUILD_TYPE=Release
   cmake --build /tmp/reya-rivin-build -j1
   ctest --test-dir /tmp/reya-rivin-build --output-on-failure

After ``fetch_benchmarks.py`` and ``audit_surface_collection.py`` have produced
the broad topology receipt, run the unmodified-topology audit first. In the
command, ``SHREC07`` denotes Shape Retrieval Contest 2007::

   .venv/bin/python benchmarks/audit_native_rivin.py \
       /tmp/reya-benchmarks/broad_topology.json \
       /tmp/reya-rivin-build/reya-rivin \
       --collection SCAPE --collection SHREC07 --collection TOSCA \
       --workers 1 --timeout-seconds 600 \
       --solver-argument=--normalize-vertex-links \
       --solver-argument=--cap-boundaries \
       --output /tmp/reya-native-unmodified.json

Repeat with ``--solver-argument=--compress-handles`` for the explicit
compression-disc policy. Do not merge the two raw counts: the first says
whether the original topology is spherical, while the second records every
cut, seam copy, and density-free cap.

An end-to-end TOSCA vertex-registration run using the same native executable is::

   .venv/bin/python benchmarks/benchmark_native_rivin_registration.py \
       /tmp/reya-benchmarks/extracted/surface-correspondence/CorrsBenchmark/Data/TOSCA/Meshes \
       /tmp/reya-rivin-build/reya-rivin \
       --pair wolf0:wolf1 --pair wolf0:wolf2 \
       --output /tmp/reya-native-registration.json

Run every lowest-numbered-reference to pose pair in all TOSCA families with::

   .venv/bin/python benchmarks/benchmark_native_rivin_registration.py \
       /tmp/reya-benchmarks/extracted/surface-correspondence/CorrsBenchmark/Data/TOSCA/Meshes \
       /tmp/reya-rivin-build/reya-rivin \
       --reference-all --score-mode coverage --skip-geodesic \
       --uniformization-workers 1 \
       --uniformization-cache /tmp/reya-native-map-cache \
       --checkpoint /tmp/reya-native-tosca-all.jsonl \
       --quiet --output /tmp/reya-native-tosca-all.json

The content-keyed checkpoint appends one complete pair at a time. Its key binds
the input mesh hashes, native executable, registration source, selector
parameters, and geodesic-evaluation policy. Repeating the command restores
finished pairs and computes only missing ones. The result defines normalized
Euclidean and edge-graph errors, reports the sphere-only ablation separately,
and validates that every hash-bound native vertex evaluation agrees with the
public sphere output. Certified mode takes both alignment quadrature and vertex
queries from the common-refinement evaluator; only the explicit fast experiment
uses endpoint chords.

The default four-rotation selector uses 16,384 deterministic equal-mass charge
samples and an independent 8,192-sample stability evaluation. A coverage gap
at most 0.04 may invoke third- and fourth-order moments, but their best
candidate must have margin at least 0.009. A provisional vertex-edge diagnostic
may overrule charge only when its median absolute logarithmic length distortion
is at most :math:`\log 2` and its candidate improvement is at least 0.01. Thus
a typical mapped edge changes by no more than a factor of two, and a sub-one-
percent edge difference is treated as numerical ambiguity. The final
target-vertex query uses sphere position plus 0.25 times standardized
logarithmic conformal density. These are one global set of parameters, not
family-specific command-line choices.

Run the corresponding 70-pair Shape Completion and Animation of People sweep
by changing only the dataset path and checkpoint names::

   .venv/bin/python benchmarks/benchmark_native_rivin_registration.py \
       /tmp/reya-benchmarks/extracted/surface-correspondence/CorrsBenchmark/Data/SCAPE/Meshes \
       /tmp/reya-rivin-build/reya-rivin \
       --reference-all --score-mode coverage --skip-geodesic \
       --uniformization-workers 1 \
       --uniformization-cache /tmp/reya-native-map-cache \
       --checkpoint /tmp/reya-native-scape-all.jsonl \
       --quiet --output /tmp/reya-native-scape-all.json

The compact cow-family diagnostic in
``docs/_data/native_rivin_cows.json`` used eight numbered OFF files with shared
connectivity and the same command shape (``--reference-all --family cow``).
Its archive and every converted mesh are hash recorded. Because the supplied
archive did not establish its original publisher or license and does not test
independent remeshing, reproduce it as a backend diagnostic only; do not place
it in a published-baseline comparison.

Authors' Möbius Registration executable
---------------------------------------

The exact reference checkout used here is ``mkazhdan/MoebiusRegistration``.
On Apple Silicon with Homebrew GCC and FFTW::

   git clone https://github.com/mkazhdan/MoebiusRegistration.git
   cd MoebiusRegistration
   make -j4 CXX=/opt/homebrew/bin/g++-16 CC=/opt/homebrew/bin/gcc-16 \
       'CFLAGS=-fpermissive -fopenmp -Wno-deprecated -std=c++11 -I/opt/homebrew/opt/fftw/include' \
       'LFLAGS=-L/opt/homebrew/opt/fftw/lib -lgomp -lfftw3 -lfftw3f'

Then, from the REYA root::

   .venv/bin/python benchmarks/benchmark_crane.py \
       --crane-register /path/to/MoebiusRegistration/Bin/Linux/Register \
       --resolutions 32 64 128 256 --repeats 3 \
       --output docs/_data/crane_same_machine.json

The TOSCA command above uses the same ``SphereMap`` and ``Register`` binaries
without source changes. ``benchmark_tosca_wolf.py`` writes temporary PLY files,
runs both full pipelines, and removes the temporary files afterward.

Documentation and manuscript
----------------------------

::

   .venv/bin/python benchmarks/make_docs_assets.py
   .venv/bin/sphinx-build -W -b html docs docs/_build/html
   cd paper
   latexmk -pdf -interaction=nonstopmode -halt-on-error reya.tex

The JSON files record the operating system and library versions. The current
timings come from one Apple Silicon machine and should not be presented as
hardware-independent constants.

Verify checked results and print the public wolf summary with::

   python benchmarks/make_manifest.py --check
   python benchmarks/summarize_tosca.py

The first command recomputes the byte count and Secure Hash Algorithm 256
digest of every checked result file and compares them with
``docs/_data/manifest.json``. The second command always prints REYA
measurements first and derived baseline ratios second.
