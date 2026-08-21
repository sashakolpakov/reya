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
