Soft correspondence benchmarks
==============================

The soft benchmarks compare dense correspondence on meshes with different
vertex counts and triangulations. The solver sees only the two meshes.
The evaluator uses a known deformation or registered template to measure
the error. All reported automatic comparisons use zero landmarks.

Run without datasets
--------------------

In the repository, run ``python examples/soft_correspondence.py`` for a
small example. To use the standalone soft benchmark kit, follow
``benchmarks/README.md``. In the extracted kit, ``python reproduce.py``
runs the synthetic check. The registered pairs require additional inputs.

Prepare registered meshes
-------------------------

Use Linux or macOS for the benchmark runners. They depend on operating
system facilities for file locking and process statistics. The checked
soft results used Python 3.14, NumPy 2.4.4 and SciPy 1.17.1.

Supply the original MPI-FAUST training registrations and the registered
SMAL cow results under ``data/benchmarks/archives/``. Obtain the archives
from their providers under the applicable terms. Neither is included
in the source tree or kits. The files used here have these SHA-256 digests.

* ``MPI-FAUST.zip`` —
  ``38bedf32cf50e0e3a7e37e607739ff75d24c118c84b727378a6cdf6986c28929``
* ``cows_results.tgz`` —
  ``4e2f0db8355f186d4763ed2f8cbf3e9ba601783e2dc1b7c0506899d32fe1d43a``

The cow input is the eight registered meshes. The standalone SMAL
parametric model cannot substitute for them. The original cow provenance
is incomplete. For the separate BeCoS layout, see
``benchmarks/prepare_becos_smal_cows.py``.

Run this code from the source or soft kit root with the dependencies
installed. It reads the binary PLY members directly and writes 100 FAUST
and eight cow OFF files. File names, ordering, numeric precision and
line endings matter because the runners verify the input hashes. Use
a fresh destination to avoid replacing existing files.

.. code-block:: python

   from pathlib import Path
   import tarfile
   import zipfile

   import numpy as np
   from benchmarks.benchmark_faust_registrations import _read_faust_ply, registration_member
   from benchmarks.prepare_becos_smal_cows import EXPECTED_COWS

   root = Path("data/benchmarks")
   archives = root / "archives"
   prepared = root / "prepared"

   def convert(stream, name):
       vertices, faces = _read_faust_ply(stream)
       path = prepared / name
       path.parent.mkdir(parents=True, exist_ok=True)
       with path.open("x", encoding="ascii", newline="\n") as out:
           out.write(f"OFF\n{len(vertices)} {len(faces)} 0\n")
           np.savetxt(out, vertices, fmt="%.17g")
           np.savetxt(out, faces, fmt="3 %d %d %d")

   with zipfile.ZipFile(archives / "MPI-FAUST.zip") as archive:
       for i in range(100):
           with archive.open(registration_member(f"{i:03d}")) as stream:
               convert(stream, f"faust_registered_off/faust{i:03d}.off")

   with tarfile.open(archives / "cows_results.tgz") as archive:
       for i, name in enumerate(EXPECTED_COWS):
           with archive.extractfile(f"cows/{name}.ply") as stream:
               convert(stream, f"cows_off/cow{i}.off")

Run the comparisons
-------------------

Run each command separately from the same root. For a different input
location, pass ``--data`` with the directory containing
``faust_registered_off/`` and ``cows_off/``. Rerun files stay under
``data/`` so the reference results in ``docs/_data/`` remain intact.

.. code-block:: console

   $ python benchmarks/benchmark_soft_correspondence.py --output data/soft-development.json
   $ python benchmarks/benchmark_soft_holdout.py --output data/soft-holdout-v1.json
   $ python benchmarks/benchmark_soft_recovery.py --output data/soft-recovery-v1.json
   $ python benchmarks/benchmark_soft_intrinsic.py --output data/soft-intrinsic-v2.json
   $ python benchmarks/benchmark_soft_subsampling.py --output data/soft-subsampling-v3.json

The first command exercises the current solver on the nine development
pairs. The two unversioned reports ``soft_correspondence.json`` and
``soft_correspondence_symmetry.json`` are historical. Their recorded
solver hashes have no exact match in this repository's Git history.
Use the first command to measure the current implementation on those
pairs. The four versioned comparisons check the source and data hashes
in ``benchmarks/manifests/soft_*.json``. Later comparisons read the checked
earlier files and verify replay inputs. Preserve those files when moving
a kit.

.. important::

   The original holdout runner exits with nonzero status on any rejection.
   Its checked result includes nine registered pairs where both FLASH
   initializers failed. Inspect the rejection stages in the output before
   proceeding. The recovery runner retains these cases for comparison.

Read the measurements
---------------------

Error is the distance to the reference position divided by the square root
of the original target area. PCK at 0.10 is the fraction of predictions
with normalized error at most 0.10. Each pair contributes equally to the
means. A hard prediction selects one target vertex. A soft prediction
averages target positions and can lie off the surface.

* **Holdout v1.** The analytic inputs comprise 12 twists and 12 bends
  with independently sampled meshes. Four pairs had median vertex error
  at least 0.20 when the area moment penalty was disabled. Enabling it
  reduced that count to zero. Of 12 registered pairs, three completed.
* **Recovery v1.** The intrinsic fallback recovered the nine rejected
  pairs. Mean vertex error across the 12 was 0.0368. Six additional
  resamplings averaged 0.0644, including a large error on ``051 → 057``.
* **Geodesic v2.** Of the 18 earlier pairs only ``051 → 057`` changed.
  Its median fell from 0.2496 to 0.0257. On 12 further pairs, mean
  vertex error fell from 0.1023 to 0.0566. One large error remained.
* **Subsampling v3.** The patch vote changed five of the 30 historical
  pairs, lowering mean vertex error from 0.0422 to 0.0290. Ten new
  resamplings kept all ten maps, with mean error 0.0257 and PCK at
  0.10 of 99.95%.

The v3 benchmark records the raw patch vote. On ``cow4 → cow5``, all nine
draws favored a map that increased mean error from 0.0452 to 0.0987.
The end-to-end ``register_soft`` function subsequently added a majority-area
test to limit switches to global disagreements. Rechecking the five
proposals accepted two, reducing median error on ``096 → 024`` from 0.3185
to 0.0271 and on ``034 → 038`` from 0.0469 to 0.0184. It blocked the cow
regression and a useful local correction on ``063 → 090``.

The area test was added after observing these results. The registered
collections had also been studied before the independent resamplings.
Performance on new collections and the majority-area rule both need
independent validation.
