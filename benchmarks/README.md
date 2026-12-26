# Reproducing REYA benchmarks

The **core**, **pointcloud** and **soft** kits run synthetic experiments offline. Each ZIP
contains the Python sources, benchmark scripts, reference results, dependency
pins, a SHA-256 manifest and a launcher. Install NumPy and SciPy separately.
Registered meshes, neuron tables and third-party binaries are excluded.

## From a source checkout

```sh
python benchmarks/package_repro.py --output dist
python -m zipfile -e dist/reya-core-repro.zip dist
python -m zipfile -e dist/reya-pointcloud-repro.zip dist
python -m zipfile -e dist/reya-soft-repro.zip dist
```

Add `--suite core`, `--suite pointcloud` or `--suite soft` to build one archive. The command prints
the digest and path of each ZIP. It also checks the archived measurements
against the result manifest and the soft inputs against their frozen protocols.

## From an extracted kit

Enter the extracted `reya-core-repro`, `reya-pointcloud-repro` or
`reya-soft-repro` directory. Use Python 3.14 to match the reference environment.
The soft kit and the external neuron table runners require a POSIX system
such as Linux or macOS.

```sh
python reproduce.py --verify-only
python -m pip install -r requirements.txt
python reproduce.py
python reproduce.py --full
```

Verification uses only the standard library. With the pinned NumPy and SciPy
already installed, skip the installation command. To install offline from
a local wheel directory, add `--no-index --find-links /path/to/wheels` to
the pip command. No dataset or network access is needed for either run.

Runs write to `results/smoke` and `results/full` respectively. Rerunning the
same mode replaces its local results. Compare against `docs/_data` in the
kit. Timings depend on the machine and numerical libraries. Allow roughly
a minute per full synthetic kit on a laptop, with more time on busy systems.

| Kit | Smoke | Full synthetic run |
|---|---|---|
| Core | 1,000 weighted sphere points, one timing repeat and one trial per noise level | Scaling through 100,000 points, seven timing repeats, 20 noise trials per level, 124 parameterizations and 60 correspondence cases |
| Point cloud | One permuted and one independently sampled cloud pair | Eight seeds per profile, 16 pairs total |
| Soft | One independent twist and one bend | All 24 analytic pairs from `soft_holdout_v1.json` |

The soft output `analytic.json` includes the original alignment, the
geometry-only refinement, the automatic moment score and soft positions.
It adds the current `register_soft` vertex result for each pair. The
historical v1 comparison predates that last method. Compare the twist and
bend groups separately. Norms are divided by the square root of target area.
Small score differences can occur across platforms.

## Point clouds and external neuron tables

The point cloud kit writes `pointcloud.json` with global and locally refined
results. It reports median errors in units of the target root mean square
radius. Only permuted samples have exact vertex identities.

For the separate FlyWire and hemibrain experiments, see `docs/point-clouds.rst`
in the kit for data sources, preparation, credits and evaluation limits. Supply
the two local annotation tables and run from the kit or source root.

```sh
python benchmarks/benchmark_flywire.py /path/to/annotations.tsv --stability --output results/flywire_v2.json
python benchmarks/benchmark_hemibrain.py --flywire /path/to/annotations.tsv --hemibrain /path/to/hemibrain.csv --stability --output results/hemibrain_v2.json
```

The v2 results include one reshuffle and three 80% subsamples. Omit
`--stability` for just the original full clouds. The unversioned reports
record the earlier local method at commit `f99c424`. The v2 runners
use the automatic method on the full clouds and compare both methods
on identical subsamples.

Both runners use cell type labels as evaluation proxies. The synthetic
smoke and full modes never read or download these tables.

For the separate feature experiments, review the data terms in
`docs/point-clouds.rst` first. The optional `--download` fetches missing
pinned files into `data/`. Omit it to work offline. Use `--data PATH`
for a different data root in any of the four commands.

```sh
python benchmarks/benchmark_synapse_features.py --download --output data/connectivity/report.json
python benchmarks/benchmark_flywire_identity.py --output data/connectivity/identity.json
python benchmarks/benchmark_partial_identity.py --output data/repeat/result.json
python benchmarks/benchmark_partner_transfer.py --output data/repeat/transfer.json
```

The first command compares coordinates, regional measurements, neighbor
profiles and graph matching. The second splits one FlyWire reconstruction
into noisy views with known cell identities. The third replays that
experiment and adds three trials with independently simulated counts
and lost connections. It measures exact matches and how often the filter
accepts a match when the original cell is absent. The fourth checks those
settings on the cross-specimen proxy task. See `docs/_data/synapse_features.json`,
`docs/_data/flywire_identity.json`, `docs/_data/partial_identity.json` and
`docs/_data/partner_transfer.json` for aggregate counts and hashes.
The kit omits raw data.

### Precision and recall

After preparing the tables above, run the six exact-identity trials.
The second command makes a static plot and an offline interactive chart
at `data/pr/curve.html`. Both commands run with the kit dependencies.

```sh
python benchmarks/benchmark_precision_recall.py --curves data/pr/tables --output data/pr/precision_recall.json
python benchmarks/plot_precision_recall.py data/pr
```

The original and fresh trials share the same underlying reconstruction.
The separate `benchmark_cross_precision.py` runner checks agreement across
specimens against type, anatomy and morphology proxies. It needs two more
tables and PyArrow. See `docs/point-clouds.rst` for download instructions
and `docs/_data/precision_recall.json` and `docs/_data/cross_precision.json`
for the reference results.

The site comparison also needs the two location tables listed in
`docs/point-clouds.rst`. It scores repeated types against morphology
proxies and keeps all cells of each type on the same side of the split.

```sh
python benchmarks/benchmark_site_transfer.py --curves data/transfer/tables --output data/transfer/site_transfer.json
python benchmarks/plot_precision_recall.py data/transfer --sites
```

Open `data/transfer/sites.html` locally. The reference counts and file
digests are in `docs/_data/site_transfer.json`.

To test extra coordinates at eight candidates per row, reuse the same
nine inputs and run

```sh
python benchmarks/benchmark_site_coordinates.py --output data/coords/site_coordinates.json
```

Compare with `docs/_data/site_coordinates.json`. Both tasks use central
neurons. The within-FlyWire comparison therefore has a smaller population
than the original whole-hemisphere benchmark. The two augmented searches
use the same initial maps to align the site clouds.

To test how reciprocal match density affects spatial alignment, reuse
the seven files for `benchmark_cross_precision.py` and run

```sh
python benchmarks/benchmark_point_density.py --output data/density/point_density.json
```

Compare with `docs/_data/point_density.json`. Each cloud includes central
neurons with or without labels. The runner withholds each fifth of the
source rows from the reciprocal weights in turn. The graphs and
measurements remain available. The ranking comparison fixes the
candidate lists and tests six position coordinates before assignment.
One additional comparison appends log densities at three bandwidths.
The `query_conditioned` positions use each point’s own matches. Compare
these separately from the estimates that exclude the query rows.

To compare assignments on the same short lists after adding all 234
coordinates, run

```sh
python benchmarks/benchmark_site_prior.py --curves data/prior/tables --output data/prior/site_prior.json
python benchmarks/plot_precision_recall.py data/prior --site-prior
```

Open `data/prior/site-prior.html` to vary the occupancy cutoff. Compare
the graph conflicts, accepted pairs and precision floors against
`docs/_data/site_prior.json`. Both site rankings use incoming contacts
and the same original alignment anchors.

With those same nine files, trace the pairs that were missing from
the original candidate lists through retrieval, one-to-one assignment
and the cutoff. The wider graph search provides a coverage control.

```sh
python benchmarks/benchmark_candidate_expansion.py --curves data/expand/tables --output data/expand/expansion.json
python benchmarks/plot_precision_recall.py data/expand --expansion
python benchmarks/benchmark_candidate_expansion.py --supplement --curves data/expand/combined/tables --output data/expand/combined/expansion.json
python benchmarks/plot_precision_recall.py data/expand/combined --expansion
```

The exploratory `--supplement` run also includes reciprocal candidates
from the wider graph. Open `expansion.html` in each output directory and
compare the counts with `docs/_data/expansion.json` and
`docs/_data/expansion_supplement.json`. The type and hemilineage check
uses annotations from the same two specimens.

To compare assignments on the same combined candidate lists, run

```sh
python benchmarks/benchmark_assignment.py --curves data/assign/tables --output data/assign/assignment.json
python benchmarks/plot_precision_recall.py data/assign --assignment
```

Open `data/assign/assignment.html` to explore the cutoff. Compare
`added_ranked` and `added_accepted` in each group with
`docs/_data/assignment.json`. They count agreements on pairs missing
from the original reciprocal search before and after filtering.
The `protected` comparison restores displaced original pairs scoring
at least 0.5 and drops conflicting occupancy assignments. Inspect
the hemilineage groups separately from the morphology groups.

To average the short and wide searches after balancing, use the same
nine local tables and run

```sh
python benchmarks/benchmark_site_consensus.py --curves data/consensus/tables --output data/consensus/site_consensus.json
python benchmarks/plot_precision_recall.py data/consensus --site-consensus
```

Compare with `docs/_data/site_consensus.json`. Open
`data/consensus/site-consensus.html` to explore the score cutoff.
The report tracks both the 372 originally missing pairs and the 64
recovered by the short search with extra coordinates. It also resamples
whole cell types in paired draws. The peak score keeps the consensus
assignment and uses the stronger weight for each winner.

To keep those candidates fixed and compare spatial evidence, run

```sh
python benchmarks/benchmark_site_density.py --curves data/propagate/tables --output data/propagate/site_density.json
python benchmarks/plot_precision_recall.py data/propagate --site-density
```

Compare with `docs/_data/site_density.json`. Open
`data/propagate/site-density.html` to explore precision and recall.
The runner reuses each search’s site histograms for the forward,
two-way and locally scaled costs. It then rescores the forward and
locally scaled assignments by agreement among outgoing partners.

To test how much one search can say about a candidate missing from the
other, keep the same inputs and run

```sh
python benchmarks/benchmark_site_sharing.py --curves data/sharing/tables --output data/sharing/site_sharing.json
python benchmarks/plot_precision_recall.py data/sharing --site-sharing
```

Compare with `docs/_data/site_sharing.json`. In `data/sharing/site-sharing.html`,
move the cutoff for all three rankings together. The mean and scores-only
rankings have identical assignments. The sharing ranking also changes which
pairs compete successfully. All three use outgoing partners.

The `wide_only` group contains original misses still absent from the short
search and present in the wide search. The `-exclusive.csv` tables count
every decision from the wide search alone on a source with a reference.
This includes errors where the short search contained the reference pair.
Each row reports cumulative counts through a complete score tie.

## Registered meshes in the soft kit

See `docs/soft-benchmarks.rst` in the kit for input preparation. Supply a
directory containing `faust_registered_off/faust000.off` through
`faust_registered_off/faust099.off` and `cows_off/cow0.off` through
`cows_off/cow7.off`. Run from the extracted soft kit or source root.

```sh
python benchmarks/benchmark_soft_correspondence.py --data /path/to/prepared --output results/development.json
python benchmarks/benchmark_soft_holdout.py --data /path/to/prepared --output results/holdout.json
python benchmarks/benchmark_soft_recovery.py --data /path/to/prepared --output results/recovery.json
python benchmarks/benchmark_soft_intrinsic.py --data /path/to/prepared --output results/intrinsic.json
python benchmarks/benchmark_soft_subsampling.py --data /path/to/prepared --output results/subsampling.json
```

The original holdout runner reports a nonzero exit when any row rejects.
The reference run recorded nine FLASH initialization failures. Keep those
rows and inspect the report before running the separate recovery experiment.
The later protocols use the packaged historical reports to check replay
inputs. Preserve the files in `docs/_data`. The v3 report measures the raw
patch vote. The end-to-end majority-area check was added after that experiment.

The [full reproduction guide](https://github.com/sashakolpakov/reya/blob/main/docs/reproduce.rst)
covers dataset acquisition, external baselines and the native solver.
