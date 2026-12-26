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
| Point cloud | Two geometry trials, density, a partial network and one site trial | 16 geometry trials, density, the partial network and 20 site trials |
| Soft | One independent twist and one bend | All 24 analytic pairs from `soft_holdout_v1.json` |

The soft output `analytic.json` includes the original alignment, the
geometry-only refinement, the automatic moment score and soft positions.
It adds the current `register_soft` vertex result for each pair. The
historical v1 comparison predates that last method. Compare the twist and
bend groups separately. Norms are divided by the square root of target area.
Small score differences can occur across platforms.

## Point clouds

Compare `results/full/pointcloud.json` with `docs/_data/pointcloud.json`.
Run the examples below from either a checkout or the extracted point cloud
kit. They use generated data and the same public functions as the benchmark.

| Report field | Example | What to check |
|---|---|---|
| `records` | `python -m examples.point_clouds` | The benchmark tests two geometry profiles. Median errors use the target root mean square radius. Only the permuted profile has exact point identities. |
| `density` | `python -m examples.point_density` | Median error on 827 shared points, in the original position units. |
| `graph` | `python -m examples.partial_points` | Correct and accepted pairs at cutoffs 20 and 18 among 549 shared points. |
| `sites` | `python -m examples.point_sites --resample` | At 0.775 the reference run accepted 2,991 correct pairs out of 2,991 for dense sites and 2,961 out of 2,967 for sparse sites. |

The first example illustrates alignment on a separate noisy volume.
The other three replay the corresponding checks. The short site run uses
seed 27. The full run pools seeds 90 through 99 at each sampling level.
`wide_only_correct` counts accepted correct pairs absent from the short
reciprocal search.

### External neuron tables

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

### Precision and recall on the neuron tables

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
The `query_conditioned` positions use each point’s own matches. Compare
these separately from the estimates that exclude the query rows.

To compare short and wide searches, add the two synapse location
tables listed in `docs/point-clouds.rst` to those seven inputs. Run the
following commands from the source root or the extracted point cloud kit.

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

The two unversioned soft correspondence reports are historical results.
Their exact solver revisions are unavailable. The first command runs the
current solver on the development panel.

The original holdout runner reports a nonzero exit when any row rejects.
The reference run recorded nine FLASH initialization failures. Keep those
rows and inspect the report before running the separate recovery experiment.
The later protocols use the packaged historical reports to check replay
inputs. Preserve the files in `docs/_data`. The v3 report measures the raw
patch vote. The end-to-end majority-area check was added after that experiment.

The [full reproduction guide](https://github.com/sashakolpakov/reya/blob/main/docs/reproduce.rst)
covers dataset acquisition, external baselines and the native solver.
