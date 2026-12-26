# Changelog

## Unreleased

### Point clouds

- Register unordered points with `register_point_clouds`. Fit reciprocal
  feature matches with `register_point_coupling`, refine with nearby
  measurements using `refine_density` and evaluate the fitted density.
- Match extra coordinates and directed graphs with `match_point_features`.
  Use `rank_point_pairs` for reciprocal one-to-one matches.
- Compare attached sites with `rank_point_sites` at two scales. Use
  `point_site_features` to enrich the short search and
  `expand_point_candidates` to build the wide search.
- Consolidate the synapse benchmarks into `benchmark_site_sharing.py`.
  The offline point cloud kit now exercises density fits, partial
  networks and two site searches alongside the geometry trials.

### Migrating from earlier development snapshots

These changes break calls to experimental interfaces. The
[previous snapshot](https://github.com/sashakolpakov/reya/tree/9b3d50b)
preserves the code, results and instructions for the retired experiments.

- Replace `supported_point_pairs` with `rank_point_pairs`. Compute the reverse
  map independently and select a threshold on the returned scores.
- Pass `supplement=(extra_forward, extra_backward)` to `expand_point_candidates`
  in place of a separate `supplement_point_candidates` call.
- Replace `point_site_weights`, `rank_site_weights`, `SiteEvidence` and
  `rank_site_consensus` with `rank_point_sites`. For two searches, pass the
  short maps first and specify `wide=(wide_forward, wide_backward)`.
- Remove `mode`, `prior_power` and `return_slack` from site calls. Both
  scales now contribute to the score. With two searches the short weights
  are softened automatically. Recheck cutoffs for older single-scale runs.

To rebuild the earlier point cloud kit from a clone with full history,
extract that snapshot into a separate directory.

```sh
snapshot=$(mktemp -d)
git archive 9b3d50b | tar -xf - -C "$snapshot"
python "$snapshot/benchmarks/package_repro.py" --suite pointcloud --output "$snapshot"
```

### Meshes and packaging

- Add bidirectional soft maps and an end-to-end `register_soft` entry point.
- Use intrinsic recovery if both spherical initializers fail. Expose the
  original route, orientation proposals, and patch votes.
- Add independent sampling benchmarks, frozen protocols, and offline
  reproduction kits. Keep the later majority-area check separate from
  the recorded patch experiment.
- Include runnable examples, Sphinx sources, benchmark scripts, and native
  build sources in the source distribution.

## 0.1.0

- Introduce spherical registration for closed genus-zero meshes, with
  discrete vertex matches and barycentric surface transfer.
