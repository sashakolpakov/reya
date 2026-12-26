# Changelog

## Unreleased

- Add optional `rank_site_consensus` and `point_site_weights(..., return_slack=True)`.
  Use competition in both searches to score candidates seen in just one.
  Track their assignments, acceptances and errors in the fly brain benchmark.

- Allow site assignment to compare positions in both frames and scale
  errors by nearby residuals. Test these options and a separate outgoing
  partner score on fixed synapse candidates.
- Add a bounded contribution from each point's own matches to
  `refine_density` for position prediction. This is off by default.
- Skip already claimed endpoints in batches during greedy assignment.
  Keep tied candidates together across batch boundaries.

- Add `register_point_coupling` for conformal alignment with reciprocal
  feature matches. Add `refine_density` for local motion estimated from
  neighboring matches. Allow extra coordinates in `rank_point_pairs`
  and test both changes on central fly brain populations.

- Evaluate a fitted point measure as a smooth density on the balanced
  three-sphere or in the original physical coordinates with `fit.density`.

- Add `point_site_weights` and `rank_site_weights` to combine searches
  before one-to-one assignment. Compare short, wide and averaged
  rankings on the fly brain proxies with paired resampling of cell types.

- Add `prior_power` to `rank_point_sites` to soften the initial weights
  during assignment. Compare three rankings on the same eight-candidate
  maps and track conflicts among newly recovered pairs.

- Add `point_site_features` for matching by the distribution of attached
  sites and their distances from the primary point. Compare retrieval
  and assignment at eight candidates per row on two fly brain tasks.

- Add an optional `mode="occupancy"` to `rank_point_sites` for unevenly
  sampled point clouds. Compare one-to-one assignments and competing
  matches on fixed cross-specimen candidate lists.

- Add `expand_point_candidates` and `supplement_point_candidates` to
  retrieve matches outside both original maps. Track recovery through
  one-to-one ranking and filtering on the cross-specimen benchmark.

- Add `rank_point_sites` for observations with attached point clouds.
  Compare the spatial distributions of synapse locations across
  specimens and report results separately for reserved cell types.

- Rank one-to-one point matches using independent forward and reverse
  maps with `rank_point_pairs`. Compare precision and recall on six
  simulated trials and check agreement with cross-specimen proxies.

- Add `graph_mode="partners"` for noisy directed graphs and
  `supported_point_pairs` for partial overlap. Compare exact cell
  recovery with weak connections retained and independent edge loss.

- Match aligned points using extra measurements and optional directed
  graphs with `match_point_features`. Benchmark connectivity on two fly
  brain comparisons and exact identity under simulated observation noise.

- Add robust affine and local fitting for dense point clouds. Select the
  method by point spacing and keep the earlier fit available through
  `fit.refine(method="local")`. Compare both methods under subsampling.
- Register unordered 3D point clouds directly with a global conformal map
  and optional local refinement. Add the point cloud reproduction kit,
  including synthetic trials and runners for two fruit fly brain datasets.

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
