# Changelog

## Unreleased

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
