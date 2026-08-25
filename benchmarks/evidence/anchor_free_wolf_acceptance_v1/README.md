# Anchor-free continuous-bulk wolf acceptance

This directory preserves the bounded iteration-3 acceptance run for commit
`979e58012fb77edf200312c4f468dc11223cd050` on branch
`experiment/anchor-free-bulk`.

The experiment uses one fixed anchor-free mean-value flow with symmetric
pre-transform area-mass whitening. It has no selector, retry, or fallback.
Both clean genus-zero wolf controls reject at source uniformization because
the flow collapses a triangle:

| Pair | Status | Failure stage | Pair time (s) | Hierarchy build (s) | Failed uniformization (s) |
| --- | --- | --- | ---: | ---: | ---: |
| `wolf0 -> wolf1` | rejected | `source_uniformization` | 61.4857 | 46.4514 | 13.4972 |
| `wolf0 -> wolf2` | rejected | `source_uniformization` | 45.8444 | 33.3268 | 11.1278 |

No metric sidecars exist because neither pair completed. This is negative
experimental evidence, not production evidence and not a passing benchmark.
It closes the third bounded uniformizer iteration; no fourth algorithm variant
was attempted.

Files:

- `receipt.json`: hash-pinned structured acceptance receipt.
- `run_once.py`: exact two-row wrapper used for the acceptance run.
- `SHA256SUMS`: integrity hashes for both files.

