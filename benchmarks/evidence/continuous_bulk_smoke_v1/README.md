# Continuous-bulk smoke v1

This directory preserves the first fixed five-pair smoke receipt for the
experimental ordered-carrier bulk pipeline at Git commit
`da7b884233ac456252b54763fc87559add3afb28`. It is diagnostic evidence, not a
passing production result.

Run contract:

- pinned Full REYA v2 data protocol;
- deterministic registered topology repairs with raw-corner provenance;
- one ordered hierarchy reduced to at most 8,192 faces;
- one punctured mean-value sphere solve per endpoint;
- 8,192 physical-mass charge samples;
- one symmetric nearest-charge E-Init alignment;
- inverse carrier lift to all raw vertices and raw face corners;
- continuous E/PCK and unique-undirected-edge G evaluation;
- no retry, fallback, selector, or per-pair algorithm option.

Command:

```console
PYTHONDONTWRITEBYTECODE=1 /Users/sasha/.venvs/global/bin/python \
  benchmarks/benchmark_continuous_bulk.py \
  /private/tmp/reya-surface-correspondence/CorrsBenchmark \
  --output /private/tmp/reya-continuous-bulk-smoke-da7b884.json
```

Results:

| Pair | Status | E median | PCK@0.10 | G median | Seconds | v2 gate |
|---|---|---:|---:|---:|---:|---|
| wolf0 to wolf1 | completed | 0.157148 | 0.308702 | 0.191576 | 152.943 | failed |
| wolf0 to wolf2 | completed | 0.150025 | 0.348297 | 0.179648 | 138.041 | failed |
| SHREC 5 to 6 | rejected at source uniformization: flipped face | - | - | - | 932.385 | not evaluated |
| SCAPE 000 to 001 | completed | 0.237958 | 0.057360 | 0.354986 | 1015.557 | failed |
| cat0 to cat1 | completed | 0.167292 | 0.256614 | 0.211362 | 4009.969 | failed |

The total run took 6,264.202 seconds. The SHREC admission diagnostic proves
that its earlier reducer failure came from one hierarchy-created forbidden
chord around a 0.105%-mass region. The committed admission rule skips that
inadmissible star while retaining the single deterministic construction;
SHREC then reaches the uniformizer and rejects on a flipped face.  The clean
wolf controls complete that uniformizer but fail accuracy badly, independently
showing that chart construction—not the repaired or excised detail—is the
remaining common bottleneck.

`receipt.json` is the authoritative aggregate. Completed rows have deterministic
NPZ sidecars under the run key. SHREC has no sidecar because it rejected before
metric evaluation. The receipt's absolute `sidecar_root` records the original
execution location; each row's `relative_path` is relocatable beneath this
directory's `sidecars/` root.
