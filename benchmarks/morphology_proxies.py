"""Evaluation-only morphology proxies for repeated FlyWire and hemibrain types.

Schlegel and Jefferis (2024), https://doi.org/10.5281/zenodo.10877326
(CC BY 4.0). FlyWire side labels account for a left-right inversion during
image acquisition. Use the mirrored FlyWire scores to compare anatomical
right hemispheres. See the orientation guide at
https://fafbseg-py.readthedocs.io/en/latest/source/tutorials/flywire_mirror.html.
Mutual NBLAST preferences describe morphological agreement and cannot
establish individual neuron identity across specimens.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.benchmark_faust_registrations import _sha256

URL = (
    "https://zenodo.org/api/records/10877326/files/"
    "nblast_flywire_mirrored_hemibrain_min_comp.feather/content"
)
SHA256 = "a1b8ba634bfd66544a6a35655df1f3f0f68b2a165ed6490218886d01b075909d"


def _scores(path, source_ids, target_ids):
    """Stream one FlyWire score vector at a time, in target cohort order."""
    import pyarrow as pa
    from pyarrow import feather, ipc

    with pa.memory_map(str(path), "r") as stream:
        names = ipc.open_file(stream).schema.names
    # FlyWire column names encode root_id,supervoxel_id. Keep the root as text.
    source = {str(key): i for i, key in enumerate(source_ids)}
    columns = []
    for k, name in enumerate(names):
        root = name.partition(",")[0]
        if root in source:
            columns.append((k, source[root]))

    query = feather.read_table(path, columns=["query"], memory_map=True)["query"].to_numpy()
    index = {str(key): j for j, key in enumerate(query)}
    rows = np.array([index.get(str(key), -1) for key in target_ids], dtype=np.intp)
    covered = rows >= 0
    # In file order, 512 columns decompress to about 191 MiB. Missing
    # targets get zero and cannot win a strictly positive match.
    for start in range(0, len(columns), 512):
        batch = columns[start:start + 512]
        table = feather.read_table(path, columns=[k for k, _ in batch], memory_map=True)
        for column, (_, i) in enumerate(batch):
            values = table.column(column).to_numpy()[rows]
            values[~covered] = 0
            yield i, values
        del table


def _mutual_pairs(scores, source_types, target_types):
    """Find strict reciprocal maxima first, then apply the type filter."""
    forward = np.full(len(source_types), -1, dtype=np.intp)
    reverse = np.full(len(target_types), -1, dtype=np.intp)
    maxima = np.zeros(len(target_types))
    for i, values in scores:
        values = np.where(np.isfinite(values), values, 0)
        j = values.argmax()
        if values[j] > 0 and np.count_nonzero(values == values[j]) == 1:
            forward[i] = j
        # Scores are rounded. A tie invalidates the previous winner even
        # when the two columns came from different batches.
        reverse[values == maxima] = -1
        reverse[values > maxima] = i
        np.maximum(maxima, values, out=maxima)

    a, b = Counter(source_types), Counter(target_types)
    i = np.array([
        k for k, j in enumerate(forward)
        if j >= 0 and reverse[j] == k
        and source_types[k] and source_types[k] == target_types[j]
        and a[source_types[k]] > 1 and b[target_types[j]] > 1
    ], dtype=np.intp)
    return i, forward[i]


def morphology_pairs(path: Path, src, dst) -> tuple[np.ndarray, np.ndarray]:
    """Return source and target indices for repeated-type morphology proxies.

    Use the full partner-transfer cohorts, with ambiguous source types
    cleared. All covered cells compete regardless of type. Count type
    frequencies across each full cohort, including uncovered cells.
    """
    if _sha256(path) != SHA256:
        raise ValueError(f"NBLAST SHA-256 mismatch. Expected {SHA256} from {URL}")
    return _mutual_pairs(_scores(path, src.ids, dst.ids), src.cell_type, dst.cell_type)
