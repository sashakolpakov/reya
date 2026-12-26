"""Measured pre- and postsynaptic positions from the FlyEM hemibrain v1.2 release.

See https://dvid.io/blog/release-v1.2/ and Scheffer et al. (2020),
doi:10.7554/eLife.57443. Only body IDs, synapse kind and voxel positions
are used. Neuron types and other annotations are excluded.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from benchmarks.benchmark_faust_registrations import _sha256
from benchmarks.benchmark_hemibrain import VOXEL_UM

URL = (
    "https://storage.googleapis.com/hemibrain/v1.2/"
    "hemibrain-v1.2-synapse-points-with-body-roi-type-status.feather?generation=1695349336013692"
)
SHA256 = "64cc53c5b9b1eff8b20609fed30e5b457bbbb926e9904950ec5cefa2312174e8"


def _batches(path, ids):
    """Read only the five required columns, one Feather record batch at a time."""
    import pyarrow as pa
    from pyarrow import compute, ipc

    targets = pa.array(ids)
    with pa.OSFile(str(path), "rb") as stream:
        names = ipc.open_file(stream).schema.names
        fields = [names.index(name) for name in ("body", "kind", "x", "y", "z")]
        reader = ipc.open_file(stream, options=ipc.IpcReadOptions(included_fields=fields))
        for k in range(reader.num_record_batches):
            batch = reader.get_batch(k)
            index = compute.index_in(batch["body"], value_set=targets).fill_null(-1).to_numpy()
            for kind in ("PreSyn", "PostSyn"):
                present = compute.equal(batch["kind"], kind).to_numpy(zero_copy_only=False)
                keep = (index >= 0) & present
                if keep.any():
                    voxels = np.column_stack([batch[axis].to_numpy()[keep] for axis in "xyz"])
                    yield kind, index[keep], (voxels * VOXEL_UM).astype(np.float32)


def load(
    path: Path, target_ids,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Return outgoing then incoming (target row indices, xyz in micrometers).

    Retain all PreSyn and PostSyn sites for the requested body IDs in file
    order within each direction. Bodies without sites contribute no rows.
    """
    if _sha256(path) != SHA256:
        raise ValueError(f"Hemibrain sites SHA-256 mismatch. Expected {SHA256} from {URL}")
    ids = np.asarray(target_ids, dtype=np.uint64)
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids):
        raise ValueError("Expected a vector of unique target body IDs")

    parts = {"PreSyn": [], "PostSyn": []}
    for kind, index, xyz in _batches(path, ids):
        parts[kind].append((index, xyz))

    def combine(kind):
        blocks = parts.pop(kind)
        if not blocks:
            return np.empty(0, np.int32), np.empty((0, 3), np.float32)
        indices, coords = zip(*blocks)
        return np.concatenate(indices), np.concatenate(coords)

    return combine("PreSyn"), combine("PostSyn")
