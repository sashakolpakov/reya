"""Read outgoing and incoming contact locations from FlyWire Codex v783."""
from __future__ import annotations

from array import array
import gzip
from pathlib import Path

import numpy as np

from benchmarks.benchmark_faust_registrations import _sha256

URL = (
    "https://storage.googleapis.com/flywire-data/codex/data/fafb/783/"
    "synapse_coordinates.csv.gz?generation=1733428450553759"
)
SHA256 = "dfcb423d9f685d56c81160e50ca158c9ab589871cb01922af2a5b8c4442216b1"
Sites = tuple[np.ndarray, np.ndarray]


def _grouped(groups) -> Sites:
    counts = np.array([len(group) // 3 for group in groups.values()], dtype=np.intp)
    i = np.repeat(np.arange(len(groups)), counts)
    xyz = np.empty((len(i), 3), dtype=np.float32)
    start = 0
    for group, count in zip(groups.values(), counts):
        xyz[start:start + count] = np.asarray(group).reshape(-1, 3)
        start += count
    xyz /= 1000  # native coordinates are nanometers
    return i, xyz


def load(path: Path, source_ids) -> tuple[Sites, Sites]:
    """Return outgoing then incoming contacts, each as (source rows, xyz in µm).

    Each record supplies one point for a pre/post contact. Several contacts
    may share a release site. The table provides no active-zone identifier.
    Keep contacts to all partners, including those outside the soma cohort.
    For a contact internal to the cohort, the same point occurs in both
    outputs, indexed by the sender and receiver respectively.
    """
    if _sha256(path) != SHA256:
        raise ValueError(f"FlyWire coordinate SHA-256 mismatch. Expected {SHA256} from {URL}")
    keys = [str(key).encode("ascii") for key in source_ids]
    outgoing = {key: array("i") for key in keys}
    incoming = {key: array("i") for key in keys}
    if len(outgoing) != len(keys):
        raise ValueError("source IDs must be unique")

    with gzip.open(path, "rb") as stream:
        if stream.readline().rstrip() != b"pre_root_id,post_root_id,x,y,z":
            raise ValueError("Unexpected FlyWire coordinate header")
        sender = receiver = None
        for row in stream:
            # IDs carry forward independently. Even when the sender changes,
            # a blank post ID still refers to the previous receiver.
            if not row.startswith(b",,"):
                pre, post, _ = row.split(b",", 2)
                if pre:
                    sender = outgoing.get(pre)
                if post:
                    receiver = incoming.get(post)
            if sender is None and receiver is None:
                continue
            _, _, x, y, z = row.split(b",")
            point = int(x), int(y), int(z)
            if sender is not None:
                sender.extend(point)
            if receiver is not None:
                receiver.extend(point)
    return _grouped(outgoing), _grouped(incoming)
