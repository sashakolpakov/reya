"""Load regional synapse profiles and directed graphs for the fly benchmarks."""
from __future__ import annotations

from array import array
from collections import defaultdict
import csv
import gzip
import io
from pathlib import Path
import tarfile

import numpy as np
from scipy.sparse import csr_matrix

_FLY = "https://storage.googleapis.com/flywire-data/codex/data/fafb/783/"
FLY_TABLE_URL = _FLY + "neuropil_synapse_table.csv.gz?generation=1733428447136436"
FLY_TABLE_SHA256 = "e525bdea7bc2fe585cf8ab8f9fc76bea5e29f2c3e5240588b6add518bcda5ab1"
FLY_EDGES_URL = _FLY + "connections.csv.gz?generation=1733428416885848"
FLY_EDGES_SHA256 = "d49dd692e59e153aa3c83f5257bfc0eff51247b86d7bb183386c6d1622c70fc9"
HB_EDGES_URL = (
    "https://storage.googleapis.com/hemibrain/v1.2/"
    "hemibrain-v1.2-all-traced-adjacencies.tar.gz?generation=1698291414127264"
)
HB_EDGES_SHA256 = "c635fb52e5d0e30aabe7a8e201348ea9b203bfce45a265115b9768d594626861"
_HB_MEMBER = "hemibrain-v1.2-all-traced-adjacencies/roi-connections.csv"
_CHANNELS = ("input synapses", "input partners", "output synapses", "output partners")
_LOBES = {
    "CA": "MB_CA", "PED": "MB_PED",
    "aL": "MB_VL", "a'L": "MB_VL",
    "bL": "MB_ML", "b'L": "MB_ML", "gL": "MB_ML",
}


def _region(name, *, cross, mirror):
    name = name.replace("(", "_").replace(")", "")
    if not name.endswith(("_L", "_R")):
        return name
    region, side = name[:-2], name[-2:]
    if mirror:
        side = "_R" if side == "_L" else "_L"
    if cross:
        if region == "IB":
            return "IB"
        region = _LOBES.get(region, region)
    return region + side


def _fold(profiles, *, cross, mirror=False):
    folded = {}
    for name, values in profiles.items():
        key = _region(name, cross=cross, mirror=mirror)
        if key in folded:
            folded[key] += values
        else:
            folded[key] = values
    return folded


def _fly_profiles(path, indices):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        names = [s.split()[-1] for s in header if s.startswith("input synapses in ")]
        expected = [f"{channel} in {name}" for channel in _CHANNELS for name in names]
        if not names or header != ["root_id", *_CHANNELS, *expected]:
            raise ValueError("Unexpected FlyWire neuropil table columns")
        data = [np.zeros((len(index), 4, len(names)), np.float32) for index in indices]
        for row in rows:
            for index, counts in zip(indices, data):
                i = index.get(row[0])
                if i is not None:
                    counts[i] = np.asarray(row[5:], np.float32).reshape(4, len(names))
    return [dict(zip(names, counts.transpose(2, 0, 1))) for counts in data]


def _graphs(stream, indices, *, hb_profiles=None):
    """Stream each edge file once, keeping within-cohort edges in compact buffers."""
    rows = csv.reader(stream)
    expected = (["bodyId_pre", "bodyId_post", "roi", "weight"] if hb_profiles is not None
                else ["pre_root_id", "post_root_id", "neuropil", "syn_count"])
    if next(rows)[:4] != expected:
        raise ValueError("Unexpected synapse edge columns")
    buffers = [(array("i"), array("i"), array("f")) for _ in indices]
    for row in rows:
        pre, post, region, weight = row[:4]
        for index, (src, dst, weights) in zip(indices, buffers):
            i, j = index.get(pre), index.get(post)
            if hb_profiles is not None:
                # Each row is a partner pair in one region. Profiles include
                # connections to cells outside the selected soma cohort.
                counts = hb_profiles[region]
                if i is not None:
                    counts[i, 2] += int(weight)
                    counts[i, 3] += 1
                if j is not None:
                    counts[j, 0] += int(weight)
                    counts[j, 1] += 1
            if i is not None and j is not None:
                src.append(i)
                dst.append(j)
                weights.append(int(weight))
    graphs = []
    for index, (src, dst, weights) in zip(indices, buffers):
        n = len(index)
        # COO to CSR sums contacts across all regions before thresholding.
        graph = csr_matrix((weights, (src, dst)), shape=(n, n), dtype=np.float32)
        graph.data[graph.data < 5] = 0
        graph.eliminate_zeros()
        graphs.append(graph)
    return graphs


def load_features(
    fly_table: Path, fly_edges: Path, hb_edges: Path,
    source_ids: np.ndarray, target_ids: np.ndarray, *, cross: bool,
) -> tuple[np.ndarray, np.ndarray, csr_matrix, csr_matrix, list[str]]:
    """Read verified files in soma order, keeping missing IDs as zero rows.

    Return two (cells, 4, shared regions) arrays, two directed pre-to-post
    graphs and sorted region names. Channels are input contacts, input partners,
    output contacts and output partners. For the hemisphere comparison, mirror
    the source regions. Across specimens, join v1.2 edges to v1.2.1 body IDs.
    """
    src, dst = ({str(key): i for i, key in enumerate(ids)} for ids in (source_ids, target_ids))
    if len(src) != len(source_ids) or len(dst) != len(target_ids):
        raise ValueError("Neuron IDs must be unique within each cohort")
    indices = [src] if cross else [src, dst]
    profiles = _fly_profiles(fly_table, indices)
    with gzip.open(fly_edges, "rt", encoding="utf-8", newline="") as stream:
        graphs = _graphs(stream, indices)
    if cross:
        hb = defaultdict(lambda: np.zeros((len(dst), 4), np.float32))
        with tarfile.open(hb_edges, "r:gz") as archive:
            member = archive.getmember(_HB_MEMBER)
            if not member.isfile():
                raise ValueError("Expected a regular hemibrain ROI file")
            with io.TextIOWrapper(archive.extractfile(member), encoding="utf-8", newline="") as stream:
                graphs.extend(_graphs(stream, [dst], hb_profiles=hb))
        profiles.append(hb)
    left = _fold(profiles[0], cross=cross, mirror=not cross)
    right = _fold(profiles[1], cross=cross)
    names = sorted((left.keys() & right.keys()) - {"UNASGD"})
    if not names:
        raise ValueError("No shared named regions")
    a, b = (np.stack([profile[k] for k in names], axis=2) for profile in (left, right))
    return a, b, graphs[0], graphs[1], names
