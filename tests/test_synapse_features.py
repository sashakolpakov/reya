import csv
import gzip
import io
import tarfile

import numpy as np
import pytest

from benchmarks.synapse_features import load_features


@pytest.fixture
def fly_files(tmp_path):
    table, edges = tmp_path / "table.csv.gz", tmp_path / "edges.csv.gz"
    names = ["AL_R", "IB_L", "FB", "MB_CA_R", "IB_R", "AL_L",
             "MB_PED_R", "MB_VL_R", "MB_ML_L", "UNASGD"]
    channels = ["input synapses", "input partners", "output synapses", "output partners"]
    with gzip.open(table, "wt", newline="") as stream:
        writer = csv.writer(stream)
        columns = [f"{channel} in {name}" for channel in channels for name in names]
        writer.writerow(["root_id", *channels, *columns])
        for i, root in enumerate(["L1", "R1", "L2", "R2"]):
            writer.writerow([root, 0, 0, 0, 0, *np.arange(1, 41) + 100 * i])
    with gzip.open(edges, "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pre_root_id", "post_root_id", "neuropil", "syn_count", "nt_type"])
        writer.writerows([
            ["L1", "L2", "AL_L", 3, "A"],
            ["L1", "L2", "UNASGD", 2, "A"],
            ["L2", "L1", "FB", 4, "A"],
            ["R2", "R1", "FB", 7, "A"],
            ["R1", "L2", "IB_R", 9, "A"],
        ])
    return table, edges


def test_hemispheres_mirror_source_and_sum_edges_before_threshold(fly_files, tmp_path):
    a, b, x, y, names = load_features(
        *fly_files, tmp_path / "unused", np.array(["L2", "L1", "L3"]),
        np.array(["R1", "R2"]), cross=False,
    )
    assert names == ["AL_L", "AL_R", "FB", "IB_L", "IB_R"]
    assert a.shape == (3, 4, 5) and b.shape == (2, 4, 5)
    assert a.dtype == b.dtype == x.dtype == y.dtype == np.float32
    np.testing.assert_array_equal(a[1, 0], [1, 6, 3, 5, 2])
    np.testing.assert_array_equal(b[0, 0], [106, 101, 103, 102, 105])
    np.testing.assert_array_equal(a[0, :, 1], [206, 216, 226, 236])
    assert not a[2].any()
    np.testing.assert_array_equal(x.toarray(), [[0, 0, 0], [5, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(y.toarray(), [[0, 0], [7, 0]])


def test_cross_specimen_profiles_include_outside_partners_and_merge_regions(fly_files, tmp_path):
    path = tmp_path / "hb.tar.gz"
    roi = (
        b"bodyId_pre,bodyId_post,roi,weight\n"
        b"1,2,CA(R),2\n1,2,NotPrimary,3\n2,1,IB,4\n"
        b"1,3,CA(R),10\n3,1,PED(R),5\n"
        b"3,1,aL(R),7\n3,1,a'L(R),8\n"
        b"1,3,bL(L),11\n1,3,b'L(L),12\n1,3,gL(L),13\n"
        b"3,4,AL(R),9\n"
    )
    with tarfile.open(path, "w:gz") as archive:
        member = tarfile.TarInfo("hemibrain-v1.2-all-traced-adjacencies/roi-connections.csv")
        member.size = len(roi)
        archive.addfile(member, io.BytesIO(roi))
    a, b, x, y, names = load_features(
        *fly_files, path, np.array(["R2", "R1"]), np.array(["2", "1", "missing"]), cross=True,
    )
    assert names == ["AL_R", "IB", "MB_CA_R", "MB_ML_L", "MB_PED_R", "MB_VL_R"]
    np.testing.assert_array_equal(a[1, 0], [101, 207, 104, 109, 107, 108])
    np.testing.assert_array_equal(b[1], [
        [0, 4, 0, 0, 5, 15],
        [0, 1, 0, 0, 1, 2],
        [0, 0, 12, 36, 0, 0],
        [0, 0, 2, 3, 0, 0],
    ])
    np.testing.assert_array_equal(b[0, :, 2], [2, 1, 0, 0])
    assert not b[2].any()
    np.testing.assert_array_equal(x.toarray(), [[0, 7], [0, 0]])
    np.testing.assert_array_equal(y.toarray(), [[0, 0, 0], [5, 0, 0], [0, 0, 0]])
    assert not (tmp_path / "hemibrain-v1.2-all-traced-adjacencies").exists()


def test_duplicate_neurons_are_rejected(fly_files, tmp_path):
    with pytest.raises(ValueError, match="unique"):
        load_features(*fly_files, tmp_path / "unused", np.array(["L1", "L1"]),
                      np.array(["R1"]), cross=False)
