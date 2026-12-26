import numpy as np
import pytest

from benchmarks import hemibrain_sites as sites


def test_checksum_precedes_optional_import(tmp_path):
    path = tmp_path / "invalid.feather"
    path.write_bytes(b"not a public release")
    with pytest.raises(ValueError, match="SHA-256"):
        sites.load(path, ["123"])


@pytest.fixture
def table(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    from pyarrow import feather

    kinds = ["PreSyn", "PostSyn", "PostSyn", "PreSyn", "Fake", "PostSyn"]
    rows = pa.table({
        "z": [125, 60, 250, 500, 125, 125],
        "y": [250, 40, 125, 0, 500, 125],
        "x": [1000, 20, 500, 1500, 250, 125],
        "kind": pa.array(kinds).dictionary_encode(),
        "body": pa.array([5000000001, 99, 2, 5000000001, 2, 5000000001], type=pa.uint64()),
        "conf": [0.0, 1.0, 0.5, 0.1, 1.0, 0.2],
    })
    path = tmp_path / "sites.feather"
    feather.write_feather(rows, path, chunksize=2)
    monkeypatch.setattr(sites, "SHA256", sites._sha256(path))
    return path


def test_sites_keep_direction_target_indices_and_xyz_in_micrometers(table):
    outgoing, incoming = sites.load(table, np.array(["2", "77", "5000000001"]))
    for index, xyz in (outgoing, incoming):
        assert np.issubdtype(index.dtype, np.integer)
        assert xyz.dtype == np.float32
    np.testing.assert_array_equal(outgoing[0], [2, 2])
    np.testing.assert_allclose(outgoing[1], [[8, 2, 1], [12, 0, 4]])
    np.testing.assert_array_equal(incoming[0], [0, 2])
    np.testing.assert_allclose(incoming[1], [[4, 1, 2], [1, 1, 1]])


def test_empty_direction_keeps_coordinate_shape_and_ignores_fake_sites(table):
    (i, xyz), (j, _) = sites.load(table, ["2"])
    assert i.shape == (0,) and xyz.shape == (0, 3)
    np.testing.assert_array_equal(j, [0])


def test_repeated_target_ids_are_ambiguous(table):
    with pytest.raises(ValueError, match="unique"):
        sites.load(table, ["2", "2"])
