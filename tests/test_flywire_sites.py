import gzip
import hashlib

import numpy as np
import pytest

from benchmarks import flywire_sites as sites


@pytest.fixture
def coordinates(tmp_path, monkeypatch):
    path = tmp_path / "synapse_coordinates.csv.gz"
    with gzip.open(path, "wt") as stream:
        stream.write(
            "pre_root_id,post_root_id,x,y,z\n"
            "720575940596125868,10,1250,2500,3750\n"
            ",,4000,5500,6000\n"
            ",11,7000,8000,9000\n"
            "20,720575940596125868,9000,9000,9000\n"
            ",,8000,8000,8000\n"
            "720575940596125869,,10000,11000,12000\n"
            ",12,13000,14000,15000\n"
        )
    monkeypatch.setattr(sites, "SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    return path


def test_outgoing_coordinates_follow_source_order_and_carry_forward_ids(coordinates):
    (i, xyz), _ = sites.load(coordinates, ["720575940596125869", "30", "720575940596125868"])
    assert np.issubdtype(i.dtype, np.integer)
    assert xyz.dtype == np.float32
    np.testing.assert_array_equal(i, [0, 0, 2, 2, 2])
    np.testing.assert_array_equal(xyz, [
        [10, 11, 12], [13, 14, 15], [1.25, 2.5, 3.75], [4, 5.5, 6], [7, 8, 9],
    ])


def test_blank_post_id_survives_change_of_sender(coordinates):
    outgoing, (i, xyz) = sites.load(coordinates, [720575940596125869, 10, 720575940596125868])
    assert np.issubdtype(i.dtype, np.integer)
    assert xyz.dtype == np.float32
    np.testing.assert_array_equal(i, [1, 1, 2, 2, 2])
    np.testing.assert_array_equal(xyz, [
        [1.25, 2.5, 3.75], [4, 5.5, 6], [9, 9, 9], [8, 8, 8], [10, 11, 12],
    ])
    # Internal contact with a new sender and the previous receiver.
    np.testing.assert_array_equal(outgoing[1][0], xyz[-1])


def test_no_contacts_preserves_shapes(coordinates):
    for i, xyz in sites.load(coordinates, [30]):
        assert i.shape == (0,) and xyz.shape == (0, 3)


def test_duplicate_source_ids_are_rejected(coordinates):
    with pytest.raises(ValueError, match="unique"):
        sites.load(coordinates, [20, "20"])


def test_checksum_is_checked_before_decompression(coordinates):
    coordinates.write_bytes(b"wrong file")
    with pytest.raises(ValueError, match="SHA-256"):
        sites.load(coordinates, [20])
