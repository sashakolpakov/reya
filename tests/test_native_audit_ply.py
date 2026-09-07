from __future__ import annotations

from pathlib import Path
import struct

import pytest

from benchmarks.audit_native_rivin import convert_ply_to_off


def _off_rows(path: Path) -> list[str]:
    return path.read_text().splitlines()


def test_ascii_ply_conversion_keeps_only_xyz_and_triangulates(tmp_path: Path) -> None:
    source = tmp_path / "quad.ply"
    source.write_text(
        """ply
format ascii 1.0
comment auxiliary properties must not leak into OFF
element vertex 4
property float x
property float y
property float z
property uchar red
element face 1
property list uchar int vertex_indices
property uchar material
end_header
0 0 0 10
1 0 0 20
1 1 0 30
0 1 0 40
4 0 1 2 3 7
"""
    )
    destination = tmp_path / "quad.off"

    receipt = convert_ply_to_off(source, destination)

    assert receipt == {
        "source_format": "ascii 1.0",
        "source_vertices": 4,
        "source_polygons": 1,
        "triangles": 2,
        "polygon_size_histogram": {"4": 1},
    }
    assert _off_rows(destination) == [
        "OFF",
        "4 2 0",
        "0 0 0",
        "1 0 0",
        "1 1 0",
        "0 1 0",
        "3 0 1 2",
        "3 0 2 3",
    ]


def test_binary_little_endian_ply_conversion(tmp_path: Path) -> None:
    source = tmp_path / "triangle.ply"
    header = b"""ply
format binary_little_endian 1.0
element vertex 3
property float x
property float y
property float z
property uchar confidence
element face 1
property list uchar int vertex_indices
end_header
"""
    vertices = b"".join(
        struct.pack("<fffB", *point, confidence)
        for point, confidence in (
            ((0.0, 0.0, 0.0), 1),
            ((1.0, 0.0, 0.0), 2),
            ((0.0, 1.0, 0.0), 3),
        )
    )
    source.write_bytes(header + vertices + struct.pack("<Biii", 3, 0, 1, 2))
    destination = tmp_path / "triangle.off"

    receipt = convert_ply_to_off(source, destination)

    assert receipt["source_format"] == "binary_little_endian 1.0"
    assert receipt["source_vertices"] == 3
    assert receipt["source_polygons"] == 1
    assert receipt["triangles"] == 1
    assert _off_rows(destination)[-1] == "3 0 1 2"


def test_truncated_binary_ply_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "truncated.ply"
    source.write_bytes(
        b"""ply
format binary_little_endian 1.0
element vertex 1
property float x
property float y
property float z
element face 0
property list uchar int vertex_indices
end_header
"""
        + struct.pack("<ff", 0.0, 0.0)
    )

    with pytest.raises(ValueError, match="truncated binary PLY record"):
        convert_ply_to_off(source, tmp_path / "unused.off")
