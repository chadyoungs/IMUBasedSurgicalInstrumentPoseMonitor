"""Tests for the dependency-free STL loader."""

from __future__ import annotations

import struct
from importlib import resources
from pathlib import Path

import numpy as np
import pytest

from instrument_monitor.mesh import load_stl


def _binary_stl(triangles, normals=None) -> bytes:
    """Build a minimal binary STL file from triangle vertex lists."""
    buf = b"\0" * 80 + struct.pack("<I", len(triangles))
    for i, tri in enumerate(triangles):
        normal = normals[i] if normals is not None else (0.0, 0.0, 1.0)
        buf += struct.pack("<3f", *normal)
        for vertex in tri:
            buf += struct.pack("<3f", *vertex)
        buf += struct.pack("<H", 0)
    return buf


# A rod elongated along Z (bbox 1 x 2 x 8), like the real instrument.
_ROD = [
    [(0, 0, 0), (1, 0, 0), (0, 2, 8)],
    [(1, 2, 8), (0, 2, 8), (1, 0, 0)],
]


def test_binary_load_and_normalization(tmp_path):
    path = tmp_path / "rod.stl"
    path.write_bytes(_binary_stl(_ROD))
    mesh = load_stl(path, target_size=2.0)

    assert mesh.triangle_count == 2
    assert mesh.vertices.shape == (6, 3)
    assert mesh.vertices.dtype == np.float32
    assert mesh.vertices.flags.c_contiguous

    lo, hi = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
    np.testing.assert_allclose((lo + hi) / 2, np.zeros(3), atol=1e-6)
    extents = hi - lo
    assert extents.max() == pytest.approx(2.0, abs=1e-5)
    # Long axis (originally Z) must now lie along X.
    assert int(np.argmax(extents)) == 0


def test_ascii_load(tmp_path):
    path = tmp_path / "tri.stl"
    path.write_text(
        "solid tri\n"
        " facet normal 0 0 1\n"
        "  outer loop\n"
        "   vertex 0 0 0\n"
        "   vertex 1 0 0\n"
        "   vertex 0 1 0\n"
        "  endloop\n"
        " endfacet\n"
        "endsolid tri\n"
    )
    mesh = load_stl(path)
    assert mesh.triangle_count == 1
    np.testing.assert_allclose(np.linalg.norm(mesh.normals, axis=1), 1.0, atol=1e-6)


def test_binary_starting_with_solid_is_detected(tmp_path):
    # The real instrument file starts with "solid" yet is binary.
    raw = _binary_stl(_ROD)
    raw = b"solid misleading".ljust(80, b"\0") + raw[80:]
    path = tmp_path / "misleading.stl"
    path.write_bytes(raw)
    assert load_stl(path).triangle_count == 2


def test_zero_normals_are_recomputed(tmp_path):
    path = tmp_path / "zero.stl"
    path.write_bytes(_binary_stl(_ROD, normals=[(0, 0, 0), (0, 0, 0)]))
    mesh = load_stl(path)
    np.testing.assert_allclose(np.linalg.norm(mesh.normals, axis=1), 1.0, atol=1e-5)


def test_normals_follow_axis_permutation(tmp_path):
    # Store the true geometric normal (0, -8, 2) in the file; after the Z->X
    # remap it must still match the normal of the permuted vertices.
    path = tmp_path / "rod.stl"
    path.write_bytes(_binary_stl(_ROD, normals=[(0, -8, 2), (0, -8, 2)]))
    mesh = load_stl(path)
    tri = mesh.vertices.reshape(-1, 3, 3)[0]
    geometric = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    geometric /= np.linalg.norm(geometric)
    np.testing.assert_allclose(mesh.normals[0], geometric, atol=1e-5)


def test_invalid_file_raises(tmp_path):
    path = tmp_path / "garbage.stl"
    path.write_bytes(b"this is not an STL file at all")
    with pytest.raises(ValueError):
        load_stl(path)


def test_bundled_models_load():
    res_dir = resources.files("instrument_monitor.resources")
    counts = {"scalpel": 5438, "surgical_instrument": 1182}
    found = set()
    for entry in res_dir.iterdir():
        if entry.is_file() and entry.name.lower().endswith(".stl"):
            stem = Path(entry.name).stem
            mesh = load_stl(Path(str(entry)))
            assert mesh.triangle_count == counts[stem]
            found.add(stem)
    assert found == set(counts)