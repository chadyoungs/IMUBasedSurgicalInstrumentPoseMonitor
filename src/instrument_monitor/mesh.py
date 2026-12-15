"""Lightweight STL mesh loading (binary and ASCII), with no extra dependencies.

The mesh is normalised for display: centred on its bounding box, uniformly
scaled so its longest extent equals ``target_size``, and rotated so the long
axis lies along +X (matching the legacy instrument proxy orientation).
Only proper rotations (cyclic axis permutations, det = +1) are used, so the
handedness of the sensor frame is preserved.
"""

from __future__ import annotations

import logging
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

_BINARY_HEADER = 84
_BINARY_RECORD = 50
_BINARY_DTYPE = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])


@dataclass(frozen=True)
class Mesh:
    """Render-ready triangle soup in float32, C-contiguous for OpenGL."""

    vertices: NDArray[np.float32]  # (3 * n_triangles, 3)
    normals: NDArray[np.float32]  # per-vertex normals, same shape

    @property
    def triangle_count(self) -> int:
        return len(self.vertices) // 3


def load_stl(path: Path, target_size: float = 2.0) -> Mesh:
    """Load an STL file and normalise it for the attitude view.

    Raises:
        ValueError: If the file is neither a valid binary nor ASCII STL,
            or contains no triangles.
    """
    raw = Path(path).read_bytes()
    triangles, normals = _parse(raw)
    if len(triangles) == 0:
        raise ValueError(f"No triangles found in {path}")

    triangles, axis_order = _normalize(triangles, target_size)
    normals = _unit_normals(triangles, normals[:, axis_order])

    mesh = Mesh(
        vertices=np.ascontiguousarray(triangles.reshape(-1, 3), dtype=np.float32),
        normals=np.ascontiguousarray(np.repeat(normals, 3, axis=0), dtype=np.float32),
    )
    logger.info("Loaded STL %s (%d triangles)", path, mesh.triangle_count)
    return mesh


def _parse(raw: bytes) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Detect the STL flavour and return (triangles (n,3,3), facet normals (n,3))."""
    # Size check first: binary STLs may also start with the word "solid".
    if len(raw) >= _BINARY_HEADER:
        (count,) = struct.unpack("<I", raw[80:84])
        if len(raw) == _BINARY_HEADER + _BINARY_RECORD * count and count > 0:
            records = np.frombuffer(raw, dtype=_BINARY_DTYPE, count=count, offset=_BINARY_HEADER)
            return (
                records["vertices"].astype(np.float64),
                records["normal"].astype(np.float64),
            )

    if raw.lstrip().lower().startswith(b"solid"):
        return _parse_ascii(raw.decode("utf-8", errors="replace"))

    raise ValueError("Not a valid STL file (neither binary nor ASCII)")


def _parse_ascii(text: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    normals: list[list[float]] = []
    vertices: list[list[float]] = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "facet" and len(parts) >= 5:
            normals.append([float(v) for v in parts[2:5]])
        elif parts[0] == "vertex" and len(parts) >= 4:
            vertices.append([float(v) for v in parts[1:4]])
    if len(vertices) != 3 * len(normals):
        raise ValueError("Malformed ASCII STL: vertex/facet count mismatch")
    return (
        np.asarray(vertices, dtype=np.float64).reshape(-1, 3, 3),
        np.asarray(normals, dtype=np.float64).reshape(-1, 3),
    )


def _normalize(
    triangles: NDArray[np.float64], target_size: float
) -> tuple[NDArray[np.float64], list[int]]:
    """Centre, uniformly scale, and align the longest bbox axis with +X.

    Returns the transformed triangles and the axis permutation, which must
    also be applied to the facet normals.
    """
    points = triangles.reshape(-1, 3)
    lo, hi = points.min(axis=0), points.max(axis=0)
    center = (lo + hi) / 2.0
    scale = target_size / float((hi - lo).max())
    centered = (triangles - center) * scale

    long_axis = int(np.argmax(hi - lo))
    order = {0: [0, 1, 2], 1: [1, 2, 0], 2: [2, 0, 1]}[long_axis]
    return centered[..., order], order


def _unit_normals(
    triangles: NDArray[np.float64], facet_normals: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Normalise facet normals; recompute degenerate ones from the geometry."""
    normals = facet_normals.copy()
    lengths = np.linalg.norm(normals, axis=1)
    bad = lengths < 1e-12
    if bad.any():
        edge1 = triangles[bad, 1] - triangles[bad, 0]
        edge2 = triangles[bad, 2] - triangles[bad, 0]
        normals[bad] = np.cross(edge1, edge2)
        lengths = np.linalg.norm(normals, axis=1)
    lengths = np.maximum(lengths, 1e-12)
    return normals / lengths[:, None]