"""Buffered raw-data recording.

Replaces the legacy behaviour of re-opening the output file for every sample
(which produced a 190 MB text blob). The file is opened once, written through
a buffered handle and flushed periodically / on close.

Column layout (21 columns, identical to the legacy ``extract_Data.txt``):
    px py pz  r11 r12 r13 r21 r22 r23 r31 r32 r33  vx vy vz  ax ay az  gx gy gz
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import TracebackType

import numpy as np

from .imu import ImuSample
from .processing import MotionState

logger = logging.getLogger(__name__)

_HEADER = (
    "px py pz r11 r12 r13 r21 r22 r23 r31 r32 r33 vx vy vz ax ay az gx gy gz"
)
_FLUSH_EVERY = 100  # samples


class SampleRecorder:
    """Context-managed, buffered writer for pose / velocity / raw IMU rows."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._file = None
        self._count = 0

    def __enter__(self) -> SampleRecorder:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self._path.open("a", encoding="utf-8", buffering=1 << 16)
        if self._path.stat().st_size == 0:
            self._file.write(_HEADER + "\n")
        logger.info("Recording raw data to %s", self._path)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def record(
        self,
        sample: ImuSample,
        state: MotionState,
        rotation: np.ndarray,
    ) -> None:
        """Append one 21-column row for the current sample."""
        if self._file is None:
            raise RuntimeError("record() called outside of the context manager")
        row = np.concatenate(
            [
                state.position,
                rotation.ravel(),
                state.velocity,
                sample.linear_acceleration,
                sample.angular_velocity,
            ]
        )
        self._file.write(" ".join(f"{v:.9g}" for v in row) + "\n")
        self._count += 1
        if self._count % _FLUSH_EVERY == 0:
            self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
            logger.info("Recording closed (%d samples)", self._count)