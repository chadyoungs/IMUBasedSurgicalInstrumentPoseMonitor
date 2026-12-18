"""Qt acquisition worker.

Runs in a single dedicated QThread (the original single-file implementation
moved one worker into two threads and re-triggered ``work`` on
``thread.finished`` — both were bugs). The worker owns the IMU source
lifecycle, integrates position, optionally records raw data, and publishes
throttled Qt signals to the GUI thread.
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import ExitStack
from pathlib import Path

from PyQt5.QtCore import QObject, pyqtSignal, pyqtSlot

from .imu import ImuSource
from .processing import (
    DriftCompensatedTracker,
    quaternion_to_axis_angle,
    quaternion_to_rotation_matrix,
)
from .recording import SampleRecorder

logger = logging.getLogger(__name__)

_IDLE_SLEEP = 0.001  # s; avoids busy-waiting when no sample is available


class AcquisitionWorker(QObject):
    """Streams IMU samples and emits pose updates via thread-safe signals.

    Signals:
        attitude_updated(angle_deg, axis_x, axis_y, axis_z): every sample,
            axis already remapped from sensor frame to the OpenGL view frame.
        position_updated(x, y, z): every ``trajectory_period`` samples.
        error_occurred(message): fatal acquisition error (worker then stops).
        finished: always emitted when the run loop exits.
    """

    attitude_updated = pyqtSignal(float, float, float, float)
    position_updated = pyqtSignal(float, float, float)
    error_occurred = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(
        self,
        source: ImuSource,
        tracker: DriftCompensatedTracker,
        trajectory_period: int = 50,
        record_path: Path | None = None,
    ) -> None:
        super().__init__()
        self._source = source
        self._tracker = tracker
        self._period = max(1, trajectory_period)
        self._record_path = record_path
        self._stop = threading.Event()

    def request_stop(self) -> None:
        """Thread-safe stop request; safe to call from the GUI thread."""
        self._stop.set()

    @pyqtSlot()
    def run(self) -> None:
        """Main acquisition loop; connect to ``QThread.started``."""
        count = 0
        logger.info("Acquisition started")
        try:
            with ExitStack() as stack:
                stack.enter_context(self._source)
                recorder = (
                    stack.enter_context(SampleRecorder(self._record_path))
                    if self._record_path is not None
                    else None
                )
                while not self._stop.is_set():
                    sample = self._source.read()
                    if sample is None:
                        time.sleep(_IDLE_SLEEP)
                        continue

                    rotation = quaternion_to_rotation_matrix(sample.quaternion)
                    state = self._tracker.update(
                        sample.linear_acceleration, sample.angular_velocity, rotation
                    )
                    angle, axis = quaternion_to_axis_angle(sample.quaternion)

                    if recorder is not None:
                        recorder.record(sample, state, rotation)

                    # Sensor -> OpenGL frame remap.
                    self.attitude_updated.emit(angle, axis[0], -axis[2], -axis[1])

                    count += 1
                    if count % self._period == 0:
                        self.position_updated.emit(*state.position)
        except Exception as exc:  # noqa: BLE001 - report any backend failure to the GUI
            logger.exception("Acquisition failed")
            self.error_occurred.emit(str(exc))
        finally:
            logger.info("Acquisition stopped after %d samples", count)
            self.finished.emit()