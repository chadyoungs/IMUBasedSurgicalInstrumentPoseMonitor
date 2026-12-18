"""Tests for the acquisition worker run loop (headless, no QThread needed).

Signals are connected directly, so ``run()`` can be exercised synchronously
without a Qt event loop.
"""

from __future__ import annotations

import numpy as np

from instrument_monitor.imu import ImuSource
from instrument_monitor.processing import DriftCompensatedTracker
from instrument_monitor.worker import AcquisitionWorker


class FakeSource(ImuSource):
    """Replays a fixed list of samples, then requests the worker to stop."""

    def __init__(self, samples):
        self._samples = list(samples)
        self.stop_callback = None
        self.closed = False

    def connect(self):
        pass

    def close(self):
        self.closed = True

    def read(self):
        if self._samples:
            return self._samples.pop(0)
        if self.stop_callback is not None:
            self.stop_callback()
        return None


class BrokenSource(ImuSource):
    def connect(self):
        raise ConnectionError("device unplugged")

    def close(self):
        pass

    def read(self):
        return None


def _collect(worker):
    events = {"attitude": [], "position": [], "error": [], "finished": 0}
    worker.attitude_updated.connect(lambda *a: events["attitude"].append(a))
    worker.position_updated.connect(lambda *p: events["position"].append(p))
    worker.error_occurred.connect(lambda m: events["error"].append(m))
    worker.finished.connect(lambda: events.__setitem__("finished", events["finished"] + 1))
    return events


def test_worker_emits_throttled_updates(make_sample):
    n = 120
    samples = [make_sample(linacc=(0.1, 0.0, 0.0)) for _ in range(n)]
    source = FakeSource(samples)
    worker = AcquisitionWorker(
        source, DriftCompensatedTracker(dt=0.01, calibration_samples=0),
        trajectory_period=50,
    )
    source.stop_callback = worker.request_stop
    events = _collect(worker)

    worker.run()

    assert len(events["attitude"]) == n
    assert len(events["position"]) == n // 50
    assert events["finished"] == 1
    assert events["error"] == []
    assert source.closed
    # Position must advance along +x under constant acceleration.
    assert events["position"][-1][0] > events["position"][0][0] > 0


def test_worker_records_raw_data(tmp_path, make_sample):
    path = tmp_path / "raw.txt"
    samples = [make_sample() for _ in range(10)]
    source = FakeSource(samples)
    worker = AcquisitionWorker(
        source, DriftCompensatedTracker(dt=0.01, calibration_samples=0), record_path=path
    )
    source.stop_callback = worker.request_stop

    worker.run()

    lines = path.read_text().strip().splitlines()
    assert len(lines) == 11  # header + 10 rows


def test_worker_reports_connection_error():
    worker = AcquisitionWorker(
        BrokenSource(), DriftCompensatedTracker(dt=0.01, calibration_samples=0)
    )
    events = _collect(worker)

    worker.run()

    assert events["error"] == ["device unplugged"]
    assert events["finished"] == 1
    assert events["attitude"] == []


def test_stop_request_is_immediate(make_sample):
    source = FakeSource([make_sample()])
    worker = AcquisitionWorker(
        source, DriftCompensatedTracker(dt=0.01, calibration_samples=0)
    )
    worker.request_stop()  # pre-set: loop must not consume any sample
    events = _collect(worker)

    worker.run()

    assert events["attitude"] == []
    assert events["finished"] == 1
    assert source.closed