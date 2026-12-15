"""Tests for the buffered sample recorder."""

from __future__ import annotations

import numpy as np
import pytest

from instrument_monitor.processing import MotionState
from instrument_monitor.recording import SampleRecorder


def test_record_writes_header_and_rows(tmp_path, make_sample):
    path = tmp_path / "raw.txt"
    sample = make_sample(linacc=(0.1, 0.2, 0.3), gyro=(0.4, 0.5, 0.6))
    state = MotionState(position=np.array([1.0, 2.0, 3.0]), velocity=np.array([0.1, 0.0, 0.0]))
    rotation = np.eye(3)

    with SampleRecorder(path) as recorder:
        for _ in range(3):
            recorder.record(sample, state, rotation)

    lines = path.read_text().strip().splitlines()
    assert len(lines) == 4  # header + 3 rows
    assert lines[0].split()[0] == "px"
    row = [float(v) for v in lines[1].split()]
    assert len(row) == 21
    np.testing.assert_allclose(row[:3], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(row[3:12], np.eye(3).ravel())
    np.testing.assert_allclose(row[15:18], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(row[18:21], [0.4, 0.5, 0.6])


def test_append_does_not_duplicate_header(tmp_path, make_sample):
    path = tmp_path / "raw.txt"
    sample = make_sample()
    state = MotionState()
    for _ in range(2):
        with SampleRecorder(path) as recorder:
            recorder.record(sample, state, np.eye(3))
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 3  # one header + two rows


def test_record_outside_context_raises(tmp_path, make_sample):
    recorder = SampleRecorder(tmp_path / "raw.txt")
    with pytest.raises(RuntimeError):
        recorder.record(make_sample(), MotionState(), np.eye(3))