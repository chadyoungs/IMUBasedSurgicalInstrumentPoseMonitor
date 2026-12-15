"""Shared fixtures; keeps Qt headless so the suite runs on CI without a display."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from instrument_monitor.imu import ImuSample


@pytest.fixture(scope="session")
def qapp():
    """One offscreen QApplication for the whole test session."""
    from PyQt5.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def make_sample():
    """Factory fixture building ImuSample instances with sensible defaults."""

    def _make(
        linacc=(0.0, 0.0, 0.0),
        quaternion=(1.0, 0.0, 0.0, 0.0),
        gyro=(0.0, 0.0, 0.0),
    ) -> ImuSample:
        return ImuSample(
            acceleration=np.asarray(linacc) + np.array([0.0, 0.0, 1.0]),
            angular_velocity=np.asarray(gyro, dtype=np.float64),
            magnetic_field=np.array([25.0, 0.0, 40.0]),
            quaternion=np.asarray(quaternion, dtype=np.float64),
            euler=np.zeros(3),
            linear_acceleration=np.asarray(linacc, dtype=np.float64),
            timestamp=0.0,
        )

    return _make