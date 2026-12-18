"""Tests for the drift-compensated tracking pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from instrument_monitor.config import AppConfig
from instrument_monitor.processing import (
    DriftCompensatedTracker,
    StaticDetector,
    create_tracker,
)

DT = 0.01
ZERO = np.zeros(3)
ACTIVE_GYRO = np.array([2.5, 0.0, 0.0])  # deg/s: moving, below the rotation gate


def _feed_rest(tracker, n, bias=ZERO, gyro=ZERO):
    for _ in range(n):
        state = tracker.update(bias, gyro)
    return state


class TestStaticDetector:
    def test_requires_full_window(self):
        det = StaticDetector(window=5)
        for _ in range(4):
            assert not det.update(ZERO, ZERO)
        assert det.update(ZERO, ZERO)

    def test_rotation_blocks_static(self):
        det = StaticDetector(window=5)
        for _ in range(10):
            result = det.update(ZERO, ACTIVE_GYRO)
        assert not result

    def test_accel_variance_blocks_static(self):
        det = StaticDetector(window=5)
        for i in range(10):
            result = det.update(np.array([0.05 * (i % 2), 0.0, 0.0]), ZERO)
        assert not result

    def test_strong_sample_breaks_static_immediately(self):
        det = StaticDetector(window=15)
        for _ in range(15):
            det.update(ZERO, ZERO)
        assert det.update(ZERO, ZERO)
        assert not det.update(np.array([0.1, 0.0, 0.0]), ZERO)  # no window lag
        assert not det.update(ZERO, ZERO)  # window must refill


class TestDriftCompensatedTracker:
    def test_calibration_estimates_bias(self):
        tracker = DriftCompensatedTracker(DT, calibration_samples=200)
        bias = np.array([0.001, -0.002, 0.002])
        assert not tracker.calibrated
        _feed_rest(tracker, 250, bias=bias)
        assert tracker.calibrated
        np.testing.assert_allclose(tracker.bias, bias, atol=1e-6)

    def test_no_integration_before_calibration(self):
        tracker = DriftCompensatedTracker(DT, calibration_samples=100)
        for _ in range(50):
            state = tracker.update(np.array([0.5, 0.0, 0.0]), ACTIVE_GYRO)
        np.testing.assert_allclose(state.position, ZERO)

    def test_constant_bias_is_absorbed_at_rest(self):
        # A constant 0.02 g bias present during the static phase is estimated
        # by the calibration/EMA and must never integrate into position.
        bias = np.array([0.0, 0.0, 0.02])
        stabilized = DriftCompensatedTracker(DT, calibration_samples=100)
        for _ in range(1000):
            state = stabilized.update(bias, ZERO)
        np.testing.assert_allclose(state.position, ZERO, atol=1e-9)

    def test_round_trip_motion_returns_near_start(self):
        tracker = DriftCompensatedTracker(DT, calibration_samples=100)
        _feed_rest(tracker, 150)
        accel = np.array([0.1, 0.0, 0.0])
        # Four-phase bang-bang profile: out, stop, back, stop.
        for phase in (accel, -accel, -accel, accel):
            for _ in range(50):
                tracker.update(phase, ACTIVE_GYRO)
        state = _feed_rest(tracker, 100)
        assert np.linalg.norm(state.position) < 0.05  # centimetric closure
        np.testing.assert_allclose(state.velocity, ZERO)

    def test_single_sample_spike_is_rejected(self):
        tracker = DriftCompensatedTracker(DT, calibration_samples=100)
        _feed_rest(tracker, 150)
        tracker.update(np.array([2.0, 0.0, 0.0]), ZERO)  # one 2 g glitch
        state = _feed_rest(tracker, 100)
        assert np.linalg.norm(state.position) < 0.01

    def test_rotation_leakage_is_not_integrated(self):
        # 30 s of fast rotation with 0.03 g gravity-leakage: must not drift.
        tracker = DriftCompensatedTracker(DT, calibration_samples=100)
        _feed_rest(tracker, 150)
        leakage = np.array([0.03, 0.0, 0.0])
        fast_gyro = np.array([120.0, 0.0, 0.0])
        for _ in range(3000):
            state = tracker.update(leakage, fast_gyro)
        assert np.linalg.norm(state.position) < 0.1
        assert np.linalg.norm(state.velocity) < 0.1

    def test_world_frame_closure_under_rotation(self):
        # A world-frame out-and-back maneuver while the instrument yaws 90 deg:
        # sensor-frame inputs must be R^T @ a_world; world integration closes.
        tracker = DriftCompensatedTracker(DT, calibration_samples=100)
        _feed_rest(tracker, 150)
        rot = np.eye(3)
        step = 0
        for sign in (1.0, -1.0, -1.0, 1.0):
            for _ in range(50):
                theta = (np.pi / 2) * step / 200
                c, s = np.cos(theta), np.sin(theta)
                rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                a_world = np.array([0.1 * sign, 0.0, 0.0])
                tracker.update(rot.T @ a_world, ACTIVE_GYRO, rot)
                step += 1
        state = _feed_rest(tracker, 100)
        assert np.linalg.norm(state.position) < 0.05

    def test_adaptive_deadband_blocks_rotation_leakage(self):
        # 0.025 g leakage at 8 deg/s: above the base 0.02 g deadband but below
        # the adaptive one (0.02 + 0.0015*8 = 0.032 g) -> must not integrate.
        tracker = DriftCompensatedTracker(DT, calibration_samples=100)
        _feed_rest(tracker, 150)
        for _ in range(500):
            state = tracker.update(np.array([0.025, 0.0, 0.0]), np.array([8.0, 0.0, 0.0]))
        assert np.linalg.norm(state.position) < 0.01

    def test_speed_clamp(self):
        tracker = DriftCompensatedTracker(DT, calibration_samples=100, max_speed=2.0)
        _feed_rest(tracker, 150)
        for _ in range(500):  # 5 s of 1 g would reach ~49 m/s unclamped
            state = tracker.update(np.array([1.0, 0.0, 0.0]), ACTIVE_GYRO)
        assert np.linalg.norm(state.velocity) <= 2.0 + 1e-9

    def test_gyro_unit_conversion(self):
        # The same physical rotation expressed in deg/s and rad/s must drive
        # the pipeline to identical trajectories.
        n = 300
        accel = np.array([0.05, 0.0, 0.0])
        gyro_deg = np.array([8.0, 0.0, 0.0])
        gyro_rad = gyro_deg * np.pi / 180.0

        tracker_deg = DriftCompensatedTracker(DT, calibration_samples=0)
        tracker_rad = DriftCompensatedTracker(
            DT, calibration_samples=0, gyro_unit="rad/s"
        )
        for _ in range(n):
            state_deg = tracker_deg.update(accel, gyro_deg)
            state_rad = tracker_rad.update(accel, gyro_rad)
        np.testing.assert_allclose(state_rad.position, state_deg.position, atol=1e-12)
        np.testing.assert_allclose(state_rad.velocity, state_deg.velocity, atol=1e-12)

    def test_invalid_gyro_unit(self):
        with pytest.raises(ValueError):
            DriftCompensatedTracker(DT, gyro_unit="furlongs/fortnight")


class TestFactory:
    def test_create_tracker_returns_pipeline(self):
        assert isinstance(create_tracker(AppConfig()), DriftCompensatedTracker)