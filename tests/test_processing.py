"""Unit tests for quaternion helpers and the ZUPT position tracker."""

from __future__ import annotations

import math

import numpy as np
import pytest

from instrument_monitor.processing import (
    GRAVITY,
    PositionTracker,
    quaternion_to_axis_angle,
    quaternion_to_rotation_matrix,
)


class TestQuaternion:
    def test_identity(self):
        np.testing.assert_allclose(
            quaternion_to_rotation_matrix(np.array([1.0, 0, 0, 0])), np.eye(3), atol=1e-12
        )

    def test_90deg_about_z(self):
        s = math.sqrt(0.5)
        q = np.array([s, 0.0, 0.0, s])
        expected = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(quaternion_to_rotation_matrix(q), expected, atol=1e-12)

    def test_rotation_matrix_is_orthonormal(self):
        rng = np.random.default_rng(42)
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        r = quaternion_to_rotation_matrix(q)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(r) == pytest.approx(1.0)

    def test_axis_angle_identity(self):
        angle, axis = quaternion_to_axis_angle(np.array([1.0, 0, 0, 0]))
        assert angle == pytest.approx(0.0)
        assert np.linalg.norm(axis) == pytest.approx(1.0)

    def test_axis_angle_90deg_about_z(self):
        s = math.sqrt(0.5)
        angle, axis = quaternion_to_axis_angle(np.array([s, 0.0, 0.0, s]))
        assert angle == pytest.approx(90.0)
        np.testing.assert_allclose(axis, [0.0, 0.0, 1.0], atol=1e-12)

    def test_axis_angle_clamps_roundoff(self):
        # w slightly above 1 must not raise a math domain error.
        angle, _ = quaternion_to_axis_angle(np.array([1.0000001, 0, 0, 0]))
        assert angle == pytest.approx(0.0)


class TestPositionTracker:
    def test_invalid_dt(self):
        with pytest.raises(ValueError):
            PositionTracker(dt=0.0)

    def test_static_stays_at_origin(self):
        tracker = PositionTracker(dt=0.01)
        for _ in range(50):
            state = tracker.update(np.zeros(3))
        np.testing.assert_allclose(state.position, np.zeros(3))
        np.testing.assert_allclose(state.velocity, np.zeros(3))
        assert not state.moving

    def test_constant_acceleration_matches_physics(self):
        dt, n = 0.01, 200
        accel_g = np.array([0.1, 0.0, 0.0])
        tracker = PositionTracker(dt=dt)
        for _ in range(n):
            state = tracker.update(accel_g)
        t = n * dt
        a = accel_g[0] * GRAVITY
        # Trapezoidal integration: exact velocity up to half a step.
        assert state.velocity[0] == pytest.approx(a * (t - dt / 2), rel=1e-9)
        assert state.position[0] == pytest.approx(0.5 * a * t * t, rel=0.02)
        assert state.moving

    def test_zupt_zeroes_velocity_and_freezes_position(self):
        tracker = PositionTracker(dt=0.01, static_hold=2)
        for _ in range(20):
            state = tracker.update(np.array([0.1, 0.0, 0.0]))
        assert np.linalg.norm(state.velocity) > 0

        # First static sample: coast at constant velocity.
        coast = tracker.update(np.zeros(3))
        np.testing.assert_allclose(coast.velocity, state.velocity)

        # Second static sample: ZUPT kicks in.
        held = tracker.update(np.zeros(3))
        np.testing.assert_allclose(held.velocity, np.zeros(3))
        frozen = tracker.update(np.zeros(3))
        np.testing.assert_allclose(frozen.position, held.position)

    def test_motion_resumes_after_static(self):
        tracker = PositionTracker(dt=0.01)
        for _ in range(10):
            tracker.update(np.zeros(3))
        state = tracker.update(np.array([0.0, 0.2, 0.0]))
        assert state.moving
        assert state.velocity[1] > 0

    def test_reset(self):
        tracker = PositionTracker(dt=0.01)
        for _ in range(10):
            tracker.update(np.array([0.1, 0.0, 0.0]))
        tracker.reset()
        state = tracker.update(np.zeros(3))
        np.testing.assert_allclose(state.position, np.zeros(3))
        np.testing.assert_allclose(state.velocity, np.zeros(3))