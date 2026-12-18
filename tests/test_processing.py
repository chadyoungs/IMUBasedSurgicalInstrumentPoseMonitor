"""Unit tests for the quaternion helpers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from instrument_monitor.processing import (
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