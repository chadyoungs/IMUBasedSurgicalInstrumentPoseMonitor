"""Tests for IMU sources and the source factory (no hardware required)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from instrument_monitor.config import AppConfig
from instrument_monitor.imu import (
    LpmsB2Source,
    SimulatedImuSource,
    create_imu_source,
)


class TestSimulatedSource:
    def test_read_requires_connect(self):
        with pytest.raises(RuntimeError):
            SimulatedImuSource(frequency=1000).read()

    def test_sample_shapes_and_unit_quaternion(self):
        with SimulatedImuSource(frequency=1000) as source:
            for _ in range(5):
                sample = source.read()
                assert sample is not None
                assert sample.linear_acceleration.shape == (3,)
                assert sample.quaternion.shape == (4,)
                assert np.linalg.norm(sample.quaternion) == pytest.approx(1.0, abs=1e-9)

    def test_context_manager_closes(self):
        source = SimulatedImuSource(frequency=1000)
        with source:
            assert source.read() is not None
        with pytest.raises(RuntimeError):
            source.read()


class TestFactory:
    def test_simulate_flag_selects_simulator(self):
        assert isinstance(create_imu_source(AppConfig(simulate=True)), SimulatedImuSource)

    def test_default_selects_hardware(self):
        assert isinstance(create_imu_source(AppConfig()), LpmsB2Source)

    @pytest.mark.skipif(
        importlib.util.find_spec("lpmslib") is not None,
        reason="vendor SDK installed; missing-SDK path not applicable",
    )
    def test_missing_sdk_raises_helpful_error(self):
        source = create_imu_source(AppConfig(port="COM99"))
        with pytest.raises(RuntimeError, match="--simulate"):
            source.connect()