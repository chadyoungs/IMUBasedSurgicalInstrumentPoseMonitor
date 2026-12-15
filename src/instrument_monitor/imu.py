"""IMU data sources.

Defines the :class:`ImuSample` value object, the :class:`ImuSource` interface,
a real LPMS-B2 hardware backend and a deterministic simulator, selected through
the :func:`create_imu_source` factory. The hardware SDK (``lpmslib``) is
imported lazily so the application (and the test suite) runs without it.
"""

from __future__ import annotations

import logging
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from types import TracebackType

import numpy as np
from numpy.typing import NDArray

from .config import AppConfig

logger = logging.getLogger(__name__)

Vector3 = NDArray[np.float64]


@dataclass(frozen=True)
class ImuSample:
    """One immutable IMU measurement frame.

    Attributes:
        acceleration: Raw acceleration including gravity, in g.
        angular_velocity: Gyroscope reading in sensor-configured units
            (see ``AppConfig.gyro_unit``; LPMS recordings are deg/s).
        magnetic_field: Magnetometer reading, in uT.
        quaternion: Orientation as ``(w, x, y, z)``.
        euler: Orientation as ``(pitch, roll, yaw)`` in rad.
        linear_acceleration: Gravity-free acceleration, in g.
        timestamp: Acquisition time (``time.monotonic()`` seconds).
    """

    acceleration: Vector3
    angular_velocity: Vector3
    magnetic_field: Vector3
    quaternion: NDArray[np.float64]
    euler: Vector3
    linear_acceleration: Vector3
    timestamp: float


class ImuSource(ABC):
    """Interface for streaming IMU devices; usable as a context manager."""

    @abstractmethod
    def connect(self) -> None:
        """Open the device and start streaming."""

    @abstractmethod
    def close(self) -> None:
        """Stop streaming and release the device."""

    @abstractmethod
    def read(self) -> ImuSample | None:
        """Return the next sample, or ``None`` if no data is available yet."""

    def __enter__(self) -> ImuSource:
        self.connect()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class LpmsB2Source(ImuSource):
    """LP-Research LPMS-B2 backend built on the vendor ``lpmslib`` SDK."""

    # Field offsets inside the raw lpmslib stream frame.
    _ACC, _GYRO, _MAG, _QUAT, _EULER, _LINACC = 6, 7, 8, 9, 10, 11

    def __init__(self, port: str, baudrate: int, stream_frequency: int) -> None:
        self._port = port
        self._baudrate = baudrate
        self._frequency = stream_frequency
        self._device = None

    def connect(self) -> None:
        try:
            from lpmslib import LpmsB2  # noqa: PLC0415 - lazy vendor import
        except ImportError as exc:
            raise RuntimeError(
                "lpmslib is required for hardware mode. Install pyserial and the "
                "LP-Research lpmslib SDK, or run with --simulate."
            ) from exc

        logger.info("Connecting to LPMS-B2 on %s @ %d baud", self._port, self._baudrate)
        self._device = LpmsB2.LpmsB2(self._port, self._baudrate)
        if not self._device.connect():
            raise ConnectionError(f"Cannot open sensor on {self._port}")

        deadline = time.monotonic() + 10.0
        while not self._device.is_connected():
            if time.monotonic() > deadline:
                raise TimeoutError(f"Sensor on {self._port} did not become ready within 10 s")
            time.sleep(0.1)

        self._device.set_stream_frequency(self._frequency)
        self._device.set_32bit_mode()
        self._device.clear_data_queue()
        logger.info("Sensor streaming at %d Hz", self._frequency)

    def close(self) -> None:
        if self._device is not None:
            self._device.disconnect()
            self._device = None
            logger.info("Sensor disconnected")

    def read(self) -> ImuSample | None:
        assert self._device is not None, "read() called before connect()"
        frame = self._device.get_stream_data()
        if not frame:
            return None
        return ImuSample(
            acceleration=np.asarray(frame[self._ACC], dtype=np.float64),
            angular_velocity=np.asarray(frame[self._GYRO], dtype=np.float64),
            magnetic_field=np.asarray(frame[self._MAG], dtype=np.float64),
            quaternion=np.asarray(frame[self._QUAT], dtype=np.float64),
            euler=np.asarray(frame[self._EULER], dtype=np.float64),
            linear_acceleration=np.asarray(frame[self._LINACC], dtype=np.float64),
            timestamp=time.monotonic(),
        )


class SimulatedImuSource(ImuSource):
    """Hardware-free simulator producing a plausible instrument motion pattern.

    Alternates 4 s of four-phase round-trip translation (out, stop, back,
    stop; ~0.08 g bursts with a mild 4 deg/s wrist rotation) with 4 s of rest,
    so bias calibration and zero-velocity updates can be observed. Samples
    are paced in real time; gyroscope output is in deg/s.
    """

    def __init__(self, frequency: int = 100) -> None:
        self._period = 1.0 / frequency
        self._next_tick: float | None = None
        self._t = 0.0

    def connect(self) -> None:
        self._next_tick = time.monotonic()
        self._t = 0.0
        self._tilt = 0.0
        self._yaw = 0.0
        logger.info("Simulated IMU streaming at %d Hz", round(1 / self._period))

    def close(self) -> None:
        self._next_tick = None
        logger.info("Simulated IMU stopped")

    def read(self) -> ImuSample | None:
        if self._next_tick is None:
            raise RuntimeError("read() called before connect()")

        # Pace the stream to the requested frequency.
        now = time.monotonic()
        if now < self._next_tick:
            time.sleep(self._next_tick - now)
        self._next_tick += self._period
        self._t += self._period
        t = self._t

        cycle = t % 8.0
        moving = cycle < 4.0
        # Four 1 s phases: accelerate out, brake, accelerate back, brake.
        phase_sign = (1.0, -1.0, -1.0, 1.0)[int(cycle)] if moving else 0.0
        linacc = np.array([0.08 * phase_sign, 0.0, 0.0])
        gyro = np.array([4.0, 0.0, 1.0]) if moving else np.zeros(3)

        # Slow gentle tilt for the attitude view; held while at rest so the
        # pose stays consistent with the zero gyroscope reading.
        if moving:
            self._tilt = 0.3 * math.sin(2.0 * math.pi * t / 16.0)
            self._yaw = 0.1 * math.sin(2.0 * math.pi * t / 24.0)
        tilt, yaw = self._tilt, self._yaw
        cr, sr = math.cos(tilt / 2), math.sin(tilt / 2)
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        quat = np.array([cr * cy, sr * cy, cr * sy, -sr * sy])
        gravity = np.array([0.0, 0.0, 1.0])

        return ImuSample(
            acceleration=gravity + linacc,
            angular_velocity=gyro,
            magnetic_field=np.array([25.0, 0.0, 40.0]),
            quaternion=quat,
            euler=np.array([tilt, 0.0, yaw]),
            linear_acceleration=linacc,
            timestamp=time.monotonic(),
        )


def create_imu_source(config: AppConfig) -> ImuSource:
    """Factory: pick the simulated or the hardware backend from configuration."""
    if config.simulate:
        return SimulatedImuSource(config.stream_frequency)
    return LpmsB2Source(config.port, config.baudrate, config.stream_frequency)