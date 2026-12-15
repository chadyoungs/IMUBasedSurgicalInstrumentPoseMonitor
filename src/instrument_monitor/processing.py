"""Pure kinematics: quaternion helpers and ZUPT dead-reckoning.

Everything here is free of Qt / hardware dependencies and fully unit-tested.
The integration scheme reproduces the legacy implementation exactly:
trapezoidal velocity integration while moving, and a zero-velocity update
(ZUPT) after ``static_hold`` consecutive near-static samples.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .config import AppConfig

logger = logging.getLogger(__name__)

GRAVITY = 9.81  # m/s^2

Vector3 = NDArray[np.float64]


def quaternion_to_rotation_matrix(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert a ``(w, x, y, z)`` quaternion to a 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def quaternion_to_axis_angle(q: NDArray[np.float64]) -> tuple[float, Vector3]:
    """Convert a ``(w, x, y, z)`` quaternion to ``(angle_degrees, unit_axis)``.

    The scalar part is clamped to [-1, 1] to guard against round-off, and a
    near-identity rotation falls back to the +X axis (angle ~ 0).
    """
    w = float(np.clip(q[0], -1.0, 1.0))
    angle = math.degrees(2.0 * math.acos(w))
    axis = np.asarray(q[1:4], dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    axis = axis / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0])
    return angle, axis


@dataclass
class MotionState:
    """Instantaneous translational state produced by :class:`PositionTracker`."""

    position: Vector3 = field(default_factory=lambda: np.zeros(3))
    velocity: Vector3 = field(default_factory=lambda: np.zeros(3))
    moving: bool = False


class PositionTracker:
    """Dead-reckoning position tracker with zero-velocity updates (ZUPT).

    Args:
        dt: Integration step in seconds (1 / stream frequency).
        motion_threshold: Linear-acceleration magnitude threshold in g.
        static_hold: Number of consecutive static samples before velocity is
            forced to zero and position is frozen.
        gravity: Gravitational acceleration used to convert g to m/s^2.
    """

    def __init__(
        self,
        dt: float,
        motion_threshold: float = 0.013,
        static_hold: int = 2,
        gravity: float = GRAVITY,
    ) -> None:
        if dt <= 0:
            raise ValueError("dt must be positive")
        self._dt = dt
        self._threshold = motion_threshold
        self._static_hold = static_hold
        self._gravity = gravity
        self.reset()

    def reset(self) -> None:
        """Reset position, velocity and internal history to the origin."""
        self._position = np.zeros(3)
        self._velocity = np.zeros(3)
        self._prev_accel = np.zeros(3)
        self._static_counter = 0

    def update(
        self,
        linear_acceleration_g: Vector3,
        angular_velocity: Vector3 | None = None,  # ignored; interface parity
        rotation: NDArray[np.float64] | None = None,  # ignored; legacy frame
    ) -> MotionState:
        """Integrate one gravity-free acceleration sample (in g)."""
        accel = np.asarray(linear_acceleration_g, dtype=np.float64) * self._gravity
        dt = self._dt
        moving = float(np.linalg.norm(linear_acceleration_g)) > self._threshold

        if moving:
            self._static_counter = 0
            delta_v = 0.5 * (accel + self._prev_accel) * dt
            self._position = self._position + self._velocity * dt + 0.5 * delta_v * dt
            self._velocity = self._velocity + delta_v
        else:
            self._static_counter += 1
            if self._static_counter >= self._static_hold:
                # Zero-velocity update: clamp drift while the tool is at rest.
                self._velocity = np.zeros(3)
            else:
                self._position = self._position + self._velocity * dt

        self._prev_accel = accel
        return MotionState(self._position.copy(), self._velocity.copy(), moving)


class StaticDetector:
    """Window-based rest detector using gyroscope magnitude + accel dispersion.

    Far more robust than the legacy instantaneous |a| threshold, which fired
    on ~70% of moving samples in the reference recording. A window is static
    only when rotation is quiet AND acceleration is tightly clustered.

    Args:
        window: Sliding window length in samples.
        gyro_threshold: Max gyro magnitude in deg/s over the window.
        accel_std_threshold: Max per-axis accel std in g over the window.
        onset_threshold: |accel| in g that immediately breaks static state
            (fast motion onset; entering static still needs a full window).
    """

    def __init__(
        self,
        window: int = 15,
        gyro_threshold: float = 2.0,
        accel_std_threshold: float = 0.006,
        onset_threshold: float = 0.04,
    ) -> None:
        self._window = window
        self._gyro_threshold = gyro_threshold
        self._std_threshold = accel_std_threshold
        self._onset_threshold = onset_threshold
        self._accel: deque[Vector3] = deque(maxlen=window)
        self._gyro: deque[float] = deque(maxlen=window)

    def update(self, linear_acceleration_g: Vector3, gyro_deg_s: Vector3) -> bool:
        accel = np.asarray(linear_acceleration_g, dtype=np.float64)
        gyro_norm = float(np.linalg.norm(gyro_deg_s))
        # Fast break-out: a strong sample must not wait for the window to drain,
        # otherwise the first ~window samples of every motion burst are lost.
        if gyro_norm > self._gyro_threshold or float(np.linalg.norm(accel)) > self._onset_threshold:
            self._accel.clear()
            self._gyro.clear()
            return False
        self._accel.append(accel)
        self._gyro.append(gyro_norm)
        if len(self._accel) < self._window:
            return False
        return (
            max(self._gyro) < self._gyro_threshold
            and float(np.std(self._accel, axis=0).max()) < self._std_threshold
        )


class DriftCompensatedTracker:
    """Dead-reckoning pipeline designed for centimetre-scale instrument motion.

    Stages (per sample):
      1. Rest detection (gyro + accel-variance window).
      2. Initial bias calibration from the first ``calibration_samples`` static
         samples; integration is held until calibration completes.
      3. Continuous bias refinement (slow EMA) while static.
      4. Bias subtraction, 3-sample median filter (kills single-sample
         glitches), EMA low-pass, and a motion deadband.
      5. Rotation-gated reliability: while |gyro| ramps from ``gyro_gate_low``
         to ``gyro_gate_high`` (deg/s), acceleration input is weighted down and
         velocity decays toward zero — gravity-cancellation leakage during
         fast rotation must not be integrated as translation.
      6. Trapezoidal integration with a physiological speed clamp.
      7. ZUPT at rest, plus retroactive linear de-drift of the finished motion
         segment: the true end velocity is zero, so the residual velocity is
         accumulated error; assuming it grew linearly, the position error is
         ``0.5 * v_end * T_segment`` and is subtracted.

    Limitation: drift still grows inside a single uninterrupted motion
    segment; absolute accuracy requires an external reference. Frequent brief
    pauses (typical for surgical manipulation) keep the error centimetric.
    """

    def __init__(
        self,
        dt: float,
        motion_threshold: float = 0.02,
        max_speed: float = 2.0,
        calibration_samples: int = 200,
        gyro_unit: str = "deg/s",
        detector: StaticDetector | None = None,
        gravity: float = GRAVITY,
        gyro_gate_low: float = 3.0,
        gyro_gate_high: float = 15.0,
        velocity_decay_tau: float = 0.7,
        deadband_gyro_gain: float = 0.0015,
    ) -> None:
        if dt <= 0:
            raise ValueError("dt must be positive")
        if gyro_unit not in ("deg/s", "rad/s"):
            raise ValueError("gyro_unit must be 'deg/s' or 'rad/s'")
        self._dt = dt
        self._threshold = motion_threshold
        self._max_speed = max_speed
        self._calibration_target = calibration_samples
        self._gyro_scale = 180.0 / math.pi if gyro_unit == "rad/s" else 1.0
        self._detector = detector if detector is not None else StaticDetector()
        self._gravity = gravity
        self._gate_low = gyro_gate_low
        self._gate_high = gyro_gate_high
        self._decay_tau = velocity_decay_tau
        self._deadband_gain = deadband_gyro_gain
        self.reset()

    def reset(self) -> None:
        self._position = np.zeros(3)
        self._velocity = np.zeros(3)
        self._prev_accel = np.zeros(3)
        self._bias = np.zeros(3)
        self._bias_samples = 0
        self._calibrated = self._calibration_target <= 0
        self._filtered = np.zeros(3)
        self._median_buffer: deque[Vector3] = deque(maxlen=3)
        self._was_moving = False
        self._segment_time = 0.0

    @property
    def bias(self) -> Vector3:
        """Current accelerometer bias estimate in g (read-only copy)."""
        return self._bias.copy()

    @property
    def calibrated(self) -> bool:
        return self._calibrated

    def update(
        self,
        linear_acceleration_g: Vector3,
        angular_velocity: Vector3,
        rotation: NDArray[np.float64] | None = None,
    ) -> MotionState:
        """Integrate one sample.

        Args:
            linear_acceleration_g: Gravity-free acceleration in sensor frame, g.
            angular_velocity: Gyroscope reading in ``gyro_unit`` units.
            rotation: Sensor-to-world rotation matrix. When given, acceleration
                is rotated into the world frame before integration (correct
                for a rotating instrument); bias is removed in sensor frame
                first because accelerometer bias is sensor-fixed.
        """
        linacc = np.asarray(linear_acceleration_g, dtype=np.float64)
        gyro_deg = np.asarray(angular_velocity, dtype=np.float64) * self._gyro_scale
        static = self._detector.update(linacc, gyro_deg)

        if static:
            return self._handle_static(linacc)
        if not self._calibrated:
            # Hold at the origin until the initial rest calibration is done.
            return MotionState(self._position.copy(), self._velocity.copy(), False)
        return self._handle_motion(linacc, float(np.linalg.norm(gyro_deg)), rotation)

    # ------------------------------------------------------------------ #

    def _handle_static(self, linacc: Vector3) -> MotionState:
        if not self._calibrated:
            self._bias += (linacc - self._bias) / (self._bias_samples + 1)
            self._bias_samples += 1
            if self._bias_samples >= self._calibration_target:
                self._calibrated = True
                logger.info("Bias calibration complete: %s g (%d samples)",
                            np.round(self._bias, 5), self._bias_samples)
        else:
            # Slow continuous refinement tracks thermal bias drift; gate on a
            # small deviation so slow motion onsets cannot poison the estimate.
            if float(np.linalg.norm(linacc - self._bias)) < 0.01:
                self._bias = 0.98 * self._bias + 0.02 * linacc
            if self._was_moving:
                # Retroactive de-drift of the segment that just ended.
                correction = 0.5 * self._velocity * self._segment_time
                self._position = self._position - correction
                logger.debug("Segment de-drift: removed %s m over %.2f s",
                             np.round(correction, 4), self._segment_time)

        self._velocity = np.zeros(3)
        self._prev_accel = np.zeros(3)
        self._filtered = np.zeros(3)
        self._median_buffer.clear()
        self._was_moving = False
        self._segment_time = 0.0
        return MotionState(self._position.copy(), self._velocity.copy(), False)

    def _handle_motion(
        self,
        linacc: Vector3,
        gyro_deg_norm: float,
        rotation: NDArray[np.float64] | None = None,
    ) -> MotionState:
        # Rotation-gated reliability: during fast rotation the sensor's
        # gravity cancellation leaks ~g*sin(attitude error) into "linear"
        # acceleration (measured: 0.02-0.04 g at 20-35 deg/s). That leakage,
        # not real translation, caused the hundred-metre drift episodes.
        # Weight the input down and decay velocity toward zero while rotating.
        span = max(self._gate_high - self._gate_low, 1e-9)
        reliability = float(np.clip((self._gate_high - gyro_deg_norm) / span, 0.0, 1.0))

        corrected = linacc - self._bias  # bias is sensor-fixed
        if rotation is not None:
            corrected = rotation @ corrected  # integrate in the world frame
        self._median_buffer.append(corrected)
        # A partial buffer would let a leading single-sample glitch through
        # (the "median" of one value is the glitch itself); hold until full.
        if len(self._median_buffer) < 3:
            accel = np.zeros(3)
        else:
            median = np.median(self._median_buffer, axis=0)
            self._filtered = 0.4 * median + 0.6 * self._filtered
            # Adaptive deadband: gravity leakage grows with rotation rate,
            # so the threshold rises with |gyro| (0.02 g + 0.0015 g/deg/s).
            deadband = self._threshold + self._deadband_gain * gyro_deg_norm
            accel = (
                self._filtered * self._gravity * reliability
                if np.linalg.norm(self._filtered) > deadband
                else np.zeros(3)
            )

        dt = self._dt
        delta_v = 0.5 * (accel + self._prev_accel) * dt
        self._position = self._position + self._velocity * dt + 0.5 * delta_v * dt
        self._velocity = self._velocity + delta_v
        # Decay only while rotation makes translation unobservable; applying
        # it during trustworthy motion would distort braking phases.
        if reliability < 0.5:
            self._velocity *= math.exp(-(1.0 - reliability) * dt / self._decay_tau)

        speed = float(np.linalg.norm(self._velocity))
        if speed > self._max_speed:
            self._velocity *= self._max_speed / speed

        self._prev_accel = accel
        self._was_moving = True
        self._segment_time += dt
        return MotionState(self._position.copy(), self._velocity.copy(), True)


def create_tracker(config: AppConfig) -> PositionTracker | DriftCompensatedTracker:
    """Factory: build the tracker selected by configuration."""
    if config.tracking_mode == "legacy":
        return PositionTracker(config.dt, config.motion_threshold, config.static_hold)
    return DriftCompensatedTracker(
        dt=config.dt,
        max_speed=config.max_speed,
        calibration_samples=config.calibration_samples,
        gyro_unit=config.gyro_unit,
    )