"""Application configuration.

All tunables live in a single immutable dataclass so that the GUI, the
acquisition worker and the CLI share one source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    """Runtime configuration for the monitor application."""

    # Serial link to the LPMS-B2 sensor.
    port: str = "COM3"
    baudrate: int = 192_000
    stream_frequency: int = 100  # Hz

    # Use the built-in simulator instead of real hardware.
    simulate: bool = False

    # Emit a trajectory update every N samples (50 -> 0.5 s at 100 Hz).
    trajectory_period: int = 50

    # Dead-reckoning parameters (kept identical to the legacy implementation).
    motion_threshold: float = 0.013  # |linear acceleration| threshold in g
    static_hold: int = 2  # consecutive static samples before zero-velocity update

    # Drift-compensated tracking pipeline ("stabilized" or "legacy").
    tracking_mode: str = "stabilized"
    gyro_unit: str = "deg/s"  # LPMS recordings are deg/s; set "rad/s" if needed
    max_speed: float = 2.0  # physiological clamp for hand motion, m/s
    calibration_samples: int = 200  # static samples for initial bias calibration

    # Optional raw-data recording (None disables recording).
    record_path: Path | None = None

    # 3D instrument model shown in the attitude view.
    # None -> bundled default (resources/instrument.stl); missing -> box proxy.
    model_path: Path | None = None

    # Logging.
    log_level: str = "INFO"
    log_file: Path | None = None

    @property
    def dt(self) -> float:
        """Integration time step derived from the stream frequency."""
        return 1.0 / self.stream_frequency