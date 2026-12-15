"""Command-line entry point: ``python -m instrument_monitor``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import AppConfig
from .logging_setup import configure_logging

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> AppConfig:
    """Parse CLI arguments into an immutable :class:`AppConfig`."""
    parser = argparse.ArgumentParser(
        prog="instrument-monitor",
        description="Real-time surgical instrument pose monitor (LPMS IMU).",
    )
    parser.add_argument("--port", default="COM3", help="serial port of the LPMS-B2 sensor")
    parser.add_argument("--baudrate", type=int, default=192_000, help="serial baudrate")
    parser.add_argument("--frequency", type=int, default=100, help="stream frequency in Hz")
    parser.add_argument("--simulate", action="store_true", help="use the built-in IMU simulator")
    parser.add_argument("--record", type=Path, default=None, metavar="PATH",
                        help="append raw pose/IMU rows to this file")
    parser.add_argument("--model", type=Path, default=None, metavar="PATH",
                        help="STL model for the attitude view (default: bundled instrument)")
    parser.add_argument("--legacy-tracking", action="store_true",
                        help="use the original uncompensated dead-reckoning (for comparison)")
    parser.add_argument("--gyro-units", default="deg/s", choices=["deg/s", "rad/s"],
                        help="gyroscope units of the sensor stream (LPMS recordings: deg/s)")
    parser.add_argument("--max-speed", type=float, default=2.0, metavar="MPS",
                        help="physiological speed clamp in m/s (stabilized tracking)")
    parser.add_argument("--calibration-samples", type=int, default=200, metavar="N",
                        help="static samples for initial bias calibration (0 disables)")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="logging level")
    parser.add_argument("--log-file", type=Path, default=None, help="optional rotating log file")
    args = parser.parse_args(argv)

    if args.frequency <= 0:
        parser.error("--frequency must be positive")

    return AppConfig(
        port=args.port,
        baudrate=args.baudrate,
        stream_frequency=args.frequency,
        simulate=args.simulate,
        record_path=args.record,
        model_path=args.model,
        tracking_mode="legacy" if args.legacy_tracking else "stabilized",
        gyro_unit=args.gyro_units,
        max_speed=args.max_speed,
        calibration_samples=args.calibration_samples,
        log_level=args.log_level,
        log_file=args.log_file,
    )


def main(argv: list[str] | None = None) -> int:
    """Application entry point."""
    config = parse_args(argv)
    configure_logging(config.log_level, config.log_file)
    logger.info("Starting monitor (simulate=%s, port=%s)", config.simulate, config.port)

    # Import Qt lazily so --help and argument errors stay lightweight.
    from PyQt5.QtWidgets import QApplication

    from .gui import MainWindow

    app = QApplication(sys.argv[:1])
    window = MainWindow(config)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())