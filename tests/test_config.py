"""Tests for configuration defaults and CLI parsing."""

from __future__ import annotations

from pathlib import Path

import pytest

from instrument_monitor.__main__ import parse_args
from instrument_monitor.config import AppConfig


def test_defaults():
    config = AppConfig()
    assert config.port == "COM3"
    assert config.baudrate == 192_000
    assert config.dt == pytest.approx(0.01)
    assert config.record_path is None
    assert not config.simulate


def test_cli_mapping():
    config = parse_args(
        ["--simulate", "--port", "/dev/tty.usbserial-1", "--frequency", "200",
         "--record", "out.txt", "--log-level", "DEBUG"]
    )
    assert config.simulate
    assert config.port == "/dev/tty.usbserial-1"
    assert config.dt == pytest.approx(0.005)
    assert config.record_path == Path("out.txt")
    assert config.log_level == "DEBUG"


def test_cli_model_path():
    config = parse_args(["--model", "scalpel/Scalpel.stl"])
    assert config.model_path == Path("scalpel/Scalpel.stl")
    assert parse_args([]).model_path is None


def test_cli_tracking_flags():
    config = parse_args(["--legacy-tracking", "--gyro-units", "rad/s", "--max-speed", "1.5"])
    assert config.tracking_mode == "legacy"
    assert config.gyro_unit == "rad/s"
    assert config.max_speed == 1.5
    default = parse_args([])
    assert default.tracking_mode == "stabilized"
    assert default.gyro_unit == "deg/s"


def test_cli_rejects_nonpositive_frequency():
    with pytest.raises(SystemExit):
        parse_args(["--frequency", "0"])


def test_config_is_immutable():
    config = AppConfig()
    with pytest.raises(AttributeError):
        config.port = "COM9"  # type: ignore[misc]