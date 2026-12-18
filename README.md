# Surgical Instrument Monitor

Real-time pose (attitude + position) monitoring of a surgical instrument from an
LP-Research **LPMS-B2 IMU**, rendered with PyQt5: a matplotlib 3D trajectory view
and an OpenGL attitude view. 

![Running in simulated mode](docs/screenshot_scalpel.png)

*Left: 3D trajectory (red) with current position (blue). Right: the instrument
STL mesh rendered with real-time attitude. Status bar shows the streaming state.*

Any STL can be loaded with `--model`, e.g. the bundled scalpel sample:

![Scalpel STL loaded via --model](src/instrument_monitor/resources/scalpel/Renderings/Scalpel-1wyic8i.jpg)

## Features

- **Layered architecture** — hardware access, kinematics, recording, Qt worker
  and GUI are separate, independently testable modules.
- **Factory-based IMU backends** — real LPMS-B2 hardware or a built-in simulator
  (`--simulate`), so the app and the whole test suite run without a sensor.
- **Drift-compensated tracking** — world-frame integration of gravity-free
  acceleration with windowed rest detection, initial/continuous bias
  calibration, glitch filtering, an adaptive gravity-leakage deadband,
  gyro-gated velocity handling, ZUPT and retroactive segment de-drift. The
  full methodology, measured evidence and rejected alternatives are
  documented in
  [`docs/signal_processing_methods.md`](docs/signal_processing_methods.md).
- **Structured logging** — console + optional rotating log file (`--log-file`).
- **Buffered recording** — the GUI's *Record to file* checkbox (or the
  `--record` CLI flag) writes the same 21-column layout for both real hardware
  and the simulator; the file opens once and is buffered, with a timestamped
  default path under `data/`.
- **STL instrument models** — the attitude view renders real instrument
  meshes. Every `.stl` placed in `src/instrument_monitor/resources/` is
  auto-discovered and offered in the GUI's **Model** selector (rename-proof;
  currently `surgical_instrument.STL` and `scalpel.stl`). Any binary/ASCII
  STL can also be loaded with `--model`; a dependency-free parser normalises,
  centres and lights the mesh. A coloured box proxy is used only as fallback.
- **Correct threading** — one worker in one `QThread`, thread-safe stop via
  `threading.Event`, clean shutdown on window close.
- **Modern GUI** — `QOpenGLWidget` (the deprecated `QGLWidget` is gone),
  in-place trajectory line updates instead of full axes re-plots.

## Project layout

```
src/instrument_monitor/
├── __main__.py       # CLI entry point (argparse -> AppConfig)
├── config.py         # frozen AppConfig dataclass
├── imu.py            # ImuSample, ImuSource ABC, LPMS-B2 + simulator, factory
├── mesh.py           # dependency-free STL parser + display normalisation
├── processing.py     # quaternion math + drift-compensated tracker (pure, unit-tested)
├── recording.py      # buffered SampleRecorder (context manager)
├── worker.py         # AcquisitionWorker (QObject, runs in one QThread)
├── gui.py            # TrajectoryCanvas, AttitudeWidget, MainWindow
└── logging_setup.py  # console + rotating file logging
scripts/              # analyze_recording.py: replay a recording and report drift
tests/                # pytest suite (headless, no hardware needed)
```

## Setup (venv)

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"          # or: pip install -r requirements-dev.txt
```

`requirements.txt` (runtime) and `requirements-dev.txt` (runtime + test tools)
are pinned alternatives to the `pyproject.toml` extras.

## Run

Entry point: `python -m instrument_monitor` (module `instrument_monitor.__main__:main`;
after installation the console script `instrument-monitor` is equivalent).

```bash
# Demo without hardware (recommended first run)
python -m instrument_monitor --simulate

# Real sensor
pip install -e ".[hardware]"     # installs pyserial
# Additionally install the vendor `lpmslib` SDK from LP-Research
# (https://lp-research.com), it is not distributed on PyPI.
python -m instrument_monitor --port /dev/tty.usbserial-XXXX --record data/run1.txt

# Load a different instrument model (binary or ASCII STL); the GUI Model
# selector also switches at runtime between all bundled STLs
python -m instrument_monitor --simulate --model src/instrument_monitor/resources/surgical_instrument.STL

# Replay a recorded session through the drift-compensated tracker
python scripts/analyze_recording.py data/extract_Data.txt

# Debug logging to a rotating file
python -m instrument_monitor --simulate --log-level DEBUG --log-file logs/monitor.log
```

The port, simulator toggle, Record to file option (file picker included) and
Connect/Disconnect controls are also available in the GUI itself. Recording
starts on Connect and stops on Disconnect; it works identically for real
hardware and the simulator.


## Tests

```bash
pytest                # or: pytest --cov=instrument_monitor
```

The suite covers quaternion math, the drift-compensated pipeline (bias
calibration, glitch rejection, rotation gating, adaptive deadband,
world-frame closure under rotation, round-trip closure, ZUPT rest handling,
speed clamp), the simulator, the source factory,
STL parsing (binary/ASCII detection, normalisation, normal permutation), the
recorder file format, the worker loop (throttling, error propagation, stop
semantics), the GUI recording controls (default state, CLI pre-fill, empty-path
guard, worker wiring) and CLI parsing. Qt runs headless (`QT_QPA_PLATFORM=offscreen`).


## Raw data format

The `--record` flag (or the GUI Record to file option) appends
whitespace-separated rows with a header line:

```
px py pz  r11 r12 r13 r21 r22 r23 r31 r32 r33  vx vy vz  ax ay az  gx gy gz
```

position [m], rotation matrix (row-major), velocity [m/s], gravity-free
acceleration [g], angular velocity [deg/s].