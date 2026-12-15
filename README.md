# Surgical Instrument Monitor

Real-time pose (attitude + position) monitoring of a surgical instrument from an
LP-Research **LPMS-B2 IMU**, rendered with PyQt5: a matplotlib 3D trajectory view
and an OpenGL attitude view. This is a modernised rewrite of the legacy
single-file script `sugical_instrument_GUI.py`, with the original algorithms
preserved.

![Running in simulated mode](docs/screenshot.png)

*Left: 3D trajectory (red) with current position (blue). Right: the instrument
STL mesh rendered with real-time attitude. Status bar shows the streaming state.*

Any STL can be loaded with `--model`, e.g. the bundled scalpel sample:

![Scalpel STL loaded via --model](docs/screenshot_scalpel.png)

## Features

- **Layered architecture** — hardware access, kinematics, recording, Qt worker
  and GUI are separate, independently testable modules.
- **Factory-based IMU backends** — real LPMS-B2 hardware or a built-in simulator
  (`--simulate`), so the app and the whole test suite run without a sensor.
- **ZUPT dead reckoning** — trapezoidal integration of gravity-free acceleration
  with zero-velocity updates while the instrument is at rest (same parameters
  as the legacy code: 0.013 g threshold, 2-sample static hold).
- **Structured logging** — console + optional rotating log file (`--log-file`).
- **Buffered recording** — optional 21-column raw data file (`--record`), layout
  compatible with the legacy `extract_Data.txt`.
- **Drift-compensated tracking** — world-frame integration, bias calibration,
  gyro-gated reliability, glitch filtering, robust rest detection and ZUPT
  with retroactive segment de-drift (full methodology below). The
  uncompensated legacy tracker remains available via `--legacy-tracking`.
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
├── processing.py     # quaternion math + PositionTracker (pure, unit-tested)
├── recording.py      # buffered SampleRecorder (context manager)
├── worker.py         # AcquisitionWorker (QObject, runs in one QThread)
├── gui.py            # TrajectoryCanvas, AttitudeWidget, MainWindow
└── logging_setup.py  # console + rotating file logging
scripts/              # analyze_recording.py: legacy-vs-stabilized replay
tests/                # pytest suite (headless, no hardware needed)
```

## Setup (venv)

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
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
python -m instrument_monitor --simulate --model src/instrument_monitor/resources/scalpel/Scalpel.stl

# Compare against the original uncompensated dead-reckoning
python -m instrument_monitor --simulate --legacy-tracking

# Replay a legacy recording through both trackers
python scripts/analyze_recording.py data/extract_Data.txt

# Debug logging to a rotating file
python -m instrument_monitor --simulate --log-level DEBUG --log-file logs/monitor.log
```

The port, simulator toggle and Connect/Disconnect controls are also available
in the GUI itself.

## Signal processing methodology

This section documents every processing stage, **why it was chosen**, which
alternatives were rejected (with measured evidence), and the fundamental
limits of the approach. All numbers come from the 80-minute reference
recording `data/extract_Data.txt` (483,986 samples @ 100 Hz) unless noted.

### 1. The problem: double integration amplifies every error

Position is obtained by double-integrating gravity-free acceleration,
\(p(t) = \iint a\,dt^2\), so each error source grows quadratically or leaks
continuously:

| Error source | Measured value | Consequence if untreated |
|---|---|---|
| Accel bias at rest | 0.9 mg (mostly z), noise std ~1 mg | 0.5 m in 10 s, 16 m in 60 s |
| Gravity leakage during rotation (attitude error ~1.5 deg leaks g·sin ε) | 0.02–0.04 g at 20–35 deg/s | 50–100 s rotation episodes → 60–180 m each |
| Single-sample accel glitches | 228 events, up to 3.3 g | ~0.15 m/s velocity kick each |
| Gyro stream units | deg/s (peak 1977 ≈ ±2000 deg/s full scale), **not** rad/s | any rad/s assumption mis-scales thresholds 57× |

The legacy pipeline (instantaneous |a| < 0.013 g ZUPT threshold, sensor-frame
integration) fired ZUPT on ~70% of *moving* samples yet could not stop
runaway: recorded "speed" reached 35.5 m/s and position −309 m. At true rest
it worked (21.5 mm drift over a 312 s quiet stretch) — proving the divergence
is a *motion-phase* problem, not a rest-detection problem.

### 2. Pipeline stages, rationale, and rejected alternatives

**Stage 0 — World-frame integration.**
`a_world = R(q) · (a_sensor − bias)`, integrated in the world frame.
*Why:* integrating sensor-frame acceleration while the instrument rotates
curves straight-line motion (a fundamental bug inherited from the legacy
code); the world frame is the only inertial frame available. Bias is
subtracted **before** rotation because accelerometer bias is sensor-fixed.
*Evidence:* a synthetic out-and-back maneuver performed while yawing 90°
closes to <5 cm only with world-frame integration
(`test_world_frame_closure_under_rotation`).

**Stage 1 — Rest detection (`StaticDetector`).**
15-sample sliding window (150 ms): static iff max |gyro| < 2 deg/s **and**
max per-axis accel std < 0.006 g. A strong sample (|gyro| > 2 deg/s or
|a| > 0.04 g) breaks static immediately and clears the window.
*Why:* the legacy instantaneous |a| threshold misfired on 70% of moving
samples; accel variance alone cannot reject gravity leakage (leakage is
smooth); the gyro adds an independent modality. Fast break-out matters:
with window-only onset the first 150 ms of every burst was lost, producing a
measured −0.2 m round-trip closure error. Entering static still requires a
full quiet window (robust against single quiet samples mid-motion).
*Rejected:* instantaneous threshold (legacy, misfires); accel-only SHOE-style
detector (leakage passes as "motion"); longer windows (onset latency).

**Stage 2 — Bias calibration.**
Mean of the first 200 detected-static samples (~2 s hold-still after
connect); integration is held at the origin until done. Afterwards a slow
EMA (β = 0.02) refines the bias, **gated** on |a − bias| < 0.01 g.
*Why:* 1 mg of bias is 16 m/min of drift, and MEMS bias drifts thermally, so
a one-shot factory value is insufficient. The gate was added after observing
slow motion onsets poisoning an ungated EMA.
*Rejected:* fixed factory bias (thermal drift); ungated continuous EMA
(poisoning observed).

**Stage 3 — Glitch rejection: 3-sample median filter.**
*Why:* 228 isolated single-sample spikes (up to 3.3 g) were measured; a
median removes isolated outliers without smearing real edges (a moving mean
would spread each spike over the window). Length 3 costs only 20 ms of
latency. The buffer must be **full** before its output is trusted: the
"median" of a single sample is the glitch itself (observed failure, fixed).
*Rejected:* moving average (smears spikes); longer medians (latency).

**Stage 4 — Low-pass EMA (α = 0.4) + adaptive deadband.**
Deadband = 0.02 g + 0.0015 g per deg/s of |gyro|.
*Why:* residual noise is ~1 mg; the EMA (~1.5-sample lag) smooths it. The
deadband must rise with rotation rate because leakage does (measured
0.02–0.04 g at 8–35 deg/s): a fixed 0.02 g deadband passed leakage at
8 deg/s; the adaptive one blocks it (`test_adaptive_deadband_blocks_rotation_leakage`).
The 0.02 g base sits at the physical floor of interest: a 5 cm move in 1 s
has ~0.02 g bang-bang peaks — slower motion is below the sensor's leakage
floor and is not recoverable by any threshold.
*Rejected:* fixed deadband (leakage passes); **high-pass DC removal**
(subtracting a 1 s slow mean) was implemented and tested — it *worsened*
replay drift from 6 m to 19 m because it removes the DC of real motion and
leaves asymmetric transients; removed from the code, kept here as evidence.

**Stage 5 — Rotation-gated reliability + conditional velocity decay.**
w = clip((15 − |gyro|) / 12, 0, 1) for |gyro| in deg/s; acceleration is
scaled by w, and velocity decays as exp(−(1−w)·dt/0.7) **only when w < 0.5**.
*Why:* during fast rotation the fusion's gravity cancellation is unreliable
and translation is effectively unobservable, so input is weighted down and
velocity is pulled toward zero (surgical motion is intermittent). A soft
ramp avoids chattering at a hard threshold. Decay is conditional because
always-on decay distorted braking phases: it made brakes finish early, gave
the return leg a head start, and broke round-trip closure by −0.2 m
(observed, then fixed).
*Rejected:* hard on/off gate (chattering); always-on velocity decay (braking
distortion, measured).

**Stage 6 — Physiological speed clamp (2 m/s).**
*Why:* hand-held instrument motion never approaches the recorded 35 m/s;
the clamp bounds the damage of any residual spike or leakage burst.
*Rejected:* no clamp (legacy runaway); tighter clamps would clip fast real
repositioning.

**Stage 7 — ZUPT + retroactive linear segment de-drift.**
At rest: velocity zeroed, position frozen, bias refined. On motion→rest
transition: `p −= ½ · v_end · T_segment`.
*Why:* the true velocity at the end of a motion segment is zero, so the
residual v_end is accumulated error; assuming it grew linearly (first-order
model of bias-driven error), its integral ½·v_end·T is the position error to
remove. This bounds per-segment error instead of letting it accumulate.
*Deferred (future work):* an EKF with ZUPT pseudo-measurements and online
bias states, plus Rauch–Tung–Striebel backward smoothing for offline
replay, is the statistically optimal version of this idea; it adds
complexity without adding information on this data (same observability
limit, see below).

### 3. Measured results

Replay of the full reference recording
(`python scripts/analyze_recording.py data/extract_Data.txt`):

| tracker | max pos | final pos | max speed | drift in 312 s rest |
|---|---|---|---|---|
| legacy (sensor-frame, instantaneous ZUPT) | 393 m | 385 m | 35.5 m/s | 21.5 mm |
| stabilized (all stages above) | **5.6 m** | **4.6 m** | **0.33 m/s** | **0.3 mm** |

Synthetic checks (unit tests): 0.73 m out-and-back closes to ~1 cm; the same
maneuver while yawing 90° closes to <5 cm in world frame; 30 s of 0.03 g
leakage at 120 deg/s produces <0.1 m; a single 2 g glitch at rest produces
<1 cm.

Variant selection experiment on the full recording (max position error):
sensor-frame 6.3 m → world-frame 7.0 m → world + adaptive deadband **5.6 m**
(adopted) → world + high-pass 19.0 m (rejected). World-frame alone is
slightly worse on this particular recording but is physically correct under
rotation; combined with the adaptive deadband it wins on every metric.

### 4. Parameter reference

| Parameter | Default | Rationale |
|---|---|---|
| detector window | 15 samples (150 ms) | latency vs robustness trade-off |
| gyro static threshold | 2 deg/s | rest gyro p95 measured 0.11 deg/s; 2°/s is generous |
| accel std threshold | 0.006 g | rest noise std ~1 mg; 6× margin |
| onset break-out | 0.04 g / 2 deg/s | immediate motion onset, no window lag |
| calibration samples | 200 (2 s) | bias mean std ~1 mg/√200 ≈ 0.07 mg |
| bias EMA β / gate | 0.02 / 0.01 g | thermal tracking vs onset poisoning |
| median length | 3 | kills isolated glitches, 20 ms latency |
| EMA α | 0.4 | ~1.5-sample lag vs noise smoothing |
| deadband base / gain | 0.02 g / 0.0015 g·s/deg | surgical accel floor / leakage-vs-rate slope |
| rotation gate | 3–15 deg/s | leakage onset measured ~3 deg/s; unobservable >15 |
| velocity decay τ | 0.7 s, only w < 0.5 | bounds unobservable translation; spares braking |
| speed clamp | 2 m/s | hand-motion prior |
| gyro units | deg/s | measured full-scale evidence; `--gyro-units rad/s` available |

### 5. Fundamental limits and what would actually help

A sustained 0.03 g for 2 s is **physically indistinguishable** from real
gentle acceleration without external information. The remaining ~5 m
accumulate over 80 minutes of vigorous shaking (3 g shocks, 2000 deg/s
spins) — not centimetric surgical manipulation. For surgical move-and-pause
patterns the per-segment error is centimetric and rest drift is sub-mm.

Further accuracy requires **new information**, not more filtering:

- external aiding: optical/EM surgical tracking, UWB anchors, or visual
  markers fused as position measurements (the decisive upgrade);
- an EKF with ZUPT pseudo-measurements + online bias/attitude states, and
  RTS backward smoothing for recorded sessions (optimal use of the same
  information; deferred, see Stage 7);
- a higher-grade IMU (lower bias instability) raises the leakage floor;
- workspace constraints (e.g. bounded surgical field) as soft priors.

Tightening thresholds beyond the current operating point starts deleting
real centimetric motion — the parameters above sit at the measured
identifiability boundary of this sensor.

## Tests

```bash
pytest                # or: pytest --cov=instrument_monitor
```

The suite covers quaternion math, ZUPT physics (constant-acceleration closed
form, static hold, resume), the stabilized pipeline (bias calibration, glitch
rejection, rotation gating, adaptive deadband, world-frame closure under
rotation, round-trip closure, speed clamp), the simulator, the source factory,
STL parsing (binary/ASCII detection, normalisation, normal permutation), the
recorder file format, the worker loop (throttling, error propagation, stop
semantics) and CLI parsing. Qt runs headless (`QT_QPA_PLATFORM=offscreen`).

## Bugs fixed from the legacy script

1. One worker was moved into **two** `QThread`s and both `started`/`finished`
   signals re-triggered `work` — replaced by a single-thread lifecycle.
2. Busy-wait `continue` when no sensor data was available — now a 1 ms idle sleep.
3. The output file was re-opened for **every sample** — now opened once,
   buffered, flushed periodically, and recording is opt-in.
4. `plt.show()` inside the embedded canvas and full `cla()` re-plots at 2 Hz —
   replaced by in-place `set_data_3d` + `draw_idle`.
5. `math.acos(qw)` could raise on round-off (`|qw| > 1`) — now clamped.
6. Deprecated `QGLWidget`, wildcard imports and `print` debugging — replaced by
   `QOpenGLWidget`, explicit imports and `logging`.

## Raw data format

`--record` appends whitespace-separated rows with a header line:

```
px py pz  r11 r12 r13 r21 r22 r23 r31 r32 r33  vx vy vz  ax ay az  gx gy gz
```

position [m], rotation matrix (row-major), velocity [m/s], gravity-free
acceleration [g], angular velocity [rad/s].