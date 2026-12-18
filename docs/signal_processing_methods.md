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
*Why:* 
Fast break-out matters:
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

**Stage 7 — ZUPT（**Zero Velocity Update**） + retroactive linear segment de-drift.**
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
(`python scripts/analyze_recording.py data/extract_Data.txt`): the script
prints the stabilized tracker metrics next to the position columns that the
original GUI recorded at acquisition time. The uncompensated tracker of the
original single-file implementation has been removed from the codebase; the
historical "legacy" figures quoted in the rationale sections below were
measured with that removed implementation and are kept as evidence only.

| tracker | max pos | final pos | max speed | drift in 312 s rest |
|---|---|---|---|---|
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
  information);
- a higher-grade IMU (lower bias instability) raises the leakage floor;
- workspace constraints (e.g. bounded surgical field) as soft priors.

Tightening thresholds beyond the current operating point starts deleting
real centimetric motion — the parameters above sit at the measured
identifiability boundary of this sensor.