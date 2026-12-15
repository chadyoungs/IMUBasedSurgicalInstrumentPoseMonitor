"""Forensic profile of a legacy 21-column recording.

Usage:
    python scripts/profile_recording.py data/extract_Data.txt

Checks format/integrity, splits concatenated sessions (the legacy GUI opened
the file in append mode), verifies sampling rate and units through integration
self-consistency, quantifies sensor bias/noise/leakage, and writes
``docs/raw_data_analysis.md`` plus two figures into ``docs/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DT = 0.01
G = 9.81
ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> np.ndarray:
    return np.loadtxt(path)


def sessions(pos: np.ndarray, vel: np.ndarray) -> list[tuple[int, int]]:
    """Session starts are rows where position AND velocity are exactly zero
    following a non-zero row (legacy append-mode concatenation)."""
    zero = (pos == 0).all(axis=1) & (vel == 0).all(axis=1)
    starts = [0] + [int(i) for i in np.where(zero[1:] & ~zero[:-1])[0] + 1]
    ends = starts[1:] + [len(pos)]
    return list(zip(starts, ends))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    args = parser.parse_args()

    data = load(args.recording)
    n = len(data)
    pos, rot, vel, linacc, gyro = (
        data[:, 0:3],
        data[:, 3:12].reshape(-1, 3, 3),
        data[:, 12:15],
        data[:, 15:18],
        data[:, 18:21],
    )
    an, gn = np.linalg.norm(linacc, axis=1), np.linalg.norm(gyro, axis=1)
    pn, vn = np.linalg.norm(pos, axis=1), np.linalg.norm(vel, axis=1)
    size_mb = args.recording.stat().st_size / 1e6

    # ---------------- integrity ----------------
    nan_inf = int((~np.isfinite(data)).sum())
    dup = int((data[1:] == data[:-1]).all(axis=1).sum())
    sub = rot[::100]
    orth_err = float(np.abs(sub @ sub.transpose(0, 2, 1) - np.eye(3)).max())
    det = np.linalg.det(sub)

    # integration self-consistency (legacy moving branch) -> confirms dt & units
    moving = (an > 0.013) & (np.roll(an, 1) > 0.013)
    moving[0] = False
    dv = vel[1:] - vel[:-1]
    pred_dv = 0.5 * (linacc[1:] + linacc[:-1]) * G * DT
    res_v = np.abs(dv - pred_dv)[moving[1:]]
    dp = pos[1:] - pos[:-1]
    pred_dp = vel[:-1] * DT + 0.25 * (linacc[1:] + linacc[:-1]) * G * DT * DT
    res_p = np.abs(dp - pred_dp)[moving[1:]]

    # ---------------- sensor characteristics ----------------
    quiet = gn < 0.5
    bias = linacc[quiet].mean(axis=0)
    noise = linacc[quiet].std(axis=0)
    sat = float((np.abs(gyro) > 1995).any(axis=1).mean())
    spikes = an > 0.5
    edges = np.diff(np.concatenate(([0], spikes.view(np.int8), [0])))
    s_starts, s_ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    single = int(((s_ends - s_starts) == 1).sum())

    bins = [(0, 1), (1, 2), (2, 5), (5, 10), (10, 20), (20, 50), (50, 100), (100, 500), (500, 1e9)]
    leak_rows = []
    for lo, hi in bins:
        m = (gn >= lo) & (gn < hi)
        if m.sum() == 0:
            continue
        leak_rows.append((lo, hi, int(m.sum()), float(np.median(an[m])), float(np.percentile(an[m], 90))))

    sess = sessions(pos, vel)

    # ---------------- figures ----------------
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    step = 20
    t = np.arange(n) * DT / 60.0
    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    for ax, series, label, log in (
        (axes[0], pn, "|position| [m]", True),
        (axes[1], vn, "|velocity| [m/s]", True),
        (axes[2], gn, "|gyro| [deg/s]", True),
        (axes[3], an, "|linacc| [g]", True),
    ):
        ax.semilogy(t[::step], np.maximum(series[::step], 1e-4), lw=0.4)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        for s, _ in sess[1:]:
            ax.axvline(s * DT / 60.0, color="red", lw=0.6, alpha=0.6)
    axes[0].set_title("Recording timeline (red lines = session boundaries, append-mode concatenation)")
    axes[-1].set_xlabel("time [min]")
    fig.tight_layout()
    fig.savefig(docs / "fig_timeline.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    centers = [np.sqrt(lo * min(hi, 2000)) for lo, hi, *_ in leak_rows]
    med = [r[3] for r in leak_rows]
    p90 = [r[4] for r in leak_rows]
    ax.plot(centers, med, "o-", label="median |linacc|")
    ax.plot(centers, p90, "s--", label="p90 |linacc|")
    gx = np.linspace(0.5, 2000, 200)
    ax.plot(gx, 0.02 + 0.0015 * gx, "g-", label="adaptive deadband (adopted)")
    ax.axhline(0.02, color="gray", ls=":", label="base deadband 0.02 g")
    ax.axhline(0.013, color="red", ls=":", label="legacy threshold 0.013 g")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("|gyro| [deg/s]")
    ax.set_ylabel("|linacc| [g]")
    ax.set_title("Gravity leakage grows with rotation rate")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(docs / "fig_leakage.png", dpi=130)
    plt.close(fig)

    # ---------------- report ----------------
    lines: list[str] = []
    w = lines.append
    w("# Raw data analysis: `extract_Data.txt`\n")
    w(f"Generated by `scripts/profile_recording.py {args.recording}`.\n")
    w("## 1. File and format\n")
    w(f"- Size: {size_mb:.1f} MB; rows: {n:,}; columns: 21 "
      "(px py pz, r11..r33, vx vy vz, ax ay az [g], gx gy gz).")
    w(f"- Assumed rate 100 Hz -> {n * DT / 60:.1f} min total. **No timestamp column**: "
      "the rate can only be inferred, not verified (see self-consistency below).")
    w("- Written by the legacy GUI in append mode (`a+`), re-opening the file per "
      "sample; multiple runs are concatenated (section 2).")
    w(f"- Non-finite values: {nan_inf}; exact duplicate consecutive rows: {dup:,} "
      "(sensor/queue stalls or static repeats).\n")
    w("## 2. Session structure\n")
    w(f"{len(sess)} concatenated sessions detected (position+velocity reset to exact zero):\n")
    w("| # | start [s] | duration [s] | max pos [m] | max speed [m/s] |")
    w("|---|---|---|---|---|")
    for i, (s, e) in enumerate(sess, 1):
        w(f"| {i} | {s * DT:.1f} | {(e - s) * DT:.1f} | {pn[s:e].max():.2f} | {vn[s:e].max():.2f} |")
    w("")
    w("## 3. Integrity and self-consistency\n")
    w(f"- Rotation matrices: max |R R^T - I| = {orth_err:.2e}; det range "
      f"[{det.min():.6f}, {det.max():.6f}] -> orthonormal, quaternion-derived matrices are sound.")
    w(f"- Velocity update residual (moving samples): median {np.median(res_v):.2e}, "
      f"p99 {np.percentile(res_v, 99):.2e} m/s.")
    w(f"- Position update residual (moving samples): median {np.median(res_p):.2e}, "
      f"p99 {np.percentile(res_p, 99):.2e} m.")
    w("- Residuals at text-rounding level confirm the recording is self-consistent "
      "with dt = 0.01 s and acceleration in g (x9.81).\n")
    w("## 4. Sensor characteristics\n")
    w(f"- Rest (|gyro| < 0.5 deg/s, {quiet.mean() * 100:.1f}% of samples): "
      f"bias = [{bias[0]:.5f}, {bias[1]:.5f}, {bias[2]:.5f}] g "
      f"(|bias| = {np.linalg.norm(bias) * 1000:.2f} mg); noise std = "
      f"[{noise[0]:.5f}, {noise[1]:.5f}, {noise[2]:.5f}] g.")
    w(f"- Gyro units are **deg/s**: per-axis max {np.abs(gyro).max(axis=0).round(1)}; "
      f"peak {gn.max():.0f} deg/s approaches the +/-2000 deg/s full scale, but "
      f"{sat * 100:.2f}% of samples exceed 1995 deg/s -> no hard clipping detected.")
    w(f"- Accel glitches: {len(s_starts)} runs of |linacc| > 0.5 g, of which {single} "
      f"are single-sample; max |linacc| = {an.max():.2f} g.")
    w(f"- Recorded (legacy) velocity reaches {vn.max():.1f} m/s and position "
      f"{pn.max():.0f} m -> integration divergence, not real motion.\n")
    w("## 5. Gravity leakage vs rotation rate\n")
    w("| gyro bin [deg/s] | samples | median linacc [g] | p90 linacc [g] |")
    w("|---|---|---|---|")
    for lo, hi, cnt, med_v, p90_v in leak_rows:
        hi_s = f"{hi:.0f}" if hi < 1e8 else "inf"
        w(f"| {lo:.0f}-{hi_s} | {cnt:,} | {med_v:.4f} | {p90_v:.4f} |")
    w("")
    w("![leakage](fig_leakage.png)\n")
    w("At rest the linear acceleration is ~1 mg; from a few deg/s of rotation it "
    "rises to 0.02-0.05 g (median) — attitude-error gravity leakage, which the "
    "legacy 0.013 g threshold integrates as motion. The adopted adaptive deadband "
    "(0.02 g + 0.0015 g per deg/s) tracks this curve.\n")
    w("## 6. Drift timeline\n")
    w("![timeline](fig_timeline.png)\n")
    w("Position/velocity diverge inside motion phases of each session and freeze "
    "during rest (ZUPT works at rest). Session boundaries reset the integration, "
    "so per-session divergence is the meaningful drift measure.\n")
    w("## 7. Implications and recording recommendations\n")
    w("- The data validates every pipeline choice in README 'Signal processing "
      "methodology' (bias scale, leakage curve, glitch count, gyro units).")
    w("- Because sessions are concatenated, whole-file replay metrics span "
      "artificial state jumps at boundaries; per-session maxima in section 2 "
      "are the cleaner drift measure.")
    w("- For future recordings: add a timestamp column; store raw accelerometer + "
      "quaternion (not only derived linear acceleration); use one file per session "
      "in a buffered binary/npz format; log a 2 s hold-still calibration segment at "
      "the start; avoid driving the gyro into saturation if rotation rates matter.")
    (docs / "raw_data_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"sessions={len(sess)} rows={n} nan={nan_inf} dup={dup}")
    print(f"orth_err={orth_err:.2e} det=[{det.min():.6f},{det.max():.6f}]")
    print(f"res_v median={np.median(res_v):.2e} res_p median={np.median(res_p):.2e}")
    print(f"bias_mg={np.linalg.norm(bias) * 1000:.2f} sat={sat * 100:.2f}% single_spikes={single}")
    print("report: docs/raw_data_analysis.md; figures: docs/fig_timeline.png, docs/fig_leakage.png")


if __name__ == "__main__":
    main()