"""Replay a legacy 21-column recording through both trackers and compare drift.

Usage:
    python scripts/analyze_recording.py data/extract_Data.txt [--max-samples N]

Expected input: whitespace-separated rows recorded by the legacy GUI
(px py pz r11..r33 vx vy vz ax ay az gx gy gz), acceleration in g,
gyroscope in deg/s, 100 Hz.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from instrument_monitor.processing import DriftCompensatedTracker, PositionTracker  # noqa: E402


def longest_quiet_stretch(gyro_norm: np.ndarray, threshold: float = 3.0) -> tuple[int, int]:
    quiet = gyro_norm < threshold
    edges = np.diff(np.concatenate(([0], quiet.view(np.int8), [0])))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    if len(starts) == 0:
        return 0, 0
    k = int(np.argmax(ends - starts))
    return int(starts[k]), int(ends[k])


def replay(tracker, linacc, gyro, rotations=None) -> tuple[np.ndarray, np.ndarray]:
    positions = np.empty((len(linacc), 3))
    speeds = np.empty(len(linacc))
    for i, (a, g) in enumerate(zip(linacc, gyro)):
        rot = rotations[i] if rotations is not None else None
        state = tracker.update(a, g, rot)
        positions[i] = state.position
        speeds[i] = np.linalg.norm(state.velocity)
    return positions, speeds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    cols = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 18, 19, 20)
    data = np.loadtxt(args.recording, usecols=cols, max_rows=args.max_samples)
    recorded_pos = data[:, :3]
    rotations = data[:, 3:12].reshape(-1, 3, 3)
    linacc, gyro = data[:, 12:15], data[:, 15:18]
    n = len(data)
    print(f"Replaying {n} samples ({n * args.dt:.1f} s) from {args.recording}\n")

    s, e = longest_quiet_stretch(np.linalg.norm(gyro, axis=1))
    print(f"Longest gyro-quiet stretch: {s * args.dt:.1f}..{e * args.dt:.1f} s "
          f"({(e - s) * args.dt:.1f} s)\n")

    trackers = {
        "legacy": PositionTracker(args.dt),
        "stabilized": DriftCompensatedTracker(args.dt),
    }
    rows = []
    for name, tracker in trackers.items():
        # The legacy tracker reproduces the original sensor-frame behaviour;
        # the stabilized one integrates in the world frame.
        rots = None if name == "legacy" else rotations
        pos, speeds = replay(tracker, linacc, gyro, rots)
        rows.append(
            (
                name,
                np.linalg.norm(pos, axis=1).max(),
                np.linalg.norm(pos[-1]),
                speeds.max(),
                np.linalg.norm(pos[e - 1] - pos[s]),
            )
        )
    rows.append(
        (
            "recorded (legacy GUI)",
            np.linalg.norm(recorded_pos, axis=1).max(),
            np.linalg.norm(recorded_pos[-1]),
            float("nan"),
            np.linalg.norm(recorded_pos[e - 1] - recorded_pos[s]),
        )
    )

    header = f"{'tracker':<22}{'max |pos| [m]':>15}{'final |pos| [m]':>17}{'max speed [m/s]':>17}{'quiet drift [m]':>17}"
    print(header)
    print("-" * len(header))
    for name, max_pos, final_pos, max_speed, quiet_drift in rows:
        print(f"{name:<22}{max_pos:>15.3f}{final_pos:>17.3f}{max_speed:>17.3f}{quiet_drift:>17.4f}")


if __name__ == "__main__":
    main()