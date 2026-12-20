"""Make a fake hand recording (same format as hand_teleop.py's R key) for testing without a camera.

    python scripts\\hand_synth.py                       # results\\hand_synth.npz: pick red block -> box
    python scripts\\hand_teleop.py --replay results\\hand_synth.npz --video results\\hand_synth.mp4

The hand moves in minimum-jerk strokes between waypoints, at 30 fps, with MediaPipe-like
landmark jitter, size (depth) noise, a little tremor and a few dropped frames.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from so101_sim.teleop import TeleopConfig  # noqa: E402

# (x, y, z) gripper target in metres, gripper closed?, seconds to get there, seconds to wait after
PICK_PLACE = [
    ((0.20, 0.00, 0.10), False, 0.5, 0.5),
    ((0.22, 0.10, 0.07), False, 1.5, 0.3),
    ((0.22, 0.10, 0.016), False, 1.2, 0.4),
    ((0.22, 0.10, 0.016), True, 0.1, 0.8),    # make a fist
    ((0.22, 0.10, 0.10), True, 1.2, 0.2),
    ((0.22, -0.15, 0.10), True, 1.8, 0.3),
    ((0.22, -0.15, 0.06), True, 0.8, 0.4),
    ((0.22, -0.15, 0.06), False, 0.1, 0.8),   # open the hand
    ((0.20, 0.00, 0.10), False, 1.5, 1.0),
]


def min_jerk(s):
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def synth(waypoints=PICK_PLACE, fps=30.0, seed=0, jitter=0.003, size_noise=0.03, drop=0.02):
    rng = np.random.default_rng(seed)
    cfg = TeleopConfig()
    p0 = np.array(cfg.start_target)
    u0, v0, s0 = 0.5, 0.5, 0.12
    path, closed = [], []
    cur = np.array(waypoints[0][0], float)
    for p, c, move, wait in waypoints:
        p = np.array(p, float)
        n = max(1, int(move * fps))
        for k in range(1, n + 1):
            path.append(cur + (p - cur) * min_jerk(k / n))
            closed.append(c)
        path += [p] * int(wait * fps)
        closed += [c] * int(wait * fps)
        cur = p
    path = np.array(path)
    t = np.arange(len(path)) / fps
    tremor = 0.002 * np.sin(2 * np.pi * 9 * t)[:, None] * rng.normal(1, 0.2, (1, 3))
    d = path - p0 + tremor
    rows = []
    for i in range(len(t)):
        if rng.random() < drop:
            rows.append([t[i], np.nan, np.nan, np.nan, np.nan, np.nan, 0.0])
            continue
        u = u0 - d[i, 1] / cfg.gain_lateral + rng.normal(0, jitter)
        v = v0 - d[i, 2] / cfg.gain_vertical + rng.normal(0, jitter)
        size = s0 * 2 ** (d[i, 0] / cfg.gain_depth) * np.exp(rng.normal(0, size_noise))
        roll = rng.normal(0, 0.03)
        openness = (0.95 if closed[i] else 1.95) + rng.normal(0, 0.08)
        rows.append([t[i], u, v, size, roll, openness, 0.95])
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "hand_synth.npz"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = synth(seed=a.seed)
    np.savez(a.out, rows=rows, columns="t,u,v,size,roll,openness,score")
    print(f"{len(rows)} samples, {rows[-1, 0]:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
