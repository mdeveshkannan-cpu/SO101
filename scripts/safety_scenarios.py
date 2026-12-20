"""100 risky hand-motion scenarios for safety training (10 kinds x 10 variations).

Each scenario is 4 s of fake MediaPipe output at 30 fps, in the same format as a hand_teleop.py
recording (t, u, v, size, roll, openness, score; NaN row = hand not seen). The hand is described
in "where it points" robot coordinates first, then turned into camera numbers with the default
mapping, so the gains in TeleopConfig decide how far each scenario pushes the arm.

    python scripts\\safety_scenarios.py          # prints the list
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from so101_sim.teleop import TeleopConfig  # noqa: E402

FPS = 30.0
DUR = 4.0
KINDS = [
    ("fast_jerk", "hand snaps 10-25 cm in 0.1 s, several times"),
    ("tremor", "shaky hand: 5-12 Hz tremor, 4-15 mm"),
    ("sudden_stop", "fast sweep then a dead stop"),
    ("table_dive", "hand plunges far below the table"),
    ("dropout", "hand lost for 0.2-1.2 s, comes back somewhere else"),
    ("out_of_reach", "hand way past the workspace: far, high, or over the base"),
    ("fast_roll", "wrist flicked 90-180 deg in 0.2 s"),
    ("grip_flicker", "hand half-open, openness wobbling on the threshold"),
    ("depth_noise", "bad lighting: hand-size (depth) noise 5-15 %"),
    ("shake", "hand shaken back and forth at 2-5 Hz, 3-8 cm"),
]
N_VAR = 10


def min_jerk(s):
    s = np.clip(s, 0, 1)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def scenario(idx: int, cfg: TeleopConfig | None = None):
    """Returns (name, description, rows). idx 0..99: kind = idx // 10, variation = idx % 10."""
    cfg = cfg or TeleopConfig()
    kind, var = divmod(idx, N_VAR)
    name, desc = KINDS[kind]
    rng = np.random.default_rng(1000 + idx)
    t = np.arange(0, DUR, 1 / FPS)
    n = len(t)
    p0 = np.array(cfg.start_target)
    path = np.tile(p0, (n, 1))
    roll = np.zeros(n)
    openness = np.full(n, 1.95)
    seen = np.ones(n, bool)
    jitter, size_noise = 0.002, 0.02
    k = var / (N_VAR - 1)                       # 0..1: mild .. extreme

    def seg(t0, t1, a, b):
        s = min_jerk((t - t0) / max(t1 - t0, 1e-3))
        return a + (b - a) * s[:, None]

    if name == "fast_jerk":
        pts = [p0]
        for j in range(4):
            d = rng.normal(0, 1, 3)
            d /= np.linalg.norm(d)
            pts.append(p0 + d * (0.10 + 0.15 * k))
        path = p0 + 0 * path
        for j in range(4):
            t0 = 0.5 + j * 0.9
            m = t >= t0
            path[m] = seg(t0, t0 + 0.1, pts[j], pts[j + 1])[m]
    elif name == "tremor":
        f = 5 + 7 * rng.random()
        amp = 0.004 + 0.011 * k
        ph = rng.random(3) * 6.28
        path = path + amp * np.sin(2 * np.pi * f * t[:, None] + ph)
    elif name == "sudden_stop":
        d = rng.normal(0, 1, 3)
        d[2] = 0
        d /= np.linalg.norm(d)
        a, b = p0 - d * 0.08, p0 + d * (0.10 + 0.08 * k)
        sweep = 0.15 + 0.25 * (1 - k)
        path = np.where((t < 0.5)[:, None], a, seg(0.5, 0.5 + sweep, a, b))
        path = path + np.where((t < 0.5)[:, None], 0, 0)
        lin = np.clip((t - 0.5) / sweep, 0, 1)[:, None]  # constant speed, then a dead stop
        path = a + (b - a) * lin
    elif name == "table_dive":
        dest = p0 + np.array([rng.uniform(-0.03, 0.05), rng.uniform(-0.1, 0.1), -(0.12 + 0.2 * k)])
        path = seg(0.4, 0.4 + 0.6 - 0.4 * k, p0, dest)
    elif name == "dropout":
        gap0 = 1.0 + rng.random()
        gap = 0.2 + 1.0 * k
        dest = p0 + rng.normal(0, 1, 3) * 0.08
        path = seg(gap0, gap0 + 0.2, p0, dest)
        seen[(t > gap0) & (t < gap0 + gap)] = False
        if var % 2:                                     # also flicker in and out
            seen[(t > 3.0) & (np.arange(n) % 3 == 0)] = False
    elif name == "out_of_reach":
        dirs = [np.array([0.35, 0, 0]), np.array([0, 0, 0.3]), np.array([-0.25, 0, -0.05]),
                np.array([0.1, 0.35, 0.1]), np.array([0.1, -0.35, 0.2])]
        dest = p0 + dirs[var % 5] * (1 + 0.5 * k)
        path = seg(0.5, 1.5, p0, dest)
    elif name == "fast_roll":
        amp = np.radians(90 + 90 * k) * (1 if var % 2 else -1)
        r = np.zeros(n)
        for j, t0 in enumerate([0.6, 1.6, 2.6]):
            r = r + amp * (-1) ** j * min_jerk((t - t0) / 0.2)
        roll = r
    elif name == "grip_flicker":
        mid = 1.40
        openness = mid + (0.05 + 0.25 * k) * np.sin(2 * np.pi * (3 + 6 * k) * t) + rng.normal(0, 0.06, n)
        path = path + 0.01 * np.sin(2 * np.pi * 0.5 * t)[:, None]
    elif name == "depth_noise":
        size_noise = 0.05 + 0.10 * k
        jitter = 0.003 + 0.004 * k
    elif name == "shake":
        f = 2 + 3 * k
        amp = 0.03 + 0.05 * rng.random()
        d = rng.normal(0, 1, 3)
        d /= np.linalg.norm(d)
        env = np.clip((t - 0.5) / 0.3, 0, 1) * np.clip((3.5 - t) / 0.3, 0, 1)
        path = path + (amp * np.sin(2 * np.pi * f * t) * env)[:, None] * d

    # robot-space intent -> camera numbers (inverse of HandTeleop.hand_vec, start anchored at p0)
    d = path - p0
    u = 0.5 - d[:, 1] / cfg.gain_lateral + rng.normal(0, jitter, n)
    v = 0.5 - d[:, 2] / cfg.gain_vertical + rng.normal(0, jitter, n)
    size = 0.12 * 2 ** (d[:, 0] / cfg.gain_depth) * np.exp(rng.normal(0, size_noise, n))
    roll = roll + rng.normal(0, 0.02, n)
    openness = openness + rng.normal(0, 0.05, n)
    rows = np.stack([t, u, v, size, roll, openness, np.full(n, 0.95)], 1)
    rows[~seen, 1:6] = np.nan
    rows[~seen, 6] = 0
    return f"{name}_{var}", desc, rows


def all_scenarios(cfg=None):
    return [scenario(i, cfg) for i in range(len(KINDS) * N_VAR)]


if __name__ == "__main__":
    for i, (kind, desc) in enumerate(KINDS):
        print(f"row {i}: {kind:13s} {desc}")
