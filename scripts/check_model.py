"""Sanity checks for the servo model, and a side-by-side of the parameter presets.

    python scripts/check_model.py            # all presets, writes results/
    python scripts/check_model.py --preset default_12v

Reference numbers from real 12 V arms (LeRobot P=16, Acc=254), see the research doc:
  lag behind a streamed goal: 110-190 ms
  position error holding a load: 1.8-2.6 deg
  static holding torque (bench): ~3.4 N*m ; datasheet stall 2.94 N*m
  no-load speed: ~4.7 rad/s
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_sim import JOINTS, PRESETS, SO101Sim  # noqa: E402

CTRL_DT = 0.02  # 50 Hz, like a LeRobot loop
HOME = np.zeros(6)
REACH = np.array([0, 1.0, -1.0, 0, 0, 0])  # arm stretched forward, worst gravity on shoulder_lift
LIFT = JOINTS.index("shoulder_lift")


def run(sim, goals_fn, T, t0=0.0):
    log = []
    t = t0
    while t < t0 + T - 1e-9:
        sim.command(goals_fn(t))
        sim.step(CTRL_DT)
        s = sim.read()
        log.append((t + CTRL_DT, s.q.copy(), s.load.copy(), s.torque.copy(), sim.site_pos()))
        t += CTRL_DT
    return log


def step_response(preset, j=LIFT, amp=np.radians(10)):
    sim = SO101Sim(preset)
    sim.reset(HOME)
    run(sim, lambda t: HOME, 1.0)
    q0 = sim.read().q[j]
    target = HOME.copy()
    target[j] += amp
    log = run(sim, lambda t: target, 1.5)
    t = np.array([e[0] for e in log])
    y = (np.array([e[1][j] for e in log]) - q0) / amp
    t63 = t[np.argmax(y >= 0.63)] if np.any(y >= 0.63) else np.nan
    t90 = t[np.argmax(y >= 0.90)] if np.any(y >= 0.90) else np.nan
    return t63 * 1000, t90 * 1000, max(0.0, (y.max() - 1) * 100), t, y


def sine_lag(preset, j=LIFT, amp=np.radians(15), f=0.5):
    sim = SO101Sim(preset)
    sim.reset(HOME)
    goal = lambda t: HOME + np.eye(6)[j] * amp * np.sin(2 * np.pi * f * t)  # noqa: E731
    log = run(sim, goal, 6.0)
    t = np.array([e[0] for e in log])
    q = np.array([e[1][j] for e in log])
    keep = t > 2.0
    g = np.array([goal(tt - CTRL_DT)[j] for tt in t])  # goal that was written before this read
    lags = np.arange(0, 0.4, 0.002)
    err = [np.mean((np.interp(t[keep] - L, t, g) - q[keep]) ** 2) for L in lags]
    return lags[int(np.argmin(err))] * 1000


def gravity_hold(preset):
    sim = SO101Sim(preset)
    sim.reset(REACH)
    log = run(sim, lambda t: REACH, 3.0)
    q, load = log[-1][1], log[-1][2]
    sim_ref = SO101Sim(preset)
    sim_ref.reset(REACH)
    err_deg = np.degrees(REACH[LIFT] - q[LIFT])
    tip_drop_mm = (sim_ref.site_pos()[2] - log[-1][4][2]) * 1000
    return abs(err_deg), tip_drop_mm, load[LIFT]


def max_hold_force(preset):
    """Push down on the gripper with a slowly rising force; report the force where the
    shoulder has deflected 10 degrees (how stiff the arm feels to a hand)."""
    sim = SO101Sim(preset)
    sim.reset(REACH)
    run(sim, lambda t: REACH, 1.0)
    for F in np.arange(0.0, 25.0, 0.25):
        sim.clear_push()
        sim.push("gripper", [0, 0, -F])
        run(sim, lambda t: REACH, 0.1)
        if abs(sim.read().q[LIFT] - REACH[LIFT]) > np.radians(10):
            return F, float(np.max(np.abs(sim.read().torque[LIFT])))
    return np.inf, float(np.max(np.abs(sim.read().torque[LIFT])))


def push_release(preset, F=3.0):
    """Push sideways on the gripper for 1 s, then let go. This is the push-reaction case."""
    sim = SO101Sim(preset)
    sim.reset(HOME)
    out, t0 = [], 0.0
    for phase, dur, force in [("before", 0.5, 0), ("push", 1.0, F), ("after", 1.5, 0)]:
        sim.clear_push()
        if force:
            sim.push("gripper", [0, force, 0])
        out += run(sim, lambda t: HOME, dur, t0)
        t0 += dur
    t = np.array([e[0] for e in out])
    pan = np.degrees(np.array([e[1][0] for e in out]))
    load = np.array([e[2][0] for e in out])
    return t, pan, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", nargs="*", default=list(PRESETS))
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    rows, curves, pushes = [], {}, {}
    for name in args.preset:
        t63, t90, ovs, t, y = step_response(name)
        lag = sine_lag(name)
        err, drop, load = gravity_hold(name)
        F, tau = max_hold_force(name)
        rows.append((name, t63, t90, ovs, lag, err, drop, load, F, tau))
        curves[name] = (t, y)
        pushes[name] = push_release(name)

    hdr = ("| preset | 10° step: 63% (ms) | 90% (ms) | overshoot % | sine lag (ms) | hold error at reach (°) "
           "| tip sag (mm) | shoulder Present_Load | tip force for 10° shoulder deflection (N) | shoulder torque then (N·m) |")
    lines = [hdr, "|" + "---|" * 10,
             "| **real 12 V arm (published)** | | | | 110–190 | 1.8–2.6 | | (measure) | (measure) | ~3.4 bench hold, 2.94 stall |"]
    for r in rows:
        lines.append("| {} | {:.0f} | {:.0f} | {:.1f} | {:.0f} | {:.2f} | {:.1f} | {:.0f} | {:.2f} | {:.2f} |".format(*r))
    table = "\n".join(lines)
    print(table)
    (out / "check_model.md").write_text(table + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plots")
        return
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for name, (t, y) in curves.items():
        ax[0].plot(t * 1000, y, label=name)
    ax[0].axhline(1, color="k", lw=0.5)
    ax[0].set(title="shoulder_lift, 10° step (50 Hz commands)", xlabel="ms after step", ylabel="fraction of step")
    for name, (t, pan, load) in pushes.items():
        ax[1].plot(t, pan, label=name)
        ax[2].plot(t, load, label=name)
    for a in ax[1:]:
        a.axvspan(0.5, 1.5, color="0.9")
    ax[1].set(title="3 N sideways push on gripper (grey = pushing)", xlabel="s", ylabel="shoulder_pan deflection (°)")
    ax[2].set(title="what the servo reports during the push", xlabel="s", ylabel="shoulder_pan Present_Load (0.1 %)")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "check_model.png", dpi=120)
    print(f"wrote {out/'check_model.md'} and {out/'check_model.png'}")


if __name__ == "__main__":
    main()
