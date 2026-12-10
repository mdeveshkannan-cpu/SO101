"""Fit the sim's STS3215 servo parameters to a logged run from sysid_run.py.

    python real\\fit.py results\\sysid_real_YYYYMMDD_HHMMSS.csv
    python real\\fit.py results\\sysid_predicted.csv          # self-test on the sim's own prediction

For each tested joint it replays that joint's part of the log in the sim (same goals, same start
pose) and tunes 7 numbers for that joint so the sim's position and Present_Load match the log:
  kp_duty, tau_full_duty, k_emf, frictionloss, armature, tau_limit, cmd_delay.
Writes results\\fitted_params.json (load with SO101Sim("results/fitted_params.json")) and a plot.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real"))
from so101_sim import SO101Sim  # noqa: E402
from so101_sim.params import DEFAULT_12V, ISAAC_9064, ServoParams  # noqa: E402

ISAAC_START = ISAAC_9064.replace(v_max=2.871, tau_limit=3.43)
from sysid_run import DT, JOINTS, load_map, to_rad  # noqa: E402

NAMES = ["kp_duty", "tau_full_duty", "k_emf", "frictionloss", "armature", "tau_limit", "cmd_delay"]
LOWER = np.array([0.3, 1.0, 0.05, 0.005, 0.002, 0.5, 0.0])
UPPER = np.array([30.0, 15.0, 6.0, 1.0, 0.2, 8.0, 0.08])
LOAD_WEIGHT = 1 / 50  # 50 load units count like 1 degree


def read_log(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    jmap = load_map()
    get = lambda r, pre: np.array([float(r[f"{pre}_{j}"]) for j in JOINTS])  # noqa: E731
    seg = [r["segment"] for r in rows]
    goal = np.array([to_rad(get(r, "goal"), jmap) for r in rows])
    pos = np.array([to_rad(get(r, "pos"), jmap) for r in rows])
    load = np.array([get(r, "load") for r in rows])
    # Present_Load's sign convention vs. the sim's joint direction is not guaranteed. In the sim,
    # load is positive while the servo pushes in +angle, e.g. while moving + through friction.
    # Detect it per joint from the slow sweeps and flip where needed.
    signs = np.ones(len(JOINTS))
    for j, name in enumerate(JOINTS):
        sw = np.array([k for k, s in enumerate(seg) if s == f"{name}:sweep"])
        if len(sw) > 10:
            v = np.gradient(pos[sw, j]) / DT
            moving = np.abs(v) > 0.05
            if moving.sum() > 10 and np.mean(load[sw, j][moving] * np.sign(v[moving])) < 0:
                signs[j] = -1
    if np.any(signs < 0):
        print("Present_Load sign flipped to match the sim for:", [JOINTS[j] for j in range(6) if signs[j] < 0])
    return seg, goal, pos, load * signs


def params_for(j, x, base: ServoParams) -> ServoParams:
    d = {}
    for name, val in zip(NAMES[:-1], x[:-1]):
        arr = base.arr(name).copy()
        arr[j] = val
        d[name] = arr
    p = base.replace(**d)
    p.cmd_delay = float(x[-1])
    p.obs_delay = 0.0
    p.load_noise = 0.0
    return p


def simulate(p, goal, pos0):
    sim = SO101Sim(p, timestep=0.004)  # coarser than 2 ms to make fitting ~2x faster
    sim.reset(pos0)
    sim.servo.setpoint[:] = goal[0]
    q, load = np.empty_like(goal), np.empty_like(goal)
    for k, g in enumerate(goal):
        sim.command(g)
        sim.step(DT)
        s = sim.read()
        q[k], load[k] = s.q, s.load
    return q, load


def cost_parts(j, x, base, goal, pos, load):
    qs, ls = simulate(params_for(j, x, base), goal, pos[0])
    e_pos = np.degrees(np.sqrt(np.mean((qs[:, j] - pos[:, j]) ** 2)))
    e_load = np.sqrt(np.mean((ls[:, j] - load[:, j]) ** 2))
    return e_pos, e_load, qs, ls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--joints", default="0,1,2,3,4")
    ap.add_argument("--iters", type=int, default=120, help="max sim replays per joint")
    ap.add_argument("--tag", default="", help="suffix for output files (for parallel runs)")
    ap.add_argument("--start", default="default", choices=["default", "isaac"], help="starting guess (isaac = self-test)")
    a = ap.parse_args()
    seg, goal, pos, load = read_log(a.log)
    base = ISAAC_START if a.start == 'isaac' else DEFAULT_12V
    fitted = {n: base.arr(n).tolist() for n in NAMES[:-1]}
    delays, report, curves = [], [], {}

    for j in [int(s) for s in a.joints.split(",")]:
        idx = np.array([k for k, s in enumerate(seg) if s.startswith(JOINTS[j] + ":")])
        if len(idx) == 0:
            continue
        g, p_, l_ = goal[idx], pos[idx], load[idx]
        x0 = np.array([base.arr(n)[j] for n in NAMES[:-1]] + [base.cmd_delay])
        def resid(x):
            qs, ls = simulate(params_for(j, x, base), g, p_[0])
            return np.concatenate([np.degrees(qs[:, j] - p_[:, j]), LOAD_WEIGHT * (ls[:, j] - l_[:, j])])

        t0 = time.time()
        before = cost_parts(j, x0, base, g, p_, l_)
        res = least_squares(resid, np.clip(x0, LOWER + 1e-6, UPPER - 1e-6), bounds=(LOWER, UPPER),
                            x_scale=(UPPER - LOWER) / 10, diff_step=1e-2, max_nfev=a.iters)
        x = res.x
        after = cost_parts(j, x, base, g, p_, l_)
        for n, v in zip(NAMES[:-1], x[:-1]):
            fitted[n][j] = float(v)
        delays.append(float(x[-1]))
        report.append((JOINTS[j], before[0], before[1], after[0], after[1], dict(zip(NAMES, np.round(x, 4)))))
        curves[JOINTS[j]] = (idx * DT, p_[:, j], before[2][:, j], after[2][:, j], l_[:, j], before[3][:, j], after[3][:, j])
        print(f"{JOINTS[j]:<14} pos RMSE {before[0]:.2f} -> {after[0]:.2f} deg | load RMSE {before[1]:.0f} -> {after[1]:.0f}"
              f" | {time.time()-t0:.0f}s | " + ", ".join(f"{k}={v}" for k, v in report[-1][5].items()))

    out = ROOT / "results"
    p = ServoParams(**{**{k: v for k, v in base.__dict__.items()}, **fitted})
    p.cmd_delay = float(np.median(delays)) if delays else base.cmd_delay
    p.note = f"Fitted to {Path(a.log).name}"
    p.to_json(out / f"fitted_params{a.tag}.json")
    lines = ["| joint | pos RMSE before (°) | after (°) | load RMSE before | after | " + " | ".join(NAMES) + " |",
             "|" + "---|" * (5 + len(NAMES))]
    for r in report:
        lines.append(f"| {r[0]} | {r[1]:.2f} | {r[3]:.2f} | {r[2]:.0f} | {r[4]:.0f} | " + " | ".join(str(r[5][n]) for n in NAMES) + " |")
    (out / f"fit_report{a.tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(curves)
        fig, ax = plt.subplots(n, 2, figsize=(14, 2.6 * n), squeeze=False)
        for r, (name, (t, real, sb, sa, lr, lb, la)) in enumerate(curves.items()):
            ax[r, 0].plot(t, np.degrees(real), "k", lw=1.2, label="real")
            ax[r, 0].plot(t, np.degrees(sb), lw=0.8, label="sim before")
            ax[r, 0].plot(t, np.degrees(sa), lw=0.8, label="sim fitted")
            ax[r, 0].set_ylabel(f"{name}\nangle (deg)")
            ax[r, 1].plot(t, lr, "k", lw=1.2)
            ax[r, 1].plot(t, lb, lw=0.8)
            ax[r, 1].plot(t, la, lw=0.8)
            ax[r, 1].set_ylabel("Present_Load")
        ax[0, 0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"fit_report{a.tag}.png", dpi=100)
    except ImportError:
        pass
    print("wrote results/fitted_params.json, fit_report.md, fit_report.png")


if __name__ == "__main__":
    main()
