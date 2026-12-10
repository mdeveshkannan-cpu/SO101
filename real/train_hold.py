"""Hold-and-yield mode (dance_push.py --hold) in the sim: how light a push moves it, and does it get home.

    python real/train_hold.py                 # compare a few settings on the same random pushes

Same sim as real/train_push.py (real servo model, softened P, bus delays, randomised friction, a hand
that damps the link), but the arm stands still and the push is read from the joint angle (0.088 deg
ticks, as the real encoder). Pushes of 0.08 - 0.8 N m at the joint on random joints, 0.8 - 4 s long.
"""

from __future__ import annotations

import dataclasses
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real"))
import dance_push as dp  # noqa: E402
from train_push import PushSim, push_profile  # noqa: E402
from so101_sim import PRESETS  # noqa: E402
from so101_sim.controller import AdmittanceConfig, YieldConfig, YieldController  # noqa: E402

DT = dp.DT
TICK = 2 * np.pi / 4096


def schedule(rng, t_end, t0=7.0):
    out, t = [], t0 + rng.uniform(0, 1)
    while True:
        dur = rng.uniform(0.8, 4.0)
        if t + dur + 8 > t_end:
            break
        amp = np.exp(rng.uniform(np.log(0.08), np.log(0.8))) * rng.choice([-1, 1])
        out.append((t, t + dur, int(rng.integers(0, 5)), amp))
        t += dur + rng.uniform(8.0, 10.0)
    return out


def rollout(cfg_kw, seed, seconds=70.0, servo_p=8, cal_factor=3.0, lead=True, pushes=None, trace=False, min_deg=0.4,
            fr_scale=1.0):
    rng = np.random.default_rng(seed)
    p0 = PRESETS["my_arm"]
    kp = p0.arr("kp_duty").copy()
    kp[:5] *= servo_p / dp.SERVO_P_FACTORY
    fr = p0.arr("frictionloss") * rng.uniform(0.8, 1.3, 6) * np.asarray(fr_scale, float)
    p = dataclasses.replace(p0, kp_duty=list(kp), a_max=[dp.ACC_RAD] * 6, frictionloss=list(fr), load_noise=0.0,
                            cmd_delay=float(rng.uniform(0.02, 0.04)), obs_delay=float(rng.uniform(0.01, 0.03)))
    sim = PushSim(p, seed=seed)
    sim.hand_b = np.full(6, rng.uniform(0.02, 0.15))
    base = np.radians(dp.WORK_DEG)
    sim.reset(base)
    ctrl = YieldController(base, dataclasses.replace(YieldConfig(), **cfg_kw), dt=DT)
    gm = ctrl.grav
    tf = p0.arr("tau_full_duty")
    stiff = p0.arr("kp_duty") * tf * servo_p / dp.SERVO_P_FACTORY
    lead_max = np.asarray(AdmittanceConfig().friction) / stiff * dp.FRICTION_LEAD
    st = {"prev": None, "v": np.zeros(6)}

    def send(goal, plan):
        off = np.clip(gm.torque(goal) / stiff, -dp.SAG_MAX, dp.SAG_MAX); off[5] = 0
        if st["prev"] is not None:
            st["v"] += 0.2 * ((plan - st["prev"]) / DT - st["v"])
        st["prev"] = plan.copy()
        lo = lead_max * np.tanh(st["v"] / np.radians(dp.LEAD_V0_DEG)) if lead else 0 * off
        lo[5] = 0
        return goal + off + lo

    for _ in range(int(1.5 / DT)):
        sim.command(send(base, base)); sim.step(DT)
    n = int(seconds / DT)
    pushes = schedule(rng, seconds) if pushes is None else pushes
    cal, calibrated, xs, tr = [], False, [], []
    for k in range(n):
        td = k * DT
        q = np.round(sim.read().q / TICK) * TICK            # encoder ticks
        goal = ctrl.update(q)
        if dp.HOLD_CAL[0] <= td < dp.HOLD_CAL[1]:
            cal.append(ctrl.push_f + ctrl.bias)
        elif td >= dp.HOLD_CAL[1] and not calibrated:
            calibrated = True
            ctrl.calibrate(np.array(cal), factor=cal_factor, min_deg=min_deg)
        plan = np.where(ctrl.returning, goal, st["prev"] if st["prev"] is not None else goal)
        sim.ext_tau = push_profile(pushes, td)
        sim.command(send(goal, plan)); sim.step(DT)
        xs.append(np.degrees(ctrl.x[:5]).copy())
        if trace:
            tr.append((td, np.degrees(q[:5] - base[:5]), np.degrees(ctrl.x[:5]), ctrl.pushed[:5].copy()))
    xs = np.array(xs); tds = np.arange(n) * DT
    rows = []
    for t0, t1, j, a in pushes:
        m = (tds >= t0) & (tds < t1 + 0.3)
        give = float(np.max(np.sign(a) * xs[m, j]))
        after = np.flatnonzero((tds > t1) & (np.abs(xs[:, j]) < 1.0))
        back = float(tds[after[0]] - t1) if len(after) else np.inf
        k8 = min(np.searchsorted(tds, t1 + 7.5), n - 1)
        rows.append({"j": j, "a": a, "give": give, "back_s": back, "left_7s": float(abs(xs[k8, j]))})
    busy = np.zeros((n, 5), bool)
    for t0, t1, j, a in pushes:
        busy[(tds >= t0) & (tds < t1 + 7.5), :] = True
    on = tds >= dp.HOLD_CAL[1]
    false = np.array([np.max(np.abs(xs[on & ~busy[:, j], j]), initial=0) for j in range(5)])
    acc = np.diff(xs, 2, axis=0) / DT ** 2
    out = {"pushes": pushes, "rows": rows, "false": false, "jerk": float(np.percentile(np.abs(acc), 99.5)),
           "thr": np.degrees(ctrl.on[:5]).round(2)}
    if trace:
        out["trace"] = tr
    return out


def report(name, res):
    rows = [r for x in res for r in x["rows"]]
    print(f"\n== {name}: threshold (deg) {np.mean([x['thr'] for x in res], 0).round(2).tolist()}, "
          f"false move with nobody pushing max {np.max([x['false'] for x in res], 0).round(1).tolist()}, "
          f"goal jerk {np.mean([x['jerk'] for x in res]):.0f} deg/s^2")
    for j in range(5):
        rr = [r for r in rows if r["j"] == j]
        if not rr:
            continue
        moved = [r for r in rr if r["give"] >= 3]
        light = [r for r in rr if abs(r["a"]) < 0.25]
        backs = [r["back_s"] for r in moved]
        print(f"   {dp.JOINTS[j]:14s} lightest push that moved it >=3 deg: {min([abs(r['a']) for r in moved], default=np.nan):.2f} N m"
              f" | light (<0.25 N m) moved {sum(r['give'] >= 3 for r in light)}/{len(light)}"
              f" | back home in (median) {np.median(backs) if backs else np.nan:.1f} s"
              f" | still off after 7.5 s: {sum(r['left_7s'] > 1.5 for r in rr)}/{len(rr)}")


def _job(a):
    name, kw, s = a
    return name, rollout(kw["cfg"], s, servo_p=kw.get("servo_p", 8), cal_factor=kw.get("cal", 3.0),
                         lead=kw.get("lead", True))


if __name__ == "__main__":
    V = {
        "P8, on 0.5 deg, follow 10 (default)": {"cfg": {}},
        "P8, on 0.5, follow 10/s": {"cfg": {"follow_hz": 10.0}},
        "P8, on 0.5, follow 3/s": {"cfg": {"follow_hz": 3.0}},
        "P6, on 0.5": {"cfg": {}, "servo_p": 6},
    }
    seeds = range(500, 508)
    with Pool(4) as pool:
        res = pool.map(_job, [(n, kw, s) for n, kw in V.items() for s in seeds])
    for n in V:
        report(n, [r for m, r in res if m == n])
