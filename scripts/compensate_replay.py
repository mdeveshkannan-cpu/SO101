"""What the arm would have done with delay compensation ON, worked out in the sim from a real run's log.

    python scripts\\compensate_replay.py results\\teleop_real_XXXX.csv               # sweep lead 0..0.6 s, keep the best
    python scripts\\compensate_replay.py results\\teleop_real_XXXX.csv --lead 0.3    # one value

The log holds your hand target every 20 ms. It goes through the same chain the real arm used
(trained smoothing, speed + accel caps, IK inside the servo limits, joint speed cap, tip speed
guard, MuJoCo safety check) but with lead_s > 0: the arm aims where your hand will be. A MuJoCo
copy of your arm follows those goals. lead 0 must reproduce the real goals (printed as a check).

Writes <log>_comp.npz (t, goal/sim joint angles for lead 0 and the chosen lead, lags) for
replay_teleop_run.py. Nothing here talks to the arm.
"""

from __future__ import annotations

import argparse
import math
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "scripts", ROOT / "real"):
    sys.path.insert(0, str(p))
import hand_teleop_real as H  # noqa: E402
from so101_sim import SO101Sim  # noqa: E402
from sysid_run import JOINTS, load_map, to_rad  # noqa: E402

DT = 0.02


def make_runner(tmp_dir):
    """The real-run Runner on a fake arm (same clamp, reach map, IK limits, checker); log goes to tmp_dir."""
    clock = types.SimpleNamespace(perf_counter=lambda: 0.0, time=lambda: 0.0, sleep=lambda s: None,
                                  strftime=lambda f: str(Path(tmp_dir) / "comp_scratch.csv"))
    real_time, H.time = H.time, clock
    try:
        got = {}

        class Grab:
            def __init__(self, a):
                got["a"] = a

            def run(self):
                pass

        keep, H.Runner = H.Runner, Grab
        argv, sys.argv = sys.argv, ["x", "--fake-arm"]
        try:
            H.main()
        finally:
            H.Runner, sys.argv = keep, argv
        r = H.Runner(got["a"])
    finally:
        H.time = real_time
    r.f.close()
    return r


def drive(r, q0, cmd0, rows, lead, sim_preset="my_arm"):
    """Replay logged hand targets through the arm chain with lead_s = lead. Returns goal + sim angles."""
    tele, c = r.tele, r.tele.cfg
    s = tele.s
    s.q_goal, s.cmd = q0.copy(), cmd0.copy()
    tele.shape_pos.reset(cmd0)
    tele.ik.q = q0[:4].copy()
    lead_v, prev = np.zeros(3), None
    last_move = -1e9
    sim = SO101Sim(sim_preset)
    sim.reset(q0)
    sim.command(q0)
    goals, sims, blocked = [], [], 0
    last_safe = q0.copy()
    for k, (t, target, tracking, roll, closed) in enumerate(rows):
        if prev is not None and np.linalg.norm(target - prev) > 1e-5:
            last_move = t
        tv = (target - prev) / DT if prev is not None else np.zeros(3)
        prev = target.copy()
        a = 1.0 - math.exp(-2 * math.pi * c.lead_cutoff * DT)
        lead_v = lead_v + a * (tv - lead_v)
        following = tracking and t - last_move < c.still_settle_s
        aim = tele.clamp(target + lead * lead_v) if (lead > 0 and following) else target
        s.cmd = tele.clamp(tele.shape_pos(aim, DT))
        q_ik, _ = tele.ik.solve(s.cmd, tele.pitch_for(s.cmd[2]), roll)
        want = np.append(q_ik, closed)
        step = np.append(np.full(5, c.max_joint_speed), c.max_gripper_speed) * DT
        dq = np.clip(want - s.q_goal, -step, step)
        p_now = tele.ik.fk(s.q_goal[:4], s.q_goal[4])[0]
        for _ in range(3):
            d = np.linalg.norm(tele.ik.fk(s.q_goal[:4] + dq[:4], s.q_goal[4])[0] - p_now)
            if d <= c.max_speed * DT * 1.02:
                break
            dq[:5] *= c.max_speed * DT / d
        s.q_goal = s.q_goal + dq
        q = s.q_goal.copy()
        if k % 2 == 0 and r.check.problems(q):       # same MuJoCo safety check as the real run
            blocked += 1
            q = last_safe.copy()
            s.q_goal = last_safe.copy()
            tele.ik.q = last_safe[:4].copy()
        else:
            last_safe = q.copy()
        sim.command(q)
        sim.step(DT)
        goals.append(q)
        sims.append(sim.read().q.copy())
    return np.array(goals), np.array(sims), blocked


def lag_ms(hand, tip):
    """Time shift (ms) that best lines the arm path up with the hand path (smallest mean distance)."""
    best, arg = 1e9, 0
    for k in range(0, int(2.0 / DT)):
        e = float(np.mean(np.linalg.norm(tip[k:] - hand[: len(hand) - k], axis=1)))
        if e < best:
            best, arg = e, k
    return arg * DT * 1000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--lead", type=float, help="seconds; default: sweep and keep the best")
    ap.add_argument("--accel", type=float, help="m/s^2, override the trained accel (max 0.5, the safety cap)")
    ap.add_argument("--gain", type=float, help="1/s, override the trained follow gain (max 4)")
    ap.add_argument("--start", type=float, default=0.0, help="seconds into the run (for quick tests)")
    ap.add_argument("--end", type=float, default=0.0)
    a = ap.parse_args()
    csv = Path(a.csv)
    d = pd.read_csv(csv, low_memory=False)
    d = d[d["t"].diff().fillna(1) > 0].reset_index(drop=True)
    jmap = load_map()
    t = d["t"].to_numpy(float)
    goal = np.array([to_rad(x, jmap) for x in d[[f"goal_{j}" for j in JOINTS]].to_numpy(int)])
    tele_rows = np.where(d["phase"].to_numpy(str) == "teleop")[0]
    t0, t1 = t[tele_rows[0]] + a.start, (t[tele_rows[-1]] if a.end <= 0 else t[tele_rows[0]] + a.end)
    tu = np.arange(t0, t1, DT)
    ix = lambda col: np.interp(tu, t, d[col].to_numpy(float))  # noqa: E731
    target = np.stack([ix("tx"), ix("ty"), ix("tz")], 1)
    tracking = ix("tracking") > 0.5
    g_log = np.stack([np.interp(tu, t, goal[:, i]) for i in range(6)], 1)
    rows = [(tt, target[k], bool(tracking[k]), g_log[k, 4], g_log[k, 5]) for k, tt in enumerate(tu)]

    tmp = Path(__file__).resolve().parent.parent / "results"
    import tempfile
    tmp = tempfile.mkdtemp()
    r = make_runner(tmp)
    c = r.tele.cfg
    if a.accel:
        c.max_accel = min(a.accel, 0.5)
    if a.gain:
        c.follow_gain = min(a.gain, 4.0)
    r.tele.shape_pos.amax, r.tele.shape_pos.k = c.max_accel, c.follow_gain
    print(f"smoothing used: accel {c.max_accel:.2f} m/s^2, follow gain {c.follow_gain:.1f} 1/s, speed cap {c.max_speed:.3f} m/s")
    q0 = g_log[0].copy()
    cmd0 = r.tele.ik.fk(q0[:4], q0[4])[0]
    fk = lambda Q: np.array([r.tele.ik.fk(q[:4], q[4])[0] for q in Q])  # noqa: E731
    tip_hand = target

    def score(lead):
        g, sm, nb = drive(r, q0, cmd0, rows, lead)
        tip = fk(sm)
        err = np.linalg.norm(tip - tip_hand, axis=1)[tracking]
        lag = lag_ms(tip_hand, tip)
        return g, sm, nb, float(np.mean(err)), lag

    g0, s0, nb0, e0, l0 = score(0.0)
    check = np.degrees(np.abs(g0 - g_log)[:, :4]).max(0)
    print(f"check, lead 0 vs the real goals: median {np.degrees(np.median(np.abs(g0 - g_log)[:, :4])):.2f} deg, "
          f"max per joint {check.round(1).tolist()} deg")
    print(f"lead 0.00 s: sim arm {l0:.0f} ms behind your hand, mean distance {e0*100:.2f} cm, blocked {nb0}")
    leads = [a.lead] if a.lead is not None else [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    best = None
    for L in leads:
        g, sm, nb, e, lg = score(L)
        print(f"lead {L:.2f} s: sim arm {lg:.0f} ms behind your hand, mean distance {e*100:.2f} cm, blocked {nb}")
        if best is None or e < best[3]:
            best = (L, g, sm, e, lg, nb)
    L, g, sm, e, lg, nb = best
    tip_s = fk(sm)
    speed = np.linalg.norm(np.diff(tip_s, axis=0), axis=1) / DT
    print(f"chosen lead {L:.2f} s: delay {l0:.0f} -> {lg:.0f} ms, distance {e0*100:.2f} -> {e*100:.2f} cm, "
          f"blocked {nb}, tip speed max {speed.max()*100:.1f} cm/s (cap {r.tele.cfg.max_speed*100:.1f})")
    out = csv.with_name(csv.stem + ("_comp_fast.npz" if (a.accel or a.gain) else "_comp.npz"))
    if a.start or a.end:
        out = Path(tmp) / out.name
    np.savez(out, t=tu, goal0=g0, sim0=s0, goal_comp=g, sim_comp=sm, lead=L, accel=c.max_accel, gain=c.follow_gain,
             lag0=l0, lag_comp=lg, err0=e0, err_comp=e)
    print("saved", out)


if __name__ == "__main__":
    main()
