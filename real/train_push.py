"""Train the push response in the MuJoCo sim, with the real arm's own noise (policy search / evolution strategy).

    python real/train_push.py --gens 40          # train, writes so101_sim/push_policy.json
    python real/train_push.py --eval             # compare today's setting with the trained one

Why: a push is read from the servo load minus what the arm should need with nobody touching. On the real
arm that leftover is never zero (stiction, model error), so every joint has a dead zone, and a light push
does not get through. The sim alone is too clean to tune this, so here the sim's load reading gets the
real leftover added, replayed from the real runs where nobody touched the arm (out-of-sample residuals of
the learned noise filter). On top, pushes of known strength (0.15 - 0.9 N m at the joint, 0.8 - 4 s) hit
random joints while the arm dances, and the sim's friction and bus delays are randomised per episode.

The "policy" is the push controller itself (so101_sim/controller.py), with 11 settings searched by an
evolution strategy: dead-zone factor and floor, soft knee, load filter, M/D/K/D_return scales, max speed,
and the new give-way assist (friction/back-EMF the servo needs while it yields, which made pushes feel
heavy). Score per episode:
  + for each push: how far the joint gave way, relative to a target that grows with the push
    (0.15 N m -> 6 deg, 0.3 -> 12, 0.6 -> 24, capped at 1),
  - false give-way with nobody pushing (anything over 1.5 deg), wobble events,
  - not getting back to the dance within 5 s after release, and goal accelerations (jerk).
Dead zones may only go down from today's (floor_mult <= 1, cal_factor <= 1.5): Dhevesh wants lighter pushes,
and the sim is a little harsher than the real arm. A small, readable controller is easier to trust on the real arm tomorrow than a neural network trained
on a sim, and it keeps every safety check of dance_push.py.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real"))
import dance_push as dp  # noqa: E402
from so101_sim import PRESETS, SO101Sim  # noqa: E402
from so101_sim.controller import AdmittanceConfig, GravityModel, PushAdmittance  # noqa: E402

DT = dp.DT
OUT = ROOT / "so101_sim" / "push_policy.json"
NOISE = ROOT / "so101_sim" / "real_noise.npz"
PUSH_START = 16.0

# name, low, high, today's value
PARAMS = [
    ("cal_factor", 0.6, 1.5, 1.3),
    ("floor_mult", 0.4, 1.0, 1.0),
    ("soft_knee", 0.0, 0.15, 0.04),
    ("load_filter_hz", 1.0, 10.0, 5.0),
    ("K_scale", 0.25, 2.0, 1.0),
    ("D_scale", 0.25, 2.0, 1.0),
    ("D_return_scale", 0.3, 2.0, 1.0),
    ("M_scale", 0.5, 3.0, 1.0),
    ("max_speed_deg", 30.0, 90.0, 60.0),
    ("assist_friction", 0.0, 0.9, 0.0),
    ("assist_emf", 0.0, 0.9, 0.0),
    ("speed_dz", 0.0, 1.0, 0.0),
]
TODAY = {n: v for n, _, _, v in PARAMS}


# ----------------------------------------------------------------------------- real noise
def curve_eval(curve, speed_deg):
    """Dead zone shape per joint: a + b*exp(-|v|/v0) (N m), v = planned speed in deg/s. curve: (5, 3)."""
    c = np.asarray(curve, float)
    return c[:, 0] + c[:, 1] * np.exp(-np.abs(speed_deg) / c[:, 2])


def fit_curve(R_lp, speed, target=0.99):
    """Fit a + b*exp(-v/v0) to the 99.5th percentile of |leftover| in plan-speed bins, then scale it so
    that `target` of the samples fall inside. The leftover is far bigger near the dance's turning points
    (plan speed ~0: stiction) than while the joint moves (pan 0.31 N m vs 0.10 at 4-8 deg/s)."""
    edges = np.r_[0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 30, 100]
    out = np.zeros((5, 3))
    for j in range(5):
        v, r = np.abs(speed[:, j]), np.abs(R_lp[:, j])
        cen, q, w = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (v >= lo) & (v < hi)
            if m.sum() >= 100:
                cen.append(np.median(v[m])); q.append(np.percentile(r[m], 99.5)); w.append(np.sqrt(m.sum()))
        cen, q, w = map(np.asarray, (cen, q, w))
        best = None
        for v0 in np.geomspace(0.3, 10, 40):
            A = np.c_[np.ones_like(cen), np.exp(-cen / v0)] * w[:, None]
            ab, *_ = np.linalg.lstsq(A, q * w, rcond=None)
            ab = np.maximum(ab, [0.03, 0.0])
            err = np.sum((w * (ab[0] + ab[1] * np.exp(-cen / v0) - q)) ** 2)
            if best is None or err < best[0]:
                best = (err, ab[0], ab[1], v0)
        _, a_, b_, v0 = best
        shape = a_ + b_ * np.exp(-v / v0)
        k = np.percentile(r / shape, 100 * target)       # scale so `target` of the samples are inside
        out[j] = [a_ * k, b_ * k, v0]
    return out


def build_noise(logs, out=NOISE):
    """Out-of-sample leftover (N m) of the learned noise filter on each real log, leave-one-run-out,
    on the stretches where nobody touched the arm. Saved as contiguous segments, with the planned
    speed at each sample and the fitted speed-dependent dead-zone curve."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    import learn_noise as L
    runs = []
    for f in logs:
        X, y, quiet, _ = L.load_run(Path(f))
        runs.append((X, y, quiet))
    segs, spd, lp = [], [], []
    for k, (X, y, q) in enumerate(runs):
        others = [r for i, r in enumerate(runs) if i != k]
        Xt = np.vstack([r[0][r[2]] for r in others]); yt = np.vstack([r[1][r[2]] for r in others])
        R = np.zeros((len(X), 5))
        for j in range(5):
            m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                              l2_regularization=1.0, random_state=0).fit(Xt, yt[:, j])
            R[:, j] = m.predict(X) - y[:, j]
        R -= np.median(R[q], 0)                    # the controller removes the steady bias itself
        Rl = np.array([L.lowpass(R[:, j], 5.0) for j in range(5)]).T
        v = np.degrees(X[:, 10:15])                # planned speed (feature columns 10-14), deg/s
        edges = np.flatnonzero(np.diff(np.r_[0, q.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a >= 150:                       # contiguous quiet stretches of >= 3 s
                segs.append(R[a:b]); spd.append(v[a:b]); lp.append(Rl[a + 20:b])
        print(f"{Path(logs[k]).name}: {q.sum()} quiet samples", flush=True)
    flat, fs = np.vstack(segs), np.vstack(spd)
    Rl = np.vstack(lp); sl = np.vstack([s[20:] for s in spd])
    p99 = np.percentile(np.abs(Rl), 99, axis=0)
    curve = fit_curve(Rl, sl)
    inside = (np.abs(Rl) <= curve_eval(curve, sl)).mean(0)
    np.savez(out, lengths=np.array([len(s) for s in segs]), data=flat, speed=fs, p99=p99, curve=curve)
    print(f"wrote {out}: {len(segs)} segments, {len(flat) * DT:.0f} s")
    print(f"  constant dead zone (p99, 5 Hz):  {p99.round(3)}")
    print(f"  speed-aware dead zone: at a turning point {curve_eval(curve, np.zeros(5)).round(3)}, "
          f"moving 5 deg/s {curve_eval(curve, np.full(5, 5.0)).round(3)}, average {np.mean(curve_eval(curve, sl), 0).round(3)}"
          f" (samples inside {inside.round(3)})")


# The replay is leave-one-run-out: for each real run, the filter is trained on the other runs, so its
# leftover is what a new run (tomorrow's) will see. That is the level used, x0.85 - 1.15 per episode.
# The real leftover is large where the real dance turned round and small where it moved. The sim dances
# a different path, so the replay is divided by the curve at the real planned speed and multiplied by
# the curve at the sim's planned speed: same character in time, noise peaks where the sim turns round.
class NoiseReplay:
    def __init__(self, path=NOISE):
        z = np.load(path)
        self.p99 = z["p99"]
        self.curve = z["curve"]
        cuts = np.cumsum(z["lengths"])[:-1]
        unit = z["data"] / curve_eval(self.curve, z["speed"])
        self.segs = np.split(unit, cuts)

    def sample(self, rng, n, scale):
        """Unit noise (multiply by the curve at the planned speed to get N m)."""
        out, blend = [], 10
        while sum(len(s) for s in out) < n + blend:
            s = self.segs[rng.integers(len(self.segs))]
            a = rng.integers(0, max(1, len(s) - 150))
            s = s[a:].copy()
            if out:  # crossfade over 0.2 s so a join is not a step
                w = np.linspace(0, 1, blend)[:, None]
                s[:blend] = (1 - w) * out[-1][-blend:] + w * s[:blend]
                out[-1] = out[-1][:-blend]
            out.append(s)
        return scale * np.vstack(out)[:n]


# ----------------------------------------------------------------------------- sim with joint pushes
class PushSim(SO101Sim):
    """SO101Sim with a push applied directly as a joint torque (N m), like a hand on one link."""

    ext_tau = None
    hand_b = np.zeros(6)   # a hand is not a pure force: it damps the link it is on (N m s/rad)

    def step(self, duration):
        nsteps = max(1, int(round(duration / self.m.opt.timestep)))
        for _ in range(nsteps):
            while self._cmd_queue and self._cmd_queue[0][0] <= self.d.time + 1e-12:
                self.goal = self._cmd_queue.popleft()[1]
            q = self.d.qpos[self.qadr]
            qd = self.d.qvel[self.dofs]
            self.d.ctrl[:] = self.servo.step(self.goal, q, qd, self.m.opt.timestep)
            self.d.qfrc_applied[:] = 0
            if self.ext_tau is not None:
                self.d.qfrc_applied[self.dofs] += self.ext_tau - self.hand_b * (self.ext_tau != 0) * qd
            mujoco.mj_step(self.m, self.d)
            self._record()


def schedule(rng, t_end):
    """Pushes: (t0, t1, joint, amplitude N m). At least 5 s of nobody touching between pushes."""
    out, t = [], PUSH_START + rng.uniform(0, 2)
    while True:
        dur = rng.uniform(0.8, 4.0)
        if t + dur + 5 > t_end - dp.FADE:
            break
        amp = np.exp(rng.uniform(np.log(0.15), np.log(0.9))) * rng.choice([-1, 1])
        out.append((t, t + dur, int(rng.integers(0, 5)), amp))
        t += dur + rng.uniform(5.0, 7.0)
    return out


def push_profile(pushes, td, ramp=0.15):
    tau = np.zeros(6)
    for t0, t1, j, a in pushes:
        if t0 <= td < t1:
            tau[j] += a * min(1.0, (td - t0) / ramp, (t1 - td) / ramp)
    return tau


def make_cfg(th, noise_p99):
    """Exactly the config dance_push.py builds on the real arm for this policy (minus the old linear
    correction, which the learned filter replaces there and the sim does not need)."""
    c = dp.controller_cfg(True, th)
    c.correction = None
    return c


# ----------------------------------------------------------------------------- one episode
def rollout(th, seed, seconds=64.0, pushes=None, noise=True, record=False):
    rng = np.random.default_rng(seed)
    replay = NoiseReplay()
    p0 = PRESETS["my_arm"]
    kp = p0.arr("kp_duty").copy()
    kp[:5] *= dp.SERVO_P / dp.SERVO_P_FACTORY
    fr = p0.arr("frictionloss") * rng.uniform(0.8, 1.25, 6)
    p = dataclasses.replace(p0, kp_duty=list(kp), a_max=[dp.ACC_RAD] * 6, frictionloss=list(fr), load_noise=0.0,
                            cmd_delay=float(rng.uniform(0.02, 0.04)), obs_delay=float(rng.uniform(0.01, 0.03)))
    sim = PushSim(p, seed=seed)
    sim.hand_b = np.full(6, rng.uniform(0.02, 0.15))
    base = np.radians(dp.WORK_DEG)
    sim.reset(base)
    t_end = seconds + 2 * dp.FADE
    n = int(t_end / DT) + 1
    R = replay.sample(rng, n, rng.uniform(0.85, 1.15)) if noise else np.zeros((n, 5))
    pushes = schedule(rng, t_end) if pushes is None else pushes
    tf = p0.arr("tau_full_duty")
    cfg = make_cfg(th, replay.p99)
    ctrl = PushAdmittance(base, tf, load_sign=p0.load_sign, cfg=cfg, dt=DT)
    gm = ctrl.grav
    stiff = p0.arr("kp_duty") * tf * dp.SERVO_P / dp.SERVO_P_FACTORY
    fric = np.asarray(AdmittanceConfig().friction)
    lead_max = fric / np.maximum(stiff, 1e-6) * dp.FRICTION_LEAD
    lead = {"prev": None, "v": np.zeros(6)}

    def send(goal, plan):
        off = np.clip(gm.torque(goal) / stiff, -dp.SAG_MAX, dp.SAG_MAX)
        off[5] = 0
        if lead["prev"] is not None:
            lead["v"] += 0.2 * ((plan - lead["prev"]) / DT - lead["v"])
        lead["prev"] = plan.copy()
        lo = lead_max * np.tanh(lead["v"] / np.radians(dp.LEAD_V0_DEG))
        lo[5] = 0
        return goal + off + lo

    for _ in range(int(1.5 / DT)):  # settle at the work pose
        sim.command(send(base, base)); sim.step(DT)
    cal, cal_v, calibrated, wob_events, wob_log = [], [], False, 0, []
    dz = dp.DeadZone(th, None, curve=replay.curve, floor=replay.p99)
    flips = [[] for _ in range(6)]; sgn0 = np.zeros(6); x_at = np.zeros(6); until = np.zeros(6)
    xs, gs, tds = [], [], []
    for k in range(n):
        td = k * DT
        ref, ref_v, ref_a = dp.dance(td, t_end, base)
        st = sim.read()
        load = sim.read_registers()["Present_Load"].astype(float)
        noise_k = R[k] * curve_eval(replay.curve, np.degrees(ref_v[:5]))
        load[:5] -= p0.load_sign * noise_k / tf[:5] * 1000.0
        goal = ctrl.update(st.q, load, home=ref, home_vel=ref_v, home_acc=ref_a)
        if dp.CAL_START <= td < dp.CAL_END:
            cal.append(ctrl.push_f.copy()); cal_v.append(np.degrees(ref_v[:5]))
        elif td >= dp.CAL_END and not calibrated:
            calibrated = True
            dz.calibrate(np.array(cal), np.array(cal_v), ctrl)
        if calibrated:
            dz.update(ctrl, ref_v)
        # wobble guard, as in dance_push.py
        xd = np.degrees(ctrl.x); sg = np.sign(ctrl.v)
        flip = (sg != 0) & (sg != sgn0) & (np.abs(xd - x_at) > dp.WOBBLE_DEG)
        for i in np.flatnonzero(flip):
            flips[i] = [t for t in flips[i] if td - t < dp.WOBBLE_WINDOW] + [td]; x_at[i] = xd[i]
        sgn0 = np.where(sg != 0, sg, sgn0)
        shake = np.array([len(f) >= dp.WOBBLE_FLIPS for f in flips]) & ctrl.active & ~ctrl.mute
        if shake.any():
            wob_events += 1
            wob_log.append((round(td, 1), [dp.JOINTS[i] for i in np.flatnonzero(shake)]))
            until = np.where(shake, td + dp.WOBBLE_HOLD, until)
            for i in np.flatnonzero(shake):
                flips[i] = []
        ctrl.mute = td < until
        sim.ext_tau = push_profile(pushes, td)
        sim.command(send(goal, ref)); sim.step(DT)
        xs.append(np.degrees(ctrl.x[:5]).copy()); gs.append(goal[:5].copy()); tds.append(td)
    xs, gs, tds = np.array(xs), np.array(gs), np.array(tds)
    out = score(xs, gs, tds, pushes, wob_events, record)
    if record:
        out["wobble_at"] = wob_log
    return out


def target_deg(a):
    return min(40.0 * abs(a), 30.0)


def score(xs, gs, tds, pushes, wob, record=False):
    # While any joint is pushed (and 5 s after), all joints count as busy: pushing one link also loads the
    # others, on the real arm too. Their motion then gets a milder penalty (cross).
    busy = np.zeros((len(tds), 5), bool)
    pushed = np.zeros((len(tds), 5), bool)
    gains, rets, rows = [], [], []
    for t0, t1, j, a in pushes:
        m = (tds >= t0) & (tds < t1 + 0.5)
        give = np.max(np.sign(a) * xs[m, j]) if m.any() else 0.0
        gains.append(np.clip(give / target_deg(a), -1, 1))
        after = np.flatnonzero((tds >= t1) & (np.abs(xs[:, j]) < 1.0))
        t_back = tds[after[0]] if len(after) else tds[-1]
        t_back = min(t_back, t1 + 15)
        busy[(tds >= t0) & (tds < t_back + 1), :] = True
        pushed[(tds >= t0) & (tds < t_back + 1), j] = True
        k = np.searchsorted(tds, t1 + 5)
        back = abs(xs[min(k, len(tds) - 1), j])
        rets.append(t_back - t1)
        rows.append({"joint": dp.JOINTS[j], "push_Nm": round(float(a), 3), "secs": round(t1 - t0, 1),
                     "give_deg": round(float(give), 1), "left_after_5s_deg": round(float(back), 1),
                     "back_in_s": round(float(t_back - t1), 1)})
    on = tds >= dp.CAL_END
    false = np.array([np.max(np.abs(xs[on & ~busy[:, j], j]), initial=0) for j in range(5)])
    cross = np.array([np.max(np.abs(xs[busy[:, j] & ~pushed[:, j], j]), initial=0) for j in range(5)])
    # staircase while pushed (move, stall, move: the "jerky" feel): 2nd difference of the pushed joint's give-way
    stair = []
    for t0, t1, j, a in pushes:
        m = (tds >= t0) & (tds < t1)
        if m.sum() > 5:
            stair.append(np.percentile(np.abs(np.diff(xs[m, j], 2)) / DT ** 2, 95))
    stair = float(np.mean(stair)) if stair else 0.0
    acc = np.diff(np.degrees(gs), 2, axis=0) / DT ** 2
    jerk = float(np.percentile(np.abs(acc[on[2:]]), 99.5))
    s = ((np.mean(gains) if gains else 0.0) - 0.15 * np.sum(np.maximum(cross - 5.0, 0)) - 0.4 * np.sum(np.maximum(false - 1.5, 0)) - 0.5 * wob
         - 0.05 * np.sum(np.maximum(np.array(rets) - 8.0, 0)) - 0.0005 * jerk - 0.0003 * stair)
    out = {"score": float(s), "give_ratio": float(np.mean(gains)) if gains else 0.0,
           "false_deg": false.round(2).tolist(), "cross_deg": cross.round(1).tolist(),
           "wobble": wob, "jerk_deg_s2": round(jerk, 0), "stair_deg_s2": round(stair, 0)}
    if record:
        out["pushes"] = rows
    return out


# ----------------------------------------------------------------------------- evolution strategy
def to_theta(u):
    return {n: lo + (hi - lo) * float(np.clip(x, 0, 1)) for (n, lo, hi, _), x in zip(PARAMS, u)}


def to_u(th):
    return np.array([(th[n] - lo) / (hi - lo) if hi > lo else 0.0 for n, lo, hi, _ in PARAMS])


def _job(args):
    u, seed = args
    return rollout(to_theta(u), seed)["score"]


def train(gens, pop, eps, workers, seed=0, start=None):
    rng = np.random.default_rng(seed)
    mean = to_u({**TODAY, **(start or {})})
    sigma = np.full(len(PARAMS), 0.12)
    best = (-1e9, mean.copy())
    hist = []
    with Pool(workers) as pool:
        for g in range(gens):
            seeds = list(rng.integers(0, 1 << 30, eps))
            half = rng.standard_normal((pop // 2, len(PARAMS)))
            eps_ = np.vstack([half, -half])                       # antithetic pairs
            cand = np.clip(mean + sigma * eps_, 0, 1)
            jobs = [(c, s) for c in np.vstack([mean[None], cand]) for s in seeds]
            sc = np.array(pool.map(_job, jobs)).reshape(len(cand) + 1, eps).mean(1)
            m_score, sc = sc[0], sc[1:]
            if m_score > best[0]:
                best = (m_score, mean.copy())
            order = np.argsort(-sc)
            mu = pop // 4
            w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum()
            top = eps_[order[:mu]]
            mean = np.clip(mean + sigma * (w @ top), 0, 1)
            sigma = np.clip(0.8 * sigma + 0.2 * sigma * np.sqrt((w @ top ** 2)), 0.02, 0.25)
            hist.append(float(m_score))
            print(f"gen {g:3d}  mean-policy score {m_score:+.3f}  best candidate {sc.max():+.3f}  "
                  f"sigma {sigma.mean():.3f}", flush=True)
            OUT.write_text(json.dumps({"params": to_theta(best[1]), "score": best[0], "history": hist,
                                       "note": "best mean policy so far (train_push.py)"}, indent=2))
    return to_theta(best[1])


def evaluate(th_list, seeds, workers):
    with Pool(workers) as pool:
        for name, th in th_list:
            res = pool.starmap(rollout, [(th, s, 64.0, None, True, True) for s in seeds])
            rows = [r for x in res for r in x["pushes"]]
            print(f"\n== {name}: score {np.mean([r['score'] for r in res]):+.3f}, "
                  f"give ratio {np.mean([r['give_ratio'] for r in res]):.2f}, wobble {sum(r['wobble'] for r in res)}, "
                  f"false give-way max (deg) {np.max([r['false_deg'] for r in res], 0).tolist()}, "
                  f"jerk p99.5 {np.mean([r['jerk_deg_s2'] for r in res]):.0f} deg/s^2")
            for j in dp.JOINTS[:5]:
                rr = [r for r in rows if r["joint"] == j]
                light = [r for r in rr if abs(r["push_Nm"]) < 0.3]
                moved = [r for r in rr if r["give_deg"] >= 3]
                lightest = min([abs(r["push_Nm"]) for r in moved], default=float("nan"))
                print(f"   {j:14s} pushes {len(rr):2d}  light (<0.3 N m) that gave >=3 deg: "
                      f"{sum(r['give_deg'] >= 3 for r in light)}/{len(light)}   lightest that moved it: {lightest:.2f} N m"
                      f"   mean give per N m: {np.mean([r['give_deg'] / abs(r['push_Nm']) for r in rr]):.0f} deg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise-from", nargs="*", help="real logs: rebuild so101_sim/real_noise.npz first")
    ap.add_argument("--gens", type=int, default=0)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--eps", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--fix", default="", help="e.g. speed_dz=1,assist_emf=0: hold these settings fixed")
    ap.add_argument("--start", default="", help="e.g. floor_mult=0.8: start the search here")
    a = ap.parse_args()
    parse = lambda txt: {k: float(v) for k, v in (kv.split("=") for kv in txt.split(",") if kv)}
    fixed = parse(a.fix)
    for i, (n, lo, hi, d) in enumerate(PARAMS):
        if n in fixed:
            PARAMS[i] = (n, fixed[n], fixed[n], d)
    if a.noise_from:
        build_noise(a.noise_from)
    if a.gens:
        t = time.time()
        th = train(a.gens, a.pop, a.eps, a.workers, start={**parse(a.start), **fixed})
        print(f"trained in {(time.time() - t) / 60:.0f} min:", json.dumps({k: round(v, 3) for k, v in th.items()}))
    if a.eval:
        seeds = list(range(1000, 1012))
        cands = [("today's setting", TODAY)]
        if OUT.exists():
            cands.append(("trained", json.loads(OUT.read_text())["params"]))
        evaluate(cands, seeds, a.workers)


if __name__ == "__main__":
    main()
