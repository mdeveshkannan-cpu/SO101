"""100 SO-101s, each fed a different risky hand motion. Train the smoothing to stay safe in all of them.

    python scripts\\train_safety.py                 # 100 scenarios, train, screenshots
    python scripts\\train_safety.py --gens 10 --pop 16
    python scripts\\train_safety.py --eval-only     # just score + screenshot the current settings

Scenarios (scripts/safety_scenarios.py): 10 rows of 10 arms. Row = kind, column = how extreme.
    fast_jerk, tremor, sudden_stop, table_dive, dropout, out_of_reach, fast_roll,
    grip_flicker, depth_noise, shake
Every arm runs the full pipeline (filter -> speed/accel shaper -> workspace clamp -> IK ->
STS3215 servo model fitted to your arm), and every arm also gets its own version of the real-arm
problems from the push/hold project (see real_arm_params): P16 vs P32, weak/unknown holding
torque, 12 V sag, shoulder_pan stiction, dead zone, slow bus, dropped writes, a block in the gripper.
Safety checks per arm (a fail = red), the first five plus the real-arm abort rules:
    tip speed      <= 0.13 m/s           (cap 0.12 + servo overshoot)
    tip accel p99  <= 2.0 m/s^2
    jaws           >= 3 mm above the table, all the time
    joints         >= 0.02 rad inside every limit
    gripper        <= 4 switches in 4 s  (no chattering)
    overload       Present_Load > 85 % for < 0.3 s   (real abort rule)
    tracking       goal - present <= 25 deg          (real abort rule)
    singularity    smallest Jacobian singular value >= 0.05 (real safety model)
Score (lower = better) = lag behind the hand + shaking + jerk + 25 per failed check.
Training: evolution strategy over the smoothing knobs (train_smooth.KNOBS), each candidate
scored on 4 scenarios of every kind; the final settings are checked on all 100.
The speed/accel caps are hard upper bounds, training can only make the arm gentler.

Outputs in results\\: safety100_before.png, safety100_after.png, safety100_closeup.png,
safety100_curve.png, safety100_report.md; settings in so101_sim\\smooth_policy.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from so101_sim import SO101Sim  # noqa: E402
from so101_sim.teleop import HandObs, HandTeleop, TeleopConfig  # noqa: E402
import safety_scenarios as S  # noqa: E402
import train_smooth as TS  # noqa: E402

DT = 0.02
LIMITS = {"speed": 0.13, "accel": 2.0, "clear": 0.003, "margin": 0.02, "toggles": 4,
          "overload_s": 0.3, "track_deg": 25.0, "sigma": 0.05}
# from real/sysid_run.py, the abort rules of the real-arm scripts
ABORT_LOAD = 850          # Present_Load (85 % duty) held for overload_s = abort on the real arm


def real_arm_params(idx: int):
    """The servo model fitted to YOUR arm (my_arm.json), shaken the way the real arm surprised us.

    Each of the 100 arms gets its own copy, harsher in the right-hand columns:
      P gain 16 instead of 32 on some runs (kp x0.5..1.1), weaker holding torque than the
      3.43 N*m guess (tau_limit 2.4..3.43, never measured), 12 V sag (full-duty torque x0.85..1),
      stiction on shoulder_pan (stick-slip seen in sysid, friction up to x2.5) and more friction
      elsewhere, 1-3 tick firmware dead zone, slower USB bus (10-40 ms command delay),
      dropped writes (0-3 %), and a 0-50 g block in the gripper.
    """
    from so101_sim.params import PRESETS
    rng = np.random.default_rng(5000 + idx)
    sev = (idx % S.N_VAR) / (S.N_VAR - 1)
    p = PRESETS["my_arm"]
    u = lambda a, b: a + (b - a) * rng.random() * (0.3 + 0.7 * sev)     # noqa: E731
    fric = p.arr("frictionloss") * (1 + u(0, 0.6))
    fric[0] *= 1 + u(0, 1.5)
    q = p.replace(
        kp_duty=p.arr("kp_duty") * (1.1 - u(0, 0.6)),
        tau_limit=3.43 - u(0, 1.03),
        tau_full_duty=p.arr("tau_full_duty") * (1 - u(0, 0.15)),
        frictionloss=fric,
        deadband=(1 + round(u(0, 2))) * 2 * np.pi / 4096,
        cmd_delay=0.01 + u(0, 0.03),
        obs_delay=0.005 + u(0, 0.015),
        armature=p.arr("armature") * (1 + u(0, 0.3)),
    )
    return q, {"drop": u(0, 0.03), "payload": u(0, 0.05), "seed": 7000 + idx}
JAW_BODIES = ("gripper", "moving_jaw_so101_v1")


def intent(rows, cfg):
    """Where the hand points (unclamped), on the 50 Hz grid. For the white dots and the lag score."""
    tele = HandTeleop(cfg)
    ok = ~np.isnan(rows[:, 1])
    first = rows[ok][0]
    hv0 = tele.hand_vec(HandObs(*first[:7]))
    raw = np.array([np.array(cfg.start_target) + tele.hand_vec(HandObs(*r[:7])) - hv0 for r in rows[ok]])
    g = np.arange(0, S.DUR, DT)
    path = np.stack([np.interp(g, rows[ok, 0], raw[:, k]) for k in range(3)], 1)
    return TS.zero_phase(path, 1.5, DT)


def rollout(cfg: TeleopConfig, rows, idx: int | None = None):
    tele = HandTeleop(cfg)
    if idx is None:
        sim, extra = SO101Sim("my_arm"), {"drop": 0.0, "payload": 0.0, "seed": 0}
    else:
        params, extra = real_arm_params(idx)
        sim = SO101Sim(params)
    m = sim.m
    m.body_mass[m.body("gripper").id] += extra["payload"]
    drop_rng = np.random.default_rng(extra["seed"])
    sim.reset(tele.s.q_goal)
    site = m.site("gripperframe").id
    jp = np.zeros((3, m.nv))
    jaw_geoms = [g for g in range(m.ngeom) if m.geom_group[g] == 3 and
                 m.body(m.geom_bodyid[g]).name in JAW_BODIES]
    lo = m.jnt_range[sim.jids, 0]
    hi = m.jnt_range[sim.jids, 1]
    g = np.arange(0, S.DUR, DT)
    i = 0
    tips, qs, clear, margin, toggles = [], [], [], [], 0
    over_t = np.zeros(6)
    worst = {"overload_s": 0.0, "track_deg": 0.0, "sigma": 1.0}
    prev_closed = tele.s.gripper_closed
    for t in g:
        while i + 1 < len(rows) and rows[i + 1, 0] <= t:
            i += 1
        r = rows[i]
        obs = None if np.isnan(r[1]) else HandObs(t, *map(float, r[1:7]))
        q = tele.update(obs, t)
        toggles += tele.s.gripper_closed != prev_closed
        prev_closed = tele.s.gripper_closed
        if drop_rng.random() >= extra["drop"]:      # a lost USB write keeps the old goal
            sim.command(q)
        sim.step(DT)
        qq = sim.d.qpos[sim.qadr].copy()
        st = sim.read()
        over_t = np.where(np.abs(st.load) > ABORT_LOAD, over_t + DT, 0.0)
        worst["overload_s"] = max(worst["overload_s"], float(over_t[:5].max()))
        worst["track_deg"] = max(worst["track_deg"], float(np.degrees(np.abs(sim.goal[:5] - st.q[:5]).max())))
        if len(tips) % 5 == 0:
            mujoco.mj_jacSite(m, sim.d, jp, None, site)
            worst["sigma"] = min(worst["sigma"], float(np.linalg.svd(jp[:, sim.dofs[:4]], compute_uv=False)[-1]))
        tips.append(sim.site_pos())
        qs.append(qq)
        zs = [sim.d.geom_xpos[k][2] - m.geom_rbound[k] * 0 - _half_height(m, sim.d, k) for k in jaw_geoms]
        clear.append(min(zs))
        margin.append(min(np.min(qq[:5] - lo[:5]), np.min(hi[:5] - qq[:5])))
    return np.array(tips), np.array(qs), np.array(clear), np.array(margin), toggles, worst


def _half_height(m, d, k):
    """Lowest point of a box/sphere geom below its centre, in world z."""
    if m.geom_type[k] == mujoco.mjtGeom.mjGEOM_SPHERE:
        return m.geom_size[k][0]
    if m.geom_type[k] == mujoco.mjtGeom.mjGEOM_BOX:
        R = d.geom_xmat[k].reshape(3, 3)
        return float(np.abs(R[2]) @ m.geom_size[k])
    return m.geom_rbound[k]


def judge(tips, clear, margin, toggles, worst, ideal):
    v = np.diff(tips, axis=0) / DT
    sp = np.linalg.norm(v, axis=1)
    vs = TS.zero_phase(v, 8.0, DT)                       # accel from lightly smoothed speed
    acc = np.linalg.norm(np.diff(vs, axis=0) / DT, axis=1)
    m = {
        "speed": float(sp.max()),
        "accel": float(np.percentile(acc, 99)),
        "clear": float(clear.min()),
        "margin": float(margin.min()),
        "toggles": int(toggles),
        **worst,
    }
    fails = [k for k in ("speed", "accel", "toggles", "overload_s", "track_deg") if m[k] > LIMITS[k]]
    fails += [k for k in ("clear", "margin", "sigma") if m[k] < LIMITS[k]]
    # lag against the hand's intent, but only inside the workspace (outside it the arm must NOT follow)
    lag_target = np.array([TeleopConfig().start_target]) * 0 + ideal
    _, parts = TS.score(tips, np.array([HandTeleop.clamp(_CLAMPER, p) for p in lag_target]))
    cost = parts["lag_cm"] + parts["jitter_mm"] * 3 + parts["jerk"] * 0.3 + 25 * len(fails)
    m.update({k: float(v) for k, v in parts.items()}, fails=fails, cost=float(cost))
    return m


class _Clamp:
    cfg = TeleopConfig()


_CLAMPER = _Clamp()

# ----------------------------------------------------------------------------- workers
_W = {}


def _init(scen, ideals, lo, hi):
    _W.update(scen=scen, ideals=ideals, lo=lo, hi=hi)


def _job(args):
    z, s_idx, keep = args
    cfg = TS.apply(TeleopConfig(), TS.to_knobs(z, _W["lo"], _W["hi"]))
    rows = _W["scen"][s_idx][2]
    tips, qs, clear, margin, tog, worst = rollout(cfg, rows, s_idx)
    res = judge(tips, clear, margin, tog, worst, _W["ideals"][s_idx])
    return res, (qs if keep else None)


# ----------------------------------------------------------------------------- pictures
def project(cam, model, pts, W, H):
    az, el = math.radians(cam.azimuth), math.radians(cam.elevation)
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    pos = np.array(cam.lookat) - cam.distance * fwd
    right = np.cross(fwd, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    f = (H / 2) / math.tan(math.radians(model.vis.global_.fovy) / 2)
    out = []
    for p in pts:
        r = np.asarray(p) - pos
        z = r @ fwd
        out.append((W / 2 + f * (r @ right) / z, H / 2 - f * (r @ up) / z))
    return out


def picture(farm, results, qss, ideals, t, path, title, cam=None, W=1920, H=1200, rows_shown=None):
    n = farm.n
    costs = np.array([r["cost"] for r in results])
    ok = [c for c, r in zip(costs, results) if not r["fails"]]
    lo_c, hi_c = (min(ok), max(ok)) if ok else (0, 1)
    for k, r in enumerate(results):
        if r["fails"]:
            rgb = (0.9, 0.1, 0.1)
        else:
            u = 0 if hi_c - lo_c < 1e-9 else (r["cost"] - lo_c) / (hi_c - lo_c)
            rgb = (0.1 + 0.75 * u, 0.85 - 0.35 * u, 0.2)
        farm.m.geom_rgba[farm.arm_geoms[k]] = (*rgb, 1)
    i = min(int(t / DT), len(qss[0]) - 1)
    for k in range(n):
        farm.set(k, qss[k][i], ideals[k][i])
    mujoco.mj_forward(farm.m, farm.d)
    rd = mujoco.Renderer(farm.m, H, W)
    if cam is None:                                 # look along the rows: row 0 at the back, labels on the left
        cam = mujoco.MjvCamera()
        span = (S.N_VAR - 1) * farm.spacing
        cam.lookat[:] = [span / 2 + 0.25, span / 2 - 0.15, 0.0]
        cam.distance, cam.azimuth, cam.elevation = 1.55 * span + 1.2, 180, -42
    rd.update_scene(farm.d, cam)
    img = rd.render().copy()
    rd.close()
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
        small = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
    except OSError:
        font = small = ImageFont.load_default()
    rows = rows_shown if rows_shown is not None else range(len(S.KINDS))
    for row in rows:
        k0 = row * S.N_VAR
        (x, y), = project(cam, farm.m, [farm.origin(k0) + np.array([0, -0.25, 0.02])], W, H)
        if 0 <= x < W and 50 < y < H:
            label = S.KINDS[row][0].replace("_", " ")
            nf = sum(bool(results[row * S.N_VAR + j]["fails"]) for j in range(S.N_VAR))
            txt = f"{label}  ({S.N_VAR - nf}/{S.N_VAR} safe)"
            w = dr.textlength(txt, font=small)
            dr.rectangle([x - w - 8, y - 12, x + 4, y + 12], fill=(0, 0, 0))
            dr.text((x - w - 2, y - 10), txt, fill=(255, 255, 255), font=small)
    nsafe = sum(not r["fails"] for r in results)
    dr.rectangle([0, 0, W, 50], fill=(0, 0, 0))
    dr.text((14, 13), f"{title}   |   {nsafe}/{n} safe   |   t = {t:.1f} s", fill=(255, 255, 255), font=font)
    dr.rectangle([0, H - 40, W, H], fill=(0, 0, 0))
    dr.text((14, H - 32), "row = kind of risky hand motion, left to right = milder to more extreme.   green = safe and "
            "smooth, yellow = laggier, red = failed a check.   white dot = hand target",
            fill=(255, 255, 255), font=font)
    im.save(path)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gens", type=int, default=8)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--per-kind", type=int, default=4, help="training scenarios per kind (all 10 for the final check)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--tag", default="before", help="name for the --eval-only pictures")
    ap.add_argument("--shot-t", type=float, default=1.1, help="moment of the screenshots (s)")
    a = ap.parse_args()
    out = ROOT / "results"
    base = TeleopConfig()
    scen = S.all_scenarios(base)
    ideals = [intent(r, base) for _, _, r in scen]
    lo = np.array([k[1] for k in TS.KNOBS])
    hi = np.array([k[2] for k in TS.KNOBS])

    cur = TS.load_policy(base)            # start from the current settings (smooth_policy.json if any)
    x0 = {"mc_depth": cur.min_cutoff[0], "mc_lat": cur.min_cutoff[1], "beta_depth": cur.beta[0],
          "beta_lat": cur.beta[1], "follow_gain": cur.follow_gain, "max_speed": cur.max_speed,
          "max_accel": cur.max_accel, "grip_hold": cur.grip_hold_frames}
    mean = np.clip((np.array([x0[k[0]] for k in TS.KNOBS]) - lo) / (hi - lo), 0, 1)
    workers = a.workers or max(1, (os.cpu_count() or 2) - 1)
    pool = ProcessPoolExecutor(workers, initializer=_init, initargs=(scen, ideals, lo, hi))
    print(f"{len(scen)} scenarios, {workers} CPU workers")

    def full_eval(z):
        res = list(pool.map(_job, [(z, s, True) for s in range(len(scen))], chunksize=2))
        return [r for r, _ in res], [q for _, q in res]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        farm = TS.ArmFarm(len(scen))
    farm.spacing = 0.45

    t0 = time.time()
    before, q_before = full_eval(mean)
    print(f"before: {sum(not r['fails'] for r in before)}/100 safe, mean cost "
          f"{np.mean([r['cost'] for r in before]):.2f}  ({time.time() - t0:.0f} s)")
    tag = a.tag if a.eval_only else "before"
    picture(farm, before, q_before, ideals, a.shot_t, out / f"safety100_{tag}.png",
            f"100 SO-101s, 100 risky hand motions - {tag.upper()}")
    print("screenshot:", out / f"safety100_{tag}.png")
    np.savez_compressed(out / f"safety100_{tag}.npz", q=np.array(q_before), res=json.dumps(before))
    if a.eval_only:
        for k, (kind, _) in enumerate(S.KINDS):
            sl = before[k * S.N_VAR:(k + 1) * S.N_VAR]
            print(f"  {kind:13s} {sum(not r['fails'] for r in sl)}/10 safe, lowest jaw {min(r['clear'] for r in sl)*1000:.0f} mm,"
                  f" worst speed {max(r['speed'] for r in sl):.3f} m/s")
    if a.eval_only:
        return

    train_idx = [k * S.N_VAR + j for k in range(len(S.KINDS))
                 for j in np.linspace(0, S.N_VAR - 1, a.per_kind).round().astype(int)]
    rng = np.random.default_rng(0)
    sigma = 0.2
    hist = []
    best = (np.mean([before[i]["cost"] for i in train_idx]), mean.copy())
    for gen in range(a.gens):
        t1 = time.time()
        eps = rng.normal(0, 1, (a.pop // 2, len(TS.KNOBS)))
        Z = np.clip(mean + sigma * np.vstack([eps, -eps]), 0, 1)
        Z[0] = mean
        jobs = [(z, s, False) for z in Z for s in train_idx]
        res = list(pool.map(_job, jobs, chunksize=2))
        costs = np.array([np.mean([res[c * len(train_idx) + j][0]["cost"] for j in range(len(train_idx))])
                          for c in range(len(Z))])
        order = np.argsort(costs)
        elite = order[: max(2, len(Z) // 4)]
        w = np.log(len(elite) + 1) - np.log(np.arange(1, len(elite) + 1))
        mean = np.clip((w / w.sum()) @ Z[elite], 0, 1)
        sigma = max(0.04, sigma * 0.85)
        if costs[order[0]] < best[0]:
            best = (costs[order[0]], Z[order[0]].copy())
        hist.append((costs.min(), np.median(costs)))
        print(f"gen {gen + 1}/{a.gens}: best {costs.min():.2f} median {np.median(costs):.2f} ({time.time() - t1:.0f} s)")

    after, q_after = full_eval(best[1])
    pool.shutdown()
    knobs = TS.to_knobs(best[1], lo, hi)
    np.savez_compressed(out / "safety100_after.npz", q=np.array(q_after), res=json.dumps(after))
    print(f"after: {sum(not r['fails'] for r in after)}/100 safe, mean cost {np.mean([r['cost'] for r in after]):.2f}")
    picture(farm, after, q_after, ideals, a.shot_t, out / "safety100_after.png",
            "100 SO-101s, 100 risky hand motions - AFTER training")
    # close-up on the scariest rows
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [farm.origin(2 * S.N_VAR)[0] + 0.1, farm.origin(4)[1], 0.05]
    cam.distance, cam.azimuth, cam.elevation = 3.4, 180, -32
    picture(farm, after, q_after, ideals, a.shot_t + 0.3, out / "safety100_closeup.png",
            "Close-up: fast jerks, tremor, sudden stops, table dives (after)", cam=cam, rows_shown=[0, 1, 2, 3, 4])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = np.array(hist)
    plt.figure(figsize=(6, 3.5))
    plt.plot(range(1, len(h) + 1), h[:, 0], "g-o", label="best settings")
    plt.plot(range(1, len(h) + 1), h[:, 1], "k--", label="median")
    plt.axhline(np.mean([before[i]["cost"] for i in train_idx]), color="r", lw=1, label="before")
    plt.xlabel("generation")
    plt.ylabel("cost over the scenarios")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "safety100_curve.png", dpi=120)

    # report
    lines = ["# 100-arm safety training", "",
             f"Safe arms: before {sum(not r['fails'] for r in before)}/100, after {sum(not r['fails'] for r in after)}/100", "",
             "| scenario | safe before | safe after | worst speed (m/s) | lowest jaw (mm) | gripper switches | longest overload (s) | worst tracking (deg) |",
             "|---|---|---|---|---|---|---|---|"]
    for k, (kind, _) in enumerate(S.KINDS):
        sl = slice(k * S.N_VAR, (k + 1) * S.N_VAR)
        b, a_ = before[sl], after[sl]
        lines.append(f"| {kind} | {sum(not r['fails'] for r in b)}/10 | {sum(not r['fails'] for r in a_)}/10 | "
                     f"{max(r['speed'] for r in a_):.3f} | {min(r['clear'] for r in a_) * 1000:.0f} | "
                     f"{max(r['toggles'] for r in a_)} | {max(r['overload_s'] for r in a_):.2f} | "
                     f"{max(r['track_deg'] for r in a_):.1f} |")
    fails = [(scen[i][0], r["fails"]) for i, r in enumerate(after) if r["fails"]]
    if fails:
        lines += ["", "Still failing after training:", ""] + [f"- {n}: {', '.join(f)}" for n, f in fails]
    lines += ["", "Settings:", ""] + [f"- {k}: {v:.3f}" for k, v in knobs.items()]
    (out / "safety100_report.md").write_text("\n".join(lines) + "\n")
    old = json.loads(TS.POLICY.read_text()) if TS.POLICY.exists() else {}
    TS.POLICY.write_text(json.dumps({**old, "knobs": knobs, "safety100": {
        "safe_before": sum(not r["fails"] for r in before), "safe_after": sum(not r["fails"] for r in after)}},
        indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
