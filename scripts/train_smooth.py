"""Stage 2: many SO-101s in MuJoCo learn to follow your hand smoothly.

    python scripts\\train_smooth.py                      # uses every results\\hand_rec_*.npz
    python scripts\\train_smooth.py --recs a.npz b.npz   # or name them
    python scripts\\train_smooth.py --arms 50 --gens 12  # population size, generations
    python scripts\\train_smooth.py --show               # live window with all arms (Windows)

Each generation, every arm gets its own smoothing settings (an evolution strategy) and replays
your recorded hand motion through the full pipeline (filter -> speed/accel shaper -> IK ->
STS3215 servo model fitted to your arm). Score per arm, lower is better:
    lag      how far the gripper is from where your hand meant to go (hand path, jitter removed)
    jitter   shaking: high-frequency wobble of the gripper
    jerk     abrupt changes of acceleration
The safety caps in TeleopConfig (0.12 m/s, 0.5 m/s^2) are hard upper bounds: training can make
the arm slower or gentler, never faster. The best settings go to so101_sim/smooth_policy.json,
which hand_teleop.py loads automatically (--no-policy ignores it).

Without recordings it trains on fake hand motion (normal and 4x fast) so it still runs.
Outputs: results\\train_smooth.png (all arms, coloured green = good ... red = bad),
results\\train_smooth.mp4, results\\train_smooth_curve.png, so101_sim/smooth_policy.json.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import subprocess
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from so101_sim import SO101Sim  # noqa: E402
from so101_sim.teleop import HandObs, HandTeleop, TeleopConfig  # noqa: E402

POLICY = ROOT / "so101_sim" / "smooth_policy.json"
DT = 0.02

# trainable knobs: name, low, high (high never above the safety cap in TeleopConfig)
_CAP = TeleopConfig()
KNOBS = [
    ("mc_depth", 0.1, 2.0),     # One Euro min cutoff, depth axis (Hz)
    ("mc_lat", 0.3, 4.0),       # ... lateral and vertical
    ("beta_depth", 0.0, 8.0),
    ("beta_lat", 0.0, 10.0),
    ("follow_gain", 1.0, 8.0),
    ("max_speed", 0.04, _CAP.max_speed),
    ("max_accel", 0.1, _CAP.max_accel),
    ("grip_hold", 1.0, 8.0),    # frames before the gripper switches (anti-flicker)
    ("lead_s", 0.0, 0.6),       # delay compensation: aim this far ahead along the hand's velocity
    ("lead_cutoff", 0.5, 5.0),  # Hz, smoothing of that velocity
]


def apply(cfg: TeleopConfig, x: dict) -> TeleopConfig:
    return replace(cfg,
                   min_cutoff=(x["mc_depth"], x["mc_lat"], x["mc_lat"], cfg.min_cutoff[3]),
                   beta=(x["beta_depth"], x["beta_lat"], x["beta_lat"], cfg.beta[3]),
                   follow_gain=x["follow_gain"],
                   max_speed=min(x["max_speed"], _CAP.max_speed),
                   max_accel=min(x["max_accel"], _CAP.max_accel),
                   grip_hold_frames=int(round(x.get("grip_hold", cfg.grip_hold_frames))),
                   lead_s=x.get("lead_s", cfg.lead_s), lead_cutoff=x.get("lead_cutoff", cfg.lead_cutoff))


def load_policy(cfg: TeleopConfig, path: Path = POLICY) -> TeleopConfig:
    if not path.exists():
        return cfg
    return apply(cfg, json.loads(path.read_text())["knobs"])


# ----------------------------------------------------------------------------- data
def load_recs(paths):
    recs = []
    for p in paths:
        rows = np.load(p)["rows"]
        rows = rows.copy()
        rows[:, 0] -= rows[0, 0]
        recs.append((Path(p).name, rows))
    if not recs:
        import hand_synth as hs
        fast = [(p, c, m * 0.25, w * 0.5) for p, c, m, w in hs.PICK_PLACE]
        recs = [("fake_normal", hs.synth(seed=1)), ("fake_fast", hs.synth(fast, seed=2))]
    return recs


def zero_phase(x, fc, dt):
    """Forward-backward 2nd-order low pass (no lag). x: (T, D)."""
    a = 1 - math.exp(-2 * math.pi * fc * dt)
    y = x.copy()
    for _ in range(2):
        for idx in (range(1, len(y)), range(len(y) - 2, -1, -1)):
            prev = idx[0] - 1 if idx.step == 1 else idx[0] + 1
            for i in idx:
                y[i] = y[prev] + a * (y[i] - y[prev])
                prev = i
    return y


def intended_path(tele_cfg: TeleopConfig, rows, t_grid):
    """Where the hand meant the gripper to go: raw mapping, gaps filled, jitter removed, clamped."""
    tele = HandTeleop(tele_cfg)
    ok = ~np.isnan(rows[:, 1])
    first = rows[ok][0]
    hv0 = tele.hand_vec(HandObs(*first[:7]))
    raw = np.array([np.array(tele_cfg.start_target) + tele.hand_vec(HandObs(*r[:7])) - hv0 for r in rows[ok]])
    tr = rows[ok, 0]
    path = np.stack([np.interp(t_grid, tr, raw[:, k]) for k in range(3)], 1)
    path = zero_phase(path, 1.5, DT)
    return np.array([tele.clamp(p) for p in path])


# ----------------------------------------------------------------------------- one arm, one recording
def rollout(cfg: TeleopConfig, rows, t_grid, keep_q=False):
    tele = HandTeleop(cfg)
    sim = SO101Sim("my_arm")
    sim.reset(tele.s.q_goal)
    i = 0
    tips, qs, exact = [], [], []
    for t in t_grid:
        while i + 1 < len(rows) and rows[i + 1, 0] <= t:
            i += 1
        r = rows[i]
        obs = None if np.isnan(r[1]) else HandObs(t, *map(float, r[1:7]))
        q = tele.update(obs, t)
        sim.command(q)
        sim.step(DT)
        tips.append(sim.site_pos())
        # where the hand points right now, with the SAME anchor as the teleop (re-anchoring after
        # the hand leaves the view is not lag): the "exact copy" arm of hand_dual.py
        if obs is not None and tele._anchor is not None and not tele.s.homing:
            hv0, tgt0, _, _ = tele._anchor
            exact.append(tele.clamp(tgt0 + (tele.hand_vec(obs) - hv0)))
        else:
            exact.append(exact[-1] if exact else tele.s.target.copy())
        if keep_q:
            qs.append(sim.d.qpos[sim.qadr].copy())
    global LAST_EXACT
    LAST_EXACT = zero_phase(np.array(exact), 1.5, DT)        # hand jitter removed, no lag added
    return np.array(tips), (np.array(qs) if keep_q else None)


LAST_EXACT = None  # exact-copy path of the last rollout (same anchoring as the teleop)
LAG_WEIGHT = 1.0   # --lag-weight: how much following your hand counts against smoothness


def score(tips, ideal):
    lag = np.mean(np.linalg.norm(tips - ideal, axis=1))
    smooth = zero_phase(tips, 3.0, DT)
    jitter = np.sqrt(np.mean(np.sum((tips - smooth) ** 2, axis=1)))
    v = np.diff(tips, axis=0) / DT
    jerk = np.sqrt(np.mean(np.sum((np.diff(v, n=2, axis=0) / DT ** 2) ** 2, axis=1)))
    total = LAG_WEIGHT * lag * 100 + jitter * 3000 + jerk * 0.3       # lag in cm; 0.3 mm jitter or 3 m/s^3 jerk ~ 1 cm lag
    return total, {"lag_cm": lag * 100, "jitter_mm": jitter * 1000, "jerk": jerk}


# ----------------------------------------------------------------------------- many arms in one scene (display)
FARM_XML = """<mujoco>
  <visual><global offwidth="1920" offheight="1200"/><headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="grid" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="grid" texture="grid" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>
  <worldbody>
    <light pos="1 1 3.5" dir="0 0 -1" directional="true"/>
    <geom type="plane" size="0 0 0.05" material="grid"/>
  </worldbody>
</mujoco>"""

class ArmFarm:
    def __init__(self, n):
        self.n = n
        self.cols = int(math.ceil(math.sqrt(n)))
        s = mujoco.MjSpec.from_string(FARM_XML)
        self.spacing = 0.45
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for k in range(n):
                child = mujoco.MjSpec.from_file(str(ROOT / "model" / "so101.xml"))
                for g in child.geoms:          # arms are coloured by score, and 100 arms x 13
                    g.material = ""            # materials would pass MuJoCo's material limit
                for mat in list(child.materials):
                    child.delete(mat)
                fr = s.worldbody.add_frame(pos=self.origin(k))
                try:
                    s.attach(child, prefix=f"a{k}_", frame=fr)
                except (AttributeError, TypeError):
                    fr.attach_body(child.body("base"), f"a{k}_", "")
                b = s.worldbody.add_body(name=f"ghost{k}", mocap=True, pos=self.origin(k) + [0.2, 0, 0.1])
                b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.008, 0, 0], rgba=[1, 1, 1, 0.6],
                           contype=0, conaffinity=0)
            self.m = s.compile()
        self.d = mujoco.MjData(self.m)
        names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
        self.qadr = [[self.m.jnt_qposadr[self.m.joint(f"a{k}_{j}").id] for j in names] for k in range(n)]
        self.arm_geoms = []
        for k in range(n):
            root = self.m.body(f"a{k}_base").id
            gs = [g for g in range(self.m.ngeom)
                  if self._under(self.m.geom_bodyid[g], root) and self.m.geom_group[g] == 2]
            self.arm_geoms.append(gs)

    def _under(self, b, root):
        while b > 0:
            if b == root:
                return True
            b = self.m.body_parentid[b]
        return False

    def origin(self, k):
        r, c = divmod(k, self.cols)
        return np.array([r * self.spacing, c * self.spacing, 0.0])

    def color(self, costs):
        lo, hi = np.min(costs), np.max(costs)
        for k, c in enumerate(costs):
            u = 0 if hi - lo < 1e-9 else (c - lo) / (hi - lo)       # 0 best .. 1 worst
            rgb = np.array([0.15 + 0.8 * u, 0.85 - 0.6 * u, 0.2])
            self.m.geom_rgba[self.arm_geoms[k]] = np.append(rgb, 1)

    def set(self, k, q, ghost):
        self.d.qpos[self.qadr[k]] = q
        self.d.mocap_pos[k] = self.origin(k) + ghost

    def camera(self):
        cam = mujoco.MjvCamera()
        span = (self.cols - 1) * self.spacing
        cam.lookat[:] = [span / 2 + 0.1, span / 2, 0.05]
        cam.distance = 0.9 + 1.0 * span
        cam.azimuth, cam.elevation = 210, -35
        return cam


# ----------------------------------------------------------------------------- parallel workers
_W = {}


def _init_worker(recs, grids, ideals, lo, hi, lag_weight=1.0):
    global LAG_WEIGHT
    LAG_WEIGHT = lag_weight
    _W.update(recs=recs, grids=grids, ideals=ideals, lo=lo, hi=hi)


def to_knobs(z, lo, hi):
    z = np.clip(z, 0, 1)
    return {k[0]: float(l + zi * (h - l)) for k, zi, l, h in zip(KNOBS, z, lo, hi)}


def evaluate(args):
    z, keep_q = args
    cfg = apply(TeleopConfig(), to_knobs(z, _W["lo"], _W["hi"]))
    tot, parts, qs = 0.0, [], []
    for (_, r), g, ideal in zip(_W["recs"], _W["grids"], _W["ideals"]):
        tips, q = rollout(cfg, r, g, keep_q)
        s, p = score(tips, LAST_EXACT)
        tot += s / len(_W["recs"])
        parts.append(p)
        qs.append(q)
    return tot, parts, qs


# ----------------------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recs", nargs="*")
    ap.add_argument("--arms", type=int, default=50)
    ap.add_argument("--gens", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--workers", type=int, default=0, help="CPU processes (default: cores - 1)")
    ap.add_argument("--show", action="store_true", help="live MuJoCo window of the farm during training")
    ap.add_argument("--lag-weight", type=float, default=1.0, help="weight of following your hand vs smoothness")
    ap.add_argument("--min-speed", type=float, default=0.04, help="lowest speed cap training may pick, m/s")
    a = ap.parse_args()

    paths = a.recs if a.recs is not None else sorted(glob.glob(str(ROOT / "results" / "hand_rec_*.npz")))
    recs = load_recs(paths)
    print("training on:", ", ".join(f"{n} ({r[-1, 0]:.0f} s)" for n, r in recs))
    base = load_policy(TeleopConfig()) if POLICY.exists() else TeleopConfig()   # start from the current policy
    grids = [np.arange(0, r[-1, 0], DT) for _, r in recs]
    ideals = [intended_path(base, r, g) for (_, r), g in zip(recs, grids)]

    lo = np.array([a.min_speed if k[0] == "max_speed" else k[1] for k in KNOBS])
    hi = np.array([k[2] for k in KNOBS])
    x0 = {"mc_depth": base.min_cutoff[0], "mc_lat": base.min_cutoff[1], "beta_depth": base.beta[0],
          "beta_lat": base.beta[1], "follow_gain": base.follow_gain, "max_speed": base.max_speed,
          "max_accel": base.max_accel, "grip_hold": base.grip_hold_frames,
          "lead_s": base.lead_s, "lead_cutoff": base.lead_cutoff}
    mean = (np.array([x0[k[0]] for k in KNOBS]) - lo) / (hi - lo)       # search in 0..1 per knob
    sigma = 0.2
    rng = np.random.default_rng(a.seed)
    farm = ArmFarm(a.arms)
    viewer = None
    if a.show:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(farm.m, farm.d)

    from concurrent.futures import ProcessPoolExecutor
    import os
    workers = a.workers or max(1, min(a.arms, (os.cpu_count() or 2) - 1))
    pool = ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(recs, grids, ideals, lo, hi, a.lag_weight))
    _init_worker(recs, grids, ideals, lo, hi, a.lag_weight)
    print(f"{workers} CPU workers")

    base_cost, base_parts, _ = evaluate((mean, False))
    print(f"start (hand-set defaults): cost {base_cost:.2f}  " +
          "  ".join(f"lag {p['lag_cm']:.2f} cm jitter {p['jitter_mm']:.2f} mm" for p in base_parts))
    best = (base_cost, mean.copy(), base_parts)
    history = []
    snap = None
    for gen in range(a.gens):
        t0 = time.time()
        eps = rng.normal(0, 1, (a.arms // 2, len(KNOBS)))
        eps = np.vstack([eps, -eps])                                   # mirrored sampling
        if len(eps) < a.arms:
            eps = np.vstack([eps, np.zeros((1, len(KNOBS)))])
        Z = np.clip(mean + sigma * eps, 0, 1)
        Z[0] = mean                                                    # arm 0 keeps the current best guess
        keep = gen == a.gens - 1
        res = list(pool.map(evaluate, [(z, keep) for z in Z]))
        costs = np.array([r[0] for r in res])
        order = np.argsort(costs)
        elite = order[: max(2, a.arms // 4)]
        w = np.log(len(elite) + 1) - np.log(np.arange(1, len(elite) + 1))
        mean = np.clip((w / w.sum()) @ Z[elite], 0, 1)
        sigma = max(0.04, sigma * 0.88)
        if costs[order[0]] < best[0]:
            best = (costs[order[0]], Z[order[0]].copy(), res[order[0]][1])
        history.append((costs.min(), np.median(costs)))
        print(f"gen {gen + 1:2d}/{a.gens}: best {costs.min():.2f}  median {np.median(costs):.2f}  "
              f"({time.time() - t0:.0f} s)")
        if res[0][2][0] is not None:
            snap = (gen + 1, costs, [r[2] for r in res])
        if viewer is not None and res[0][2][0] is not None:
            farm.color(costs)
            for i in range(0, len(grids[0]), 2):
                for k in range(a.arms):
                    farm.set(k, res[k][2][0][i], ideals[0][i])
                mujoco.mj_forward(farm.m, farm.d)
                viewer.sync()
                time.sleep(0.02)

    pool.shutdown()
    knobs = to_knobs(best[1], lo, hi)
    POLICY.write_text(json.dumps({
        "knobs": knobs, "cost": best[0], "start_cost": base_cost,
        "per_recording": [dict(name=n, **p) for (n, _), p in zip(recs, best[2])],
        "trained_on": [n for n, _ in recs], "arms": a.arms, "gens": a.gens,
        "caps": {"max_speed": _CAP.max_speed, "max_accel": _CAP.max_accel},
    }, indent=2))
    print(f"\nbest cost {best[0]:.2f} (start {base_cost:.2f}) -> {POLICY}")
    for k, v in knobs.items():
        print(f"  {k:12s} {v:.3f}")
    for (n, _), p in zip(recs, best[2]):
        print(f"  {n}: lag {p['lag_cm']:.2f} cm, jitter {p['jitter_mm']:.2f} mm, jerk {p['jerk']:.0f}")

    out = ROOT / "results"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = np.array(history)
    plt.figure(figsize=(6, 3.5))
    plt.plot(range(1, len(h) + 1), h[:, 0], "g-o", label="best arm")
    plt.plot(range(1, len(h) + 1), h[:, 1], "k--", label="median arm")
    plt.axhline(base_cost, color="r", lw=1, label="hand-set defaults")
    plt.xlabel("generation")
    plt.ylabel("cost (lower = smoother + closer)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "train_smooth_curve.png", dpi=120)

    if snap is not None:
        gen, costs, qs = snap
        farm.color(costs)
        r = mujoco.Renderer(farm.m, 1000, 1600)
        cam = farm.camera()
        g0, ideal0 = grids[0], ideals[0]
        frames = []
        idx = range(0, len(g0), 4) if not a.no_video else [int(len(g0) * 0.4)]
        for i in idx:
            for k in range(a.arms):
                farm.set(k, qs[k][0][i], ideal0[i])
            mujoco.mj_forward(farm.m, farm.d)
            r.update_scene(farm.d, cam)
            frames.append(r.render().copy())
        shot = frames[len(frames) * 2 // 5]
        try:
            from PIL import Image, ImageDraw
            im = Image.fromarray(shot)
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, 1600, 44], fill=(0, 0, 0))
            dr.text((14, 12), f"{a.arms} SO-101s replaying the same hand motion, each with its own smoothing "
                    f"(generation {gen}). Green = smooth and close to the hand, red = worst. White dot = hand target.",
                    fill=(255, 255, 255))
            im.save(out / "train_smooth.png")
        except ImportError:
            import cv2
            cv2.imwrite(str(out / "train_smooth.png"), shot[:, :, ::-1])
        if not a.no_video:
            p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                  "-s", "1600x1000", "-r", "12.5", "-i", "-", "-vf", "scale=960:-2",
                                  "-pix_fmt", "yuv420p", str(out / "train_smooth.mp4")], stdin=subprocess.PIPE)
            for f in frames:
                p.stdin.write(f.tobytes())
            p.stdin.close()
            p.wait()
        print(f"screenshot: {out / 'train_smooth.png'}")
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
