"""Videos of a real hand-teleop run, rebuilt from its log (results\\teleop_real_<time>.csv).

    python scripts\\replay_teleop_run.py results\\teleop_real_XXXX.csv            # both videos
    python scripts\\replay_teleop_run.py results\\teleop_real_XXXX.csv --only delay --start 60 --end 120

1. <log>_arm_vs_sim.mp4 : left the real arm (its measured joint angles), right the MuJoCo sim copy
   that got the same goals at the same time.
2. <log>_delay.mp4      : the real arm, with a faint ghost of where it was told to be (the goal) and
   scrolling plots of the gripper height / sideways position: your hand target, the goal, the real
   arm and the sim. The gap between the lines is the delay; the measured lags are printed on top.

Nothing here talks to the arm. Needs ffmpeg on PATH.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "real"))
from sysid_run import JOINTS, load_map, to_rad  # noqa: E402

H = 540                      # render height
PLOT_W, PLOT_S = 560, 6.0    # plot width (px) and seconds shown
COL = {"hand": (255, 255, 255), "goal": (90, 160, 255), "real": (60, 220, 60), "sim": (255, 150, 40)}
LABEL = {"hand": "your hand target", "goal": "goal sent", "real": "real arm", "sim": "sim arm"}


def lag_ms(a, b, dt):
    """How much later b follows a (ms), by cross-correlating their velocities."""
    va, vb = np.diff(a), np.diff(b)
    if np.std(va) < 1e-9 or np.std(vb) < 1e-9:
        return float("nan")
    va, vb = (va - va.mean()) / va.std(), (vb - vb.mean()) / vb.std()
    best, arg = -1e9, 0
    for k in range(0, int(1.5 / dt)):
        c = float(np.dot(va[: len(va) - k], vb[k:])) / (len(va) - k)
        if c > best:
            best, arg = c, k
    return arg * dt * 1000


class Scene:
    def __init__(self, w):
        self.m = mujoco.MjModel.from_xml_path(str(ROOT / "model" / "scene.xml"))
        self.m.vis.global_.offwidth, self.m.vis.global_.offheight = max(w, 640), max(H, 480)
        self.d = mujoco.MjData(self.m)
        self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(j).id] for j in JOINTS])
        self.tip = self.m.site("gripperframe").id
        self.r = mujoco.Renderer(self.m, H, w)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.17, 0.0, 0.09]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 0.58, 135, -20

    def fk(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.tip].copy()

    def render(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_forward(self.m, self.d)
        self.r.update_scene(self.d, self.cam)
        return self.r.render().astype(np.float32)


def text(img, s, xy, scale=0.6, col=(255, 255, 255), th=1):
    cv2.putText(img, s, (xy[0] + 1, xy[1] + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def writer(path, w, fps):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{w}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                             "-pix_fmt", "yuv420p", "-crf", "22", str(path)], stdin=subprocess.PIPE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--only", choices=["arm_vs_sim", "delay"])
    ap.add_argument("--start", type=float, default=0.0, help="seconds into the run")
    ap.add_argument("--end", type=float, default=0.0, help="0 = to the end")
    ap.add_argument("--fps", type=int, default=25)
    a = ap.parse_args()
    csv = Path(a.csv)
    d = pd.read_csv(csv, low_memory=False)
    d = d[d["t"].diff().fillna(1) > 0].reset_index(drop=True)
    jmap = load_map()
    t = d["t"].to_numpy(float)
    ang = {k: np.array([to_rad(r, jmap) for r in d[[f"{k}_{j}" for j in JOINTS]].to_numpy(int)])
           for k in ("goal", "pos", "sim")}
    hand = d[["tx", "ty", "tz"]].to_numpy(float)
    phase = d["phase"].to_numpy(str)
    blocked = d["blocked"].fillna("").astype(str).to_numpy()

    # uniform 50 Hz copy for the lag numbers and the plots
    dt = 0.02
    tu = np.arange(t[0], t[-1], dt)
    interp = lambda x: np.stack([np.interp(tu, t, x[:, i]) for i in range(x.shape[1])], 1)  # noqa: E731
    sc = Scene(H)
    tips = {k: np.array([sc.fk(q) for q in interp(ang[src])]) for k, src in
            (("goal", "goal"), ("real", "pos"), ("sim", "sim"))}
    tips["hand"] = interp(hand)
    tele = np.interp(tu, t, (phase == "teleop").astype(float)) > 0.5
    lags = {}
    for name, (x, y) in {"goal->real": ("goal", "real"), "goal->sim": ("goal", "sim"),
                         "hand->real": ("hand", "real")}.items():
        lags[name] = np.nanmedian([lag_ms(tips[x][tele, i], tips[y][tele, i], dt) for i in range(3)])
    err = np.linalg.norm(tips["real"][tele] - tips["sim"][tele], axis=1)
    print("lags (ms):", {k: round(v) for k, v in lags.items()},
          f"real vs sim gripper gap: median {np.median(err)*100:.1f} cm, 95% {np.percentile(err, 95)*100:.1f} cm")

    t_end = t[-1] if a.end <= 0 else min(t[-1], t[0] + a.end)
    frames = np.arange(t[0] + a.start, t_end, 1.0 / a.fps)

    def at(x, tt):
        return np.array([np.interp(tt, t, x[:, i]) for i in range(x.shape[1])])

    def stamp(img, tt, k):
        text(img, f"t = {tt - t[0]:6.1f} s   {phase[k]}", (12, 28), 0.7)
        if blocked[k]:
            text(img, f"BLOCKED: {blocked[k][:40]}", (12, H - 16), 0.55, (255, 80, 80))

    if a.only in (None, "arm_vs_sim"):
        out = csv.with_name(csv.stem + "_arm_vs_sim.mp4")
        sc2 = Scene(H)
        ff = writer(out, 2 * H, a.fps)
        for tt in frames:
            k = min(int(np.searchsorted(t, tt)), len(t) - 1)
            L = sc.render(at(ang["pos"], tt)).astype(np.uint8)
            R = sc2.render(at(ang["sim"], tt)).astype(np.uint8)
            text(L, "REAL ARM (measured)", (12, 58), 0.7, COL["real"], 2)
            text(R, "MUJOCO SIM (same goals)", (12, 58), 0.7, COL["sim"], 2)
            stamp(L, tt, k)
            img = np.concatenate([L, R], 1)
            img[:, H - 1:H + 1] = 255
            ff.stdin.write(np.ascontiguousarray(img).tobytes())
        ff.stdin.close()
        ff.wait()
        print("saved", out)

    if a.only in (None, "delay"):
        out = csv.with_name(csv.stem + "_delay.mp4")
        W = H + PLOT_W
        ff = writer(out, W, a.fps)
        rows = [("gripper height (cm)", 2), ("gripper sideways (cm)", 1)]
        for tt in frames:
            k = min(int(np.searchsorted(t, tt)), len(t) - 1)
            real = sc.render(at(ang["pos"], tt))
            ghost = sc.render(at(ang["goal"], tt))
            arm = np.clip(0.7 * real + 0.3 * ghost, 0, 255).astype(np.uint8)
            text(arm, "real arm + faint ghost = goal", (12, 58), 0.6, COL["real"], 1)
            stamp(arm, tt, k)
            pl = np.full((H, PLOT_W, 3), 28, np.uint8)
            i0, i1 = np.searchsorted(tu, tt - PLOT_S), np.searchsorted(tu, tt)
            top = 70
            ph = (H - top - 20) // 2
            text(pl, f"delay  goal->real {lags['goal->real']:.0f} ms   goal->sim {lags['goal->sim']:.0f} ms",
                 (10, 24), 0.55)
            text(pl, f"hand->real arm {lags['hand->real']:.0f} ms (incl. smoothing + speed cap)", (10, 48), 0.55)
            for r, (title, ax) in enumerate(rows):
                y0 = top + r * ph
                cv2.rectangle(pl, (40, y0 + 18), (PLOT_W - 10, y0 + ph - 12), (70, 70, 70), 1)
                text(pl, title, (44, y0 + 14), 0.5)
                if i1 - i0 < 2:
                    continue
                seg = {n: tips[n][i0:i1, ax] * 100 for n in ("hand", "goal", "sim", "real")}
                lo = min(v.min() for v in seg.values()) - 1
                hi = max(v.max() for v in seg.values()) + 1
                for n, v in seg.items():
                    xs = 40 + (tu[i0:i1] - (tt - PLOT_S)) / PLOT_S * (PLOT_W - 50)
                    ys = (y0 + ph - 12) - (v - lo) / (hi - lo) * (ph - 30)
                    pts = np.stack([xs, ys], 1).astype(np.int32)
                    cv2.polylines(pl, [pts], False, COL[n], 2 if n == "real" else 1, cv2.LINE_AA)
                text(pl, f"{hi:.0f}", (4, y0 + 30), 0.4)
                text(pl, f"{lo:.0f}", (4, y0 + ph - 14), 0.4)
            for j, n in enumerate(("hand", "goal", "real", "sim")):
                text(pl, LABEL[n], (44 + j * 128, H - 6), 0.45, COL[n])
            ff.stdin.write(np.ascontiguousarray(np.concatenate([arm, pl], 1)).tobytes())
        ff.stdin.close()
        ff.wait()
        print("saved", out)


if __name__ == "__main__":
    main()
