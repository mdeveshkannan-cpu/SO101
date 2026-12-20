"""One video of a live hand-teleop session: your screen, the real arm, the sim arm with delay compensation, the delay.

    python scripts\\live_session_video.py results\\teleop_real_XXXX.csv results\\screen_XXXX.mp4 [--offset 2.0]

Needs <log>_comp_fast.npz (or <log>_comp.npz) from compensate_replay.py.
Layout (1280x720):
    top left     your screen recording (hand camera, MuJoCo, gripper view), as it happened
    top right    REAL ARM: measured joint angles (no compensation)
    bottom right SIM ARM: the same hand movements with delay compensation ON
    bottom left  gripper height and sideways position: your hand, the real arm, the compensated sim arm
--offset: seconds from the start of the screen recording to t = 0 of the log (default 2.0).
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

W2, H2 = 640, 360
FPS = 25
WIN = 6.0
COL = {"hand": (255, 255, 255), "real": (60, 220, 60), "comp": (255, 90, 255)}


def text(img, s, xy, scale=0.55, col=(255, 255, 255), th=1):
    cv2.putText(img, s, (xy[0] + 1, xy[1] + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


class Arm:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(ROOT / "model" / "scene.xml"))
        self.m.vis.global_.offwidth, self.m.vis.global_.offheight = 800, 600
        self.d = mujoco.MjData(self.m)
        self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(j).id] for j in JOINTS])
        self.tip = self.m.site("gripperframe").id
        self.r = mujoco.Renderer(self.m, H2, W2)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.17, 0.0, 0.09]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 0.55, 135, -20

    def fk(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.tip].copy()

    def render(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_forward(self.m, self.d)
        self.r.update_scene(self.d, self.cam)
        return np.ascontiguousarray(self.r.render())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("screen")
    ap.add_argument("--offset", type=float, default=2.0)
    ap.add_argument("--crop", default="960:540:0:140",
                    help="ffmpeg crop w:h:x:y of the screen recording (default: the main monitor)")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=0.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    csv = Path(a.csv)
    comp_path = csv.with_name(csv.stem + "_comp_fast.npz")
    if not comp_path.exists():
        comp_path = csv.with_name(csv.stem + "_comp.npz")
    z = np.load(comp_path)
    base = csv.with_name(csv.stem + "_comp.npz")
    lag_real = float(np.load(base)["lag0"]) if base.exists() else float(z["lag0"])   # with the trained smoothing
    d = pd.read_csv(csv, low_memory=False)
    d = d[d["t"].diff().fillna(1) > 0].reset_index(drop=True)
    jmap = load_map()
    t = d["t"].to_numpy(float)
    pos = np.array([to_rad(x, jmap) for x in d[[f"pos_{j}" for j in JOINTS]].to_numpy(int)])
    hand = d[["tx", "ty", "tz"]].to_numpy(float)
    phase = d["phase"].to_numpy(str)
    tc, qc = z["t"], z["sim_comp"]
    arm = Arm()

    # 50 Hz tracks for the plot
    tu = np.arange(t[0], t[-1], 0.02)
    lerp = lambda tt, x: np.stack([np.interp(tt, t, x[:, i]) for i in range(x.shape[1])], -1)  # noqa: E731
    tips = {"hand": lerp(tu, hand), "real": np.array([arm.fk(q) for q in lerp(tu, pos)])}
    comp_tip = np.array([arm.fk(q) for q in qc])
    tips["comp"] = np.stack([np.interp(tu, tc, comp_tip[:, i], left=np.nan, right=np.nan) for i in range(3)], 1)
    for i in range(3):   # outside the teleop part the compensated arm is not defined: show the real one
        tips["comp"][:, i] = np.where(np.isnan(tips["comp"][:, i]), tips["real"][:, i], tips["comp"][:, i])

    t_end = t[-1] if a.end <= 0 else min(t[-1], a.end)
    frames = np.arange(max(t[0], a.start), t_end, 1.0 / FPS)
    out = Path(a.out) if a.out else csv.with_name(csv.stem + "_live_session.mp4")

    ss = max(0.0, frames[0] + a.offset)
    scr = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-ss", f"{ss:.3f}", "-i", a.screen, "-vf",
                            f"fps={FPS},crop={a.crop},scale={W2}:{H2}:force_original_aspect_ratio=decrease,"
                            f"pad={W2}:{H2}:(ow-iw)/2:(oh-ih)/2", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           stdout=subprocess.PIPE)
    lead_txt = f"compensation ON: aims {float(z['lead']):.2f} s ahead"
    if "accel" in z.files:
        lead_txt += f", accel {float(z['accel']):.2f} m/s2"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{2 * W2}x{2 * H2}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart", str(out)],
                          stdin=subprocess.PIPE)
    last_scr = np.zeros((H2, W2, 3), np.uint8)
    for tt in frames:
        if tt + a.offset >= 0:
            buf = scr.stdout.read(W2 * H2 * 3)
            if len(buf) == W2 * H2 * 3:
                last_scr = np.frombuffer(buf, np.uint8).reshape(H2, W2, 3).copy()
        s_img = last_scr.copy()
        text(s_img, "YOUR SCREEN (live)", (10, 22), 0.6, (255, 230, 80), 2)
        k = min(int(np.searchsorted(t, tt)), len(t) - 1)
        real = arm.render(lerp(tt, pos))
        text(real, "REAL ARM - no compensation", (10, 22), 0.6, COL["real"], 2)
        text(real, f"t = {tt:6.1f} s   {phase[k]}", (10, H2 - 12), 0.55)
        if tc[0] <= tt <= tc[-1]:
            qcomp = np.array([np.interp(tt, tc, qc[:, i]) for i in range(6)])
        else:
            qcomp = lerp(tt, pos)
        comp = arm.render(qcomp)
        text(comp, "SIM ARM - delay compensation ON", (10, 22), 0.6, COL["comp"], 2)
        text(comp, lead_txt, (10, H2 - 12), 0.5)
        pl = np.full((H2, W2, 3), 28, np.uint8)
        text(pl, f"delay behind your hand:  real arm {lag_real:.0f} ms  ->  sim + compensation "
                 f"{float(z['lag_comp']):.0f} ms", (10, 22), 0.5)
        i0, i1 = np.searchsorted(tu, tt - WIN), np.searchsorted(tu, tt)
        ph = (H2 - 60) // 2
        for r, (title, ax) in enumerate((("gripper height (cm)", 2), ("gripper sideways (cm)", 1))):
            y0 = 34 + r * ph
            cv2.rectangle(pl, (40, y0 + 16), (W2 - 10, y0 + ph - 6), (70, 70, 70), 1)
            text(pl, title, (44, y0 + 13), 0.45)
            if i1 - i0 < 2:
                continue
            seg = {n: tips[n][i0:i1, ax] * 100 for n in ("hand", "real", "comp")}
            lo = min(np.nanmin(v) for v in seg.values()) - 1
            hi = max(np.nanmax(v) for v in seg.values()) + 1
            xs = 40 + (tu[i0:i1] - (tt - WIN)) / WIN * (W2 - 50)
            for n, v in seg.items():
                ys = (y0 + ph - 6) - (v - lo) / (hi - lo) * (ph - 24)
                cv2.polylines(pl, [np.stack([xs, ys], 1).astype(np.int32)], False, COL[n],
                              2 if n != "hand" else 1, cv2.LINE_AA)
            text(pl, f"{hi:.0f}", (6, y0 + 28), 0.4)
            text(pl, f"{lo:.0f}", (6, y0 + ph - 8), 0.4)
        for j, (n, lab) in enumerate((("hand", "your hand"), ("real", "real arm"), ("comp", "sim + compensation"))):
            text(pl, lab, (44 + j * 170, H2 - 8), 0.45, COL[n])
        img = np.concatenate([np.concatenate([s_img, real], 1), np.concatenate([pl, comp], 1)], 0)
        img[H2 - 1:H2 + 1] = 255
        img[:, W2 - 1:W2 + 1] = 255
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    ff.wait()
    scr.kill()
    print("saved", out)


if __name__ == "__main__":
    main()
