"""Replay a logged run (hold_real_*.csv, dance_real_*.csv, ...) in MuJoCo and save an MP4.

Left: the MuJoCo arm at the measured joint angles, with a faint ghost of the target (home) pose.
Right: how far each joint was pushed away from its target (deg), with a moving time cursor.

    python real/replay_mujoco.py results/hold_real_XXXX.csv [--out video.mp4] [--fps 25]
Needs offscreen rendering (MUJOCO_GL=egl on Linux; Windows works as is) and ffmpeg on PATH.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "glfw")
import mujoco  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
NAMES = ["base", "shoulder", "elbow", "wrist flex", "wrist roll"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--size", type=int, default=720)
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    out = Path(a.out or Path(a.csv).with_suffix(".mp4"))
    t = d["t"].values.astype(float)
    q = np.radians(d[[f"pos_{j}" for j in JOINTS]].values.astype(float))
    ref = np.radians(d[[f"dance_{j}" for j in JOINTS]].values.astype(float))
    dev = np.degrees(q - ref)[:, :5]

    m = mujoco.MjModel.from_xml_path(str(ROOT / "model" / "scene.xml"))
    data = mujoco.MjData(m)
    qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in JOINTS])
    H = a.size
    W_PLOT = int(H * 0.8)
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, H)
    m.vis.global_.offheight = max(m.vis.global_.offheight, H)
    r = mujoco.Renderer(m, H, H)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.15, 0.0, 0.15]
    cam.distance, cam.azimuth, cam.elevation = 0.75, 135, -20

    def render(qq):
        data.qpos[qadr] = qq
        mujoco.mj_forward(m, data)
        r.update_scene(data, cam)
        return r.render().astype(np.float32)

    # plot background, drawn once
    dpi = 100
    fig, ax = plt.subplots(figsize=(W_PLOT / dpi, H / dpi), dpi=dpi)
    for i, n in enumerate(NAMES):
        ax.plot(t, dev[:, i], lw=1.4, label=n)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("pushed away from target (deg)")
    ax.set_title(Path(a.csv).name, fontsize=9)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(t[0], t[-1])
    fig.tight_layout()
    fig.canvas.draw()
    bg = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    x0, x1 = ax.transData.transform([(t[0], 0), (t[-1], 0)])[:, 0]
    y_top, y_bot = (H - ax.bbox.y1, H - ax.bbox.y0)
    plt.close(fig)

    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{H + W_PLOT}x{H}", "-r", str(a.fps), "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", str(out)],
                          stdin=subprocess.PIPE)
    for tt in np.arange(t[0], t[-1], 1.0 / a.fps):
        k = min(int(np.searchsorted(t, tt)), len(t) - 1)
        real = render(q[k])
        ghost = render(ref[k])
        img = np.clip(0.72 * real + 0.28 * ghost, 0, 255).astype(np.uint8)
        pl = bg.copy()
        x = int(round(x0 + (x1 - x0) * (tt - t[0]) / max(t[-1] - t[0], 1e-9)))
        pl[int(y_top):int(y_bot), max(x - 1, 0):x + 1] = (200, 0, 0)
        ff.stdin.write(np.concatenate([img, pl], axis=1).tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"saved {out}  ({t[-1] - t[0]:.0f} s, max push per joint {np.abs(dev).max(0).round(1).tolist()} deg)")


if __name__ == "__main__":
    main()
