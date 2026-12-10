"""Hold the arm at a fixed pose, push it with scripted forces, and render a video + plot.

    python scripts/push_video.py                    # results/push_demo.mp4 and .png
    python scripts/push_video.py --preset isaac_9064

Needs ffmpeg on PATH for the mp4. On a headless Linux box, set MUJOCO_GL=egl.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_sim import JOINTS, SO101Sim  # noqa: E402

POSE = np.array([0.0, 0.7, -0.9, 0.5, 0.0, 0.0])  # arm reaching forward, gripper tilted down
CTRL_DT, FPS = 0.02, 25
# (start s, end s, force in world frame N, label)
PUSHES = [
    (1.0, 2.5, [0, 3.0, 0], "3 N sideways"),
    (4.0, 5.5, [0, 0, -4.0], "4 N down"),
    (7.0, 8.5, [-4.0, 0, 0], "4 N back toward base"),
    (10.0, 11.0, [0, -10.0, 0], "10 N sideways (hard shove)"),
]
T_END = 13.5
W, H = 960, 540


def force_at(t):
    for a, b, f, label in PUSHES:
        if a <= t < b:
            return np.array(f, float), label
    return None, "no push"


def add_arrow(scene, start, force):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    end = start - force / np.linalg.norm(force) * (0.04 + 0.012 * np.linalg.norm(force))
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                        np.array([1, 0.2, 0.1, 1], dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.008, end, start)
    scene.ngeom += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="my_arm")
    ap.add_argument("--out", default="results/push_demo")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    sim = SO101Sim(args.preset)
    sim.reset(POSE)
    for _ in range(25):  # settle under gravity first
        sim.command(POSE)
        sim.step(CTRL_DT)
    sim.d.time = 0.0
    sim._history.clear(); sim._record()

    sim.m.vis.global_.offwidth, sim.m.vis.global_.offheight = W, H
    r = mujoco.Renderer(sim.m, H, W)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 135, -22, 0.85
    cam.lookat[:] = [0.2, 0.0, 0.15]
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p",
                           "-vcodec", "libx264", str(out.with_suffix(".mp4"))], stdin=subprocess.PIPE)
    log = []
    frame_every = round(1 / FPS / CTRL_DT)
    step = 0
    while sim.d.time < T_END:
        f, label = force_at(sim.d.time)
        sim.clear_push()
        if f is not None:
            sim.push("gripper", f, sim.site_pos())
        sim.command(POSE)
        sim.step(CTRL_DT)
        st = sim.read()
        log.append((sim.d.time, np.degrees(st.q - POSE), st.load.copy(), f if f is not None else np.zeros(3)))
        if step % frame_every == 0:
            r.update_scene(sim.d, cam)
            if f is not None:
                add_arrow(r.scene, sim.site_pos(), f)
            img = Image.fromarray(r.render())
            dr = ImageDraw.Draw(img)
            dev = np.degrees(st.q - POSE)
            lines = [f"t = {sim.d.time:5.2f} s    push: {label}", "",
                     "joint            offset    Present_Load"]
            lines += [f"{j:<15} {dev[i]:+6.2f} deg   {int(st.load[i]):+5d}" for i, j in enumerate(JOINTS[:5])]
            dr.rectangle([8, 8, 400, 30 + 22 * len(lines)], fill=(0, 0, 0))
            for k, line in enumerate(lines):
                dr.text((16, 14 + 22 * k), line, fill=(255, 255, 255), font=font)
            dr.text((16, H - 30), f"SO-101 sim, preset {args.preset}: servos hold a fixed pose", fill=(255, 255, 255), font=font)
            ff.stdin.write(np.asarray(img).tobytes())
        step += 1
    ff.stdin.close()
    ff.wait()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.array([e[0] for e in log])
    dev = np.array([e[1] for e in log])
    load = np.array([e[2] for e in log])
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for i in range(5):
        ax[0].plot(t, dev[:, i], label=JOINTS[i])
        ax[1].plot(t, load[:, i], label=JOINTS[i])
    for a in ax:
        for s, e, _, lab in PUSHES:
            a.axvspan(s, e, color="0.9")
    for s, e, _, lab in PUSHES:
        ax[0].text((s + e) / 2, ax[0].get_ylim()[1], lab, ha="center", va="bottom", fontsize=8)
    ax[0].set_ylabel("deflection from held pose (deg)")
    ax[1].set_ylabel("Present_Load (0.1 % duty)")
    ax[1].set_xlabel("time (s)   grey = pushing on the gripper")
    ax[0].legend(fontsize=8, ncol=5, loc="lower left")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=110)
    print("wrote", out.with_suffix(".mp4"), "and", out.with_suffix(".png"))


if __name__ == "__main__":
    main()
