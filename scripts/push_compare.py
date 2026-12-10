"""Same scripted pushes on the sim arm, with and without the push-reaction controller.

    python scripts/push_compare.py           # results/push_compare.png
    python scripts/push_compare.py --video   # also results/push_compliant.mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_sim import JOINTS, PRESETS, SO101Sim  # noqa: E402
from so101_sim.controller import PushAdmittance  # noqa: E402

HOME = np.radians([0, -20, 0, 60, 0, 0])   # same mid-air pose as the measurement run
DT = 0.02
PUSHES = [  # (start, end, force N in world frame, label)
    (1.0, 3.0, [0, 3.0, 0], "3 N sideways"),
    (6.0, 7.0, [0, -6.0, 0], "6 N sideways shove"),
    (10.0, 12.0, [0, 0, -3.0], "3 N down"),
    (15.0, 17.0, [-3.0, 0, 0], "3 N back"),
    (20.0, 20.25, [0, 8.0, 0], "short tap 8 N"),
]
T_END = 24.0


def force_at(t):
    for a, b, f, lab in PUSHES:
        if a <= t < b:
            return np.array(f, float), lab
    return None, ""


def run(compliant, preset="my_arm", frames=None):
    p = PRESETS[preset]
    sim = SO101Sim(p, seed=1)
    sim.reset(HOME)
    for _ in range(50):
        sim.command(HOME)
        sim.step(DT)
    ctrl = PushAdmittance(HOME, p.arr("tau_full_duty"), load_sign=p.load_sign) if compliant else None
    log = []
    t = 0.0
    while t < T_END:
        f, lab = force_at(t)
        sim.clear_push()
        if f is not None:
            sim.push("gripper", f, sim.site_pos())
        regs = sim.read_registers()
        st = sim.read()
        goal = ctrl.update(st.q, regs["Present_Load"]) if ctrl else HOME
        sim.command(goal)
        sim.step(DT)
        t += DT
        log.append((t, np.degrees(sim.read().q - HOME), np.degrees(goal - HOME), regs["Present_Load"],
                    sim.site_pos().copy(), ctrl.blocked if ctrl else False))
        if frames is not None:
            frames(sim, t, lab, f, compliant)
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()
    out = Path(__file__).resolve().parent.parent / "results"
    stiff, comp = run(False), run(True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for log, style, name in ((stiff, ":", "servos only (stiff)"), (comp, "-", "push-reaction on")):
        t = np.array([e[0] for e in log])
        dq = np.array([e[1] for e in log])
        tip = np.array([e[4] for e in log])
        disp = np.linalg.norm(tip - tip[0], axis=1) * 1000
        ax[0].plot(t, disp, style, color="k" if style == ":" else "C3", label=name)
        for j in range(4):
            ax[1].plot(t, dq[:, j], style, color=f"C{j}", label=f"{JOINTS[j]} ({name})" if style == "-" else None)
        ld = np.array([e[3] for e in log])
        if style == "-":
            for j in range(4):
                ax[2].plot(t, ld[:, j], color=f"C{j}", label=JOINTS[j])
    for x in ax:
        for s, e, _, lab in PUSHES:
            x.axvspan(s, e, color="0.92")
    for s, e, _, lab in PUSHES:
        ax[0].text((s + e) / 2, ax[0].get_ylim()[1] * 0.98, lab, ha="center", va="top", fontsize=8)
    ax[0].set_ylabel("gripper moved (mm)")
    ax[0].legend(loc="upper right", fontsize=8)
    ax[1].set_ylabel("joint offset from home (deg)\nsolid = push-reaction on")
    ax[1].legend(fontsize=7, ncol=4, loc="lower left")
    ax[2].set_ylabel("Present_Load (raw)\npush-reaction on")
    ax[2].legend(fontsize=7, ncol=4)
    ax[2].set_xlabel("time (s)   grey = person pushing on the gripper")
    fig.tight_layout()
    fig.savefig(out / "push_compare.png", dpi=100)

    for log, name in ((stiff, "stiff"), (comp, "compliant")):
        tip = np.array([e[4] for e in log])
        t = np.array([e[0] for e in log])
        disp = np.linalg.norm(tip - tip[0], axis=1) * 1000
        print(f"{name:10s} max gripper move {disp.max():6.1f} mm | after last push back within "
              f"{disp[t > T_END - 0.5].max():.1f} mm | blocked steps {sum(e[5] for e in log)}")

    if a.video:
        import subprocess

        import mujoco
        from PIL import Image, ImageDraw, ImageFont
        W, H = 960, 540
        state = {}

        def frames(sim, t, lab, f, compliant):
            if "r" not in state:
                sim.m.vis.global_.offwidth, sim.m.vis.global_.offheight = W, H
                state["r"] = mujoco.Renderer(sim.m, H, W)
                cam = mujoco.MjvCamera()
                cam.azimuth, cam.elevation, cam.distance = 150, -20, 0.8
                cam.lookat[:] = [0.15, 0, 0.15]
                state["cam"] = cam
                state["ff"] = subprocess.Popen(
                    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                     "-r", "25", "-i", "-", "-pix_fmt", "yuv420p", "-vcodec", "libx264", str(out / "push_compliant.mp4")],
                    stdin=subprocess.PIPE)
                try:
                    state["font"] = ImageFont.truetype("DejaVuSans.ttf", 20)
                except OSError:
                    state["font"] = ImageFont.load_default()
                state["k"] = 0
            state["k"] += 1
            if state["k"] % 2:
                return
            r = state["r"]
            r.update_scene(sim.d, state["cam"])
            if f is not None:
                g = r.scene.geoms[r.scene.ngeom]
                s = sim.site_pos()
                e = s - f / np.linalg.norm(f) * (0.04 + 0.01 * np.linalg.norm(f))
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                                    np.array([1, .2, .1, 1], dtype=np.float32))
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.008, e, s)
                r.scene.ngeom += 1
            img = Image.fromarray(r.render())
            ImageDraw.Draw(img).text((14, 12), f"push-reaction ON   t={t:5.1f}s   {lab}", fill=(255, 255, 255),
                                     font=state["font"])
            state["ff"].stdin.write(np.asarray(img).tobytes())

        run(True, frames=frames)
        state["ff"].stdin.close()
        state["ff"].wait()
    print("wrote results/push_compare.png" + (" and push_compliant.mp4" if a.video else ""))


if __name__ == "__main__":
    main()
