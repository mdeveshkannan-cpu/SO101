"""Figures for the real-arm hand-teleop run: lag over time and a ghost render at one moment.

    python scripts/make_lag_figures.py results/teleop_real_20261221_031354.csv
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "real")]
from so101_sim import SO101Sim  # noqa: E402
from so101_sim.ghost import Ghost  # noqa: E402
from so101_sim.ik import ArmIK  # noqa: E402
from so101_sim.teleop import TeleopConfig  # noqa: E402
from sysid_run import load_map, to_rad  # noqa: E402

J = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
OUT = ROOT / "docs" / "img"


def main(csv):
    d = pd.read_csv(csv)
    jm, ik, cfg = load_map(), ArmIK(), TeleopConfig()
    t = d[(d.phase == "teleop") & (d.tracking == 1)].copy()
    qs = np.array([to_rad(r[[f"goal_{j}" for j in J]].to_numpy(int), jm) for _, r in t.iterrows()])
    qr = np.array([to_rad(r[[f"pos_{j}" for j in J]].to_numpy(int), jm) for _, r in t.iterrows()])
    tip = lambda q: ik.fk(q[:4], q[4])[0]  # noqa: E731
    S, R, T = np.array([tip(q) for q in qs]), np.array([tip(q) for q in qr]), t[["tx", "ty", "tz"]].to_numpy()
    es, er = np.linalg.norm(S - T, axis=1) * 100, np.linalg.norm(R - T, axis=1) * 100
    tt = t.t.to_numpy() - t.t.iloc[0]
    print(f"sent behind hand: mean {es.mean():.1f} cm, median {np.median(es):.1f}, p95 {np.percentile(es, 95):.1f}")
    print(f"real behind hand: mean {er.mean():.1f} cm, median {np.median(er):.1f}, p95 {np.percentile(er, 95):.1f}")
    print(f"real behind sent: mean {np.linalg.norm(R - S, axis=1).mean() * 100:.1f} cm")

    # 1) lag over time: the busiest 60 s window
    gaps = np.where(np.diff(tt) > 0.5)[0]
    w = 60.0
    starts = np.arange(0, max(tt[-1] - w, 0) + 1, 1.0)
    best = max(starts, key=lambda s: er[(tt >= s) & (tt < s + w)].sum())
    m = (tt >= best) & (tt < best + w)
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=200)
    x = tt[m] - best
    xs = x.copy(); xs[1:][np.diff(x) > 0.5] = np.nan  # break the line where the hand was held
    ax.plot(xs, es[m], color="#3B6FD8", lw=1.4, label="sent arm (smoothed, delay-compensated)")
    ax.plot(xs, er[m], color="#E4572E", lw=1.4, label="real arm (motor readings)")
    ax.set_xlabel("time (s)"); ax.set_ylabel("behind the hand (cm)")
    ax.set_xlim(0, w); ax.set_ylim(0, None)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.25)
    ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
    ax.set_title(f"Real SO-101 following my hand · mean lag: sent {es.mean():.1f} cm, real {er.mean():.1f} cm",
                 fontsize=9, loc="left", pad=22)
    fig.tight_layout(); fig.savefig(OUT / "teleop_lag.png"); plt.close(fig)
    del gaps

    # 2) ghost render at a moment with a typical-large lag (~80th percentile)
    k = int(np.argsort(er)[int(len(er) * 0.8)])
    sim = SO101Sim("my_arm", scene=ROOT / "model" / "scene.xml")
    m_ = sim.m; m_.vis.global_.offwidth = 1600; m_.vis.global_.offheight = 1200; d_ = mujoco.MjData(m_)
    d_.qpos[sim.qadr] = qs[k]
    mujoco.mj_forward(m_, d_)
    real = Ghost(m_, sim.qadr, (0.55, 0.55, 0.55, 0.45)); real.set(qr[k])
    hq, _ = ik.solve(T[k], cfg.pitch_low if T[k][2] < cfg.pitch_blend_z[0] else
                     (cfg.pitch_high if T[k][2] > cfg.pitch_blend_z[1] else
                      cfg.pitch_low + (cfg.pitch_high - cfg.pitch_low) *
                      (T[k][2] - cfg.pitch_blend_z[0]) / (cfg.pitch_blend_z[1] - cfg.pitch_blend_z[0])), qs[k][4])
    hand = Ghost(m_, sim.qadr, (0.25, 0.5, 1.0, 0.35)); hand.set(np.append(hq, qs[k][5]))
    r = mujoco.Renderer(m_, 900, 1200)
    cam = mujoco.MjvCamera(); cam.lookat[:] = (0.12, 0.0, 0.14); cam.distance = 0.62
    cam.azimuth, cam.elevation = 115, -18
    r.update_scene(d_, camera=cam)
    real.draw(r.scene); hand.draw(r.scene)
    img = r.render()
    plt.imsave(OUT / "teleop_ghosts.png", img)
    print(f"ghost frame at t={tt[k]:.1f}s: sent {es[k]:.1f} cm, real {er[k]:.1f} cm behind")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results" / "teleop_real_20261221_031354.csv")
