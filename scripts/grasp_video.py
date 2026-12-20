"""Videos and figures for the self-taught grasping run.

    python scripts\\grasp_video.py --timelapse      # every practice try, one frame each + live curve
    python scripts\\grasp_video.py --demo           # real-time: untrained tries, then trained tries
    python scripts\\grasp_video.py --curve          # results/grasp/curve.png
    python scripts\\grasp_video.py --maps           # grasp-map overlays on test scenes (grasp_maps.png)
    python scripts\\grasp_video.py --all
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "glfw")

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from so101_sim.grasp_net import N_ROT, GraspPredictor  # noqa: E402
import self_grasp as G  # noqa: E402

OUT = ROOT / "results" / "grasp"
GREEN, RED, WHITE, GREY = (40, 200, 90), (230, 60, 50), (245, 245, 245), (150, 150, 150)
BG = (22, 24, 28)
CMAP = plt.get_cmap("inferno")


def font(size):
    for name in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def overlay(img, qmax=None, u=None, v=None, k=None, ok=None, scale=3, alpha=0.55):
    """Wrist picture (120x160) enlarged, grasp map blended on top, the tried grasp drawn as jaws."""
    big = np.kron(img, np.ones((scale, scale, 1), np.uint8)).astype(float)
    if qmax is not None:
        q = np.kron(qmax.astype(float) / 255.0, np.ones((scale, scale)))
        col = CMAP(0.35 + 0.65 * q)[..., :3] * 255
        a = alpha * np.clip((q - 0.35) / 0.45, 0, 1)[..., None]     # only show confident grasp areas
        big = big * (1 - a) + col * a
    im = Image.fromarray(big.astype(np.uint8))
    if u is not None:
        d = ImageDraw.Draw(im)
        ang = k * math.pi / N_ROT
        cx, cy = (u + 0.5) * scale, (v + 0.5) * scale
        half = 24 * scale / 2        # ~55 mm jaw opening is ~48 px in the small image
        dx, dy = math.cos(ang), math.sin(ang)
        c = (GREEN if ok else RED) if ok is not None else WHITE
        p1, p2 = (cx - dx * half, cy - dy * half), (cx + dx * half, cy + dy * half)
        d.line([p1, p2], fill=c, width=3)
        for px, py in (p1, p2):    # jaw plates
            d.line([(px - dy * 9, py + dx * 9), (px + dy * 9, py - dx * 9)], fill=c, width=6)
        d.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=c)
    return np.asarray(im)


def best_model(out):
    return out / "model_best.pt" if (out / "model_best.pt").exists() else out / "model.pt"


def read_log(out):
    with open(out / "log.csv") as f:
        return list(csv.DictReader(f))


def read_eval(out):
    p = out / "eval.csv"
    if not p.exists():
        return []
    with open(p) as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


# ---------------------------------------------------------------------- curve
def make_curve(out, path=None, upto=None, size=(7.6, 4.6), dpi=150):
    rows = read_log(out)
    ev = read_eval(out)
    base = json.loads((out / "baselines.json").read_text())
    n = len(rows) if upto is None else upto
    s = np.array([int(r["servo_label"]) for r in rows[:n]], float)
    expl = np.array([int(r["explore"]) for r in rows[:n]])
    fig, ax = plt.subplots(figsize=size, dpi=dpi)
    ax.axhline(base["random"]["success"] * 100, color="#9aa0a6", ls=":", lw=1.5, label="random grasps")
    ax.axhline(base["heuristic"]["success"] * 100, color="#e3a008", ls="--", lw=1.5,
               label="hand-coded vision (blob centre + PCA)")
    if n >= 10:
        k = 100
        x = np.arange(1, n + 1)
        roll = np.array([s[max(0, i - k + 1):i + 1].mean() for i in range(n)]) * 100
        ax.plot(x, roll, color="#4c8bf5", lw=1.2, alpha=0.6, label="practice, last 100 tries (incl. exploring)")
        g = expl == 0
        if g.sum() > 20:
            sg = np.where(g, s, np.nan)
            rg = [np.nanmean(sg[max(0, i - k + 1):i + 1]) if g[max(0, i - k + 1):i + 1].sum() >= 30 else np.nan
                  for i in range(n)]
            ax.plot(x, np.array(rg) * 100, color="#4c8bf5", lw=2.2, label="practice, own choices only")
    ev = [e for e in ev if e["tries"] <= n]
    if ev:
        ax.plot([e["tries"] for e in ev], [e["success"] * 100 for e in ev], "o-", color="#1e8e3e", lw=2.4,
                ms=6, label="held-out test (100 new scenes)")
        last = ev[-1]
        ax.annotate(f"{last['success']:.0%}", (last["tries"], last["success"] * 100), textcoords="offset points",
                    xytext=(6, 6), color="#1e8e3e", fontsize=11, weight="bold")
    total = len(rows) if upto is None else max(len(rows), 1)
    ax.set_xlim(0, max(total, 10))
    ax.set_ylim(0, 102)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("practice tries (no human labels: the gripper servo load is the only teacher)")
    ax.set_ylabel("grasp success (%)")
    ax.set_title("SO-101 teaches itself to grasp", loc="left", weight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8, frameon=False,
              ncol=3 if size[0] >= 7 else 2)
    fig.tight_layout()
    if path is None:
        fig.canvas.draw()
        a = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        return a
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------- timelapse
def make_timelapse(out, fps=30, every=1):
    rows = read_log(out)
    snaps = sorted((out / "snap").glob("try_*.npz"))
    if not snaps:
        print("no snapshots")
        return
    path = out / "timelapse.mp4"
    wr = imageio.get_writer(path, fps=fps, codec="libx264", quality=7, macro_block_size=8)
    f_big, f_small = font(30), font(20)
    succ = np.array([int(r["servo_label"]) for r in rows], float)
    curve_cache = {}
    for j, sp in enumerate(snaps[::every]):
        z = np.load(sp)
        i = int(sp.stem.split("_")[1])
        panel = overlay(z["img"], z["q"] if z["q"].any() else None, int(z["u"]), int(z["v"]), int(z["k"]),
                        bool(z["success"]), scale=4)                   # 480 x 640
        key = (i // 25) * 25
        if key not in curve_cache:
            curve_cache = {key: make_curve(out, upto=max(key, 10), size=(6.4, 4.8), dpi=100)}
        curve = np.asarray(Image.fromarray(curve_cache[key]).resize((640, 480)))
        canvas = Image.new("RGB", (1280, 600), BG)
        canvas.paste(Image.fromarray(panel), (0, 120))
        canvas.paste(Image.fromarray(curve), (640, 120))
        d = ImageDraw.Draw(canvas)
        last = succ[max(0, i - 100):i].mean() if i > 0 else 0
        d.text((20, 18), f"Self-taught grasping  |  try {i}", font=f_big, fill=WHITE)
        d.text((20, 62), f"success over the last 100 tries: {last:.0%}   "
                          f"(wrist camera + grasp map; green = held, red = missed)", font=f_small, fill=GREY)
        wr.append_data(np.asarray(canvas))
    wr.close()
    print("wrote", path)


# ---------------------------------------------------------------------- real-time demo
class Recorder:
    def __init__(self, world, w=640, h=480):
        self.world = world
        self.r = mujoco.Renderer(world.m, h, w)
        self.frames = []
        self.n = 0
        self.side = None

    def __call__(self, world):
        self.n += 1
        if self.n % 2:            # 50 Hz control -> 25 fps video
            return
        self.r.update_scene(world.d, camera="overview")
        self.frames.append((self.r.render().copy(), self.side))


def compose(frame, side, title, sub, f_big, f_small):
    canvas = Image.new("RGB", (1280, 600), BG)
    canvas.paste(Image.fromarray(frame), (0, 110))
    if side is not None:
        canvas.paste(Image.fromarray(side), (640, 110))
    d = ImageDraw.Draw(canvas)
    d.text((20, 16), title, font=f_big, fill=WHITE)
    d.text((20, 60), sub, font=f_small, fill=GREY)
    return np.asarray(canvas)


def make_demo(out, n_each=4, seed=2024):
    n_each = int(os.environ.get("DEMO_N", n_each))
    net = GraspPredictor()
    net.load(best_model(out))
    path = out / "before_after.mp4"
    wr = imageio.get_writer(path, fps=25, codec="libx264", quality=8, macro_block_size=8)
    f_big, f_small = font(30), font(20)
    for stage, policy, title in (("before", "random", "Before practice: untrained (random grasps)"),
                                 ("after", "learned", "After self-taught practice: grasp map from the wrist camera")):
        P = G.Practice(seed, randomize=False)        # nominal lighting for the video
        rec = Recorder(P.world)
        P.world.frame_hook = rec
        hits = 0
        for t in range(n_each):
            P.new_scene()
            img, fg = P.look()
            if policy == "random":
                u, v, k = G.pick_random(P.rng, fg, P.valid)
                q = None
            else:
                u, v, k, _, _, qm = G.pick_learned(P.rng, net, img, fg, P.valid, 0.0)
                q = (qm.max(0) * P.valid * 255).astype(np.uint8)
            side_pre = overlay(img, q, u, v, k, None, scale=4)
            rec.side = side_pre
            xy, phi = G.grasp_from_pixel(P.world, u, v, k)
            start = len(rec.frames)
            res = P.world.attempt(xy, phi)
            hits += res.success
            side_post = overlay(img, q, u, v, k, res.success, scale=4)
            verdict = (f"servo load {res.load:.0f} -> HELD" if res.success else f"servo load {res.load:.0f} -> missed")
            for fr, _ in [(rec.frames[start][0], None)] * 12:                         # pause on the plan
                wr.append_data(compose(fr, side_pre, title, f"try {t + 1}: planning from the wrist image", f_big, f_small))
            for j, (fr, _) in enumerate(rec.frames[start:]):
                late = j > 0.55 * (len(rec.frames) - start)
                wr.append_data(compose(fr, side_post if late else side_pre, title,
                                       f"try {t + 1}: " + (verdict if late else "grasping..."), f_big, f_small))
            rec.frames.clear()
        print(stage, hits, "/", n_each)
    wr.close()
    print("wrote", path)


def make_maps(out, n=8, seed=4242):
    net = GraspPredictor()
    net.load(best_model(out))
    P = G.Practice(seed)
    tiles = []
    for t in range(n):
        P.new_scene()
        img, fg = P.look()
        u, v, k, _, _, qm = G.pick_learned(P.rng, net, img, fg, P.valid, 0.0)
        res = P.world.attempt(*G.grasp_from_pixel(P.world, u, v, k))
        tiles.append(overlay(img, (qm.max(0) * P.valid * 255).astype(np.uint8), u, v, k, res.success, scale=2))
    rows = [np.concatenate(tiles[i:i + 4], 1) for i in range(0, n, 4)]
    Image.fromarray(np.concatenate(rows, 0)).save(out / "grasp_maps.png")
    print("wrote", out / "grasp_maps.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timelapse", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--curve", action="store_true")
    ap.add_argument("--maps", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    if a.curve or a.all:
        make_curve(out, out / "curve.png")
        print("wrote", out / "curve.png")
    if a.maps or a.all:
        make_maps(out)
    if a.timelapse or a.all:
        make_timelapse(out, every=a.every)
    if a.demo or a.all:
        make_demo(out)


if __name__ == "__main__":
    main()
