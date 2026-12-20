"""Self-taught grasping: the SO-101 practises alone, labels every try from the gripper servo
load, and trains a dense grasp-success network from its own experience.

    python scripts\\self_grasp.py                    # 1500 practice tries + held-out tests (~1 h on CPU)
    python scripts\\self_grasp.py --tries 300        # quick run
    python scripts\\self_grasp.py --baselines-only   # just score random + hand-coded grasping

Every try:  look (wrist camera)  ->  grasp map  ->  grasp  ->  servo-load label  ->  train.
No human labels, no overhead camera, no object models: the only supervision is Present_Load
of the gripper servo after the lift.

Outputs (results/grasp/):
    log.csv              one row per practice try (what it tried, servo verdict, truth, safety)
    eval.csv             held-out test success rate at checkpoints (same 100 test scenes each time)
    curve.png            success rate vs practice tries, against random and hand-coded baselines
    model.pt             the trained network
    snap/                frames for the timelapse video (scripts/grasp_video.py)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "glfw")

import numpy as np
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from so101_sim.grasp_net import H, N_ROT, W, GraspPredictor  # noqa: E402
from so101_sim.grasp_world import MAT_CENTRE, MAT_HALF, MAX_REACH, GraspWorld  # noqa: E402

OUT = ROOT / "results" / "grasp"


# ---------------------------------------------------------------------- image <-> table
def small_to_full(u, v):
    return 2 * u + 0.5, 2 * v + 0.5


def grasp_from_pixel(world: GraspWorld, u, v, k):
    """(pixel in the 160x120 image, angle index) -> table point xy and closing direction phi."""
    uf, vf = small_to_full(u, v)
    a = k * math.pi / N_ROT
    p0 = world.pixel_to_table(uf, vf)
    p1 = world.pixel_to_table(uf + 8 * math.cos(a), vf + 8 * math.sin(a))
    return p0[:2], math.atan2(p1[1] - p0[1], p1[0] - p0[0])


def mat_mask(world: GraspWorld):
    """Pixels whose table point lies on the mat (where the arm may grasp)."""
    vv, uu = np.mgrid[0:H, 0:W]
    uf, vf = small_to_full(uu.ravel(), vv.ravel())
    p, R, f = world.camera_model()
    rays = np.stack([(uf - world.cam_w / 2) / f, -(vf - world.cam_h / 2) / f, -np.ones_like(uf)], 1) @ R.T
    t = (0.02 - p[2]) / rays[:, 2]
    pts = (p + t[:, None] * rays)[:, :2]
    inside = np.all(np.abs(pts - MAT_CENTRE) < MAT_HALF + 0.008, axis=1) & (np.linalg.norm(pts, axis=1) < MAX_REACH)
    return inside.reshape(H, W)


def foreground(img, ref, valid, thr=40):
    """Something that isn't the empty mat: colour difference to the reference picture."""
    diff = np.abs(img.astype(int) - ref.astype(int)).sum(-1)
    return (diff > thr) & valid


# ---------------------------------------------------------------------- policies
def pick_random(rng, fg, valid):
    cand = np.argwhere(fg) if fg.any() else np.argwhere(valid)
    v, u = cand[rng.integers(len(cand))]
    return int(u), int(v), int(rng.integers(N_ROT))


def pick_heuristic(rng, fg, valid):
    """Hand-coded computer vision: largest blob (connected components), grasp its centre with the
    jaws across its short axis (PCA). The classic pipeline before learned grasping."""
    if fg.sum() < 5:
        return pick_random(rng, fg, valid)
    lab, n = ndimage.label(ndimage.binary_opening(fg, iterations=1))
    if n == 0:
        return pick_random(rng, fg, valid)
    big = 1 + int(np.argmax(ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))))
    pts = np.argwhere(lab == big)[:, ::-1].astype(float)  # (u, v)
    c = pts.mean(0)
    evals, evecs = np.linalg.eigh(np.cov((pts - c).T))
    minor = evecs[:, 0]                                    # smallest spread = short side
    a = math.atan2(minor[1], minor[0]) % math.pi
    k = int(round(a / (math.pi / N_ROT))) % N_ROT
    return int(round(c[0])), int(round(c[1])), k


def pick_learned(rng, net: GraspPredictor, img, fg, valid, eps):
    q = net.predict(img)
    q_valid = np.where(valid[None], q, -1)
    if rng.random() < eps:
        u, v, k = pick_random(rng, fg, valid)
        return u, v, k, float(q[k, v, u]), True, q
    k, v, u = np.unravel_index(np.argmax(q_valid), q_valid.shape)
    return int(u), int(v), int(k), float(q[k, v, u]), False, q


# ---------------------------------------------------------------------- one try
class Practice:
    def __init__(self, seed, randomize=True):
        self.world = GraspWorld(seed=seed)
        self.rng = np.random.default_rng(seed + 1000)
        self.randomize = randomize
        self.valid = None
        self.new_scene(new_obj=False)

    def new_scene(self, new_obj=True):
        w = self.world
        if self.randomize:
            w.randomize_visuals()
        if new_obj:
            w.new_scene()
        self.valid = mat_mask(w)
        self.ref = w.reference_image()

    def look(self):
        img = self.world.wrist_image()
        return img, foreground(img, self.ref, self.valid)

    def run(self, policy, net=None, eps=0.0):
        w = self.world
        img, fg = self.look()
        pred, explore, qmap = float("nan"), True, None
        if policy == "random":
            u, v, k = pick_random(self.rng, fg, self.valid)
        elif policy == "heuristic":
            u, v, k = pick_heuristic(self.rng, fg, self.valid)
            explore = False
        else:
            u, v, k, pred, explore, qmap = pick_learned(self.rng, net, img, fg, self.valid, eps)
        xy, phi = grasp_from_pixel(w, u, v, k)
        kind = "+".join(sorted(str(w.specs[n].kind) for n in w.actives))
        res = w.attempt(xy, phi)
        return dict(img=img, u=u, v=v, k=k, xy=xy, phi=phi, pred=pred, explore=explore, res=res,
                    kind=kind, qmap=qmap)


# ---------------------------------------------------------------------- held-out test
TEST_SEED, VAL_SEED = 777, 555      # test scenes: reported only. Validation scenes: pick the checkpoint.


def evaluate(policy, net=None, n=100, seed=TEST_SEED, randomize=True):
    """Same n scenes every time and for every policy (scene i has its own seed): fresh objects,
    poses, lighting. No learning."""
    p = Practice(seed, randomize)
    succ, truth, safe, label_ok = 0, 0, 0, 0
    by_n = {}
    for i in range(n):
        p.world.rng = np.random.default_rng(seed * 1000 + i)   # scene i is the same for every policy
        p.new_scene()
        k = len(p.world.actives)
        r = p.run(policy, net, eps=0.0)["res"]
        by_n.setdefault(k, []).append(int(r.success))
        succ += r.success
        truth += r.truth
        safe += r.safe
        label_ok += r.success == r.truth
    return dict(success=succ / n, truth=truth / n, safe=safe / n, label_acc=label_ok / n,
                by_objects={str(k): [sum(v), len(v)] for k, v in sorted(by_n.items())})


# ---------------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tries", type=int, default=1500)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-n", type=int, default=100)
    ap.add_argument("--val-n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--new-object-p", type=float, default=0.3, help="chance of a new object after a try")
    ap.add_argument("--train-steps", type=int, default=3)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--warmup", type=int, default=60, help="pure exploration tries before using the net")
    ap.add_argument("--snap-every", type=int, default=1, help="save timelapse frame data every N tries")
    ap.add_argument("--baselines-only", action="store_true")
    ap.add_argument("--no-randomize", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "snap").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, (os.cpu_count() or 2)))
    rand = not a.no_randomize

    t0 = time.time()
    base_file = out / "baselines.json"
    if base_file.exists() and not a.baselines_only:
        base = json.loads(base_file.read_text())
    else:
        base = {pol: evaluate(pol, n=a.eval_n, randomize=rand) for pol in ("random", "heuristic")}
        base_file.write_text(json.dumps(base, indent=2))
    print("baselines", base, f"{time.time() - t0:.0f}s", flush=True)
    if a.baselines_only:
        return

    net = GraspPredictor(seed=a.seed, total_steps=a.tries * a.train_steps)
    P = Practice(a.seed, rand)
    buf = []                        # (img, u, v, k, label)
    log_f = open(out / "log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["try", "eps", "explore", "kind", "u", "v", "k", "x", "y", "phi", "pred", "servo_label",
                  "truth", "load", "gap", "safe", "reason", "reached", "off_mat", "loss", "t"])
    ev_f = open(out / "eval.csv", "w", newline="")
    ev = csv.writer(ev_f)
    ev.writerow(["tries", "success", "truth", "safe", "label_acc", "random", "heuristic", "val"])
    best = {"val": -1.0, "tries": 0}

    def do_eval(n_tries):
        val = evaluate("learned", net, n=a.val_n, seed=VAL_SEED, randomize=rand)["success"]
        if val >= best["val"]:
            best.update(val=val, tries=n_tries)
            net.save(out / "model_best.pt")
        r = evaluate("learned", net, n=a.eval_n, randomize=rand)
        ev.writerow([n_tries, r["success"], r["truth"], r["safe"], r["label_acc"],
                     base["random"]["success"], base["heuristic"]["success"], val])
        ev_f.flush()
        print(f"[eval] after {n_tries} tries: val {val:.0%}  test success {r['success']:.0%} (random "
              f"{base['random']['success']:.0%}, hand-coded {base['heuristic']['success']:.0%}) "
              f"safe {r['safe']:.0%} label acc {r['label_acc']:.0%}", flush=True)
        return r

    do_eval(0)
    loss = float("nan")
    streak = 0
    for i in range(1, a.tries + 1):
        eps = 1.0 if i <= a.warmup else max(0.1, 0.6 * math.exp(-(i - a.warmup) / 250))
        if streak >= 4:            # stuck on one object: try something different (it may move the object)
            eps = 1.0
        out_try = P.run("learned", net, eps=eps)
        r = out_try["res"]
        streak = 0 if r.success else streak + 1
        label = float(r.success)
        buf.append((out_try["img"], out_try["u"], out_try["v"], out_try["k"], label))
        # learn: newest try + a replay batch, positives up-weighted while they are rare
        if len(buf) >= 16:
            labels = np.array([b[4] for b in buf])
            pos = max(labels.mean(), 0.05)
            w_pos = min((1 - pos) / pos, 4.0)
            for _ in range(a.train_steps):
                idx = list(rng_choice(len(buf), a.batch - 1)) + [len(buf) - 1]
                bb = [buf[j] for j in idx]
                ws = [w_pos if b[4] > 0.5 else 1.0 for b in bb]
                loss = net.train_step([b[0] for b in bb], [b[3] for b in bb],
                                      [(b[1], b[2]) for b in bb], [b[4] for b in bb], ws)
        log.writerow([i, round(eps, 3), int(out_try["explore"]), out_try["kind"], out_try["u"], out_try["v"],
                      out_try["k"], round(float(out_try["xy"][0]), 4), round(float(out_try["xy"][1]), 4),
                      round(out_try["phi"], 3), round(out_try["pred"], 3), int(r.success), int(r.truth),
                      round(r.load, 1), round(r.gap, 3), int(r.safe), r.reason, int(r.reached),
                      int(r.off_mat), round(loss, 4), round(time.time() - t0, 1)])
        if i % a.snap_every == 0:
            np.savez_compressed(out / "snap" / f"try_{i:05d}.npz", img=out_try["img"], u=out_try["u"],
                                v=out_try["v"], k=out_try["k"], success=r.success,
                                q=(out_try["qmap"].max(0) * P.valid * 255).astype(np.uint8) if out_try["qmap"] is not None
                                else np.zeros((H, W), np.uint8))
        if i % 25 == 0:
            log_f.flush()
            recent = np.array([b[4] for b in buf[-50:]]).mean()
            print(f"try {i}: last-50 success {recent:.0%} eps {eps:.2f} loss {loss:.3f} "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
        # reset the scene: new object sometimes, always when it left the mat
        if r.off_mat or P.rng.random() < a.new_object_p:
            P.new_scene()
        if i % a.eval_every == 0:
            net.save(out / "model.pt")
            do_eval(i)
    net.save(out / "model.pt")
    log_f.close()
    ev_f.close()
    # the checkpoint picked on the validation scenes, scored once on the test scenes
    sel = GraspPredictor()
    sel.load(out / "model_best.pt")
    r = evaluate("learned", sel, n=a.eval_n, randomize=rand)
    r.update(tries=best["tries"], val=best["val"])
    (out / "selected.json").write_text(json.dumps(r, indent=2))
    print(f"selected checkpoint (best on validation) after {best['tries']} tries: test {r['success']:.0%}", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


_rng = np.random.default_rng(123)


def rng_choice(n, k):
    return _rng.integers(0, n, size=k)


if __name__ == "__main__":
    main()
