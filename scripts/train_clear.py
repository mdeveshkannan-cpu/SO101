"""100 simulated arms teach themselves to clear a cluttered desk. Runs on the PC by itself.

    python scripts\\train_clear.py                    # train; Ctrl+C any time, the same command goes on
    python scripts\\train_clear.py --live             # the same, with a live window of all 100 arms
    python scripts\\train_clear.py --rounds 60        # how many rounds in total
    python scripts\\train_clear.py --test             # only score the best network on 100 test desks

One round = 100 arms, each with its own desk of 3-6 items. Every arm looks left, ahead and right, lets the shared
network choose a grasp, tries it, and the gripper servo says if it holds something. That label is the only
teacher. What it holds goes in the box; it goes on until the camera sees nothing or it runs out of tries.
After each round the network learns from all tries so far.

In results\\clear_train\\:
    round_001.png ...   the 100 desks after each round, green edge = cleared
    video_round_*.mp4   nine arms at work (round 1 and every 5th), learning.mp4 = all round pictures in a row
    curve.png, log.csv  desks cleared and grasp success per round, scores on fixed validation desks
    model.pt            latest network + state (for going on), model_best.pt = best on the validation desks
"""

from __future__ import annotations

import argparse
import csv
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "glfw")
os.environ.setdefault("OMP_NUM_THREADS", "1")            # one thread per arm process; the learner sets its own

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "clear_train"
ARMS, KEEP = 100, 12000       # KEEP = newest tries to learn from (about 0.7 GB of memory)
COLS = "round eps desks items grasp label_ok table_touches tries val_desks val_items minutes".split()
LIVE_TICKS = 5                  # sim steps per picture in the live window
FILM, FILM_TICKS = 9, 12         # arms in a video, sim steps (20 ms) per frame
VAL_SEED, TEST_SEED = 50_000_000, 70_000_000

TH, TW = 144, 192                # size of one arm's picture
_w = _net = _live = None


def _init(live=None):
    global _w, _net, _live
    _live = live
    import torch
    torch.set_num_threads(1)
    from so101_sim.desk_world import DeskWorld
    from so101_sim.grasp_net import GraspPredictor
    _w, _net = DeskWorld(), GraspPredictor()


def clear_one(job):
    """One arm clears one desk. -> tries for learning + score"""
    import torch
    from so101_sim.desk_world import VIEWS
    from so101_sim.grasp_net import N_ROT
    seed, weights, eps, film, *slot = job
    _net.net.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    w = _w
    w.rng = np.random.default_rng(seed)
    rng = np.random.default_rng(seed + 1)
    w.new_desk(int(rng.integers(3, 7)))
    n0, tries, bad, seen_empty = w.start_n, [], [], False
    refs = []
    for az in VIEWS:
        refs.append(w.picture(az, empty=True).astype(int))
    limit = 2 * n0 + 2
    frames, tick, pause = [], [0], [0.0]

    def shoot(world):
        tick[0] += 1
        if film and tick[0] % FILM_TICKS == 0:
            frames.append(cv2.imencode(".jpg", world.thumb()[:, :, ::-1])[1])
        if tile is not None and tick[0] % LIVE_TICKS == 0 and time.time() > pause[0]:
            t = time.time()
            tile[:] = world.thumb()[:, :, ::-1]
            info[:] = 1, world.picked, n0
            pause[0] = time.time() + 4 * (time.time() - t)      # drawing gets at most a fifth of the time
    tile = info = None
    if _live is not None and slot:
        i = slot[0]
        tile = np.frombuffer(_live[0], np.uint8).reshape(-1, TH, TW, 3)[i]
        info = np.frombuffer(_live[1], np.int32).reshape(-1, 3)[i]
    if film or tile is not None:
        if film:
            import cv2
        w.frame_hook = shoot
    seen = {}                                            # pictures and maps, kept until something can have moved
    while len(tries) < limit:
        best = None
        cands = []
        for az, ref in zip(VIEWS, refs):
            if az not in seen:
                img = w.picture(az)
                seen[az] = [img, (np.abs(img.astype(int) - ref).sum(-1) > 45) & w.valid(), w.camera_model(), None]
            img, fg, cam, q = seen[az]
            if fg.sum() < 12:
                continue
            if rng.random() < eps:
                v, u = np.argwhere(fg)[rng.integers(fg.sum())]
                cands.append((rng.random(), int(u), int(v), int(rng.integers(N_ROT)), img, cam, az))
                continue
            if q is None:
                q = seen[az][3] = _net.predict(img)
            score = np.where(fg[None], q, -1.0)
            for bu, bv, bk, baz in bad:                  # don't repeat a grasp that just failed
                if baz == az:
                    score[max(0, bk - 1):bk + 2, max(0, bv - 4):bv + 5, max(0, bu - 4):bu + 5] *= 0.3
            k, v, u = np.unravel_index(np.argmax(score), score.shape)
            cands.append((float(score[k, v, u]), int(u), int(v), int(k), img, cam, az))
        if not cands:
            seen_empty = True
            break
        best = max(cands, key=lambda c: c[0])
        _, u, v, k, img, cam, az = best
        p, R, f = cam

        def table(uf, vf):
            ray = R @ np.array([(uf - w.cam_w / 2) / f, -(vf - w.cam_h / 2) / f, -1.0])
            return (p + (0.02 - p[2]) / ray[2] * ray)[:2]
        a = k * math.pi / N_ROT
        p0, p1 = table(2 * u + .5, 2 * v + .5), table(2 * u + .5 + 8 * math.cos(a), 2 * v + .5 + 8 * math.sin(a))
        r = w.grasp(p0, math.atan2(*(p1 - p0)[::-1]))
        tries.append((img, u, v, k, r["success"], r["reached"], r["truth"], r["safe"]))
        if r["reached"]:
            seen = {}
        if r["success"]:
            bad = []
        else:
            bad.append((u, v, k, az))
    w.frame_hook = None
    left = len(w.actives)                                # knocked out of the area counts as not cleared
    if tile is not None:
        tile[:] = w.thumb()[:, :, ::-1]
        info[:] = 2 if left == 0 else 3, w.picked, n0
    return dict(tries=tries, n0=n0, picked=w.picked, left=left, seen_empty=seen_empty, thumb=w.thumb(), frames=frames)


def play(pool, net, seeds, eps, film=0, window=None, title=""):
    weights = {k: v.detach().cpu().numpy() for k, v in net.net.state_dict().items()}
    jobs = pool.map_async(clear_one, [(s, weights, eps, i < film, i) for i, s in enumerate(seeds)], chunksize=1)
    if window is not None:
        window.start(len(seeds), title)
    while not jobs.ready():
        jobs.wait(0.1)
        if window is not None:
            window.draw()
    return jobs.get()


class Window:
    """All arms of the round in one window. Closing it does not stop the training."""
    NAME = "SO-101 training: all arms (Q = close window, training goes on)"

    def __init__(self, arms):
        self.pix, self.info = mp.RawArray("B", arms * TH * TW * 3), mp.RawArray("i", arms * 3)
        self.open, self.made, self.n, self.title, self.last = True, False, 0, "", 0.0

    def start(self, n, title):
        self.n, self.title = n, title
        tiles = np.frombuffer(self.pix, np.uint8)        # waiting desks show their last picture, dimmed
        tiles[:] = tiles // 5 * 2 + 20
        np.frombuffer(self.info, np.int32)[:] = 0

    def preload(self, path):
        """Fill the tiles from the last saved round picture."""
        import cv2
        im = cv2.imread(str(path))
        tiles = np.frombuffer(self.pix, np.uint8).reshape(-1, TH, TW, 3)
        cols = 0 if im is None else im.shape[1] // (TW + 6)
        for i in range(min(len(tiles), cols * ((im.shape[0] - 44) // (TH + 6))) if cols else 0):
            y, x = 44 + i // cols * (TH + 6) + 3, i % cols * (TW + 6) + 3
            tiles[i] = im[y:y + TH, x:x + TW]

    def page(self):
        import cv2
        tiles = np.frombuffer(self.pix, np.uint8).reshape(-1, TH, TW, 3)
        info = np.frombuffer(self.info, np.int32).reshape(-1, 3)[: self.n].copy()
        cols = math.ceil(math.sqrt(self.n))
        rows = math.ceil(self.n / cols)
        page = np.full((rows * (TH + 6) + 44, cols * (TW + 6), 3), 24, np.uint8)
        for i, (st, got, n) in enumerate(info):
            y, x = 44 + i // cols * (TH + 6), i % cols * (TW + 6)
            page[y:y + TH + 6, x:x + TW + 6] = [(60, 60, 60), (255, 255, 255), (60, 200, 60), (40, 120, 230)][st]
            page[y + 3:y + 3 + TH, x + 3:x + 3 + TW] = tiles[i]
            if st:
                cv2.putText(page, f"{got}/{n}", (x + 8, y + 22), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        done, ok = int((info[:, 0] > 1).sum()), int((info[:, 0] == 2).sum())
        cv2.putText(page, f"{self.title}: {done} of {self.n} desks done, {ok} cleared", (10, 30), 0, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        return page

    def draw(self, note=None):
        import cv2
        if note:
            self.title = note
        if not self.open or time.time() - self.last < 0.08:
            return
        self.last = time.time()
        page = self.page()
        if not self.made:
            cv2.namedWindow(self.NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.NAME, 1150, 1150 * page.shape[0] // page.shape[1])
            self.made = True
        cv2.imshow(self.NAME, page)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27) or cv2.getWindowProperty(self.NAME, cv2.WND_PROP_VISIBLE) < 1:
            self.open = False
            cv2.destroyAllWindows()


def score(res):
    t = [x for r in res for x in r["tries"]]
    return dict(desks=np.mean([r["left"] == 0 for r in res]), items=sum(r["picked"] for r in res) / sum(r["n0"] for r in res),
                grasp=np.mean([x[4] for x in t]) if t else 0, unsafe=sum(not x[7] for x in t), tries=len(t),
                label=np.mean([x[4] == x[6] for x in t]) if t else 0)


def picture(res, title, path):
    import cv2
    h, w = res[0]["thumb"].shape[:2]
    cols = math.ceil(math.sqrt(len(res)))
    rows = math.ceil(len(res) / cols)
    page = np.full((rows * (h + 6) + 44, cols * (w + 6), 3), 24, np.uint8)
    for i, r in enumerate(res):
        y, x = 44 + (i // cols) * (h + 6), (i % cols) * (w + 6)
        f = r["picked"] / max(r["n0"], 1)
        col = (60, 200, 60) if r["left"] == 0 else (40, int(60 + 140 * f), 230)
        page[y:y + h + 6, x:x + w + 6] = col
        page[y + 3:y + 3 + h, x + 3:x + 3 + w] = r["thumb"][:, :, ::-1]
        cv2.putText(page, f"{r['picked']}/{r['n0']}", (x + 8, y + 20), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(page, title, (10, 30), 0, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), page)


def movie(res, title, path):
    """The filmed arms side by side, about 5 times real speed."""
    import cv2
    res = [r for r in res if r["frames"]]
    if not res:
        return
    h, w = res[0]["thumb"].shape[:2]
    cols = math.ceil(math.sqrt(len(res)))
    rows = math.ceil(len(res) / cols)
    k = 2
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (cols * w * k, rows * h * k + 40))
    for t in range(max(len(r["frames"]) for r in res) + 20):
        page = np.full((rows * h * k + 40, cols * w * k, 3), 24, np.uint8)
        cv2.putText(page, title, (10, 28), 0, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        for i, r in enumerate(res):
            im = cv2.resize(cv2.imdecode(r["frames"][min(t, len(r["frames"]) - 1)], 1), (w * k, h * k))
            if t >= len(r["frames"]):
                cv2.rectangle(im, (2, 2), (w * k - 3, h * k - 3), (60, 200, 60) if r["left"] == 0 else (40, 120, 230), 5)
                cv2.putText(im, f"{r['picked']}/{r['n0']} cleared", (12, 30), 0, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            y, x = 40 + i // cols * h * k, i % cols * w * k
            page[y:y + h * k, x:x + w * k] = im
        out.write(page)
    out.release()


def progress_movie(out):
    """All round pictures one after the other: 100 arms getting better."""
    import cv2
    pics = sorted(out.glob("round_*.png"))
    im = cv2.imread(str(pics[-1]))
    size = (im.shape[1] // 2 * 2, im.shape[0] // 2 * 2)
    v = cv2.VideoWriter(str(out / "learning.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    for p in pics:
        im = cv2.resize(cv2.imread(str(p)), size)
        for _ in range(8):
            v.write(im)
    v.release()


def curve(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pr = [x for x in rows if x["grasp"] != ""]
    v = [x for x in rows if x["val_desks"] != ""]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([int(x["round"]) for x in pr], [100 * float(x["grasp"]) for x in pr], color="0.6", label="grasps that held (practice)")
    ax.plot([int(x["round"]) for x in v], [100 * float(x["val_items"]) for x in v], "o-", label="items cleared (validation desks)")
    ax.plot([int(x["round"]) for x in v], [100 * float(x["val_desks"]) for x in v], "o-", label="desks fully cleared (validation desks)")
    ax.set(xlabel="round (100 arms each)", ylabel="%", ylim=(0, 100))
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--arms", type=int, default=ARMS)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="processes at once")
    ap.add_argument("--steps", type=int, default=250, help="learning steps per round")
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--val-n", type=int, default=40)
    ap.add_argument("--from-scratch", action="store_true", help="don't start from the earlier grasp network")
    ap.add_argument("--live", action="store_true", help="window with all arms, live")
    ap.add_argument("--film", type=int, default=FILM, help="arms to film in round 1 and every --val-every rounds")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    import torch
    from so101_sim.grasp_net import GraspPredictor
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 2))
    net = GraspPredictor(lr=5e-4, lr_min=1e-4, total_steps=a.rounds * a.steps)
    state, buf, rows, start, best = out / "model.pt", [], [], 1, -1.0
    old = ROOT / "results" / "grasp" / "model_best.pt"

    window = Window(max(a.arms, a.val_n, 100)) if a.live else None
    shared = ((window.pix, window.info),) if window else ()
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=shared) as pool:
        if a.test:
            net.load(out / "model_best.pt")
            res = play(pool, net, [TEST_SEED + 10 * i for i in range(100)], 0.0, a.film, window, "test desks")
            movie(res, "trained network on test desks (5x speed)", out / "video_test.mp4")
            s = score(res)
            picture(res, f"100 test desks: {s['desks']:.0%} cleared, {s['items']:.0%} of the items", out / "test.png")
            print(f"test desks fully cleared {s['desks']:.0%}, items {s['items']:.0%}, grasps held {s['grasp']:.0%}, "
                  f"table touches {s['unsafe']} in {s['tries']} tries")
            return
        if state.exists():
            net.load(state)
            with np.load(out / "tries.npz") as z:
                imgs, uvk, ys = z["img"], z["uvk"], z["y"]      # read once: every z[...] unpacks the whole file
            buf = [(imgs[i].copy(), *map(int, uvk[i]), float(ys[i])) for i in range(len(ys))]
            del imgs
            rows = list(csv.DictReader(open(out / "log.csv")))
            start = int(rows[-1]["round"]) + 1
            best = max([float(r["val_items"]) for r in rows if r["val_items"] != ""], default=-1.0)
            print(f"going on from round {start - 1} with {len(buf)} tries")
        elif old.exists() and not a.from_scratch:
            net.load(old)
            net.steps = 0
            print("starting from the network that taught itself single grasps")
        if window is not None and list(out.glob("round_*.png")):
            window.preload(sorted(out.glob("round_*.png"))[-1])
        rng = np.random.default_rng(start)
        if not rows:                                     # the score before any practice, to compare with
            v = score(play(pool, net, [VAL_SEED + 10 * i for i in range(a.val_n)], 0.0, 0, window, "score before practice"))
            rows.append(dict.fromkeys(COLS, "") | {"round": 0, "val_desks": round(float(v["desks"]), 3), "val_items": round(v["items"], 3)})
            best = v["items"]
            net.save(out / "model_best.pt")
            print(f"before practice: desks cleared {v['desks']:.0%}, items {v['items']:.0%} (validation)", flush=True)
        try:
            for rd in range(start, a.rounds + 1):
                t0 = time.time()
                eps = max(0.05, 0.35 * math.exp(-(rd - 1) / 8))
                film = a.film if rd == 1 or rd % a.val_every == 0 or rd == a.rounds else 0
                res = play(pool, net, [100_000 * rd + 10 * i for i in range(a.arms)], eps, film, window, f"round {rd} of {a.rounds}")
                s = score(res)
                picture(res, f"round {rd}: {s['desks']:.0%} of desks cleared, {s['items']:.0%} of items, "
                             f"{s['grasp']:.0%} of grasps held", out / f"round_{rd:03d}.png")
                movie(res, f"round {rd}: practising (5x speed)", out / f"video_round_{rd:03d}.mp4")
                progress_movie(out)
                buf += [(t[0], t[1], t[2], t[3], float(t[4])) for r in res for t in r["tries"] if t[7]]
                buf = buf[-KEEP:]
                y = np.array([b[4] for b in buf])
                pos = float(np.clip(y.mean(), 0.05, 0.95))
                for _ in range(a.steps if len(buf) >= 64 else 0):
                    if window is not None:
                        window.draw(f"round {rd} of {a.rounds}, learning from {len(buf)} tries")
                    bb = [buf[i] for i in rng.integers(0, len(buf), 24)]
                    net.train_step([b[0] for b in bb], [b[3] for b in bb], [(b[1], b[2]) for b in bb], [b[4] for b in bb],
                                   [min((1 - pos) / pos, 4.0) if b[4] else 1.0 for b in bb])
                v = None
                if rd % a.val_every == 0 or rd == a.rounds:
                    v = score(play(pool, net, [VAL_SEED + 10 * i for i in range(a.val_n)], 0.0, 0, window, f"round {rd}, score"))
                    if v["items"] >= best:
                        best = v["items"]
                        net.save(out / "model_best.pt")
                rows.append({"round": rd, "eps": round(eps, 3), "desks": round(float(s["desks"]), 3), "items": round(s["items"], 3),
                             "grasp": round(float(s["grasp"]), 3), "label_ok": round(float(s["label"]), 3),
                             "table_touches": s["unsafe"], "tries": s["tries"],
                             "val_desks": round(float(v["desks"]), 3) if v else "", "val_items": round(v["items"], 3) if v else "",
                             "minutes": round((time.time() - t0) / 60, 1)})
                # everything needed to go on, written together after the round
                np.savez_compressed(out / "tries.npz", img=np.array([b[0] for b in buf]),
                                    uvk=np.array([b[1:4] for b in buf]), y=np.array([b[4] for b in buf], np.float32))
                net.save(state)
                with open(out / "log.csv", "w", newline="") as f:
                    c = csv.DictWriter(f, COLS)
                    c.writeheader()
                    c.writerows(rows)
                curve(rows, out / "curve.png")
                print(f"round {rd}/{a.rounds}: desks cleared {s['desks']:.0%}, items {s['items']:.0%}, grasps held "
                      f"{s['grasp']:.0%}, table touches {s['unsafe']}/{s['tries']}"
                      + (f" | validation: desks {v['desks']:.0%}, items {v['items']:.0%}" if v else "")
                      + f" | {rows[-1]['minutes']} min", flush=True)
        except KeyboardInterrupt:
            print("\nstopped. Finished rounds are saved; run the same command to go on.")
            pool.terminate()


if __name__ == "__main__":
    main()
