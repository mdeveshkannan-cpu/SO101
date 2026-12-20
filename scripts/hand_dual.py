"""Side by side in MuJoCo: an arm that copies your hand EXACTLY, next to the smooth trained arm.

    python scripts\\hand_dual.py                                  # live, webcam 0
    python scripts\\hand_dual.py --compare results\\smooth_policy_before_lead.json
                                                                  # 3 arms: exact | before | now
    python scripts\\hand_dual.py --replay results\\hand_rec_X.npz --video out.mp4   # render a recording

Left arm (blue): goes exactly where your hand points, instantly, no smoothing, no speed limit,
perfect motors. That is "what you meant". It is NOT safe for the real arm; it is the reference.
Right arm(s) (green): the real pipeline with the trained smoothing, the 12 cm/s safety cap and
the servo model fitted to your arm. The white dot over every arm is where your hand points.
The number in the hand window is how far the smooth gripper is behind the exact one (cm).
Training (scripts\\train_smooth.py) adds delay compensation: the smooth arm aims a little ahead
along your hand's motion, so that number shrinks while the safety caps stay the same.

Keys (hand window): SPACE clutch, H home, R record, Q quit.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from so101_sim import SO101Sim  # noqa: E402
from so101_sim.ik import ArmIK  # noqa: E402
from so101_sim.teleop import HandObs, HandTeleop, TeleopConfig  # noqa: E402
from hand_teleop import obs_to_row, overlay, row_to_obs  # noqa: E402
from train_smooth import POLICY, ArmFarm, apply  # noqa: E402

DT = 0.02
COLORS = {"exact": (0.25, 0.5, 1.0), "smooth": (0.2, 0.85, 0.3), "before": (1.0, 0.6, 0.15)}


class RowFarm(ArmFarm):
    """Arms in one row along x, so a side view shows every arm in profile."""

    def origin(self, k):
        return np.array([k * 0.6, 0.0, 0.0])


class ExactArm:
    """Copies the hand exactly: same mapping and anchor as the teleop, nothing else."""

    def __init__(self, tele: HandTeleop):
        self.tele = tele
        self.ik = ArmIK()
        self.target = np.array(tele.cfg.start_target, float)
        self.roll = 0.0
        self.q = tele.s.q_goal.copy()

    def update(self, h: HandObs | None):
        t = self.tele
        if h is not None and t._anchor is not None and not t.s.clutch and not t.s.homing:
            hv0, tgt0, roll0, wr0 = t._anchor
            self.target = t.clamp(tgt0 + (t.hand_vec(h) - hv0))
            self.roll = wr0 + (t.cfg.gain_roll * (h.roll - roll0) if t.cfg.use_roll else 0.0)
            self.q[5] = t.cfg.gripper_closed if t.s.gripper_closed else t.cfg.gripper_open
        elif t.s.homing:
            self.target, self.roll = np.array(t.cfg.start_target, float), 0.0
        q5, _ = self.ik.solve(self.target, t.pitch_for(self.target[2]), self.roll)
        self.q[:5] = q5
        return self.q


def policy_cfg(path):
    cfg = TeleopConfig()
    if path and Path(path).exists():
        cfg = apply(cfg, json.loads(Path(path).read_text())["knobs"])
    return cfg


class Dual:
    def __init__(self, a):
        self.labels = ["exact"] + (["before"] if a.compare else []) + ["smooth"]
        paths = ([a.compare] if a.compare else []) + [None if a.no_policy else str(POLICY)]
        self.teles = [HandTeleop(policy_cfg(p)) for p in paths]
        for t in self.teles:
            t.cfg.still_radius = a.still
            t.cfg.max_gripper_speed = a.grip_speed
        self.exact = ExactArm(self.teles[-1])
        self.sims = []
        for t in self.teles:
            s = SO101Sim(a.preset)
            s.reset(t.s.q_goal)
            self.sims.append(s)
        self.farm = RowFarm(len(self.labels))
        for k, lab in enumerate(self.labels):
            self.farm.m.geom_rgba[self.farm.arm_geoms[k]] = np.append(COLORS[lab], 1)
        self.lag = np.zeros(len(self.teles))
        for k, t in enumerate(self.teles):
            lead = t.cfg.lead_s
            print(f"{self.labels[k + 1]:>7}: max speed {t.cfg.max_speed:.3f} m/s, delay compensation "
                  f"{'off' if lead <= 0 else f'{lead:.2f} s ahead'}")

    def step(self, obs, t):
        qs = []
        for tele, sim in zip(self.teles, self.sims):
            q = tele.update(obs, t)
            sim.command(q)
            sim.step(DT)
            qs.append(sim.d.qpos[sim.qadr].copy())
        qe = self.exact.update(obs)
        all_q = [qe] + qs
        for k, q in enumerate(all_q):
            self.farm.set(k, q, self.exact.target)
        mujoco.mj_forward(self.farm.m, self.farm.d)
        tips = [self.farm.d.site(f"a{k}_gripperframe").xpos - self.farm.origin(k) for k in range(len(all_q))]
        self.lag = np.array([np.linalg.norm(tp - tips[0]) for tp in tips[1:]])
        return tips

    def camera(self):
        cam = mujoco.MjvCamera()
        n = len(self.labels)
        cam.lookat[:] = [0.15 + (n - 1) * 0.3, 0.0, 0.1]
        cam.distance = 0.55 + 0.45 * n
        cam.azimuth, cam.elevation = 90, -15
        return cam


def label_frame(img, dual, t):
    n = len(dual.labels)
    w = img.shape[1]
    for k, lab in enumerate(dual.labels):
        x = int((k + 0.5) / n * w) - 60
        name = {"exact": "EXACT COPY", "smooth": "SMOOTH (trained)", "before": "BEFORE"}[lab]
        cv2.putText(img, name, (x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if k > 0:
            cv2.putText(img, f"{dual.lag[k - 1] * 100:4.1f} cm behind", (x, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2)
    cv2.putText(img, f"t {t:5.1f} s", (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return img


def run_live(a):
    from so101_sim.hand import HandTracker
    from mujoco import viewer as mj_viewer
    dual = Dual(a)
    tracker = HandTracker(camera=a.camera)
    rec, recording = [], False
    lags = []
    with mj_viewer.launch_passive(dual.farm.m, dual.farm.d) as viewer:
        c = dual.camera()
        viewer.cam.lookat[:], viewer.cam.distance = c.lookat, c.distance
        viewer.cam.azimuth, viewer.cam.elevation = c.azimuth, c.elevation
        t0 = time.perf_counter()
        nxt = t0
        while viewer.is_running():
            t = time.perf_counter() - t0
            obs, frame = tracker.latest()
            dual.step(obs, t)
            viewer.sync()
            if dual.teles[-1].s.tracking:
                lags.append(dual.lag)
            if recording:
                rec.append(obs_to_row(obs, t))
            if frame is not None:
                img = overlay(frame, dual.teles[-1], obs, tracker.fps, recording)
                txt = "   ".join(f"{lab} {lg * 100:4.1f} cm behind" for lab, lg in zip(dual.labels[1:], dual.lag))
                cv2.putText(img, txt, (10, img.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
                cv2.putText(img, txt, (10, img.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
                cv2.imshow("hand (SPACE clutch, H home, R record, Q quit)", img)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord(" "):
                for tl in dual.teles:
                    tl.set_clutch(not tl.s.clutch)
            if k == ord("h"):
                for tl in dual.teles:
                    tl.go_home()
            if k == ord("r"):
                recording = not recording
                if not recording and rec:
                    out = ROOT / "results" / time.strftime("hand_rec_%Y%m%d_%H%M%S.npz")
                    np.savez(out, rows=np.array(rec), columns="t,u,v,size,roll,openness,score,both_up")
                    print(f"saved {len(rec)} samples to {out}")
                    rec = []
            nxt += DT
            time.sleep(max(0.0, nxt - time.perf_counter()))
    tracker.close()
    cv2.destroyAllWindows()
    if lags:
        L = np.array(lags) * 100
        for lab, col in zip(dual.labels[1:], L.T):
            print(f"{lab}: behind the exact arm on average {col.mean():.1f} cm, 95% of the time under "
                  f"{np.percentile(col, 95):.1f} cm")


def run_replay(a):
    rows = np.load(a.replay)["rows"].copy()
    rows[:, 0] -= rows[0, 0]
    if a.start or a.end:
        keep = (rows[:, 0] >= a.start) & (rows[:, 0] <= (a.end or 1e9))
        rows = rows[keep]
        rows[:, 0] -= rows[0, 0]
    dual = Dual(a)
    renderer = mujoco.Renderer(dual.farm.m, 540, 960) if a.video else None
    cam = dual.camera()
    frames, lags = [], []
    i = 0
    for t in np.arange(0, rows[-1, 0], DT):
        while i + 1 < len(rows) and rows[i + 1, 0] <= t:
            i += 1
        obs = row_to_obs(rows[i]) if rows[i, 0] <= t else None
        if obs is not None:
            obs.t = t
        dual.step(obs, t)
        if dual.teles[-1].s.tracking:
            lags.append(dual.lag)
        if renderer is not None and int(round(t / DT)) % 2 == 0:
            renderer.update_scene(dual.farm.d, cam)
            frames.append(label_frame(renderer.render().copy(), dual, t))
    L = np.array(lags) * 100
    out = {}
    for lab, col in zip(dual.labels[1:], L.T):
        out[lab] = (float(col.mean()), float(np.percentile(col, 95)))
        print(f"{lab}: behind the exact arm on average {col.mean():.2f} cm, 95% under {np.percentile(col, 95):.2f} cm")
    if renderer is not None:
        h, w = frames[0].shape[:2]
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                              "-s", f"{w}x{h}", "-r", "25", "-i", "-", "-pix_fmt", "yuv420p", str(a.video)],
                             stdin=subprocess.PIPE)
        for f in frames:
            p.stdin.write(f.tobytes())
        p.stdin.close()
        p.wait()
        print("video:", a.video)
        if a.still_png:
            cv2.imwrite(a.still_png, frames[len(frames) // 2][:, :, ::-1])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--compare", help="a second policy json to show as an extra arm (e.g. before training)")
    ap.add_argument("--no-policy", action="store_true", help="smooth arm uses the hand-set defaults")
    ap.add_argument("--preset", default="my_arm")
    ap.add_argument("--still", type=float, default=0.015)
    ap.add_argument("--grip-speed", type=float, default=0.6)
    ap.add_argument("--replay", help="drive from a recording instead of the camera")
    ap.add_argument("--start", type=float, default=0.0, help="with --replay: start at this time (s)")
    ap.add_argument("--end", type=float, default=0.0, help="with --replay: stop at this time (s)")
    ap.add_argument("--video", help="with --replay: write an mp4")
    ap.add_argument("--still-png", help="with --video: also save the middle frame")
    a = ap.parse_args()
    if a.replay:
        run_replay(a)
    else:
        run_live(a)


if __name__ == "__main__":
    main()
