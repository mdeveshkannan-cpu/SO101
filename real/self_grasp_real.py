"""Self-taught grasping on the REAL SO-101, step 1: look + gripper-load test. No grasping yet.

    python real\\self_grasp_real.py --fake-arm                       # dry run, simulated arm, sim camera
    python real\\self_grasp_real.py --real --confirm-clear            # real arm: look + pictures
    python real\\self_grasp_real.py --real --confirm-clear --grip-test

Only start the real arm when it is folded at rest and nothing is near it.

What happens:
  1. Reads the arm (no motion). Refuses to start unless it is folded at rest.
  2. Motors on, holding where it is. Unfolds slowly (15 deg/s) via the work pose to the LOOK
     pose: wrist camera ~17 cm above the table, looking straight down at the area 15-30 cm in
     front of the base. Every goal on the way is checked in MuJoCo first (clearance, self-contact,
     singularity, servo limits).
  3. Saves wrist-camera pictures, the sim's picture from the same pose, and the sim-trained grasp
     map drawn on the real picture (results\\grasp_real\\).
  4. --grip-test: the gripper opens, closes on nothing, then on an object you hold between the
     jaws (hold it by its end, fingers outside the jaws). Present_Load and Present_Position are
     logged: these set the success rule for the real self-taught tries.
  5. Folds back slowly, motors off. Also on Ctrl+C or any abort rule (high load 0.3 s, tracking
     error > 25 deg, temperature > 55 C, voltage < 10.5 V, bus errors), and the gripper never
     squeezes longer than 2 s.

Log: results\\grasp_real\\look_<time>.csv (goal, position, load, temperature, volts per cycle).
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

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "real"))
os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "glfw")

from sysid_run import JOINTS, REST_DEG, WORK_DEG, load_map, ramp, to_rad, to_ticks  # noqa: E402
from hand_teleop_real import (FOLD_SPEED, REST_TOL, UNFOLD_SPEED, WRIST_MAX, CamReader, FakeArm,  # noqa: E402
                              GoalChecker, Monitor)
from live_view import CameraGeometry, LiveView, blob_on_table, find_yellow  # noqa: E402

DT = 0.02
# LOOK pose for the real arm (sim joint angles, rad). The real wrist_flex stops at ~77.6 deg
# (servo limit 2931 ticks), so the sim's LOOK pose (89 deg) is out of reach; this one keeps the
# wrist at 74.5 deg and still points the camera straight down (0.5 deg tilt), 17 cm above the
# table, centred 21.6 cm in front of the base. Lowest arm point 10 cm, wrist 7 cm off the base axis.
REAL_LOOK = np.array([0.01, -1.11, 0.79, 1.30, -1.523, 0.55])
GRIP_OPEN = 0.55             # rad, ~55 mm between the finger tips
SQUEEZE_MAX_S = 2.0          # never squeeze longer than this
OUT = ROOT / "results" / "grasp_real"
# --- the real grasp (--grasp): one slow top-down grasp of the yellow object, labelled by the servos
GRASP_CLEAR = 0.010          # m, lowest point of the arm during the grasp (lowest jaw part is 8 mm below the tip)
PRE_Z, LIFT_Z = 0.07, 0.10   # m, jaw-midpoint height above the object / after the lift
DESCEND_SPEED = 0.02         # m/s, slow straight-down approach
LIFT_SPEED = 0.03            # m/s
LAND_TICKS = 45              # ~4 deg tracking lag on lift/elbow/wrist while descending = landed on something
LIGHT_SQUEEZE = 80           # ticks past where the jaws stopped: a light, steady grip
HOLD_MAX_S = 10.0            # never hold an object longer than this
OPENING_MM = np.array([16.3, 39.2, 57.8, 75.5, 88.9, 101.3, 110.0, 118.1])  # jaw-tip gap (sim) at these angles:
OPENING_RAD = np.array([0.0, 0.3, 0.55, 0.8, 1.0, 1.2, 1.35, 1.5])        # (servo allows 1.76; 1.5 checked in sim)
OPEN_MARGIN_MM = (15, 30)    # jaws at least / ideally this much wider than the object
REACH = (0.18, 0.30)         # m, grasp only inside this radius band


class Rig:
    def __init__(self, a):
        self.a = a
        self.jmap = load_map()
        if a.real:
            from sysid_run import RealArm
            self.arm = RealArm(a.port)
        else:
            self.arm = FakeArm(self.jmap)
        lo, hi = self.arm.limits()
        self.lo, self.hi = lo, hi
        self.check = GoalChecker(self.jmap, lo, hi, a.clearance)
        self.mon = Monitor(self.jmap)
        OUT.mkdir(parents=True, exist_ok=True)
        self.stamp = time.strftime("%Y%m%d_%H%M%S")
        self.f = open(OUT / f"look_{self.stamp}{'' if a.real else '_fake'}.csv", "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["t", "phase"] + [f"goal_{j}" for j in JOINTS] + [f"pos_{j}" for j in JOINTS]
                        + [f"load_{j}" for j in JOINTS] + [f"temp_{j}" for j in JOINTS] + ["volt"])
        self.t0 = time.perf_counter()
        self.goal_ticks = None
        self.last = None
        self.unfolded = False
        self.phase = "start"
        self.cam = None
        if a.wrist_cam >= 0:
            self.cam = CamReader(a.wrist_cam)
            frame_fn = self.cam.latest
        else:
            self.simcam = self.make_simcam()
            frame_fn = self.simcam.render
        self.live = LiveView(JOINTS, frame_fn, OUT, self.stamp + ("" if a.real else "_fake"), fovy=a.cam_fovy,
                             marker_mm=a.marker_mm, show=not a.no_window, shot_every=a.shot_every)
        if self.live.error:
            raise SystemExit(f"live view failed: {self.live.error}")
        self.geo_m = mujoco.MjModel.from_xml_path(str(ROOT / "model" / "grasp_scene.xml"))
        self.geo_d = mujoco.MjData(self.geo_m)
        self.geo = CameraGeometry(self.geo_m, fovy_deg=a.cam_fovy)
        self.grasp_check = GoalChecker(self.jmap, lo, hi, GRASP_CLEAR)
        self.planner = None

    def make_simcam(self):
        return SimCam(self, self.a.fake_duck)

    # -- bus
    def cycle(self, ticks, phase, check=True):
        self.arm.goal(ticks)
        self.goal_ticks = np.asarray(ticks)
        s = self.arm.read()
        if s is None:
            return None
        pos, spd, load, volt, temp, cur = s
        self.phase = phase
        self.q_now = to_rad(pos, self.jmap)
        self.live.set_arm(self.q_now, phase)
        now = time.perf_counter() - self.t0
        self.w.writerow([f"{now:.3f}", phase] + list(map(int, ticks)) + list(map(int, pos)) + list(map(int, load))
                        + list(map(int, temp)) + [volt])
        self.last = (pos, load, volt, temp)
        if check:
            r = self.mon.check(now, self.goal_ticks, pos, load, volt, temp)
            if r:
                raise RuntimeError("; ".join(r))
        return pos

    def read_here(self):
        reads = [r[0] for r in (self.arm.read() for _ in range(5)) if r is not None][:3]
        if not reads:
            raise IOError("arm does not answer")
        return np.median(np.array(reads), axis=0).round().astype(int)

    def stream(self, path, phase, check=True, stop_fn=None):
        nxt = time.perf_counter()
        for i, q in enumerate(path):
            t = self.check.clamp_gripper(to_ticks(q, self.jmap))
            pos = self.cycle(t, phase, check)
            if stop_fn is not None and pos is not None and stop_fn(t, pos):
                return i
            nxt += DT
            time.sleep(max(0.0, nxt - time.perf_counter()))
        return None

    def hold(self, q, seconds, phase):
        self.stream([q] * int(round(seconds / DT)), phase)

    def checked_path(self, segments, start_ticks):
        path, prev = [], start_ticks
        for qa, qb, speed, near_rest in segments:
            for q in ramp(qa, qb, speed):
                p = self.check.problems(q, near_rest=near_rest, prev_ticks=prev)
                if p:
                    raise SystemExit(f"path refused by the sim check: {p}")
                path.append(q)
                prev = to_ticks(q, self.jmap)
        return path

    # -- start / stop
    def unfold(self):
        here = self.read_here()
        rest = to_ticks(np.radians(REST_DEG), self.jmap)
        off = np.abs(here - rest)
        print("arm now (ticks):", here.tolist(), " folded rest:", rest.tolist())
        if np.any(off[:5] > REST_TOL):
            raise SystemExit(f"arm is not folded at rest (off by {off.tolist()} ticks): not starting")
        q_here = to_rad(here, self.jmap)
        work = np.radians(WORK_DEG)
        work[5] = GRIP_OPEN
        look = REAL_LOOK.copy()
        p = self.check.problems(look)
        if p:
            raise SystemExit(f"LOOK pose refused by the sim check: {p}")
        path = self.checked_path([(q_here, work, UNFOLD_SPEED, True), (work, look, UNFOLD_SPEED, False)], here)
        self.arm.goal(here)
        self.goal_ticks = here
        self.arm.torque(True)
        self.unfolded = True
        print("motors ON - unfolding slowly to the LOOK pose")
        time.sleep(0.3)
        self.stream(path, "unfold")
        self.hold(look, 1.0, "settle")

    def fold_back(self, reason):
        print(f"\n{reason}\nfolding back slowly ...")
        try:
            here = self.read_here()
            q_here = to_rad(here, self.jmap)
            q_here[5] = GRIP_OPEN                      # let go of anything first
            self.stream(ramp(to_rad(here, self.jmap), q_here, 1.0), "release", check=False)
            work = np.radians(WORK_DEG)
            work[5] = GRIP_OPEN
            rest = np.radians(REST_DEG)
            try:
                path = self.checked_path([(q_here, work, FOLD_SPEED, False), (work, rest, FOLD_SPEED, True)], here)
            except SystemExit:
                path = [q for qa, qb in ((q_here, work), (work, rest)) for q in ramp(qa, qb, FOLD_SPEED)]
            self.stream(path, "fold", check=False)
            time.sleep(0.8)
            self.arm.torque(False)
            print("folded at rest, motors OFF")
        except Exception as e:  # noqa: BLE001
            print("could not fold back:", e, "- support the arm by hand and switch the power off")
        self.f.close()

    def close_views(self):
        time.sleep(0.6)
        self.live.close()
        if self.cam is not None:
            self.cam.close()
        print(f"live video: {self.live.video_path} ({self.live.frames_written} frames), "
              f"{len(self.live.shots)} screenshots in {self.live.out}")

    # -- step 3: pictures
    def pictures(self):
        import cv2
        look_ticks = self.check.clamp_gripper(to_ticks(REAL_LOOK, self.jmap))
        sim_img = sim_view(to_rad(self.read_here(), self.jmap))
        cv2.imwrite(str(OUT / f"sim_view_{self.stamp}.png"), cv2.cvtColor(sim_img, cv2.COLOR_RGB2BGR))
        frames = []
        for k in range(3):
            for _ in range(15):                          # keep the servos fed while waiting
                self.cycle(look_ticks, "look")
                time.sleep(DT)
            f = self.live.last_frame
            if f is None:
                continue
            cv2.imwrite(str(OUT / f"wrist_{self.stamp}_{k}.png"), f)
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        print(f"saved {len(frames)} wrist pictures" + ("" if self.cam else " (sim camera)"))
        if not frames:
            return
        grasp_map(frames[-1], OUT / f"grasp_map_{self.stamp}.png")

    # -- step 4: gripper load
    def grip_test(self):
        look = REAL_LOOK.copy()
        g_closed = to_rad(np.array([0, 0, 0, 0, 0, self.lo[5] + 20]), self.jmap)[5]
        results = {}
        for name, prompt in (("empty", None),
                             ("object", "Hold an object between the open jaws (by its end, fingers OUTSIDE the jaws), then press Enter")):
            if prompt:
                self.hold(look, 0.5, "wait")
                self.idle_until_enter(look, prompt)
            # close at 0.6 rad/s like the teleop
            path = list(ramp(look, np.append(look[:5], g_closed), 0.6))
            self.stream(path, f"close_{name}")
            loads, pos = [], []
            t_end = time.perf_counter() + 1.0
            while time.perf_counter() < t_end:          # squeeze 1 s (well under SQUEEZE_MAX_S)
                p = self.cycle(self.check.clamp_gripper(to_ticks(np.append(look[:5], g_closed), self.jmap)),
                               f"squeeze_{name}")
                if p is not None:
                    loads.append(self.last[1][5])
                    pos.append(p[5])
                time.sleep(DT)
            self.stream(list(ramp(np.append(look[:5], g_closed), look, 1.0)), "open")
            results[name] = {"load_mean": float(np.mean(np.abs(loads))), "load_max": int(np.max(np.abs(loads))),
                             "pos_ticks": float(np.mean(pos)), "goal_ticks": int(self.lo[5] + 20),
                             "gap_rad": float(np.mean(pos) - (self.lo[5] + 20)) * 2 * np.pi / 4096}
            print(f"gripper {name}: |load| {results[name]['load_mean']:.0f} (max {results[name]['load_max']}), "
                  f"stopped {results[name]['gap_rad']:.3f} rad short of the closed goal")
            if name == "object":
                self.idle_until_enter(look, "Take the object out, then press Enter")
        (OUT / f"grip_test_{self.stamp}.json").write_text(json.dumps(results, indent=2))
        return results

    def idle_until_enter(self, q, prompt, seconds=10):
        """Countdown while holding still (works without a keyboard, e.g. from Remote Control)."""
        print(prompt, flush=True)
        t_end = time.perf_counter() + seconds
        last = None
        while (left := t_end - time.perf_counter()) > 0:
            if last != int(left):
                last = int(left)
                print(f"  {last + 1} s", flush=True)
                self.live.note = f"{prompt[:60]}  {last + 1} s"
            self.cycle(self.check.clamp_gripper(to_ticks(q, self.jmap)), "wait")
            time.sleep(DT)
        self.live.note = ""

    # -- step 5: one real grasp of the yellow object, labelled by the gripper servo
    def see_yellow(self, n=10):
        """Average the yellow object's table position over n camera frames at the current pose."""
        here = self.read_here()
        q = to_rad(here, self.jmap)
        adr = [self.geo_m.jnt_qposadr[self.geo_m.joint(j).id] for j in JOINTS]
        self.geo_d.qpos[adr] = q
        mujoco.mj_kinematics(self.geo_m, self.geo_d)
        mujoco.mj_camlight(self.geo_m, self.geo_d)
        z_plane = 0.8 * self.a.obj_height                # the outline the camera sees is near the top
        got, edge = [], False
        for _ in range(n):
            for _ in range(5):
                self.cycle(here, self.phase)
                time.sleep(DT)
            f = self.live.last_frame
            if f is None:
                continue
            b = find_yellow(f)
            if b is None:
                continue
            h, w = f.shape[:2]
            c = b["contour"]
            edge |= bool(np.any((c[:, 0] < 3) | (c[:, 1] < 3) | (c[:, 0] > w - 4) | (c[:, 1] > h - 4)))
            t = blob_on_table(self.geo, self.geo_d, b, w, h, z_plane)
            if t is not None:
                got.append(t)
        if len(got) < n // 2:
            return None, "no yellow object in view"
        cen = np.median([g["centre"] for g in got], 0)
        short = float(np.median([g["short"] for g in got]))
        long_ = float(np.median([g["long"] for g in got]))
        ph = np.array([g["phi"] for g in got])
        phi = float(np.arctan2(np.median(np.sin(2 * ph)), np.median(np.cos(2 * ph))) / 2)   # axis, mod pi
        return {"centre": cen, "short": short, "long": long_, "phi": phi, "edge": edge}, None

    def make_planner(self):
        from so101_sim.grasp_world import GraspWorld
        gw = GraspWorld()
        ik = gw.ik
        a, b = to_rad(self.lo + 22, self.jmap)[:4], to_rad(self.hi - 22, self.jmap)[:4]
        ik.lo = np.maximum(ik.lo, np.minimum(a, b))
        ik.hi = np.minimum(ik.hi, np.maximum(a, b))
        ik.hi[3] = min(ik.hi[3], WRIST_MAX)
        self.planner = gw

    def pose_at(self, xy, phi, z, grip, q_prev=None):
        """IK for the jaw midpoint at (xy, z), jaws closing along phi. Tries several starting poses
        (the IK can get stuck when the wrist is at its limit) and keeps the accurate one nearest q_prev."""
        gw = self.planner
        starts = [q_prev, REAL_LOOK, np.array([0.0, -0.3, 0.6, 1.2, 0, 0]), np.array([0.0, -0.9, 0.9, 1.25, 0, 0])]
        best = None
        for q0 in starts:
            if q0 is None:
                continue
            gw.ik.q = np.clip(np.asarray(q0[:4], float), gw.ik.lo, gw.ik.hi)
            tgt, roll = gw._site_target(np.asarray(xy, float), phi, z)
            q, _ = gw._ik(tgt, roll)
            want = np.array([xy[0], xy[1], z])
            for _ in range(5):                           # move the site target until the jaw midpoint is there
                q = polish(gw.ik, tgt, q)
                mid, _ = gw._jaw_mid(q)
                if np.linalg.norm(want - mid) < 5e-4:
                    break
                tgt = tgt + (want - mid)
            err = float(np.linalg.norm(mid - want))
            jump = 0.0 if q_prev is None else float(np.max(np.abs(q[:4] - np.asarray(q_prev[:4]))))
            score = (err > 0.002, jump if err <= 0.002 else err)
            if best is None or score < best[0]:
                best = (score, q, err)
        return np.append(best[1], grip), best[2]

    def line(self, xy, phi, z0, z1, grip, speed, q_from):
        """Straight vertical line of the jaw midpoint z0 -> z1, as joint goals every DT, checked in MuJoCo."""
        n_way = max(2, int(abs(z1 - z0) / 0.005) + 1)
        zs = np.linspace(z0, z1, n_way)
        order = range(n_way) if z0 < z1 else range(n_way - 1, -1, -1)   # solve from the low end up
        way, q = [None] * n_way, None
        for k in order:
            q, err = self.pose_at(xy, phi, zs[k], grip, q)
            if err > 0.004:
                raise SystemExit(f"grasp pose at z {zs[k]*100:.1f} cm not reachable ({err*1000:.0f} mm off)")
            way[k] = q
        if np.max(np.abs(way[0][:5] - np.asarray(q_from)[:5])) > 0.15:
            way.insert(0, np.asarray(q_from, float))                     # joint-blend from where we are
        steps = max(1, int(round(abs(z1 - z0) / speed / DT / (n_way - 1))))
        n_way = len(way)
        path = [qa + (qb - qa) * s for qa, qb in zip(way[:-1], way[1:]) for s in np.linspace(0, 1, steps + 1)[1:]]
        for q in path:
            p = self.grasp_check.problems(q)
            if p:
                raise SystemExit(f"grasp path refused by the sim check: {p}")
        return path

    def grip_reading(self, q, seconds, phase):
        loads, pos = [], []
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            p = self.cycle(self.check.clamp_gripper(to_ticks(q, self.jmap)), phase)
            if p is not None:
                loads.append(abs(int(self.last[1][5])))
                pos.append(int(p[5]))
            time.sleep(DT)
        return float(np.mean(loads)), float(np.mean(pos))

    def grasp(self):
        if self.planner is None:
            self.make_planner()
        look = REAL_LOOK.copy()
        closed_t = int(self.lo[5] + 20)
        g_closed = to_rad(np.array([0, 0, 0, 0, 0, closed_t]), self.jmap)[5]
        res = {"t": self.stamp}

        # empty close at LOOK: the "nothing in the jaws" reference for the label
        self.live.note = "empty close: reference for the label"
        self.stream(list(ramp(look, np.append(look[:5], g_closed), 0.6)), "empty_close")
        res["empty_load"], res["empty_pos"] = self.grip_reading(np.append(look[:5], g_closed), 0.6, "empty_close")
        self.stream(list(ramp(np.append(look[:5], g_closed), look, 1.0)), "open")
        print(f"empty close: |load| {res['empty_load']:.0f}, jaws at {res['empty_pos']:.0f} ticks (goal {closed_t})")

        # look for the yellow object
        self.live.note = "looking for the yellow object"
        obj, why = self.see_yellow()
        if obj is None:
            self.idle_until_enter(look, "Put the yellow duck in the middle of the camera view (where the phone was)", 15)
            obj, why = self.see_yellow()
        if obj is None:
            raise SystemExit(why)
        x, y = obj["centre"][:2]
        r = math.hypot(x, y)
        res.update({"x": x, "y": y, "short_mm": obj["short"] * 1000, "long_mm": obj["long"] * 1000,
                    "phi_deg": math.degrees(obj["phi"])})
        print(f"yellow object at x {x*100:.1f} y {y*100:.1f} cm (r {r*100:.1f}), "
              f"{obj['short']*1000:.0f} x {obj['long']*1000:.0f} mm, jaws close at {math.degrees(obj['phi']):.0f} deg")
        if obj["edge"]:
            raise SystemExit("the object is partly out of the picture: move it towards the middle of the view")
        if not REACH[0] <= r <= REACH[1]:
            raise SystemExit(f"object at {r*100:.1f} cm from the base: grasp only {REACH[0]*100:.0f}-{REACH[1]*100:.0f} cm")
        if obj["short"] * 1000 + OPEN_MARGIN_MM[0] > OPENING_MM[-1]:
            raise SystemExit(f"object {obj['short']*1000:.0f} mm wide: too wide for the jaws")
        want_mm = min(obj["short"] * 1000 + OPEN_MARGIN_MM[1], OPENING_MM[-1])
        grip = float(np.clip(np.interp(want_mm, OPENING_MM, OPENING_RAD), GRIP_OPEN, OPENING_RAD[-1]))
        opening = float(np.interp(grip, OPENING_RAD, OPENING_MM)) / 1000
        z_grasp = float(np.clip(self.a.grasp_z, 0.017, self.a.obj_height - 0.01))
        z_pre = max(PRE_Z, self.a.obj_height + 0.03)
        xy = (x, y)
        self.live.target = {"centre": (x, y, 0.002), "phi": obj["phi"], "opening": opening,
                            "label": f"plan: grasp at z {z_grasp*100:.1f} cm, jaws {opening*1000:.0f} mm"}

        # plan everything before moving (all checked in MuJoCo)
        q_pre, err = self.pose_at(xy, obj["phi"], z_pre, grip, look)
        if err > 0.004 or self.grasp_check.problems(q_pre):
            raise SystemExit(f"pre-grasp pose refused: {self.grasp_check.problems(q_pre)} ({err*1000:.0f} mm off)")
        to_pre = list(ramp(look, q_pre, UNFOLD_SPEED))
        for q in to_pre:
            if self.grasp_check.problems(q):
                raise SystemExit(f"path to the object refused: {self.grasp_check.problems(q)}")
        down = self.line(xy, obj["phi"], z_pre, z_grasp, grip, DESCEND_SPEED, q_pre)
        print(f"plan OK: {len(to_pre) + len(down)} goals checked, jaws open {opening*1000:.0f} mm, "
              f"grasp at {z_grasp*100:.1f} cm")

        self.live.note = ""
        self.stream(to_pre, "approach")
        self.hold(q_pre, 0.4, "approach")

        def landed(goal, pos):
            return bool(np.any(np.abs(np.asarray(pos[1:4]) - np.asarray(goal[1:4])) > LAND_TICKS))
        stop = self.stream(down, "descend", stop_fn=landed)
        q_low = down[-1] if stop is None else to_rad(self.read_here(), self.jmap)
        if stop is not None:
            q_low[5] = grip
            print(f"landed on something {(len(down) - stop) * DT * DESCEND_SPEED * 1000:.0f} mm early: grasping there")
        self.hold(q_low, 0.3, "descend")

        # close, then a light steady squeeze where the jaws stopped
        q_close = np.append(q_low[:5], g_closed)
        self.stream(list(ramp(q_low, q_close, 0.6)), "close")
        t_grip = time.perf_counter()
        _, stopped = self.grip_reading(q_close, 0.4, "close")
        hold_t = max(closed_t, int(stopped) - LIGHT_SQUEEZE)
        q_hold = q_low.copy()
        q_hold[5] = to_rad(np.array([0, 0, 0, 0, 0, hold_t]), self.jmap)[5]
        res["load_closed"], res["pos_closed"] = self.grip_reading(q_hold, 0.4, "close")

        # lift and weigh: the label
        z_now = z_grasp if stop is None else z_grasp + (len(down) - stop) * DT * DESCEND_SPEED
        up = self.line(xy, obj["phi"], z_now, LIFT_Z, q_hold[5], LIFT_SPEED, q_hold)
        self.stream(up, "lift")
        res["load_lift"], res["pos_lift"] = self.grip_reading(up[-1], 1.0, "lift")
        gap = (res["pos_lift"] - closed_t) * 2 * np.pi / 4096
        empty_gap = (res["empty_pos"] - closed_t) * 2 * np.pi / 4096
        res["gap_rad"], res["empty_gap_rad"] = gap, empty_gap
        res["success"] = bool(gap > empty_gap + self.a.gap_threshold)
        verdict = "SUCCESS - holding it" if res["success"] else "MISS - jaws empty"
        print(f"label from the servo: {verdict} (jaws {gap:.2f} rad open vs {empty_gap:.2f} empty, "
              f"|load| {res['load_lift']:.0f} vs {res['empty_load']:.0f} empty)")
        self.live.target = dict(self.live.target, label=f"servo label: {verdict}", ok=res["success"])
        self.live.screenshot()
        self.hold(up[-1], 1.5, "lifted")
        if time.perf_counter() - t_grip > HOLD_MAX_S:
            print("held long enough")

        # put it back where it was and let go
        back = self.line(xy, obj["phi"], LIFT_Z, z_now + 0.005, q_hold[5], DESCEND_SPEED, up[-1])
        self.stream(back, "place")
        q_rel = back[-1].copy()
        q_rel[5] = grip
        self.stream(list(ramp(back[-1], q_rel, 1.0)), "release")
        self.stream(self.line(xy, obj["phi"], z_now + 0.005, z_pre, grip, LIFT_SPEED, q_rel), "retreat")
        self.stream(list(ramp(self.q_target_last(), look, UNFOLD_SPEED)), "back_to_look")
        self.live.target = None
        (OUT / f"grasp_{self.stamp}{'' if self.a.real else '_fake'}.json").write_text(json.dumps(res, indent=2))
        return res

    def q_target_last(self):
        return to_rad(self.goal_ticks, self.jmap)


def polish(ik, pos, q5):
    """Position-only damped least-squares steps (the PC's ik.py has no such final pass: when the
    wrist sits on its limit the finger-direction task can stop the position from converging)."""
    q = np.asarray(q5[:4], float).copy()
    jp, jr = np.zeros((3, ik.m.nv)), np.zeros((3, ik.m.nv))
    for _ in range(30):
        p, _R = ik.fk(q, q5[4])
        e = np.asarray(pos) - p
        if np.linalg.norm(e) < 3e-4:
            break
        mujoco.mj_jacSite(ik.m, ik.d, jp, jr, ik.site)
        free = np.ones(4, bool)
        for _pass in range(3):
            J = jp[:, ik.dof][:, free]
            dq = np.zeros(4)
            dq[free] = J.T @ np.linalg.solve(J @ J.T + 0.01 ** 2 * np.eye(3), e)
            hit = free & (((q <= ik.lo + 1e-4) & (dq < 0)) | ((q >= ik.hi - 1e-4) & (dq > 0)))
            if not hit.any():
                break
            free &= ~hit
        q = np.clip(q + np.clip(dq, -0.3, 0.3), ik.lo, ik.hi)
    return np.append(q, q5[4])


class SimCam:
    """Dry-run camera: MuJoCo's wrist camera at the (fake) arm's pose, with a yellow stand-in object."""

    def __init__(self, rig, duck):
        self.rig, self.duck, self.r = rig, duck, None

    def render(self):
        if self.r is None:                               # create on the render thread (GL context)
            self.m = mujoco.MjModel.from_xml_path(str(ROOT / "model" / "grasp_scene.xml"))
            self.d = mujoco.MjData(self.m)
            self.adr = [self.m.jnt_qposadr[self.m.joint(j).id] for j in JOINTS]
            g = self.m.geom("obj0_a").id
            self.m.geom_type[g] = mujoco.mjtGeom.mjGEOM_CYLINDER
            self.m.geom_size[g] = (0.022, 0.025, 0)
            self.m.geom_rgba[g] = (0.85, 0.52, 0.12, 1)   # rubber-duck yellow (H ~20)
            self.m.geom_rbound[g] = 0.04
            self.oadr = self.m.jnt_qposadr[self.m.body("obj0").jntadr[0]]
            for i in range(self.m.ngeom):                # the real printed arm is teal, not yellow
                b = self.m.body(self.m.geom_bodyid[i]).name
                if i != g and not b.startswith("obj") and self.m.geom_bodyid[i] != 0:
                    self.m.geom_rgba[i, :3] = (0.1, 0.6, 0.6)
            self.m.mat_rgba[:, :3] = np.where(self.m.mat_rgba[:, :1] > self.m.mat_rgba[:, 2:3] + 0.2,
                                              (0.1, 0.6, 0.6), self.m.mat_rgba[:, :3])
            self.r = mujoco.Renderer(self.m, 480, 640)
        q = getattr(self.rig, "q_now", None)
        if q is not None:
            self.d.qpos[self.adr] = q
        self.d.qpos[self.oadr:self.oadr + 7] = (self.duck[0], self.duck[1], 0.025, 1, 0, 0, 0)
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)
        self.r.update_scene(self.d, camera="wrist_cam")
        import cv2
        return cv2.cvtColor(self.r.render(), cv2.COLOR_RGB2BGR)


def sim_view(q, w=640, h=480):
    """The sim wrist camera at joint angles q (real-arm pose copied into the sim)."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(ROOT / "model" / "grasp_scene.xml"))
    d = mujoco.MjData(m)
    for j, qq in zip(JOINTS, q):
        d.qpos[m.jnt_qposadr[m.joint(j).id]] = qq
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, h, w)
    r.update_scene(d, camera="wrist_cam")
    return r.render().copy()


def grasp_map(img_rgb, path):
    """Run the sim-trained grasp map on a real picture and save it with the best grasp drawn."""
    try:
        import cv2
        from so101_sim.grasp_net import GraspPredictor
        from grasp_video import overlay
    except Exception as e:  # noqa: BLE001
        print("grasp map skipped (pip install -r requirements-grasp.txt):", e)
        return
    model = ROOT / "results" / "grasp" / "model_best.pt"
    if not model.exists():
        print("grasp map skipped: no", model)
        return
    net = GraspPredictor()
    net.load(model)
    small = cv2.resize(img_rgb, (160, 120), interpolation=cv2.INTER_AREA)
    q = net.predict(small)
    k, v, u = np.unravel_index(np.argmax(q), q.shape)
    out = overlay(small, (q.max(0) * 255).astype(np.uint8), int(u), int(v), int(k), None, scale=4)
    cv2.imwrite(str(path), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    print(f"grasp map saved: best p={q[k, v, u]:.2f} at pixel ({u * 4}, {v * 4}) of 640x480 -> {path.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", action="store_true", help="move the REAL arm")
    ap.add_argument("--fake-arm", action="store_true", help="dry run with a simulated arm")
    ap.add_argument("--confirm-clear", action="store_true", help="required with --real: arm folded, area clear")
    ap.add_argument("--port", default="COM11")
    ap.add_argument("--wrist-cam", type=int, default=0, help="gripper camera index (-1 = sim picture)")
    ap.add_argument("--clearance", type=float, default=0.03, help="lowest point of the whole arm, m")
    ap.add_argument("--grip-test", action="store_true", help="also measure the gripper load (needs you)")
    ap.add_argument("--hold", type=float, default=2.0, help="seconds to stay at LOOK before folding back")
    ap.add_argument("--grasp", action="store_true", help="one slow grasp of the yellow object, labelled by the servo")
    ap.add_argument("--obj-height", type=float, default=0.05, help="object height, m (the duck ~5 cm)")
    ap.add_argument("--grasp-z", type=float, default=0.025, help="jaw-midpoint height for the grasp, m")
    ap.add_argument("--gap-threshold", type=float, default=0.12, help="rad more open than empty = holding it")
    ap.add_argument("--cam-fovy", type=float, default=None, help="real camera vertical field of view, deg")
    ap.add_argument("--marker-mm", type=float, default=None, help="ArUco black-square side on the phone, mm")
    ap.add_argument("--fake-duck", type=float, nargs=2, default=(0.22, -0.02), help="dry run: object x y, m")
    ap.add_argument("--no-window", action="store_true", help="no live window (still saves video + screenshots)")
    ap.add_argument("--shot-every", type=float, default=5.0, help="seconds between automatic screenshots")
    ap.add_argument("--skip-pictures", action="store_true")
    a = ap.parse_args()
    if a.real == a.fake_arm:
        raise SystemExit("choose --real or --fake-arm")
    if a.real and not a.confirm_clear:
        raise SystemExit("--real needs --confirm-clear: arm folded at rest, nothing near it")
    if a.fake_arm and a.wrist_cam >= 0:
        a.wrist_cam = -1
    rig = Rig(a)
    reason = "done"
    try:
        rig.unfold()
        if not a.skip_pictures:
            rig.pictures()
        if a.grip_test:
            rig.grip_test()
        if a.grasp:
            rig.grasp()
        rig.hold(REAL_LOOK, a.hold, "hold")
    except KeyboardInterrupt:
        reason = "Ctrl+C"
    except (RuntimeError, IOError) as e:
        reason = f"ABORT: {e}"
    except SystemExit as e:
        if not rig.unfolded:
            rig.f.close()
            rig.close_views()
            raise
        reason = f"stopped: {e}"
    if rig.unfolded:
        rig.fold_back(reason)
    else:
        rig.f.close()
    rig.close_views()
    print("files in", OUT)


if __name__ == "__main__":
    main()
