"""Drive the REAL SO-101 with your hand (webcam + MediaPipe), with the sim running alongside.

    python scripts\\hand_teleop_real.py --fake-arm                  # no arm: a simulated arm stands in
    python scripts\\hand_teleop_real.py --real --port COM11 --confirm-clear   # moves the real arm

Only start the real arm when it is folded at rest and nothing is near it.

What happens:
  1. Reads the arm (no motion). Refuses to start unless it is folded at rest.
  2. Motors on, holding where it is. Then it unfolds slowly (15 deg/s) to the start pose
     (gripper 20 cm out, 10 cm up). Every goal on that path is checked in MuJoCo first.
  3. Your hand drives it exactly like the sim teleop (same smoothing, 9.7 cm/s cap,
     stillness, slow gripper), but the gripper stays at least --z-min (4 cm) above the table.
  4. Every goal is checked in MuJoCo before it is sent: whole arm >= --clearance above the
     table, no self-contact, away from singularities, inside the servo limits. A goal that
     fails is not sent; the arm holds the last safe pose.
  5. It stops (holds, then folds back slowly and turns the motors off) on: high load for 0.3 s,
     tracking error > 25 deg, temperature > 55 C, voltage < 10.5 V, bus errors, Ctrl+C.
  6. Q (or closing the MuJoCo window) = drive home, fold back to rest slowly, motors off.

Windows: hand camera, MuJoCo (the sim copy, driven with the same goals), gripper camera
(the real wrist camera, --wrist-cam index, or the sim render if it can't be opened).
Log: results\\teleop_real_<time>.csv with goal, real position, sim position, load, temp, volts.

Keys (click the hand camera window first): SPACE clutch, H home, R record hand, Q quit.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "real"))

from so101_sim import SO101Sim  # noqa: E402
from hand_teleop import SCENES, make_teleop, obs_to_row, overlay  # noqa: E402
from sysid_run import (ABORT_LOAD, ABORT_LOAD_TIME, ABORT_TEMP, ABORT_TRACK_DEG, ABORT_VOLT,  # noqa: E402
                       DEBOUNCE, IDS, JOINTS, MIN_SIGMA, MIN_WRIST_RADIUS, REST_DEG, WORK_DEG,
                       SafetyModel, load_map, ramp, to_rad, to_ticks)

DT = 0.02
REST_TOL = 120             # ticks (~10 deg): "folded at rest" check before starting
LIMIT_MARGIN = 20          # ticks inside the servo position limits
UNFOLD_SPEED = np.radians(15)
FOLD_SPEED = np.radians(12)
WRIST_MAX = np.radians(75)  # real wrist_flex servo limit is ~77.6 deg: the gripper tilts instead
HIGH_R_FROM = 0.12   # m: above this height ...
HIGH_R_SLOPE = 0.9   # ... the gripper keeps this much more distance from the base per metre of height
PITCH_MARGIN = np.radians(4)   # ask for this much less than the steepest reachable finger angle
TELEOP_WRIST_RADIUS = 0.04  # m; the 6 cm sysid value blocks normal high poses, sigma still guards singularity


# ----------------------------------------------------------------------------- fake arm
class FakeArm:
    """Same interface as RealArm, backed by a separate sim of your arm (for dry runs)."""

    def __init__(self, jmap, preset="my_arm"):
        self.jmap = jmap
        self.sim = SO101Sim(preset)
        self.sim.reset(np.radians(REST_DEG))
        self.sim.set_torque(False)
        self.on = False
        self.writes = 0

    def limits(self):
        # the real servos' own limits, as saved by probe.py, so a dry run refuses what the arm refuses
        servos = json.loads((ROOT / "results" / "probe.json").read_text())["servos"]
        return (np.array([servos[j]["Min_Position_Limit"] for j in JOINTS]),
                np.array([servos[j]["Max_Position_Limit"] for j in JOINTS]))

    def read(self):
        s = self.sim.read()
        pos = to_ticks(s.q, self.jmap)
        spd = np.round(s.qd * 4096 / (2 * np.pi)).astype(int)
        return pos, spd, s.load.astype(int), 12.3, np.full(6, 33), np.zeros(6, int)

    def goal(self, ticks):
        self.writes += 1
        if self.on:
            self.sim.command(to_rad(np.asarray(ticks), self.jmap))
        self.sim.step(DT)

    def torque(self, on):
        self.on = on
        self.sim.set_torque(on)
        if on:
            self.sim.command(self.sim.read().q)


# ----------------------------------------------------------------------------- wrist camera
class CamReader:
    def __init__(self, index, w=640, h=480):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        ok, f = self.cap.read()
        if not ok:
            self.cap.release()
            raise RuntimeError(f"wrist camera {index} gives no picture")
        self.frame, self.run = f, True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.run:
            ok, f = self.cap.read()
            if ok:
                self.frame = f

    def latest(self):
        return self.frame

    def close(self):
        self.run = False
        time.sleep(0.05)
        self.cap.release()


# ----------------------------------------------------------------------------- safety
class GoalChecker:
    """Checks one goal in MuJoCo before it goes to the servos."""

    def __init__(self, jmap, lo, hi, clearance):
        self.sm, self.jmap, self.clearance = SafetyModel(), jmap, clearance
        self.lo, self.hi = lo + LIMIT_MARGIN, hi - LIMIT_MARGIN
        _, _, _, self.rest_contacts = self.sm.check(np.radians(REST_DEG))
        # the folded rest pose sits slightly past some limits (the wrist does): near rest only,
        # allow up to the rest pose itself
        rest = to_ticks(np.radians(REST_DEG), jmap)
        self.lo_ext = np.minimum(self.lo, rest - REST_TOL)
        self.hi_ext = np.maximum(self.hi, rest + REST_TOL)

    def problems(self, q, near_rest=False, prev_ticks=None):  # noqa: ARG002
        z, sigma, radius, contacts = self.sm.check(q)
        out = []
        if not near_rest:
            if z < self.clearance:
                out.append(f"{z*100:.1f} cm above table")
            if sigma < MIN_SIGMA:
                out.append(f"near singular ({sigma:.3f})")
            if radius < TELEOP_WRIST_RADIUS:
                out.append(f"wrist over base axis ({radius*100:.1f} cm)")
        new = contacts - self.rest_contacts
        if new:
            out.append(f"self-contact {sorted(new)}")
        t = to_ticks(q, self.jmap)
        lo, hi = (self.lo_ext, self.hi_ext) if near_rest else (self.lo, self.hi)
        for i in range(5):
            if not (lo[i] <= t[i] <= hi[i]):
                out.append(f"{JOINTS[i]} outside servo limits ({t[i]})")
        return out

    def clamp_gripper(self, ticks):
        ticks = ticks.copy()
        ticks[5] = int(np.clip(ticks[5], self.lo[5], self.hi[5]))
        return ticks


class ReachMap:
    """Steepest finger angle and highest point the arm can reach inside the IK joint limits.

    The steepest angle always has the wrist at its upper limit, so one sweep over lift and
    elbow gives it. Asking the IK for more than this makes it miss the position.
    """

    def __init__(self, ik):
        ik.fk(np.zeros(4))
        self.axis = ik.d.xanchor[ik.jid[0]][:2].copy()
        pts = []
        for lift in np.arange(ik.lo[1], ik.hi[1], np.radians(2)):
            for elbow in np.arange(ik.lo[2], ik.hi[2], np.radians(2)):
                p, R = ik.fk(np.array([0.0, lift, elbow, ik.hi[3]]))
                pts.append((np.hypot(*(p[:2] - self.axis)), p[2], np.arcsin(np.clip(R[2, 0], -1, 1))))
        pts = np.array(pts)
        # highest reachable point per radius: any wrist angle counts here (the gripper may tilt)
        hp = []
        for lift in np.arange(ik.lo[1], ik.hi[1], np.radians(3)):
            for elbow in np.arange(ik.lo[2], ik.hi[2], np.radians(3)):
                for wrist in np.linspace(ik.lo[3], ik.hi[3], 9):
                    p, _ = ik.fk(np.array([0.0, lift, elbow, wrist]))
                    hp.append((np.hypot(*(p[:2] - self.axis)), p[2]))
        hp = np.array(hp)
        self.r, self.z = np.arange(0.08, 0.36, 0.01), np.arange(0.02, 0.31, 0.01)
        self.pitch = np.full((len(self.r), len(self.z)), np.nan)
        for i, r in enumerate(self.r):
            for k, z in enumerate(self.z):
                near = np.hypot(pts[:, 0] - r, pts[:, 1] - z) < 0.008
                if near.any():
                    self.pitch[i, k] = pts[near, 2].min()
        ok = ~np.isnan(self.pitch)
        self.zmax = np.array([max(self.z[0], hp[np.abs(hp[:, 0] - r) < 0.006, 1].max() - 0.02)
                              if (np.abs(hp[:, 0] - r) < 0.006).any() else self.z[0] for r in self.r])
        for i in range(len(self.r)):         # out of reach: use the nearest reachable height
            if ok[i].any():
                self.pitch[i] = np.interp(self.z, self.z[ok[i]], self.pitch[i, ok[i]])
        self.pitch = np.nan_to_num(self.pitch, nan=-np.pi / 2)

    def radius(self, p):
        return float(np.hypot(p[0] - self.axis[0], p[1] - self.axis[1]))

    def steepest(self, p, z):
        col = [np.interp(self.radius(p), self.r, self.pitch[:, k]) for k in range(len(self.z))]
        return float(np.interp(z, self.z, col))

    def highest(self, p):
        return float(np.interp(self.radius(p), self.r, self.zmax))


class Monitor:
    """Abort rules from the push project (debounced so single bad bytes don't stop it)."""

    def __init__(self, jmap):
        self.jmap = jmap
        self.high_since = np.full(5, np.nan)
        self.streak = {"temp": 0, "volt": 0, "track": 0}
        self.ignored = 0

    def check(self, now, goal_ticks, pos, load, volt, temp):
        hi = np.abs(load[:5]) > ABORT_LOAD
        self.high_since = np.where(hi, np.where(np.isnan(self.high_since), now, self.high_since), np.nan)
        reasons = []
        if np.any(now - self.high_since > ABORT_LOAD_TIME):
            reasons.append(f"high load {load.tolist()}")
        err = np.degrees(np.abs(to_rad(goal_ticks, self.jmap) - to_rad(pos, self.jmap)))[:5]
        bad = {"track": bool(np.any(err > ABORT_TRACK_DEG)), "temp": bool(temp.max() > ABORT_TEMP),
               "volt": bool(volt < ABORT_VOLT)}
        text = {"track": f"tracking error {err.round(1).tolist()} deg", "temp": f"temperature {temp.tolist()}",
                "volt": f"voltage {volt}"}
        for k, b in bad.items():
            self.streak[k] = self.streak[k] + 1 if b else 0
            if self.streak[k] >= DEBOUNCE[k]:
                reasons.append(text[k])
            elif b:
                self.ignored += 1
        return reasons


# ----------------------------------------------------------------------------- main loop
class Runner:
    def __init__(self, a):
        self.a = a
        self.jmap = load_map()
        if a.real:
            from sysid_run import RealArm
            self.arm = RealArm(a.port)
        else:
            self.arm = FakeArm(self.jmap)
        lo, hi = self.arm.limits()
        self.check = GoalChecker(self.jmap, lo, hi, a.clearance)
        self.mon = Monitor(self.jmap)
        self.tele = make_teleop(a)
        c = self.tele.cfg
        c.z_range = (max(a.z_min, c.z_range[0]), min(a.z_max, c.z_range[1]))
        c.r_min = max(c.r_min, 0.17)          # closer in, the wrist ends up over the base axis
        c.x_range = (max(c.x_range[0], 0.15), c.x_range[1])
        self.limit_ik()
        self.sim = SO101Sim(a.preset, scene=SCENES[a.scene])
        out = ROOT / "results" / time.strftime("teleop_real_%Y%m%d_%H%M%S.csv")
        if not a.real:
            out = out.with_name(out.stem.replace("teleop_real", "teleop_fake") + ".csv")
        self.log_path = out
        self.f = open(out, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["t", "phase", "sent"] + [f"goal_{j}" for j in JOINTS] + [f"pos_{j}" for j in JOINTS]
                        + [f"sim_{j}" for j in JOINTS] + [f"load_{j}" for j in JOINTS]
                        + [f"temp_{j}" for j in JOINTS] + ["volt", "tx", "ty", "tz", "tracking", "blocked"])
        self.t0 = time.perf_counter()
        self.goal_ticks = None
        self.blocked = ""
        self.n_blocked = 0

    def limit_ik(self):
        """Keep the IK inside the servo limits, then solve the start pose again with them."""
        ik, s = self.tele.ik, self.tele.s
        a, b = to_rad(self.check.lo + 2, self.jmap)[:4], to_rad(self.check.hi - 2, self.jmap)[:4]
        ik.lo = np.maximum(ik.lo, np.minimum(a, b))
        ik.hi = np.minimum(ik.hi, np.maximum(a, b))
        ik.hi[3] = min(ik.hi[3], WRIST_MAX)
        reach, pitch0, clamp0 = ReachMap(ik), self.tele.pitch_for, self.tele.clamp

        def pitch_for(z):
            return max(pitch0(z), reach.steepest(s.cmd, z) + PITCH_MARGIN)

        def clamp(p):
            p = clamp0(p)
            p[2] = max(self.tele.cfg.z_range[0], min(p[2], reach.highest(p)))
            # higher up, stay further out: close to the base AND high puts the wrist over the base axis
            r_need = self.tele.cfg.r_min + HIGH_R_SLOPE * max(0.0, p[2] - HIGH_R_FROM)
            r = float(np.hypot(p[0], p[1]))
            if r < r_need:
                p[:2] *= r_need / max(r, 1e-6)
            return p

        self.tele.pitch_for, self.tele.clamp = pitch_for, clamp
        ik.q = np.clip(ik.q, ik.lo, ik.hi)
        for _ in range(10):
            q, info = ik.solve(s.target, self.tele.pitch_for(s.target[2]), 0.0)
        if info["pos_err"] > 0.005:
            raise SystemExit(f"start pose not reachable inside the servo limits ({info['pos_err']*100:.1f} cm off)")
        s.q_goal = np.append(q, self.tele.cfg.gripper_open)

    # -- one bus cycle: send goal, read, log, check abort rules
    def cycle(self, ticks, phase, sent=True, check=True):
        if sent:
            self.arm.goal(ticks)
            self.goal_ticks = ticks
        s = self.arm.read()
        now = time.perf_counter() - self.t0
        if s is None:
            return None
        pos, spd, load, volt, temp, cur = s
        tg = self.tele.s.target
        self.w.writerow([f"{now:.3f}", phase, int(sent)] + list(map(int, self.goal_ticks)) + list(map(int, pos))
                        + list(map(int, to_ticks(self.sim.read().q, self.jmap))) + list(map(int, load))
                        + list(map(int, temp)) + [volt, f"{tg[0]:.4f}", f"{tg[1]:.4f}", f"{tg[2]:.4f}",
                                                    int(self.tele.s.tracking), self.blocked])
        if check:
            reasons = self.mon.check(now, self.goal_ticks, pos, load, volt, temp)
            if reasons:
                raise RuntimeError("; ".join(reasons))
        return pos

    def read_here(self):
        reads = [r[0] for r in (self.arm.read() for _ in range(5)) if r is not None][:3]
        if not reads:
            raise IOError("arm does not answer")
        return np.median(np.array(reads), axis=0).round().astype(int)

    def stream(self, path, phase, check=True):
        nxt = time.perf_counter()
        for q in path:
            self.sim.command(q)
            self.sim.step(DT)
            self.cycle(to_ticks(q, self.jmap), phase, check=check)
            nxt += DT
            time.sleep(max(0.0, nxt - time.perf_counter()))

    def checked_path(self, segments, start_ticks):
        """Join ramps and check every goal; returns the list or raises with the reason."""
        path, prev = [], start_ticks
        for (qa, qb, speed, near_rest) in segments:
            for q in ramp(qa, qb, speed):
                p = self.check.problems(q, near_rest=near_rest, prev_ticks=prev)
                if p:
                    raise SystemExit(f"start/stop path refused by the sim check: {p}")
                path.append(q)
                prev = to_ticks(q, self.jmap)
        return path

    def startup(self):
        here = self.read_here()
        rest = to_ticks(np.radians(REST_DEG), self.jmap)
        off = np.abs(here - rest)
        print("arm now (ticks):", here.tolist(), " folded rest:", rest.tolist())
        if np.any(off[:5] > REST_TOL):
            raise SystemExit(f"arm is not folded at rest (off by {off.tolist()} ticks): not starting")
        q_here = to_rad(here, self.jmap)
        q_start = self.tele.s.q_goal.copy()
        work = np.radians(WORK_DEG)
        work[5] = q_start[5]
        self.path_out = self.checked_path([(q_here, work, UNFOLD_SPEED, True),
                                           (work, q_start, UNFOLD_SPEED, False)], here)
        self.q_start = q_start
        self.last_safe = q_start.copy()
        self.sim.reset(q_here)
        self.sim.command(q_here)
        self.arm.goal(here)             # hold exactly where it is when torque comes on
        self.goal_ticks = here
        self.arm.torque(True)
        print("motors ON - unfolding slowly to the start pose")
        time.sleep(0.3)
        self.stream(self.path_out, "unfold")

    def teleop_step(self, obs, t):
        q = self.tele.update(obs, t)
        p = self.check.problems(q)
        if p:
            self.blocked = p[0]
            self.n_blocked += 1
            q = self.last_safe.copy()
            self.tele.s.q_goal = self.last_safe.copy()   # re-approach slowly from the safe pose
            self.tele.ik.q = self.last_safe[:4].copy()   # and restart the IK from there too
        else:
            self.blocked = ""
            self.last_safe = q.copy()
        self.sim.command(q)
        self.sim.step(DT)
        pos = self.cycle(self.check.clamp_gripper(to_ticks(q, self.jmap)), "teleop")
        if pos is not None:
            self.last_pos = pos
        return q

    def fold_back(self, reason):
        print(f"\n{reason}\nholding, then folding back slowly ...")
        try:
            here = self.read_here()
            self.cycle(here, "hold")
            time.sleep(1.0)
            q_here = to_rad(here, self.jmap)
            rest = np.radians(REST_DEG)
            work = np.radians(WORK_DEG)
            # first back to the start pose in a straight joint ramp only if that is checked safe,
            # otherwise straight up to the work pose (the arm is above the table already)
            try:
                path = self.checked_path([(q_here, self.q_start, FOLD_SPEED, False),
                                          (self.q_start, work, FOLD_SPEED, False),
                                          (work, rest, FOLD_SPEED, True)], here)
            except SystemExit:
                path = [q for qa, qb in ((q_here, work), (work, rest)) for q in ramp(qa, qb, FOLD_SPEED)]
            self.stream(path, "fold", check=False)
            time.sleep(0.8)
            self.arm.torque(False)
            print("folded at rest, motors OFF")
        except Exception as e:  # noqa: BLE001
            print("could not fold back:", e, "- support the arm by hand and switch the power off")

    def run(self):
        from so101_sim.hand import HandTracker
        from mujoco import viewer as mj_viewer
        a = self.a
        wcam_real = wcam_sim = None
        try:
            wcam_real = CamReader(a.wrist_cam) if a.wrist_cam >= 0 else None
        except Exception as e:  # noqa: BLE001
            print(f"real wrist camera off ({e}); showing the sim gripper camera")
        if wcam_real is None and not a.no_wrist_cam:
            try:
                from so101_sim.wristcam import WristCam
                wcam_sim = WristCam(self.sim.m)
            except Exception as e:  # noqa: BLE001
                print(f"gripper camera view off: {e}")
        tracker = HandTracker(camera=a.camera)
        status = "quit"
        ghosts = None
        if not a.no_ghosts:
            # solid arm = what is SENT (smooth, delay-compensated); grey ghost = REAL arm (motor readings);
            # blue ghost = EXACT copy of your hand. Same spot, so the gaps are the delay.
            from so101_sim.ghost import Ghost
            from hand_dual import ExactArm
            ghosts = (Ghost(self.sim.m, self.sim.qadr, (0.55, 0.55, 0.55, 0.45)),
                      Ghost(self.sim.m, self.sim.qadr, (0.25, 0.5, 1.0, 0.35)), ExactArm(self.tele))
        self.last_pos = None
        lag_real = lag_sent = 0.0
        rec, recording = [], False
        try:
            with mj_viewer.launch_passive(self.sim.m, self.sim.d) as viewer:
                viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 200, -30, 0.75
                viewer.cam.lookat[:] = [0.18, 0.0, 0.05]
                self.startup()
                self.tele.set_clutch(False)
                print("FOLLOWING YOUR HAND. Q = fold back and stop.")
                nxt = time.perf_counter()
                step = 0
                while viewer.is_running():
                    t = time.perf_counter() - self.t0
                    obs, frame = tracker.latest()
                    self.teleop_step(obs, t)
                    if ghosts is not None:
                        g_real, g_exact, exact = ghosts
                        g_exact.set(exact.update(obs))
                        if self.last_pos is not None:
                            g_real.set(to_rad(self.last_pos, self.jmap))
                        tip_x = g_exact.tip()
                        lag_real = float(np.linalg.norm(g_real.tip() - tip_x))
                        lag_sent = float(np.linalg.norm(self.sim.d.site("gripperframe").xpos - tip_x))
                    with viewer.lock():
                        viewer.user_scn.ngeom = 0
                        if ghosts is not None:
                            ghosts[0].draw(viewer.user_scn)
                            ghosts[1].draw(viewer.user_scn)
                        for pos, rgba in ((self.tele.s.target, (1, 1, 1, 0.5)), (self.tele.s.cmd, (0, 1, 0, 0.8))):
                            g = viewer.user_scn.geoms[viewer.user_scn.ngeom]
                            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, [0.008, 0, 0],
                                                np.asarray(pos, float), np.eye(3).flatten(),
                                                np.asarray(rgba, np.float32))
                            viewer.user_scn.ngeom += 1
                    viewer.sync()
                    if recording:
                        rec.append(obs_to_row(obs, t))
                    if frame is not None:
                        img = overlay(frame, self.tele, obs, tracker.fps, recording)
                        banner = "REAL ARM" if a.real else "FAKE ARM (sim)"
                        if ghosts is not None:
                            banner += f"   behind your hand: sent {lag_sent * 100:4.1f} cm, real {lag_real * 100:4.1f} cm"
                        if self.blocked:
                            banner += f"   BLOCKED: {self.blocked}"
                        cv2.putText(img, banner, (10, img.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
                        cv2.putText(img, banner, (10, img.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                    (0, 0, 255) if a.real else (0, 200, 255), 1)
                        cv2.imshow("hand (SPACE clutch, H home, R record, Q quit)", img)
                    step += 1
                    if step % 2 == 0:
                        if wcam_real is not None:
                            cv2.imshow("gripper camera (real)", wcam_real.latest())
                        elif wcam_sim is not None:
                            cv2.imshow("gripper camera", wcam_sim.render(self.sim.d, self.tele.s.gripper_closed,
                                                                         self.tele.cfg.gripper_closed))
                    k = cv2.waitKey(1) & 0xFF
                    if k in (ord("q"), 27):
                        break
                    if k == ord(" "):
                        self.tele.set_clutch(not self.tele.s.clutch)
                    if k == ord("h"):
                        self.tele.go_home()
                    if k == ord("r"):
                        recording = not recording
                        if not recording and rec:
                            out = ROOT / "results" / time.strftime("hand_rec_%Y%m%d_%H%M%S.npz")
                            np.savez(out, rows=np.array(rec), columns="t,u,v,size,roll,openness,score,both_up")
                            print(f"saved {len(rec)} samples to {out}")
                            rec = []
                    if a.max_time and t > a.max_time:
                        break
                    nxt += DT
                    time.sleep(max(0.0, nxt - time.perf_counter()))
        except SystemExit as e:
            status = f"not started: {e}"
            print(status)
            self.f.close()
            tracker.close()
            return status
        except (RuntimeError, KeyboardInterrupt, IOError) as e:
            status = f"STOPPED: {e!r}"
        finally:
            if self.goal_ticks is not None and getattr(self, "q_start", None) is not None and not self.f.closed:
                self.fold_back(status)
            tracker.close()
            if wcam_real is not None:
                wcam_real.close()
            cv2.destroyAllWindows()
            if not self.f.closed:
                self.f.close()
        print(f"{status}; goals blocked by the sim check: {self.n_blocked}; bad reads ignored: {self.mon.ignored}")
        print(f"log: {self.log_path}")
        return status


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", action="store_true", help="move the REAL arm")
    ap.add_argument("--fake-arm", action="store_true", help="dry run: a simulated arm stands in")
    ap.add_argument("--confirm-clear", action="store_true", help="required with --real: arm folded, area clear")
    ap.add_argument("--port", default="COM11")
    ap.add_argument("--camera", type=int, default=0, help="hand camera (laptop webcam)")
    ap.add_argument("--wrist-cam", type=int, default=1, help="real wrist camera index (-1 = sim view)")
    ap.add_argument("--z-min", type=float, default=0.04, help="lowest gripper height above the table, m")
    ap.add_argument("--z-max", type=float, default=0.25, help="highest gripper height, m (lift your hand -> the arm goes up to here)")
    ap.add_argument("--clearance", type=float, default=0.02, help="lowest point of the whole arm, m")
    ap.add_argument("--max-time", type=float, default=0, help="stop after this many seconds (0 = no limit)")
    ap.add_argument("--scene", choices=list(SCENES), default="empty")
    ap.add_argument("--preset", default="my_arm")
    ap.add_argument("--no-policy", action="store_true")
    ap.add_argument("--no-ghosts", action="store_true", help="hide the real-arm and exact-copy ghosts in the sim view")
    ap.add_argument("--still", type=float, default=0.015)
    ap.add_argument("--grip-speed", type=float, default=0.6)
    ap.add_argument("--no-wrist-cam", action="store_true")
    ap.add_argument("--no-roll", action="store_true")
    ap.add_argument("--roll-gain", type=float, default=1.0)
    ap.add_argument("--max-speed", type=float, default=0.12)
    ap.add_argument("--close-below", type=float, default=1.25)
    ap.add_argument("--open-above", type=float, default=1.55)
    a = ap.parse_args()
    if a.real == a.fake_arm:
        raise SystemExit("choose --fake-arm (dry run) or --real")
    if a.real and not a.confirm_clear:
        raise SystemExit("--real needs --confirm-clear: arm folded at rest and nothing near it")
    Runner(a).run()


if __name__ == "__main__":
    main()
