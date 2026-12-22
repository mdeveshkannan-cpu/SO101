"""Clear a cluttered table with the wrist camera: look around, pick things one by one, drop them in a box.

    python real\\clear_table.py --test-camera                           # NO arm motion, no servos: just the detector
    python real\\clear_table.py --fake-arm                              # dry run: simulated arm, camera and clutter
    python real\\clear_table.py --real --confirm-clear --look-only      # real arm: scan and map, grips nothing
    python real\\clear_table.py --real --confirm-clear --picks 1        # one pick
    python real\\clear_table.py --real --confirm-clear                  # until the workspace is empty

Only start the real arm when it is folded at rest and nothing but the objects is near it.

Markers (scripts\\make_markers.py prints them): ids 0-3 flat on the table at the corners of the area to
clear, id 10 flat on the bottom of the box (or on the table where things should go). With fewer than
three corner markers the area is a fan, 20-30 cm from the base. Without id 10, give --drop X Y (m).

The loop:
  1. Pan the LOOK pose left to right, read the markers.
  2. Scan: outline every object with the detector, map it to the table.
  3. Take the easiest object. Look at it from two sides: the parallax gives its height.
  4. Choose a grip: narrow, parallel sides, free table for both fingers. Every goal is checked in MuJoCo.
  5. Grip, lift, and let the gripper servo say if something is held. Carry it to the box, let go.
  6. Scan again. A missed object is tried again and again, each time at another spot or angle and a bit
     lower, until it is in the box or the time (--minutes) is up. Other objects go first in between. Only an
     object with no possible grip (too wide, too tall, out of reach) is left alone.

What it can take: up to 7 cm tall, 1.5 to 10 cm wide at the grip, light (about 200 g), 20-30 cm from the
base. Nothing in the area may be taller than 8 cm: the open jaws pass over it at 10 cm.
Every try is saved (picture, grip, servo label) in results\\clear_table\\ for later self-teaching.

Ctrl+C lets go, lifts, folds back and switches the motors off. Same abort rules as self_grasp_real.py.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real"))

import self_grasp_real as sg  # noqa: E402
from self_grasp_real import (DESCEND_SPEED, DT, GRIP_OPEN, JOINTS, LIFT_SPEED, LIGHT_SQUEEZE,  # noqa: E402
                             OPENING_MM, OPENING_RAD, REAL_LOOK, Rig, ramp, to_rad, to_ticks)
from live_view import CameraGeometry, aruco_detector, detect, marker_on_table  # noqa: E402
from so101_sim.detector import Taught, YoloSeg, arm_mask, clean  # noqa: E402
from so101_sim.table_map import common_outline, find_grips, inside, same_object, triangulate, workspace_from_markers  # noqa: E402

OUT = ROOT / "results" / "clear_table"
MODEL = ROOT / "model" / "detector.onnx"
TAUGHT = OUT / "my_items.json"     # names taught by clicking in --test-camera
CORNERS, DROP_ID = (0, 1, 2, 3), 10
REACH = (0.195, 0.30)        # m from the base axis
MAX_TOP = 0.075              # m, tallest object it will grip
Z_LOW, Z_PRE, Z_DROP = 0.021, 0.09, 0.11     # m, jaw midpoint: lowest grasp / above the object / over the box
PAN_SPEED = math.radians(25)
SCAN_DEG = (-40, 0, 40)
SCAN_TILT = 0.15             # rad: the picture then covers about 16-34 cm from the base
MARKER_SCAN_DEG = (-80, -40, 0, 40, 80)
SIDE_DEG = 9                 # the two looks for the height
# Measured on the real arm (runs of 2026-12-22: jaw outlines + items seen from 14 poses, error about 3 px):
GRIP_OFF = -0.194            # rad: the real jaws are this much more closed than the gripper servo's angle says
CAM_FIT = ((-0.0002, -0.0010, 0.0056), (0.0691, 0.0298, 0.0100), 65.4)   # shift m, turn rad, fov deg
MAX_OPEN = float(np.interp(OPENING_RAD[-1] + GRIP_OFF, OPENING_RAD, OPENING_MM)) / 1000
MARGINS = (0.045, 0.030, 0.022, 0.015)       # m, free width around the object: the most that fits
NO_WAY = 2                   # an object without any possible grip is left after this many looks; a miss is always retried
FLOOR = 0.003                # m, lowest jaw part above the table, from the measured joint angles
LAND_MM = 13                 # the free arm lags -9 to +7 mm in height (real run of 2026-12-21)
# the real jaws in the 640x480 picture at gripper angle GRIP_OPEN (they never move relative to the camera)
JAWS_PX = [np.array([[312, 314], [314, 480], [84, 480], [262, 326]]),
           np.array([[516, 322], [566, 316], [640, 362], [640, 480], [530, 480]])]


def fit_camera(m, geo=None):
    """Put the model's wrist camera where the real one was measured to be."""
    c = m.camera("wrist_cam").id
    dq, q0, out = np.zeros(4), m.cam_quat[c].copy(), np.zeros(4)
    rot = np.array(CAM_FIT[1])
    mujoco.mju_axisAngle2Quat(dq, rot / np.linalg.norm(rot), float(np.linalg.norm(rot)))
    mujoco.mju_mulQuat(out, q0, dq)
    m.cam_quat[c] = out
    m.cam_pos[c] += CAM_FIT[0]
    m.cam_fovy[c] = CAM_FIT[2]
    if geo is not None:
        geo.fovy = CAM_FIT[2]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class SkipObject(Exception):
    """This object can't be gripped now; the arm is at a safe height."""


class OutOfReach(SkipObject):
    """Too far away: looking again won't help."""


class RealJaws:
    """The grasp check, with the jaws as open as they really are (GRIP_OFF)."""

    def __init__(self, checker):
        self.inner, self.sm = checker, checker.sm

    def problems(self, q, **k):
        q = np.array(q, float)
        q[5] += GRIP_OFF
        return self.inner.problems(q, **k)

    def allow(self, clearance):
        self.inner.clearance = clearance


class ClearRig(Rig):
    def __init__(self, a):
        self.scene = SimTable(a.seed) if a.fake_arm else None
        a.fake_duck = None
        sg.OUT = OUT                                     # logs, video and pictures of this script go here
        super().__init__(a)
        if self.scene is not None:
            self.scene.attach(self)
            self.jaw_mask = None
            self.detector = None
        else:
            self.jaw_mask = jaw_mask()
            self.detector = YoloSeg(a.model, conf=a.conf)
            self.taught = Taught(TAUGHT)
        self.grasp_check = RealJaws(self.grasp_check)
        if self.scene is None and not a.cam_fovy:
            fit_camera(self.geo_m, self.geo)
        self.live.show_yellow = False
        if self.scene is not None:
            self.live.cam_title = "SIMULATED gripper camera (dry run)"
        self.live.marker_z = 0.0
        self.live.yellow_z = 0.0
        self.aruco = aruco_detector()
        self.last_raw = None
        self.markers, self.poly, self.drop = {}, None, None
        self.cleared, self.missed, self.no_way, self.far, self.tries, self.left = [], [], [], [], [], {}
        self.adr = [self.geo_m.jnt_qposadr[self.geo_m.joint(j).id] for j in JOINTS]
        self.data = OUT / f"tries_{self.stamp}"
        self.data.mkdir(parents=True, exist_ok=True)
        # shoulder_pan -> direction the camera looks at (sign and offset from the model)
        az = []
        for dp in (0.0, 0.1):
            q = REAL_LOOK.copy()
            q[0] += dp
            self.set_geo(q)
            c = self.geo.to_table(self.geo_d, 320, 240, 640, 480)
            az.append(math.atan2(c[1], c[0]))
        self.pan_sign = math.copysign(1.0, wrap(az[1] - az[0]))
        self.pan_az0 = az[0]

    def make_simcam(self):
        return self.scene

    # -- small helpers
    def set_geo(self, q):
        self.geo_d.qpos[self.adr] = q
        mujoco.mj_kinematics(self.geo_m, self.geo_d)
        mujoco.mj_camlight(self.geo_m, self.geo_d)

    def look_q(self, az, grip=GRIP_OPEN, tilt=0.0):
        """LOOK pose turned towards az; tilt (rad) points the camera further out."""
        q = REAL_LOOK.copy()
        q[3] -= tilt
        q[0] += self.pan_sign * wrap(az - self.pan_az0)
        q[5] = grip
        return q

    def here(self):
        return self.q_target_last()

    def go(self, q, phase, speed=PAN_SPEED):
        """Checked joint move from the last goal to q."""
        path = list(ramp(self.here(), np.asarray(q, float), speed))
        for p in path[:: 4] + path[-1:]:
            bad = self.grasp_check.problems(p)
            if bad:
                raise SkipObject(f"move refused by the sim check: {bad}")
        self.live.dets = []                              # outlines only fit a still picture
        self.stream(path, phase)

    def busy(self, fn):
        """Run fn in a thread while the arm holds still, so the servo loop never waits for the detector."""
        box = {}

        def job():
            try:
                box["r"] = fn()
            except BaseException as e:  # noqa: BLE001
                box["e"] = e
        th = threading.Thread(target=job, daemon=True)
        th.start()
        t = self.goal_ticks
        while th.is_alive():
            self.cycle(t, self.phase)
            time.sleep(DT)
        if "e" in box:
            raise box["e"]
        return box["r"]

    def snapshot(self, az, phase, tilt=0.0):
        """Look towards az, wait until still, detect. -> dict(frame, dets, q)"""
        self.go(self.look_q(az, tilt=tilt), phase)
        self.hold(self.here(), 0.7, phase)               # settle, and let the camera catch up
        q = to_rad(self.read_here(), self.jmap)
        t_end, n0 = time.perf_counter() + 20, self.live.frame_no
        while self.live.frame_no < n0 + 2 and time.perf_counter() < t_end:   # a picture taken after it stood still
            self.cycle(self.goal_ticks, phase)
            time.sleep(DT)
        if self.live.frame_no < n0 + 2:
            raise RuntimeError("no new camera picture")
        frame = self.live.last_frame.copy()
        if self.scene is None and self.last_raw is not None and np.array_equal(frame, self.last_raw):
            raise RuntimeError("the camera picture is frozen")
        self.last_raw = frame.copy()
        if self.scene is not None:
            dets, jaws = self.busy(self.scene.sim_detect)
        else:
            dets, jaws = self.busy(lambda: self.detector(frame)), self.jaw_mask | arm_mask(frame)
        dets = clean(dets, jaws)
        if self.scene is None:
            self.taught.name(frame, dets)
        self.live.dets = [(d["contour"], f"{d['name']} {d['score']:.2f}", (255, 200, 0)) for d in dets]
        self.set_geo(q)
        h, w = frame.shape[:2]
        for mid, c in detect(self.aruco, frame):
            mk = marker_on_table(self.geo, self.geo_d, c, w, h, 0.0)
            if mk is not None and mid in CORNERS + (DROP_ID,):
                off = float(np.linalg.norm(c.mean(0) - (w / 2, h / 2)))
                old = self.markers.get(mid)
                if old is None or off < old["off"]:
                    if old is not None:
                        mk["spread"] = float(np.linalg.norm(mk["centre"] - old["centre"]))
                    self.markers[mid] = dict(mk, off=off)
        return {"frame": frame, "dets": dets, "q": q}

    def on_table(self, view, contour, z):
        self.set_geo(view["q"])
        c = contour[:: max(1, len(contour) // 120)]
        p = [self.geo.to_table(self.geo_d, u, v, 640, 480, z) for u, v in c]
        return np.array([x[:2] for x in p if x is not None])

    # -- 1. markers
    def find_markers(self):
        self.live.note = "reading the markers"
        looks = [(d, 0.0) for d in MARKER_SCAN_DEG] + [(d, 0.25) for d in MARKER_SCAN_DEG[::-1]]
        for deg, tilt in looks:
            try:
                self.snapshot(math.radians(deg), "markers", tilt)
            except SkipObject as e:
                print(f"  can't look at {deg} deg: {e}")
        for i, m in sorted(self.markers.items()):
            print(f"  marker {i}: x {m['centre'][0]*100:.1f} y {m['centre'][1]*100:.1f} cm, side "
                  f"{m['side']*1000:.0f} mm" + (f", two views {m['spread']*1000:.0f} mm apart" if "spread" in m else ""))
        self.poly = workspace_from_markers({i: m["centre"] for i, m in self.markers.items()}, CORNERS)
        print("workspace: " + ("inside the corner markers" if self.poly is not None else
                               "fewer than 3 corner markers seen, using the fan in front of the arm"))
        if self.a.drop:
            self.drop = np.array(self.a.drop)
        elif DROP_ID in self.markers:
            self.drop = self.markers[DROP_ID]["centre"][:2]
        if self.poly is not None:
            self.live.outlines = [(self.poly, (0.2, 0.9, 0.3, 1))]
        if self.a.look_only:
            return
        if self.drop is None:
            raise SystemExit(f"no drop box: put marker {DROP_ID} in it, or give --drop X Y")
        r = float(np.hypot(*self.drop))
        if not 0.20 <= r <= 0.30:
            raise SystemExit(f"the drop box is {r*100:.0f} cm from the base: put its middle at 20-30 cm")
        if self.poly is not None and inside(self.poly, self.drop):
            raise SystemExit("the drop box is inside the area to clear: move it out")
        az, best = math.atan2(self.drop[1], self.drop[0]), None
        for turn in (90, 0, 45, -45):                    # any gripper turn will do for letting go
            q, err = self.pose_at(self.drop, az + math.radians(turn), Z_DROP, GRIP_OPEN, self.look_q(az))
            if not self.grasp_check.problems(q) and (best is None or err < best[1]):
                best = (q, err)
            if best is not None and best[1] < 0.003:
                break
        if best is None or best[1] > 0.012:
            raise SystemExit("can't reach over the drop box: put it 22-28 cm from the base, at most 75 deg to the side")
        self.q_drop = best[0]

    # -- 2. scan
    def usable(self, xy):
        """'' if an object here is in the area to clear, else why not."""
        if any(np.linalg.norm(m["centre"][:2] - xy) < 0.03 for m in self.markers.values()):
            return "marker"
        if self.drop is not None and np.linalg.norm(self.drop - xy) < self.a.drop_radius:
            return "in the drop box"
        if not inside(self.poly, xy):
            return "outside the area"
        if self.poly is None and abs(math.degrees(math.atan2(xy[1], xy[0]))) > 55:
            return "outside the area"
        return ""

    def scan(self):
        self.live.note = "looking around"
        found = []
        for deg in SCAN_DEG:
            view = self.snapshot(math.radians(deg), "scan", SCAN_TILT)
            for d in view["dets"]:
                ol = self.on_table(view, d["contour"], 0.02)
                if len(ol) < 3:
                    continue
                xy = (ol.min(0) + ol.max(0)) / 2
                if self.usable(xy):
                    continue
                size = float(np.ptp(ol, 0).max())
                q = d["cut"] + d["hidden"] + abs(wrap(math.atan2(xy[1], xy[0]) - math.radians(deg)))   # best view wins
                found.append({"xy": xy, "name": d["name"], "score": d["score"], "ol": ol, "q": q, "size": size, "view": deg})
        found.sort(key=lambda o: o["q"])
        objs = []
        for o in found:
            if not any(same_object(o["xy"], k["xy"], max(0.035 if o["view"] == k["view"] else 0.05, 0.35 * k["size"])) for k in objs):
                objs.append(o)
        self.live.outlines = ([(self.poly, (0.2, 0.9, 0.3, 1))] if self.poly is not None else []) \
            + [(o["ol"], (1, 0.6, 0, 1)) for o in objs]
        self.live.note = f"{len(objs)} object(s) on the table"
        self.live.screenshot()
        print(f"scan: {len(objs)} object(s): " + ", ".join(
            f"{o['name']} ({o['xy'][0]*100:.0f}, {o['xy'][1]*100:.0f}) cm" for o in objs))
        return objs

    # -- 3. height from two sides, 4. grip
    def tilt_for(self, xy):
        """Camera tilt that shows the object in the upper half of the picture, clear of the jaws."""
        az, best = math.atan2(xy[1], xy[0]), None
        for tilt in np.linspace(0.0, 0.35, 15):
            self.set_geo(self.look_q(az, tilt=tilt))
            uv = self.geo.project(self.geo_d, (xy[0], xy[1], 0.01), 640, 480)
            if uv is not None and (best is None or abs(uv[1] - 190) < best[0]):
                best = (abs(uv[1] - 190), float(tilt))
        return best[1] if best else 0.0

    def plan(self, o, n_miss=0):
        az = math.atan2(o["xy"][1], o["xy"][0])
        self.live.note = f"measuring the {o['name']}"
        views = []
        tilt = self.tilt_for(o["xy"])
        for s in (-1, 1):
            v = self.snapshot(az + s * math.radians(SIDE_DEG), "measure", tilt)
            best = None
            for d in v["dets"]:
                p = self.on_table(v, d["contour"], 0.02)
                if len(p) < 3:
                    continue
                dist = float(np.linalg.norm((p.min(0) + p.max(0)) / 2 - o["xy"]))
                if dist < 0.05 and (best is None or dist < best[0]):
                    best = (dist, d)
            if best is not None:
                views.append((v, best[1]))
        if not views:
            raise SkipObject("lost sight of it")
        z_mid = 0.02
        whole = [vd for vd in views if not vd[1]["cut"] and vd[1]["hidden"] < 0.05]
        if len(whole) == 2:                              # both see all of it: the parallax gives the height
            rays = []
            for v, d in whole:
                self.set_geo(v["q"])
                mo = cv2.moments(d["mask"], True)
                rays.append(self.geo.ray(self.geo_d, mo["m10"] / mo["m00"], mo["m01"] / mo["m00"], 640, 480))
            x, miss = triangulate(rays)
            if miss < 0.012:
                z_mid = float(np.clip(x[2], 0.004, 0.12))
        if z_mid > MAX_TOP:
            raise SkipObject(f"too tall (about {z_mid*100:.0f} cm)")
        v, d = min(views, key=lambda vd: vd[1]["cut"] + vd[1]["hidden"])
        if d["cut"]:
            raise SkipObject("sticks out of the picture: too long, or too far out")
        if z_mid == 0.02:                                # height not measured: a thin thing is about as high as wide
            thin = min(cv2.minAreaRect((self.on_table(v, d["contour"], 0.01)[:, :2] * 1000).astype(np.float32))[1]) / 1000
            z_mid = float(np.clip(thin / 2, 0.005, 0.02))
        ol = self.on_table(v, d["contour"], z_mid)
        if len(whole) == 2:
            v2, d2 = next(vd for vd in whole if vd[1] is not d)
            ol = common_outline(ol, self.on_table(v2, d2["contour"], z_mid))
        others = [self.on_table(v, k["contour"], 0.02) for k in v["dets"] if k is not d]
        cv2.imwrite(str(self.data / f"{len(self.tries):03d}.png"), v["frame"])
        return self.busy(lambda: self.choose(ol, [p for p in others if len(p) > 2], z_mid, n_miss))

    def choose(self, ol, others, z_mid, miss=0):
        """miss = how often this object was missed: every retry takes another spot or angle, and goes a bit lower."""
        grips = find_grips(ol, others, MAX_OPEN, MARGINS)
        if not grips:
            w = np.ptp(ol, 0) * 1000
            raise SkipObject(f"no free grip ({w[0]:.0f} x {w[1]:.0f} mm: too wide, or something is too close)")
        in_reach = [g for g in grips if REACH[0] <= np.hypot(*g["xy"]) <= REACH[1]]
        if not in_reach:
            raise OutOfReach(f"{np.hypot(*grips[0]['xy'])*100:.0f} cm from the base: out of reach")
        lower = 0.002 * min(miss, 2)
        z_g = float(np.clip(0.6 * z_mid, Z_LOW, 0.035)) - lower
        why, differ = "", []
        for g in in_reach:                               # best first; a few that really differ
            if not any(np.linalg.norm(g["xy"] - k["xy"]) < 0.012 and abs(math.sin(g["phi"] - k["phi"])) < 0.3 for k in differ):
                differ.append(g)
            if len(differ) >= 5:
                break
        k = miss % len(differ)
        self.grasp_check.allow(sg.GRASP_CLEAR - lower)
        try:
            for g in differ[k:] + differ[:k]:
                # wide open the moving jaw swings lower: if that is refused, open less, then stay a bit higher
                less = dict(g, opening=min(g["opening"], g["width"] + 0.022))
                for gg, z in ((g, z_g), (less, z_g), (less, z_g + 0.004)):
                    try:
                        return dict(self.plan_motion(gg, z), z_mid=z_mid, outline=ol)
                    except (SkipObject, SystemExit) as e:
                        why = str(e)
        finally:
            self.grasp_check.allow(sg.GRASP_CLEAR)
        raise SkipObject(f"no safe path: {why}")

    def pose_at(self, xy, phi, z, grip, q_prev=None):
        """As in Rig, but for the real jaw opening: the jaws' middle moves with it, because only one jaw moves."""
        q, err = super().pose_at(xy, phi, z, grip, q_prev)
        gw, want = self.planner, np.array([xy[0], xy[1], z])
        _, site = gw._jaw_mid(q[:5])
        tgt, q5 = site.copy(), q[:5]
        for _ in range(8):
            mid, _ = gw._jaw_mid(q5, grip + GRIP_OFF)
            err = float(np.linalg.norm(mid - want))
            if err < 5e-4:
                break
            tgt = tgt + (want - mid)
            q5 = sg.polish(gw.ik, tgt, q5)
        return np.append(q5, grip), err

    def plan_motion(self, g, z_g):
        grip = float(np.clip(np.interp(g["opening"] * 1000, OPENING_MM, OPENING_RAD) - GRIP_OFF, 0.3, OPENING_RAD[-1]))
        start = self.look_q(math.atan2(g["xy"][1], g["xy"][0]))
        q_pre, err = self.pose_at(g["xy"], g["phi"], Z_PRE, grip, start)
        if err > 0.004 or self.grasp_check.problems(q_pre):
            raise SkipObject(f"above it: {self.grasp_check.problems(q_pre)} ({err*1000:.0f} mm off)")
        down = self.line(g["xy"], g["phi"], Z_PRE, z_g, grip, DESCEND_SPEED, q_pre)
        return dict(g, grip=grip, q_pre=q_pre, down=down, z_grasp=z_g)

    # -- 5. grip, lift, weigh, carry
    def gap(self, pos):
        return (pos - (int(self.lo[5]) + 20)) * 2 * math.pi / 4096

    def pick(self, o, p, miss=0):
        self.live.target = {"centre": (*p["xy"], 0.002), "phi": p["phi"], "opening": p["opening"],
                            "label": f"{o['name']}: {p['width']*1000:.0f} mm wide, about {p['z_mid']*100:.0f} cm high"}
        self.live.note = f"picking the {o['name']}"
        g_closed = to_rad(np.array([0, 0, 0, 0, 0, int(self.lo[5]) + 20]), self.jmap)[5]
        self.hold(p["q_pre"], 0.4, "approach")
        down = p["down"]

        def landed(goal, pos):                           # held up: the jaws stay well above where they should be
            qg, qr = (to_rad(np.asarray(t), self.jmap) for t in (goal, pos))
            zg, zr = (self.planner._jaw_mid(q[:5], p["grip"] + GRIP_OFF)[0][2] for q in (qg, qr))
            if zr < 0.03:
                qr[5] += GRIP_OFF
                if self.grasp_check.sm.check(qr)[0] < FLOOR:             # the arm sags: low enough
                    return True
            return zr - zg > LAND_MM / 1000
        stop = self.stream(down, "descend", stop_fn=landed)
        k = len(down) if stop is None else max(1, stop - 10)     # landed: back off 4 mm, grip there
        low = down[k - 1]
        self.stream(down[k - 1: k] * 15, "descend")
        # close, then only a light squeeze
        self.stream(list(ramp(low, np.append(low[:5], g_closed), 0.6)), "close")
        _, stopped = self.grip_reading(np.append(low[:5], g_closed), 0.4, "close")
        hold_t = np.array([0, 0, 0, 0, 0, max(int(self.lo[5]) + 20, int(stopped) - LIGHT_SQUEEZE)])
        g_hold = to_rad(hold_t, self.jmap)[5]
        # straight up: the way down, backwards (already checked)
        up = [np.append(q[:5], g_hold) for q in down[:k][::-1]]
        self.stream(up, "lift")
        self.stream(list(ramp(up[-1], np.append(p["q_pre"][:5], g_hold), LIFT_SPEED * 10)), "lift")
        load, pos = self.grip_reading(np.append(p["q_pre"][:5], g_hold), 0.6, "weigh")
        gap = self.gap(pos)
        ok = gap > self.empty_gap + self.a.gap_threshold
        t = {"name": o["name"], "retry": miss, "z_goal_mm": round(p["z_grasp"] * 1000, 1), "xy": np.round(p["xy"], 4).tolist(), "phi": round(p["phi"], 3),
             "width_mm": round(p["width"] * 1000), "height_cm": round(p["z_mid"] * 100, 1), "landed": stop is not None,
             "gap_rad": round(gap, 3), "empty_gap_rad": round(self.empty_gap, 3), "load": round(load), "held": bool(ok),
             "picture": f"{len(self.tries):03d}.png", "dropped_on_the_way": False}
        self.tries.append(t)
        self.live.target = dict(self.live.target, ok=bool(ok), label=f"servo: {'holding it' if ok else 'jaws empty'}")
        self.live.screenshot()
        if ok:
            self.live.note = f"carrying the {o['name']} to the box"
            self.go(np.append(self.look_q(math.atan2(p["xy"][1], p["xy"][0]))[:5], g_hold), "carry")
            self.go(self.look_q(math.atan2(self.drop[1], self.drop[0]), g_hold), "carry")
            self.go(np.append(self.q_drop[:5], g_hold), "carry")
            _, pos = self.grip_reading(np.append(self.q_drop[:5], g_hold), 0.2, "carry")
            if self.gap(pos) <= self.empty_gap + self.a.gap_threshold:
                t["dropped_on_the_way"], ok = True, False
            held_at = to_rad(np.array([0, 0, 0, 0, 0, pos]), self.jmap)[5]           # open well past what it held
            wide = np.append(self.q_drop[:5], min(max(p["grip"], GRIP_OPEN, held_at + 0.35), OPENING_RAD[-1]))
            self.stream(list(ramp(self.here(), wide, 1.0)), "drop")
            self.hold(wide, 0.4, "drop")
            self.go(self.look_q(math.atan2(self.drop[1], self.drop[0])), "back")
        else:
            self.go(self.look_q(math.atan2(p["xy"][1], p["xy"][0])), "back")
        self.live.target = None
        return ok, t

    def reference(self):
        q = self.here()
        g = to_rad(np.array([0, 0, 0, 0, 0, int(self.lo[5]) + 20]), self.jmap)[5]
        shut = np.append(q[:5], g)
        self.live.note = "empty close: reference for 'am I holding something?'"
        self.stream(list(ramp(q, shut, 0.6)), "empty_close")
        _, pos = self.grip_reading(shut, 0.5, "empty_close")
        self.empty_gap = self.gap(pos)
        self.stream(list(ramp(shut, q, 1.0)), "open")

    # -- the loop
    def clear(self):
        self.make_planner()
        self.hold(self.here(), 0.3, "look")
        self.reference()
        self.find_markers()
        empty_scans, t0, self.check_xy = 0, time.time(), None
        self.result = "stopped early"
        while True:
            objs = self.scan()
            if self.check_xy is not None:                # is the last one really gone from its place?
                back = [o for o in objs if same_object(o["xy"], self.check_xy, 0.03)]
                if back and self.cleared:
                    print(f"  still there: {self.cleared.pop()} was not in the jaws, will retry")
                    self.tries[-1]["held"] = False
                    self.missed.append(self.check_xy)
                self.check_xy = None
            if self.a.look_only:
                self.result = f"look only: {len(objs)} object(s) seen"
                return
            if len(self.tries) == 0 and "before" not in self.__dict__:
                self.before = len(objs)
            todo = [o for o in objs if sum(same_object(o["xy"], m) for m in self.no_way) < NO_WAY
                    and not any(same_object(o["xy"], m, 0.05) for m in self.far)]
            if not todo:
                empty_scans += 1
                if empty_scans >= 2:
                    self.result = "table is clear" if not objs else f"{len(objs)} object(s) left that it can't take"
                    self.final_left = [{"name": o["name"], "xy": np.round(o["xy"], 3).tolist(), "why": self.why(o)}
                                       for o in objs]
                    return
                continue
            empty_scans = 0
            # nothing close by first, then the nearest to the middle of the reach
            def ease(o):
                near = min([np.linalg.norm(o["xy"] - k["xy"]) for k in objs if k is not o] or [0.2])
                return -min(near, 0.12) + abs(np.hypot(*o["xy"]) - 0.24) + 0.1 * misses(o)

            def misses(o):
                return int(sum(same_object(o["xy"], m) for m in self.missed))
            progress = False
            for o in sorted(todo, key=ease):
                n = misses(o)
                try:
                    p = self.plan(o, n)
                    self.go(p["q_pre"], "approach", sg.UNFOLD_SPEED * 1.5)
                except SkipObject as e:
                    print(f"  {o['name']}: {e}")
                    (self.far if isinstance(e, OutOfReach) else self.no_way).append(o["xy"])
                    self.left[len(self.left)] = (o["xy"], str(e))
                    continue
                ok, t = self.pick(o, p, n)
                if ok:
                    self.cleared.append(o["name"])
                    if all(k is o or np.linalg.norm(o["xy"] - k["xy"]) > 0.06 for k in objs):
                        self.check_xy = o["xy"]
                    self.no_way.clear()                  # there may be room now for what was blocked
                    self.missed = [m for m in self.missed if not same_object(o["xy"], m)]
                else:
                    self.missed.append(o["xy"])
                    self.left[len(self.left)] = (o["xy"], "slipped out" if t["dropped_on_the_way"] else "missed the grip")
                print(f"  {o['name']}: {'in the box' if ok else 'slipped on the way, will retry' if t['dropped_on_the_way'] else 'missed, will retry another way'}"
                      f" (jaws {t['gap_rad']:.2f} rad open, {self.empty_gap:.2f} when empty)")
                self.live.banner = f"cleared {len(self.cleared)} in {len(self.tries)} tries"
                progress = True
                break                                    # things may have moved: scan again
            if self.a.picks and len(self.tries) >= self.a.picks:
                self.result = f"did the {self.a.picks} pick(s) you asked for"
                return
            if time.time() - t0 > self.a.minutes * 60:
                self.result = f"time limit of {self.a.minutes:.0f} min"
                return
            if not progress:
                continue

    def why(self, o):
        w = [r for xy, r in self.left.values() if same_object(o["xy"], xy)]
        return w[-1] if w else "?"

    def report(self):
        held = sum(t["held"] for t in self.tries)
        rep = {"time": self.stamp, "real": bool(self.a.real), "result": getattr(self, "result", "stopped early"),
               "objects_at_start": getattr(self, "before", None), "cleared": self.cleared, "tries": self.tries,
               "left": getattr(self, "final_left", []),
               "workspace": None if self.poly is None else np.round(self.poly, 3).tolist(),
               "markers": {str(i): {"xy": np.round(m["centre"][:2], 4).tolist(), "side_mm": round(m["side"] * 1000, 1),
                                    "two_views_mm": round(m.get("spread", 0) * 1000, 1)}
                           for i, m in self.markers.items()}}
        (OUT / f"clear_{self.stamp}{'' if self.a.real else '_fake'}.json").write_text(json.dumps(rep, indent=2))
        print(f"\n{rep['result']}. Cleared {len(self.cleared)} with {len(self.tries)} tries ({held} held).")
        for x in rep["left"]:
            print(f"  left: {x['name']} at ({x['xy'][0]*100:.0f}, {x['xy'][1]*100:.0f}) cm: {x['why']}")

    def fold_back(self, reason):
        """Let go, go up to LOOK height where it is, pan to the front, then the usual fold."""
        self.live.dets, self.live.target = [], None
        try:
            q = to_rad(self.read_here(), self.jmap)
            if np.max(np.abs(q[:5] - REAL_LOOK[:5])) > 0.1:
                opened = np.append(q[:5], max(q[5], GRIP_OPEN))
                self.stream(ramp(q, opened, 1.0), "release", check=False)
                up = REAL_LOOK.copy()
                up[0], up[5] = q[0], opened[5]
                self.stream(ramp(opened, up, sg.FOLD_SPEED), "raise", check=False)
                self.stream(ramp(up, REAL_LOOK, sg.UNFOLD_SPEED), "raise", check=False)
        except Exception as e:  # noqa: BLE001
            print("could not raise the arm first:", e)
        super().fold_back(reason)


def jaw_mask():
    m = np.zeros((480, 640), np.uint8)
    for p in JAWS_PX:
        cv2.fillPoly(m, [p.astype(np.int32)], 1)
    return cv2.dilate(m, np.ones((9, 9), np.uint8))


# ----------------------------------------------------------------------------- dry-run table
class SimTable:
    """A simulated table for --fake-arm: clutter, markers and a perfect detector.

    It tests the loop, the geometry and the arm's paths. It is no test of the real detector, and the grip is
    simplified: an object is held when the jaws close around it with both fingers outside.
    """
    THINGS = [("ball", "sph", (0.021,)), ("cube", "box", (0.015, 0.015, 0.015)), ("cube", "box", (0.018, 0.018, 0.018)),
              ("tape roll", "cyl", (0.024, 0.012)), ("battery", "box", (0.012, 0.03, 0.012)),
              ("tool", "box", (0.011, 0.05, 0.010)), ("duck", "ell", (0.028, 0.034, 0.025)),
              ("box", "box", (0.06, 0.065, 0.02))]        # the last one is too wide: must be left

    def __init__(self, seed=0, n=6):
        rng = np.random.default_rng(seed)
        self.poly = [(0.175, -0.13), (0.27, -0.13), (0.27, 0.13), (0.175, 0.13)]
        self.drop = (0.065, -0.242)
        self.objs, tries = [], 0
        order = list(rng.permutation(7)[: n - 1]) + ([7] if seed % 2 else [])
        while order and tries < 5000:
            tries += 1
            if tries % 600 == 0:
                order.pop()                              # no room for this one
                continue
            name, kind, size = self.THINGS[order[-1]]
            xy = np.array([rng.uniform(0.20, 0.265), rng.uniform(-0.12, 0.12)])
            rad = max(size[:2]) if kind != "sph" else size[0]
            if all(np.linalg.norm(xy - np.array(p)) > rad + 0.04 for p in self.poly) and all(np.linalg.norm(xy - o["xy"]) > rad + o["rad"] + 0.006 for o in self.objs):
                self.objs.append({"name": name, "kind": kind, "size": size, "xy": xy, "yaw": rng.uniform(0, math.pi),
                                  "rad": rad, "z": size[-1], "state": "table"})
                order.pop()
        self.rgba = rng.uniform(0.15, 0.9, (len(self.objs), 3))
        self.r, self.req, self.ans, self.held = None, threading.Event(), threading.Event(), None

    def attach(self, rig):
        from so101_sim.grasp_world import GraspWorld
        self.rig, self.gw = rig, GraspWorld(render=False)      # its own model: planning runs in another thread
        arm, inner = rig.arm, rig.arm.goal

        def goal(ticks):
            ticks = np.asarray(ticks).copy()
            q = to_rad(ticks, rig.jmap)
            q[5] = self.grip(q)
            ticks[5] = to_ticks(q, rig.jmap)[5]
            inner(ticks)
        arm.goal = goal

    def grip(self, q):
        """Gripper angle after contact, and which object is held."""
        q = np.array(q, float)
        q[5] += GRIP_OFF
        mid, _ = self.gw._jaw_mid(q[:5], q[5])
        gap = np.interp(q[5], OPENING_RAD, OPENING_MM) / 1000
        if self.held is None and self.rig.phase in ("descend", "close") and mid[2] < 0.045 and gap < getattr(self, "last_gap", 1) - 1e-5:
            d = self.gw.ik.d
            f = np.mean([d.geom(f"fixed_jaw_sph_tip{i}").xpos for i in (1, 2, 3)], 0)
            mv = np.mean([d.geom(f"moving_jaw_sph_tip{i}").xpos for i in (1, 2, 3)], 0)
            u = (mv - f)[:2] / np.linalg.norm((mv - f)[:2])
            for o in self.objs:
                w = self.width(o, u)
                if o["state"] == "table" and 0 < (o["xy"] - f[:2]) @ u < gap + 0.005 and gap <= w + 0.016 \
                        and abs((o["xy"] - mid[:2]) @ np.array([-u[1], u[0]])) < o["rad"] and mid[2] < 2 * o["z"] + 0.004:
                    self.held = dict(o=o, w=w, ang=float(np.interp((w + 0.016) * 1000, OPENING_MM, OPENING_RAD)))
                    o["state"] = "held"
        self.last_gap = gap
        if self.held is not None:
            o = self.held["o"]
            if q[5] > self.held["ang"] + 0.05:
                o["state"], self.held = "table", None
                o["xy"] = mid[:2].copy()
                o["lift"] = 0.0
            else:
                o["xy"], o["lift"] = mid[:2].copy(), max(0.0, mid[2] - 0.025)
                return max(q[5], self.held["ang"]) - GRIP_OFF
        return q[5] - GRIP_OFF

    @staticmethod
    def width(o, u):
        if o["kind"] in ("sph", "cyl"):
            return 2 * o["size"][0]
        a = np.array([math.cos(o["yaw"]) * u[0] + math.sin(o["yaw"]) * u[1],
                      -math.sin(o["yaw"]) * u[0] + math.cos(o["yaw"]) * u[1]])
        s = np.array(o["size"][:2])
        return float(2 * (np.abs(a) @ s if o["kind"] == "box" else np.linalg.norm(a * s)))

    # render thread
    def render(self):
        if self.r is None:
            T = mujoco.mjtGeom
            kinds = {"sph": T.mjGEOM_SPHERE, "box": T.mjGEOM_BOX, "cyl": T.mjGEOM_CYLINDER, "ell": T.mjGEOM_ELLIPSOID}
            self.m = m = mujoco.MjModel.from_xml_path(str(ROOT / "model" / "grasp_scene.xml"))
            m.light_castshadow[:] = 0
            self.d = mujoco.MjData(m)
            self.adr = [m.jnt_qposadr[m.joint(j).id] for j in JOINTS]
            m.geom_rgba[m.geom("mat").id, 3] = 0
            self.gid, self.oadr = [], []
            for i, o in enumerate(self.objs):
                g = m.geom(f"obj{i}_a").id
                m.geom_type[g] = kinds[o["kind"]]
                m.geom_size[g] = np.r_[o["size"], np.zeros(3 - len(o["size"]))]
                m.geom_rgba[g] = (*self.rgba[i], 1)
                m.geom_rbound[g] = 0.1
                self.gid.append(g)
                self.oadr.append(m.jnt_qposadr[m.body(f"obj{i}").jntadr[0]])
            self.robot = [g for g in range(m.ngeom) if m.geom_bodyid[g] and not m.body(m.geom_bodyid[g]).name.startswith("obj")]
            self.r, self.rs = mujoco.Renderer(m, 480, 640), mujoco.Renderer(m, 480, 640)
            self.rs.enable_segmentation_rendering()
            self.geo = CameraGeometry(m)
            dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            self.tags = [(xy, cv2.copyMakeBorder(cv2.aruco.generateImageMarker(dic, i, 240), 48, 48, 48, 48,
                                                 cv2.BORDER_CONSTANT, value=255))
                         for i, xy in list(enumerate(self.poly)) + [(DROP_ID, self.drop)]]
        q = getattr(getattr(self, "rig", None), "q_now", None)
        if q is not None:
            self.d.qpos[self.adr] = q
            self.d.qpos[self.adr[5]] += GRIP_OFF
        for o, a in zip(self.objs, self.oadr):
            self.d.qpos[a:a + 7] = (*o["xy"], o["z"] + o.get("lift", 0), math.cos(o["yaw"] / 2), 0, 0, math.sin(o["yaw"] / 2))
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)
        self.r.update_scene(self.d, camera="wrist_cam")
        img = cv2.cvtColor(self.r.render(), cv2.COLOR_RGB2BGR)
        self.rs.update_scene(self.d, camera="wrist_cam")
        seg = self.rs.render()
        seg = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
        free = ~np.isin(seg, self.robot + self.gid)
        for xy, tag in self.tags:                        # 40 mm squares with a white edge, lying flat
            c = [self.geo.project(self.d, (xy[0] + a, xy[1] + b, 0), 640, 480)
                 for a, b in ((.028, .028), (.028, -.028), (-.028, -.028), (-.028, .028))]
            if any(p is None for p in c) or max(np.abs(np.array(c)).max(), 0) > 3000:
                continue
            H = cv2.getPerspectiveTransform(np.float32([[0, 0], [336, 0], [336, 336], [0, 336]]), np.float32(c))
            w = cv2.warpPerspective(tag, H, (640, 480), flags=cv2.INTER_AREA, borderValue=0)
            on = (cv2.warpPerspective(np.full_like(tag, 255), H, (640, 480)) > 127) & free
            img[on] = w[on][:, None]
        if self.req.is_set():
            self.seg = seg
            self.req.clear()
            self.ans.set()
        return img

    def sim_detect(self):
        self.ans.clear()
        self.req.set()
        if not self.ans.wait(10):
            raise RuntimeError("no simulated picture")
        dets = [{"name": o["name"], "score": 1.0, "mask": (self.seg == g).astype(np.uint8)}
                for o, g in zip(self.objs, self.gid)]
        jaws = np.isin(self.seg, self.robot).astype(np.uint8)
        return dets, jaws


# ----------------------------------------------------------------------------- detector only
def test_camera(a):
    """Detector on the live wrist camera or on picture files. The arm is not touched.

    Click an item and type its name to teach it; right-click a taught item to forget that name.
    """
    det, taught = YoloSeg(a.model, conf=a.conf), Taught(TAUGHT)
    OUT.mkdir(parents=True, exist_ok=True)

    def look(img):
        jaws = arm_mask(img)
        if a.jaws:
            jaws |= jaw_mask()
        return taught.name(img, clean(det(img), jaws))

    def draw(img, ds, note, pick=None):
        img = img.copy()
        for d in ds:
            col = (0, 255, 0) if d.get("taught") else (0, 200, 255)
            cv2.polylines(img, [d["contour"].astype(np.int32)], True, (255, 0, 255) if d is pick else col, 2)
            u, v = d["contour"].min(0)
            cv2.putText(img, f"{d['name']} {d['score']:.2f}", (max(4, u), max(16, v - 6)), 0, 0.55, (0, 255, 0), 2)
        cv2.rectangle(img, (0, 456), (640, 480), (0, 0, 0), -1)
        cv2.putText(img, note, (8, 473), 0, 0.48, (255, 255, 255), 1)
        return img
    if a.images:
        for f in a.images:
            img = cv2.resize(cv2.imread(f)[:, :640], (640, 480))
            ds = look(img)
            p = OUT / f"detect_{Path(f).stem}.jpg"
            cv2.imwrite(str(p), draw(img, ds, f"{len(ds)} objects"))
            print(p, [(d["name"], round(d["score"], 2)) for d in ds])
        return
    win, clicks = "detector test (arm off)", []
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, lambda e, x, y, *_: clicks.append((e, x, y))
                         if e in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN) else None)
    cap = sg.CamReader(a.wrist_cam)
    try:
        while True:
            img = cap.latest().copy()
            t = time.perf_counter()
            ds = look(img)
            ms = (time.perf_counter() - t) * 1000
            shown = draw(img, ds, f"{len(ds)} objects, {ms:.0f} ms   click an item = teach its name   S = save   Q = quit")
            cv2.imshow(win, shown)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k in (ord("s"), 19):                        # S or Ctrl+S
                p = OUT / time.strftime("detect_%H%M%S.jpg")
                cv2.imwrite(str(p), shown)
                cv2.imwrite(str(p.with_name(p.stem + "_raw.png")), img)      # without the drawings, for later training
                print("saved", p)
            if clicks:
                e, x, y = clicks[-1]
                clicks.clear()
                pick = next((d for d in ds if 0 <= y < 480 and 0 <= x < 640 and d["mask"][y, x]), None)
                if pick is None:
                    continue
                if e == cv2.EVENT_RBUTTONDOWN:
                    if pick.get("taught"):
                        taught.forget(pick["name"])
                        print("forgot", pick["name"])
                    continue
                name = ""
                while True:                                # the picture stands still while you type
                    cv2.imshow(win, draw(img, ds, f"name: {name}_   (Enter = remember, Esc = cancel)", pick))
                    k = cv2.waitKey(30) & 0xFF
                    if k in (13, 10, 27):
                        break
                    if k == 8:
                        name = name[:-1]
                    elif 32 <= k < 127:
                        name += chr(k)
                if k != 27 and name.strip():
                    n = taught.teach(det, img, pick, name.strip())
                    print(f"remembered '{name.strip()}' ({n} views)")
                clicks.clear()
    finally:
        cap.close()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", action="store_true", help="move the REAL arm")
    ap.add_argument("--fake-arm", action="store_true", help="dry run in simulation")
    ap.add_argument("--test-camera", action="store_true", help="detector only, the arm is not touched")
    ap.add_argument("--images", nargs="*", help="with --test-camera: picture files instead of the camera")
    ap.add_argument("--jaws", action="store_true", help="with --test-camera: ignore the jaws' place in the picture")
    ap.add_argument("--confirm-clear", action="store_true", help="required with --real: arm folded, area clear")
    ap.add_argument("--look-only", action="store_true", help="scan and map, grip nothing")
    ap.add_argument("--picks", type=int, default=0, help="stop after this many tries (0 = until clear)")
    ap.add_argument("--minutes", type=float, default=20, help="time limit")
    ap.add_argument("--drop", type=float, nargs=2, help="drop point x y in m, instead of marker 10")
    ap.add_argument("--drop-radius", type=float, default=0.09, help="ignore objects this close to the drop point, m")
    ap.add_argument("--conf", type=float, default=0.12, help="detector threshold: higher = fewer false finds")
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--gap-threshold", type=float, default=0.010,
                    help="rad more open than empty = holding it (real run: pen 0.06, hair tie 0.01, empty 0.003 at most)")
    ap.add_argument("--port", default="COM11")
    ap.add_argument("--wrist-cam", type=int, default=0)
    ap.add_argument("--clearance", type=float, default=0.03)
    ap.add_argument("--cam-fovy", type=float, default=None)
    ap.add_argument("--marker-mm", type=float, default=40.0)
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--shot-every", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0, help="dry run: which clutter")
    a = ap.parse_args()
    if a.test_camera:
        return test_camera(a)
    if a.real == a.fake_arm:
        raise SystemExit("choose --test-camera, --fake-arm or --real")
    if a.real and not a.confirm_clear:
        raise SystemExit("--real needs --confirm-clear: arm folded at rest, only the objects near it")
    if a.fake_arm:
        a.wrist_cam = -1
    rig = ClearRig(a)
    reason = "done"
    try:
        rig.unfold()
        rig.clear()
    except KeyboardInterrupt:
        reason = "Ctrl+C"
    except (RuntimeError, IOError, SkipObject) as e:
        reason = f"ABORT: {e}"
    except SystemExit as e:
        reason = f"stopped: {e}"
    finally:
        if rig.unfolded:
            rig.fold_back(reason)
        else:
            print(reason)
            rig.f.close()
        rig.report()
        rig.close_views()
    print("files in", OUT)


if __name__ == "__main__":
    main()
