"""Live view for the real-arm grasping runs: wrist camera + ArUco marker | MuJoCo mirror.

Left panel : the real gripper camera, ArUco markers outlined, marker position on the table.
Right panel: MuJoCo, the sim arm copied from the real arm's servo positions, the camera's view
             footprint on the table (yellow), and each detected marker placed on the table where
             the camera sees it (black/white tile with a red edge for its "up" side).

The marker's table position comes from the camera ray through each corner, intersected with the
table plane (z = marker_z). That needs the camera pose (from the arm's joint angles, MuJoCo's
wrist_cam) and the field of view, but not the marker size, so the measured side length is a check
on the field of view: if you know the real side, --marker-mm reports the field of view that fits.

Screenshots: one every `shot_every` s and on every phase change -> results/grasp_real/live_<time>/,
plus an mp4 of the whole window (live_<time>.mp4). Rendering runs in its own thread so the 50 Hz
servo loop never waits for it. Press S in the window for an extra screenshot.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PANEL_W, PANEL_H = 640, 480
ARUCO_DICT = cv2.aruco.DICT_4X4_50


def aruco_detector():
    if not hasattr(cv2, "aruco"):
        print("this OpenCV has no ArUco module: marker detection off")
        return None
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(d, p)


def detect(det, bgr):
    """-> list of (id, corners 4x2 float) in image pixels."""
    if det is None:
        return []
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        # the gripper camera picture is dark: retry on a contrast-stretched copy
        gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
        corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return []
    return [(int(i), c.reshape(4, 2).astype(float)) for i, c in zip(ids.ravel(), corners)]


class CameraGeometry:
    """Pixel <-> table for a MuJoCo camera at the current arm pose."""

    def __init__(self, m, cam="wrist_cam", fovy_deg=None):
        self.m = m
        self.cid = m.camera(cam).id
        self.fovy = float(fovy_deg if fovy_deg else m.cam_fovy[self.cid])

    def pose(self, d):
        return d.cam_xpos[self.cid].copy(), d.cam_xmat[self.cid].reshape(3, 3).copy()

    def ray(self, d, u, v, w, h):
        f = (h / 2) / math.tan(math.radians(self.fovy) / 2)
        pos, R = self.pose(d)
        dc = np.array([(u - w / 2) / f, -(v - h / 2) / f, -1.0])   # MuJoCo camera looks along -z, y up
        dw = R @ dc
        return pos, dw / np.linalg.norm(dw)

    def to_table(self, d, u, v, w, h, z=0.0):
        p, r = self.ray(d, u, v, w, h)
        if r[2] > -1e-6:
            return None
        t = (z - p[2]) / r[2]
        return p + t * r

    def project(self, d, pw, w, h):
        f = (h / 2) / math.tan(math.radians(self.fovy) / 2)
        pos, R = self.pose(d)
        pc = R.T @ (np.asarray(pw) - pos)
        if pc[2] > -1e-6:
            return None
        return np.array([w / 2 + f * pc[0] / -pc[2], h / 2 - f * pc[1] / -pc[2]])


def find_yellow(bgr, min_area=600):
    """Largest yellow blob (the rubber duck). -> dict(contour, centre_px, area) or None."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (14, 80, 140), (26, 255, 255))   # duck H 20-23; the green logo is H 28+
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    a = cv2.contourArea(c)
    if a < min_area:
        return None
    mo = cv2.moments(c)
    return {"contour": c.reshape(-1, 2), "centre_px": np.array([mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]]),
            "area": a}


def blob_on_table(geo, d, blob, w, h, z):
    """Project a blob's outline onto the plane z: centre, long/short widths (m) and the short-axis angle."""
    pts = [geo.to_table(d, u, v, w, h, z) for u, v in blob["contour"]]
    if any(p is None for p in pts):
        return None
    xy = np.array(pts)[:, :2]
    centre = xy.mean(0)
    cov = np.cov((xy - centre).T)
    ev, evec = np.linalg.eigh(cov)                       # ascending: evec[:,0] = short axis
    proj = (xy - centre) @ evec
    widths = proj.max(0) - proj.min(0)
    centre = centre + evec @ ((proj.max(0) + proj.min(0)) / 2)   # bounding-box centre, not the outline mean
    phi = math.atan2(evec[1, 0], evec[0, 0])            # the jaws close along the short axis
    return {"centre": np.array([centre[0], centre[1], z]), "short": float(widths[0]), "long": float(widths[1]),
            "phi": phi, "outline": np.c_[xy, np.full(len(xy), z)]}


def marker_on_table(geo, d, corners, w, h, z):
    pts = [geo.to_table(d, u, v, w, h, z) for u, v in corners]
    if any(p is None for p in pts):
        return None
    pts = np.array(pts)
    centre = pts.mean(0)
    side = float(np.mean([np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]))
    up = pts[0] - pts[3]                                  # ArUco corner 0 = top-left, 3 = bottom-left
    yaw = math.atan2(up[1], up[0])
    return {"centre": centre, "side": side, "yaw": yaw, "corners": pts}


def fovy_for_side(fovy_deg, side_measured, side_true, h_px):
    """Field of view that makes the measured marker side match the true one (pinhole, same pose)."""
    f = (h_px / 2) / math.tan(math.radians(fovy_deg) / 2)
    f_new = f * side_measured / side_true
    return math.degrees(2 * math.atan((h_px / 2) / f_new))


def add_geom(scn, gtype, size, pos, mat, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float),
                        np.asarray(mat, float).ravel(), np.asarray(rgba, np.float32))
    scn.ngeom += 1


def add_line(scn, a, b, rgba, width=0.0015):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                        np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(a, float), np.asarray(b, float))
    scn.ngeom += 1


def text(img, s, org, col, scale):
    """Text on a dark half-transparent box (outlined text spaces differently with thickness)."""
    (tw, th), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = int(org[0]), int(org[1])
    x0, y0, x1, y1 = max(0, x - 4), max(0, y - th - 5), min(img.shape[1], x + tw + 4), min(img.shape[0], y + base + 3)
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(np.uint8)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class LiveView:
    """Feed it with set_arm(q, phase); it grabs camera frames itself from `frame_fn`."""

    def __init__(self, joints, frame_fn, out_dir, stamp, fovy=None, marker_mm=None, marker_z=0.016,
                 shot_every=5.0, fps=10.0, record=True, show=True, overview=None):
        self.joints, self.frame_fn = joints, frame_fn
        self.out = Path(out_dir) / f"live_{stamp}"
        self.out.mkdir(parents=True, exist_ok=True)
        self.video_path = Path(out_dir) / f"live_{stamp}.mp4"
        self.fovy, self.marker_mm, self.marker_z = fovy, marker_mm, marker_z
        self.shot_every, self.fps, self.record, self.show = shot_every, fps, record, show
        self.overview = overview
        self.q, self.phase, self.note = None, "start", ""
        self.lock = threading.Lock()
        self.run_flag = True
        self.shot_req = False
        self.markers = []            # last detections on the table (for the caller / log)
        self.frames_written = 0
        self.shots = []
        self.last_frame = None       # newest raw camera frame (BGR), for the caller
        self.yellow = None           # newest yellow blob in the camera (pixels)
        self.target = None           # planned grasp to draw: dict(centre, phi, opening, label)
        self.yellow_z = 0.02
        self.cam_title = "REAL gripper camera"
        self.frame_no = 0            # counts camera pictures
        self.show_yellow = True      # False: other objects are handled by the caller (clear_table.py)
        self.dets = []               # outlines to draw on the camera: (contour px, text, BGR)
        self.outlines = []           # outlines to draw on the sim table: (Nx2 m, RGBA)
        self.banner = ""
        self.ready = threading.Event()
        self.error = None
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()
        self.ready.wait(20)

    # -- called from the servo loop (cheap)
    def set_arm(self, q, phase=None, note=None):
        with self.lock:
            self.q = np.asarray(q, float).copy()
            if phase is not None and phase != self.phase:
                self.phase = phase
                self.shot_req = True
            if note is not None:
                self.note = note

    def screenshot(self):
        self.shot_req = True

    def close(self):
        self.run_flag = False
        self.th.join(5)

    # -- render thread (owns the GL context and the window)
    def _loop(self):
        try:
            self._setup()
        except Exception as e:  # noqa: BLE001
            self.error = e
            self.ready.set()
            return
        self.ready.set()
        period = 1.0 / self.fps
        nxt = time.perf_counter()
        last_shot = time.perf_counter()
        try:
            while self.run_flag:
                img = self._compose()
                if self.writer is not None:
                    self.writer.write(img)
                    self.frames_written += 1
                now = time.perf_counter()
                if self.shot_req or now - last_shot >= self.shot_every:
                    with self.lock:
                        tag = self.phase
                        self.shot_req = False
                    p = self.out / f"{len(self.shots):03d}_{tag}.png"
                    cv2.imwrite(str(p), img)
                    self.shots.append(p)
                    last_shot = now
                if self.show:
                    cv2.imshow("SO-101 live: wrist camera + ArUco | MuJoCo mirror", img)
                    k = cv2.waitKey(1) & 0xFF
                    if k in (ord("s"), ord("S")):
                        self.shot_req = True
                nxt += period
                time.sleep(max(0.0, nxt - time.perf_counter()))
        finally:
            if self.writer is not None:
                self.writer.release()
            if self.show:
                cv2.destroyAllWindows()
            self.r.close()

    def _setup(self):
        self.m = mujoco.MjModel.from_xml_path(str(ROOT / "model" / "grasp_scene.xml"))
        for i in range(self.m.ngeom):                    # hide the sim objects: the real ones are unknown
            if self.m.geom_bodyid[i] and self.m.body(self.m.geom_bodyid[i]).name.startswith("obj"):
                self.m.geom_rgba[i, 3] = 0
        self.m.vis.global_.offwidth = max(self.m.vis.global_.offwidth, PANEL_W)
        self.m.vis.global_.offheight = max(self.m.vis.global_.offheight, PANEL_H)
        self.d = mujoco.MjData(self.m)
        self.qadr = [self.m.jnt_qposadr[self.m.joint(j).id] for j in self.joints]
        self.geo = CameraGeometry(self.m, fovy_deg=self.fovy)
        self.r = mujoco.Renderer(self.m, PANEL_H, PANEL_W, max_geom=3000)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = (0.15, -0.02, 0.08) if self.overview is None else self.overview[:3]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = (0.75, 145, -32) if self.overview is None \
            else self.overview[3:]
        self.det = aruco_detector()
        self.writer = None
        if self.record:
            self.writer = cv2.VideoWriter(str(self.video_path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps,
                                          (2 * PANEL_W, PANEL_H))

    def _compose(self):
        with self.lock:
            q = None if self.q is None else self.q.copy()
            phase, note = self.phase, self.note
        if q is not None:
            self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)

        frame = self.frame_fn()
        if frame is None:
            frame = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
        frame = cv2.resize(frame, (PANEL_W, PANEL_H)) if frame.shape[:2] != (PANEL_H, PANEL_W) else frame.copy()
        self.last_frame = frame.copy()
        self.frame_no += 1
        h, w = frame.shape[:2]
        blob = find_yellow(frame) if self.show_yellow else None
        self.yellow = blob
        yb = blob_on_table(self.geo, self.d, blob, w, h, self.yellow_z) if blob is not None else None
        if blob is not None:
            cv2.polylines(frame, [blob["contour"].astype(np.int32)], True, (0, 220, 255), 2)
            cv2.drawMarker(frame, tuple(blob["centre_px"].astype(int)), (0, 220, 255), cv2.MARKER_CROSS, 18, 2)

        found = []
        for mid, c in detect(self.det, frame):
            mk = marker_on_table(self.geo, self.d, c, w, h, self.marker_z)
            cv2.polylines(frame, [c.astype(np.int32)], True, (0, 255, 0), 2)
            cv2.circle(frame, tuple(c[0].astype(int)), 5, (0, 0, 255), -1)
            if mk is None:
                continue
            mk["id"] = mid
            mk["px"] = float(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]))
            found.append(mk)
            x, y, _ = mk["centre"]
            org = tuple((c.mean(0) + (-60, -70)).astype(int))
            txt = f"id {mid}: x {x * 100:.1f} y {y * 100:.1f} cm"
            text(frame, txt, org, (0, 255, 0), 0.55)
        self.markers = found

        for c, s, col in list(self.dets):
            c = np.asarray(c, np.int32)
            cv2.polylines(frame, [c], True, col, 2)
            text(frame, s, (max(4, int(c[:, 0].min())), max(116, int(c[:, 1].min()) - 6)), col, 0.5)

        # --- sim panel
        self.r.update_scene(self.d, self.cam)
        scn = self.r.scene
        cam_pos, _ = self.geo.pose(self.d)
        foot = [self.geo.to_table(self.d, u, v, w, h, 0.001) for u, v in ((0, 0), (w, 0), (w, h), (0, h))]
        if all(f is not None for f in foot):
            for i in range(4):
                add_line(scn, foot[i], foot[(i + 1) % 4], (1, 0.85, 0.1, 1))
                add_line(scn, cam_pos, foot[i], (1, 0.85, 0.1, 0.35), 0.0008)
        for mk in found:
            s = mk["side"] / 2
            R = rotz(mk["yaw"])
            c = mk["centre"].copy()
            add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, (s * 1.25, s * 1.25, 0.0015), c - (0, 0, 0.002), R,
                     (1, 1, 1, 1))
            add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, (s, s, 0.0018), c, R, (0.05, 0.05, 0.05, 1))
            top = mk["corners"][0], mk["corners"][1]
            add_line(scn, top[0] + (0, 0, 0.003), top[1] + (0, 0, 0.003), (0.9, 0.1, 0.1, 1), 0.002)
            add_line(scn, cam_pos, c, (0.1, 0.9, 0.2, 0.9), 0.001)
        if yb is not None and yb["short"] < 0.2:
            ol = yb["outline"]
            step = max(1, len(ol) // 40)
            for i in range(0, len(ol), step):
                add_line(scn, ol[i], ol[(i + step) % len(ol)], (1, 0.8, 0, 1), 0.002)
            add_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, (min(yb["short"], yb["long"]) / 2, yb["centre"][2] / 2, 0),
                     yb["centre"] - (0, 0, yb["centre"][2] / 2), np.eye(3), (1, 0.85, 0.1, 0.55))
        for ol, col in list(self.outlines):
            step = max(1, len(ol) // 40)
            for i in range(0, len(ol), step):
                a, b = ol[i], ol[(i + step) % len(ol)] if i + step < len(ol) else ol[0]
                add_line(scn, (a[0], a[1], 0.003), (b[0], b[1], 0.003), col, 0.0018)
        t = self.target
        if t is not None:
            c = np.asarray(t["centre"], float)
            dvec = np.array([math.cos(t["phi"]), math.sin(t["phi"]), 0]) * t.get("opening", 0.05) / 2
            add_line(scn, c - dvec + (0, 0, 0.004), c + dvec + (0, 0, 0.004), (0.95, 0.1, 0.1, 1), 0.003)
        sim = cv2.cvtColor(self.r.render(), cv2.COLOR_RGB2BGR)

        # --- text
        def label(img, s, y, col=(255, 255, 255), scale=0.6):
            text(img, s, (12, y), col, scale)

        label(frame, self.cam_title, 26)
        label(frame, f"ArUco 4x4_50: {len(found)} found", 50, (0, 255, 0) if found else (0, 160, 255))
        label(sim, "MuJoCo mirror (servo positions)", 26)
        label(sim, f"phase: {phase}", 50, (255, 220, 120))
        cz = cam_pos[2]
        label(sim, f"camera {cz * 100:.1f} cm above table, fov {self.geo.fovy:.0f} deg", 74, scale=0.5)
        if found:
            mk = found[0]
            s = f"marker side {mk['side'] * 1000:.0f} mm ({mk['px']:.0f} px)"
            if self.marker_mm:
                s += f", true {self.marker_mm:.0f} mm -> fov {fovy_for_side(self.geo.fovy, mk['side'], self.marker_mm / 1000, h):.1f}"
            label(sim, s, 98, scale=0.5)
        if yb is not None:
            label(frame, f"yellow object: x {yb['centre'][0] * 100:.1f} y {yb['centre'][1] * 100:.1f} cm, "
                         f"{yb['short'] * 1000:.0f} x {yb['long'] * 1000:.0f} mm", 74, (0, 220, 255), 0.5)
        if t is not None and t.get("label"):
            label(sim, t["label"], PANEL_H - 40, (120, 255, 120) if t.get("ok") else (255, 255, 255), 0.55)
        if self.banner:
            label(sim, self.banner, 122, (120, 255, 120), 0.6)
        if note:
            label(sim, note, PANEL_H - 16, (120, 220, 255))
        label(frame, time.strftime("%H:%M:%S"), PANEL_H - 16, scale=0.5)
        return np.hstack([frame, sim])
