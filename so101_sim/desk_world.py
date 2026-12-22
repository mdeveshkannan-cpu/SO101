"""One simulated arm and its cluttered desk, for scripts/train_clear.py.

Builds on GraspWorld (same servo model, same servo label). New here:
  - a wide desk: 20-36 cm from the base, 75 degrees to each side
  - the camera looks in three directions, from the pose the real arm uses (17 cm up, tilted outward)
  - every grasp is planned straight ahead and then turned with the base, so all directions work alike
  - the goal is raised by the known sag of the stretched arm
  - what the servo says is held goes into the box; the desk is done when the camera sees nothing
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .grasp_world import (GAP_THRESHOLD, GRASP_Z, GRIP_CLOSED, GRIP_OPEN, LIFT_Z, LOAD_THRESHOLD, LOOK_Q,
                          MIN_CLEARANCE, PRE_Z, TIP_SPEED, DT, GraspWorld, ObjSpec, _colour, random_object)

R_MIN, R_MAX, AZ_MAX = 0.195, 0.36, math.radians(75)
VIEWS = np.radians([-50, 0, 50])
REAL_LOOK = np.array([0.01, -1.11, 0.79, 1.30, -1.523, 0.55])     # as in real/self_grasp_real.py
TILT = 0.20                                                       # rad, camera pointed further out
SAG_R, SAG_Z = (0.20, 0.24, 0.30, 0.34, 0.38), (0.004, 0.0067, 0.011, 0.0137, 0.0179)    # servo model, m


def desk_object(rng) -> ObjSpec:
    """Stationery-like shapes the jaws can take, mixed with the generic ones."""
    k = rng.choice(["generic", "marker", "glue", "tape", "eraser", "stapler", "ball"], p=[.34, .14, .1, .12, .12, .1, .08])
    u = rng.uniform
    if k == "generic":
        return random_object(rng)
    kind, size, lying = {
        "marker": ("cyl", (u(.0095, .013), u(.045, .065)), True), "glue": ("cyl", (u(.012, .016), u(.035, .05)), True),
        "tape": ("cyl", (u(.016, .024), u(.010, .013)), False), "eraser": ("box", (u(.010, .013), u(.02, .03), u(.010, .013)), False),
        "stapler": ("box", (u(.014, .019), u(.045, .065), u(.014, .022)), False),
        "ball": ("ell", (u(.016, .022),) * 3, False)}[k]
    return ObjSpec(kind, np.array(size), lying, _colour(rng), float(u(.015, .08)), float(u(.6, 1.2)))


class DeskWorld(GraspWorld):
    def __init__(self, seed=0):
        super().__init__(seed=seed)
        self.m.geom_rgba[self.m.geom("mat").id, 3] = 0
        for g in [*self.obj_geom.values(), *self.obj_geom_b.values()]:
            self.m.geom_condim[g] = 6                    # with rolling friction: round things stop again
            self.m.geom_friction[g, 2] = 5e-4
        self.look0 = REAL_LOOK.copy()
        self.look0[3] -= TILT
        self.vd = mujoco.MjData(self.m)                  # scratch arm for the pictures
        self.ik.fk(np.zeros(4))
        self.axis = self.ik.d.xanchor[self.ik.jid[0]][:2].copy()
        self.az0, a1 = self._look_az(self.look0), None
        q = self.look0.copy()
        q[0] += 0.1
        a1 = self._look_az(q)
        self.sign = math.copysign(1.0, a1 - self.az0)
        self.picked = 0

    # -- pictures
    def _look_az(self, q):
        self._pose_view(q)
        c = self.pixel_to_table(self.cam_w / 2, self.cam_h / 2)[:2] - self.axis
        return math.atan2(c[1], c[0])

    def _pose_view(self, q):
        self.vd.qpos[:] = self.d.qpos
        self.vd.qpos[self.sim.qadr] = q
        mujoco.mj_kinematics(self.m, self.vd)
        mujoco.mj_camlight(self.m, self.vd)

    def camera_model(self):
        c = self.vd.cam("wrist_cam")
        f = 0.5 * self.cam_h / np.tan(np.radians(self.m.cam_fovy[self.m.camera("wrist_cam").id]) / 2)
        return c.xpos.copy(), c.xmat.reshape(3, 3).copy(), f

    def look_q(self, az):
        q = self.look0.copy()
        q[0] += self.sign * (az - self.az0)
        return q

    def picture(self, az, empty=False):
        """120 x 160 wrist picture towards az. The arm is posed with a little servo error."""
        q = self.look_q(az)
        q[:5] += self.rng.normal(0, 0.006, 5)
        self._pose_view(q)
        if empty:
            for n in self.obj_names:
                self.vd.qpos[self.obj_qadr[n]] = -3
            mujoco.mj_kinematics(self.m, self.vd)
        self.renderer.update_scene(self.vd, camera="wrist_cam")
        s = self.renderer.render().reshape(self.cam_h // 2, 2, self.cam_w // 2, 2, 3).mean((1, 3))
        return np.clip(s + self.rng.normal(0, 2.0, s.shape), 0, 255).astype(np.uint8)

    def valid(self):
        """Pixels of the current view whose table point the arm may grasp at."""
        H, W = self.cam_h // 2, self.cam_w // 2
        vv, uu = np.mgrid[0:H, 0:W]
        p, R, f = self.camera_model()
        ray = np.stack([(2 * uu + .5 - self.cam_w / 2) / f, -(2 * vv + .5 - self.cam_h / 2) / f, -np.ones(uu.shape)], -1) @ R.T
        xy = p[:2] + ((0.02 - p[2]) / ray[..., 2])[..., None] * ray[..., :2]
        r, az = np.hypot(xy[..., 0], xy[..., 1]), np.arctan2(xy[..., 1], xy[..., 0])
        return (r > R_MIN) & (r < R_MAX - 0.005) & (np.abs(az) < AZ_MAX) & (ray[..., 2] < 0)

    # -- scene
    def new_desk(self, n):
        self.randomize_visuals()
        self.sim.reset(self.look0)
        for i, name in enumerate(self.obj_names):
            self._park(name, i)
        self.actives, self.specs, self.picked = [], {}, 0
        for i in range(n):
            name, s = self.obj_names[i], desk_object(self.rng)
            self._set_shape(name, s)
            for _ in range(40):
                if self.actives and self.rng.random() < 0.5:         # next to something: clutter
                    a = self.rng.uniform(0, 2 * np.pi)
                    xy = self.obj_pos(self.rng.choice(self.actives))[:2] + self.rng.uniform(.035, .07) * np.array([np.cos(a), np.sin(a)])
                else:
                    r, a = math.sqrt(self.rng.uniform(.215 ** 2, .345 ** 2)), self.rng.uniform(-1.15, 1.15)
                    xy = np.array([r * math.cos(a), r * math.sin(a)])
                r, a = np.hypot(*xy), math.atan2(xy[1], xy[0])
                if not (0.21 < r < 0.35 and abs(a) < 1.2):
                    continue
                self._put(name, s, xy, self.rng.uniform(0, np.pi))
                if not self._touching(name, self.actives):
                    self.actives.append(name)
                    self.specs[name] = s
                    break
            else:
                self._park(name, i)
        self._hold(self.look0, 0.4, record=False)
        self.start_n = len(self.actives)

    # -- one grasp
    def _solve(self, tgt, roll, seed=None):
        if seed is not None:
            self.ik.q = np.asarray(seed[:4], float).copy()
        q, info = self._ik(tgt, roll)
        return q, info["pos_err"]

    def grasp(self, xy, phi):
        """-> dict(reached, success, truth, safe, reason). Success is the servo's verdict."""
        self._unsafe = ""
        no = dict(reached=False, success=False, truth=False, safe=True)
        xy = np.asarray(xy, float)
        az = math.atan2(xy[1] - self.axis[1], xy[0] - self.axis[0])
        r = float(np.linalg.norm(xy - self.axis))
        ahead = self.axis + (r, 0.0)                     # plan straight ahead, then turn the base
        rad = float(np.hypot(*xy))
        if not R_MIN - .005 < rad < R_MAX:
            return dict(no, reason="out of reach")
        low, roll = self._site_target(ahead, phi - az, GRASP_Z)
        lift = 0.8 * float(np.interp(rad, SAG_R, SAG_Z))
        n = int(np.ceil((PRE_Z - GRASP_Z) / TIP_SPEED / DT))
        zs = np.linspace(0, PRE_Z - GRASP_Z, n + 1)
        for _ in range(5):                               # far out the hand tilts: grip a little higher there
            q_low, e0 = self._solve(low, roll, LOOK_Q)
            if e0 > 4e-3:
                return dict(no, reason="out of reach")
            if self.clearance(q_low) >= MIN_CLEARANCE:
                break
            low = low + (0, 0, 0.003)
        else:
            return dict(no, reason="would touch the table")
        way = []
        for z in zs:                                     # from the table up, so the solver stays on one branch
            q, e = self._solve(low + (0, 0, z + lift), roll)
            if e > 6e-3:
                return dict(no, reason="out of reach")
            way.append(q)
        for z in np.linspace(PRE_Z, LIFT_Z, 10)[1:]:
            q, e = self._solve(low + (0, 0, z - GRASP_Z + lift), roll)
            if e > 6e-3:
                break
            way.append(q)
        turn = self.sign * az
        way = [np.r_[q[0] + turn, q[1:]] for q in way]
        if not all(self.qlo[0] + .05 < q[0] < self.qhi[0] - .05 for q in way):
            return dict(no, reason="out of reach")
        z0 = {k: self.obj_pos(k)[2] for k in self.actives}
        self._move_joints(self.look_q(az))
        self._move_joints(np.append(way[n], GRIP_OPEN))
        k = n
        while k > 0:                                     # down; stop when the jaws sit on something
            self._tick(np.append(way[k - 1], GRIP_OPEN))
            k -= 1
            self.vd.qpos[:] = self.d.qpos
            self.vd.qpos[self.sim.qadr] = np.append(way[k], GRIP_OPEN)
            mujoco.mj_kinematics(self.m, self.vd)
            if self.d.site("gripperframe").xpos[2] - self.vd.site("gripperframe").xpos[2] > 0.010:
                k = min(n, k + 2)
                break
        q5 = way[k]
        self._hold(np.append(q5, GRIP_OPEN), 0.1)
        for j in range(1, 16):
            self._tick(np.append(q5, GRIP_OPEN + (GRIP_CLOSED - GRIP_OPEN) * j / 15))
        self._hold(np.append(q5, GRIP_CLOSED), 0.35)
        for q in way[k:]:
            self._tick(np.append(q, GRIP_CLOSED))
        self._hold(np.append(way[-1], GRIP_CLOSED), 0.25)
        load, qg = self.gripper_reading(0.3)
        ok = load > LOAD_THRESHOLD and qg - GRIP_CLOSED > GAP_THRESHOLD
        up = [m for m in self.actives if self.obj_pos(m)[2] > z0[m] + 0.04]
        safe, why = not self._unsafe, self._unsafe
        if ok:                                           # into the box (the carry itself is not simulated)
            for m in up:
                self._park(m, self.obj_names.index(m))
                self.actives.remove(m)
                self.picked += 1
        self._move_joints(np.append(self.sim.goal[:5], GRIP_OPEN), speed=2.0)
        self._move_joints(self.look_q(az))
        return dict(reached=True, success=bool(ok), truth=bool(up), safe=safe, reason=why)

    def thumb(self, w=192, h=144):
        """Outside view of arm and desk for the 100-arm picture."""
        if not hasattr(self, "_tr"):
            self._tr, self._tc = mujoco.Renderer(self.m, h, w), mujoco.MjvCamera()
            self._tc.type = mujoco.mjtCamera.mjCAMERA_FREE
            self._tc.lookat[:] = (0.17, 0, 0.02)
            self._tc.distance, self._tc.azimuth, self._tc.elevation = 0.78, 180, -52
        self._tr.update_scene(self.d, self._tc)
        return self._tr.render().copy()
