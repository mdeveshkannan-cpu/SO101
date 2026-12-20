"""Self-taught grasping world: one SO-101, a practice mat, one object at a time.

One practice try (``GraspWorld.attempt``), all driven like the real arm (Goal_Position at 50 Hz
into the STS3215 servo model fitted to your arm):

  1. look   : the arm holds the LOOK pose, the wrist camera looks straight down at the mat
  2. choose : the caller picks a grasp = point on the mat (x, y) + closing angle phi
  3. reach  : joint-space move to 7 cm above the point, gripper open, wrist rolled to phi
  4. descend: straight down until the finger tips are GRASP_Z above the table
  5. close  : gripper to GRIP_CLOSED (just short of the jaws touching each other)
  6. lift   : straight up to 10 cm, wait
  7. judge  : success = gripper servo still pushing (|Present_Load| high) AND the jaws held apart.
              No human, no camera: the label comes from the gripper servo alone.
  8. reset  : on success, carry the object to a random spot on the mat and drop it,
              so the next try sees a new pose (the arm resets its own practice scene).
  9. back to LOOK.

The sim also knows the truth (object height), used only to check how often the servo label is
right. Safety is checked on every try: no arm/finger contact with the table, joints kept inside
their limits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from .ik import ArmIK, IKConfig
from .sim import JOINTS, SO101Sim

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
SCENE = MODEL_DIR / "grasp_scene.xml"
DT = 0.02

# LOOK pose: wrist camera 23 cm above the mat centre, looking straight down (found by
# optimising the camera pose over the 5 arm joints, see scripts/self_grasp.py --find-look).
LOOK_Q = np.array([0.013, -0.928, 0.302, 1.559, -1.533, 0.55])

# The practice mat sits forward of the camera's nadir so that no part of it is hidden behind the
# fixed jaw, which always covers the lower-left corner of the wrist image (found in run 3:
# objects behind the jaw were missed again and again).
MAT_CENTRE = np.array([0.24, -0.01])
MAT_HALF = np.array([0.055, 0.10])         # visual mat, 11 x 20 cm
PLACE_HALF = np.array([0.035, 0.07])       # where the arm drops objects back (inside the mat)

GRIP_OPEN = 0.55          # rad, ~55 mm between the finger tips
GRIP_CLOSED = -0.10       # rad, an empty gripper gets here with almost no load
GRASP_Z = 0.017           # m, finger tips above the table at the bottom of the grasp (lowest jaw part ~9 mm up)
PRE_Z = 0.07              # m, approach height
LIFT_Z = 0.10             # m
TIP_SPEED = 0.10          # m/s, vertical moves
JOINT_SPEED = 1.0         # rad/s, joint-space moves (same cap as the hand teleop)

MAX_REACH = 0.31         # m from the base axis to the grasp point. Beyond this the stretched arm sags
                         # ~9 mm under the servo model and the fingers can touch the table (final run, try 441)
MIN_CLEARANCE = 0.006    # m, planned gap between any arm part and the table at the bottom of a grasp
LOAD_THRESHOLD = 150      # |Present_Load| (0.1 % duty) above this after the lift = something held
GAP_THRESHOLD = 0.06      # rad above GRIP_CLOSED = jaws held apart by something


GEOM_TYPE = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cyl": mujoco.mjtGeom.mjGEOM_CYLINDER,
             "cap": mujoco.mjtGeom.mjGEOM_CAPSULE, "ell": mujoco.mjtGeom.mjGEOM_ELLIPSOID}


@dataclass
class ObjSpec:
    kind: str                     # box, cyl, cap, ell, L, T
    size: np.ndarray              # MuJoCo geom size of the main part
    lying: bool = False           # cylinders: on their side
    rgba: np.ndarray = field(default_factory=lambda: np.array([0.8, 0.2, 0.2, 1.0]))
    mass: float = 0.04
    friction: float = 1.0
    size_b: np.ndarray | None = None   # L / T: the second bar (box)
    pos_a: np.ndarray = field(default_factory=lambda: np.zeros(3))
    pos_b: np.ndarray = field(default_factory=lambda: np.zeros(3))


def _colour(rng):
    hue = rng.random()
    rgb = np.clip(np.abs(((hue * 6 + np.array([0, 4, 2])) % 6) - 3) - 1, 0, 1) * 0.75 + 0.1
    return np.append(rgb, 1.0)


def random_object(rng: np.random.Generator, kind: str | None = None) -> ObjSpec:
    kind = kind or rng.choice(["box", "box", "cyl", "cap", "ell", "L", "T"])
    lying, size_b = False, None
    pos_a, pos_b = np.zeros(3), np.zeros(3)
    if kind == "box":       # widths 24-50 mm, lengths up to 90 mm (too long to grab end-on)
        size = np.array([rng.uniform(0.012, 0.025), rng.uniform(0.012, 0.045), rng.uniform(0.012, 0.024)])
    elif kind == "cyl":
        lying = rng.random() < 0.5
        size = (np.array([rng.uniform(0.012, 0.019), rng.uniform(0.02, 0.045)]) if lying
                else np.array([rng.uniform(0.012, 0.023), rng.uniform(0.012, 0.024)]))
    elif kind == "cap":     # lying sausages
        size = np.array([rng.uniform(0.011, 0.018), rng.uniform(0.015, 0.04)])
    elif kind == "ell":     # flat pebbles: one side narrow enough for the jaws, the other may not be
        size = np.array([rng.uniform(0.013, 0.023), rng.uniform(0.013, 0.04), rng.uniform(0.012, 0.02)])
    else:                   # L and T: two bars; their centre of mass can be in thin air
        w, h = rng.uniform(0.011, 0.016), rng.uniform(0.012, 0.02)
        la, lb = rng.uniform(0.025, 0.04), rng.uniform(0.02, 0.033)
        size, size_b = np.array([la, w, h]), np.array([w, lb, h])
        if kind == "L":
            pos_a, pos_b = np.array([la - w, 0, 0]), np.array([0, lb - w + 0.001, 0])
        else:
            pos_a, pos_b = np.zeros(3), np.array([0, -(w + lb) + 0.001, 0])
    return ObjSpec(str(kind), size, lying, _colour(rng), float(rng.uniform(0.02, 0.08)),
                   float(rng.uniform(0.6, 1.2)), size_b, pos_a, pos_b)


def _quat_z(yaw):
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


@dataclass
class Result:
    success: bool                 # the servo's verdict (what the robot learns from)
    truth: bool                   # object really lifted (sim only, to check the verdict)
    load: float                   # mean |Present_Load| of the gripper after the lift
    gap: float                    # gripper angle above GRIP_CLOSED (rad)
    safe: bool
    reason: str = ""
    reached: bool = True          # IK reached the grasp point (else the try is skipped)
    off_mat: bool = False         # object ended outside the mat: needs a reset


class GraspWorld:
    def __init__(self, seed: int = 0, params: str = "my_arm", render: bool = True,
                 cam_w: int = 320, cam_h: int = 240):
        self.rng = np.random.default_rng(seed)
        self.sim = SO101Sim(params, scene=SCENE, seed=seed)
        self.m, self.d = self.sim.m, self.sim.d
        self.ik = ArmIK(SCENE, IKConfig(iters=20))
        self.obj_names = [f"obj{i}" for i in range(10)]
        self.obj_body = {n: self.m.body(n).id for n in self.obj_names}
        self.obj_geom = {n: self.m.geom(n + "_a").id for n in self.obj_names}
        self.obj_geom_b = {n: self.m.geom(n + "_b").id for n in self.obj_names}
        self.obj_qadr = {n: self.m.jnt_qposadr[self.m.body_jntadr[self.obj_body[n]]] for n in self.obj_names}
        self.obj_dadr = {n: self.m.jnt_dofadr[self.m.body_jntadr[self.obj_body[n]]] for n in self.obj_names}
        for b in self.obj_body.values():         # shapes change at run time: no frame shortcuts
            self.m.body_sameframe[b] = 0
            if hasattr(self.m, "body_simple"):
                self.m.body_simple[b] = 0
        self.actives: list[str] = []
        self.specs: dict[str, ObjSpec] = {}
        floor = self.m.geom("floor").id
        self.floor = floor
        obj_ids = set(self.obj_geom.values()) | set(self.obj_geom_b.values())
        self.arm_geoms = {g for g in range(self.m.ngeom)
                          if self.m.geom_bodyid[g] != 0 and g not in obj_ids}
        self.qlo = self.m.jnt_range[self.sim.jids, 0]
        self.qhi = self.m.jnt_range[self.sim.jids, 1]
        self.renderer = mujoco.Renderer(self.m, cam_h, cam_w) if render else None
        self.cam_w, self.cam_h = cam_w, cam_h
        self.frame_hook = None    # called with the world every tick while moving (for videos)
        self.phase_hook = None    # called with (world, phase name) at each step of a try
        self.sim.reset(LOOK_Q)
        self.ik.q = LOOK_Q[:4].copy()
        self.new_scene(1)

    # ------------------------------------------------------------------ objects
    @property
    def active(self) -> str:           # the first object (single-object scenes, tests)
        return self.actives[0]

    @property
    def spec(self) -> ObjSpec:
        return self.specs[self.actives[0]]

    def _set_shape(self, name: str, s: ObjSpec) -> None:
        m = self.m
        ga, gb, b = self.obj_geom[name], self.obj_geom_b[name], self.obj_body[name]
        parts = [(ga, "box" if s.kind in ("L", "T") else s.kind, s.size, s.pos_a)]
        if s.size_b is not None:
            parts.append((gb, "box", s.size_b, s.pos_b))
        m.geom_contype[gb] = m.geom_conaffinity[gb] = 1 if s.size_b is not None else 0
        m.geom_rgba[gb] = s.rgba if s.size_b is not None else 0
        vols, centres, lo, hi = [], [], [], []
        for g, kind, size, pos in parts:
            sz = np.zeros(3)
            sz[:len(size)] = size
            m.geom_type[g] = GEOM_TYPE[kind]
            m.geom_size[g] = sz
            m.geom_pos[g] = pos
            if kind == "box":
                ext, vol = sz, 8 * np.prod(sz)
            elif kind == "cyl":
                ext, vol = np.array([sz[0], sz[0], sz[1]]), 2 * np.pi * sz[0] ** 2 * sz[1]
            elif kind == "cap":
                ext, vol = np.array([sz[0], sz[0], sz[0] + sz[1]]), np.pi * sz[0] ** 2 * (2 * sz[1] + 4 / 3 * sz[0])
            else:
                ext, vol = sz.copy(), 4 / 3 * np.pi * np.prod(sz)
            m.geom_rbound[g] = np.linalg.norm(ext)
            m.geom_aabb[g] = np.concatenate([np.zeros(3), ext])
            m.geom_rgba[g] = s.rgba
            m.geom_friction[g, 0] = s.friction
            vols.append(vol)
            centres.append(pos)
            lo.append(pos - ext)
            hi.append(pos + ext)
        vols = np.array(vols)
        com = (np.array(centres) * vols[:, None]).sum(0) / vols.sum()
        ext = (np.max(hi, 0) - np.min(lo, 0)) / 2
        if not hasattr(self, "_centre"):
            self._centre = {}
        self._centre[name] = (np.max(hi, 0) + np.min(lo, 0)) / 2     # middle of the footprint, body frame
        I = s.mass / 3 * np.array([ext[1] ** 2 + ext[2] ** 2, ext[0] ** 2 + ext[2] ** 2, ext[0] ** 2 + ext[1] ** 2])
        m.body_mass[b] = s.mass
        m.body_ipos[b] = com
        m.body_iquat[b] = [1, 0, 0, 0]
        m.body_inertia[b] = I * (0.6 if s.kind in ("cyl", "cap", "ell") else 1.0)
        if not hasattr(self, "_const_d"):
            self._const_d = mujoco.MjData(m)
        mujoco.mj_setConst(m, self._const_d)       # scratch data: mj_setConst overwrites qpos

    def _rest_height_quat(self, s: ObjSpec, yaw: float):
        """Height of the body origin and orientation for the object lying still on the table."""
        side = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0])     # z axis -> horizontal
        if s.kind == "cap" or (s.kind == "cyl" and s.lying):
            return s.size[0], _quat_mul(_quat_z(yaw), side)
        if s.kind == "cyl":
            return s.size[1], _quat_z(yaw)
        return s.size[2], _quat_z(yaw)

    def _park(self, name, i):
        a = self.obj_qadr[name]
        self.d.qpos[a:a + 7] = [-3, 0.5 - 0.1 * i, 0.05, 1, 0, 0, 0]
        self.d.qvel[self.obj_dadr[name]:self.obj_dadr[name] + 6] = 0

    def _touching(self, name, others) -> bool:
        """True if `name` overlaps (penetrates) any body in `others` by more than 1 mm."""
        mujoco.mj_forward(self.m, self.d)
        bid = self.obj_body[name]
        ob = {self.obj_body[o] for o in others}
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if ((b1 == bid and b2 in ob) or (b2 == bid and b1 in ob)) and c.dist < -0.001:
                return True
        return False

    def new_scene(self, n: int | None = None, specs: list[ObjSpec] | None = None, clutter_p: float = 0.6):
        """1-4 random objects on the mat. Often placed next to each other (clutter), never overlapping."""
        if specs is None:
            n = n or int(self.rng.choice([1, 2, 3, 4], p=[0.25, 0.3, 0.25, 0.2]))
            specs = [random_object(self.rng) for _ in range(n)]
        for i, name in enumerate(self.obj_names):
            self._park(name, i)
        self.actives, self.specs = [], {}
        for i, s in enumerate(specs):
            name = self.obj_names[i]
            self._set_shape(name, s)
            for _try in range(40):
                if self.actives and self.rng.random() < clutter_p:     # next to an object already there
                    ref = self.obj_pos(self.actives[int(self.rng.integers(len(self.actives)))])[:2]
                    ang = self.rng.uniform(0, 2 * np.pi)
                    xy = ref + self.rng.uniform(0.035, 0.065) * np.array([np.cos(ang), np.sin(ang)])
                    xy = np.clip(xy, MAT_CENTRE - PLACE_HALF, MAT_CENTRE + PLACE_HALF)
                else:
                    xy = MAT_CENTRE + self.rng.uniform(-PLACE_HALF, PLACE_HALF)
                self._put(name, s, xy, self.rng.uniform(0, np.pi))
                if not self._touching(name, self.actives):
                    break
            else:
                self._park(name, i)
                continue
            self.actives.append(name)
            self.specs[name] = s
        mujoco.mj_forward(self.m, self.d)
        self._hold(LOOK_Q, 0.5, record=False)
        return [self.specs[n] for n in self.actives]

    def new_object(self, spec: ObjSpec | None = None) -> ObjSpec:
        """A scene with one object (random unless given)."""
        return self.new_scene(specs=[spec or random_object(self.rng)])[0]

    def _put(self, name, s, xy, yaw):
        """Place the object so the middle of its footprint is at xy."""
        z, q = self._rest_height_quat(s, yaw)
        c = self._centre.get(name, np.zeros(3)) if s.kind in ("L", "T", "box", "ell") else np.zeros(3)
        xy = np.asarray(xy) - np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]) @ c[:2]
        a = self.obj_qadr[name]
        self.d.qpos[a:a + 7] = np.concatenate([[xy[0], xy[1], z + 0.002], q])
        self.d.qvel[self.obj_dadr[name]:self.obj_dadr[name] + 6] = 0

    def obj_pos(self, name: str | None = None) -> np.ndarray:
        return self.d.xpos[self.obj_body[name or self.active]].copy()

    def obj_on_mat(self) -> bool:
        for n in self.actives:
            p = self.obj_pos(n)
            if not (np.all(np.abs(p[:2] - MAT_CENTRE) < MAT_HALF + 0.005) and p[2] < 0.06):
                return False
        return True

    # ------------------------------------------------------------------ domain randomisation
    def randomize_visuals(self, strength: float = 1.0) -> None:
        """New lighting, mat and table colour, camera field of view: the network must not rely on
        one exact look, so it has a chance on the real Pi camera."""
        if not hasattr(self, "_vis0"):
            self._vis0 = (self.m.light_diffuse.copy(), self.m.light_dir.copy(),
                          self.m.mat_rgba.copy(), self.m.cam_fovy.copy(), self.m.vis.headlight.ambient.copy())
        dif, ldir, mat, fovy, amb = self._vis0
        r, k = self.rng, strength
        self.m.light_diffuse[:] = dif * r.uniform(1 - 0.4 * k, 1 + 0.4 * k)
        self.m.light_dir[:] = ldir + r.normal(0, 0.25 * k, ldir.shape)
        self.m.vis.headlight.ambient[:] = amb * r.uniform(1 - 0.4 * k, 1 + 0.4 * k)
        mid = self.m.material("mat").id
        tid = self.m.material("table").id
        self.m.mat_rgba[mid, :3] = np.clip(mat[mid, :3] + r.normal(0, 0.08 * k, 3), 0, 1)
        self.m.mat_rgba[tid, :3] = np.clip(r.uniform(0.6, 1.4, 3) * k + (1 - k), 0.2, 1.6)
        cid = self.m.camera("wrist_cam").id
        self.m.cam_fovy[cid] = fovy[cid] + r.uniform(-2, 2) * k

    # ------------------------------------------------------------------ camera
    def wrist_image(self, full=False, noise=2.0) -> np.ndarray:
        """Wrist camera picture. Default 120 x 160 (the 320 x 240 render, 2x2 averaged) + sensor noise."""
        self.renderer.update_scene(self.d, camera="wrist_cam")
        img = self.renderer.render().copy()
        if full:
            return img
        small = img.reshape(self.cam_h // 2, 2, self.cam_w // 2, 2, 3).mean((1, 3))
        if noise > 0:
            small = small + self.rng.normal(0, noise, small.shape)
        return np.clip(small, 0, 255).astype(np.uint8)

    def reference_image(self) -> np.ndarray:
        """Picture of the empty mat (object hidden): the real robot takes one when it starts."""
        keep = self.d.qpos.copy()
        for i, n in enumerate(self.actives):
            a = self.obj_qadr[n]
            self.d.qpos[a:a + 3] = [-3, -0.6 - 0.1 * i, 0.05]
        mujoco.mj_forward(self.m, self.d)
        img = self.wrist_image(noise=0)
        self.d.qpos[:] = keep
        mujoco.mj_forward(self.m, self.d)
        return img

    def render(self, camera="overview", w=None, h=None) -> np.ndarray:
        r = self.renderer if w is None else mujoco.Renderer(self.m, h, w)
        r.update_scene(self.d, camera=camera)
        return r.render().copy()

    def camera_model(self):
        """Wrist camera pose (world) and focal length in pixels, at the current arm pose."""
        c = self.d.cam("wrist_cam")
        R = c.xmat.reshape(3, 3).copy()
        f = 0.5 * self.cam_h / np.tan(np.radians(self.m.cam_fovy[self.m.camera("wrist_cam").id]) / 2)
        return c.xpos.copy(), R, f

    def pixel_to_table(self, u, v, z_plane=0.02):
        """Ray through pixel (u right, v down) hits the horizontal plane z = z_plane."""
        p, R, f = self.camera_model()
        ray_cam = np.array([(u - self.cam_w / 2) / f, -(v - self.cam_h / 2) / f, -1.0])
        ray = R @ ray_cam
        t = (z_plane - p[2]) / ray[2]
        return p + t * ray

    def table_to_pixel(self, xyz):
        p, R, f = self.camera_model()
        c = R.T @ (np.asarray(xyz) - p)
        return np.array([self.cam_w / 2 + f * c[0] / -c[2], self.cam_h / 2 - f * c[1] / -c[2]])

    def image_angle(self, phi, xy):
        """Angle in the image (rad, u right, v down) of a closing direction phi on the table at xy."""
        p0 = np.array([xy[0], xy[1], 0.02])
        d = np.array([np.cos(phi), np.sin(phi), 0]) * 0.02
        a, b = self.table_to_pixel(p0 - d), self.table_to_pixel(p0 + d)
        return float(np.arctan2(b[1] - a[1], b[0] - a[0]))

    # ------------------------------------------------------------------ motion
    def _tick(self, goal, record=True):
        self.sim.command(goal)
        self.sim.step(DT)
        if record:
            self._check_safety()
            if self.frame_hook is not None:
                self.frame_hook(self)

    def _hold(self, goal, seconds, record=True):
        for _ in range(int(round(seconds / DT))):
            self._tick(goal, record)

    def _check_safety(self):
        d = self.d
        for i in range(d.ncon):
            c = d.contact[i]
            pair = {c.geom1, c.geom2}
            if self.floor in pair and (pair - {self.floor}) & self.arm_geoms:
                self._unsafe = "arm touched the table"
        q = d.qpos[self.sim.qadr]
        if np.any(q[:5] < self.qlo[:5] + 0.02) or np.any(q[:5] > self.qhi[:5] - 0.02):
            self._unsafe = "joint at its limit"

    def _move_joints(self, q_goal, speed=JOINT_SPEED):
        q0 = self.sim.goal.copy()
        q_goal = np.asarray(q_goal, float)
        T = max(np.max(np.abs(q_goal - q0)) / speed * 1.5, 0.2)    # smoothstep peak = 1.5x mean
        n = int(np.ceil(T / DT))
        for k in range(1, n + 1):
            s = k / n
            s = s * s * (3 - 2 * s)
            self._tick(q0 + s * (q_goal - q0))

    def _jaw_mid(self, q5, grip=GRIP_OPEN):
        """Midpoint between the finger tips for joint angles q5 (FK on the IK model)."""
        m, d = self.ik.m, self.ik.d
        d.qpos[:] = 0
        d.qpos[self.ik.qadr] = q5[:4]
        d.qpos[self.ik.roll_adr] = q5[4]
        d.qpos[m.jnt_qposadr[m.joint("gripper").id]] = grip
        mujoco.mj_kinematics(m, d)
        tips = lambda pre: np.mean([d.geom(f"{pre}_jaw_sph_tip{i}").xpos for i in (1, 2, 3)], 0)
        return (tips("fixed") + tips("moving")) / 2, d.site_xpos[self.ik.site].copy()

    def _site_target(self, p_grasp, phi, z_tip):
        """Site position and wrist roll so the open jaws' midpoint lands on (p_grasp, z_tip)
        and the jaws close along world direction phi (mod pi)."""
        want = np.array([p_grasp[0], p_grasp[1], z_tip])
        roll = self.roll_for(phi, p_grasp)
        tgt = want.copy()
        m, d = self.ik.m, self.ik.d
        for _ in range(4):
            q, _ = self.ik.solve(tgt, -np.pi / 2, roll, q_init=LOOK_Q)
            for _ in range(2):
                q, _ = self.ik.solve(tgt, -np.pi / 2, roll)
            mid, _ = self._jaw_mid(q)
            tgt = tgt + (want - mid)
            f = np.mean([d.geom(f"fixed_jaw_sph_tip{i}").xpos for i in (1, 2, 3)], 0)
            mv = np.mean([d.geom(f"moving_jaw_sph_tip{i}").xpos for i in (1, 2, 3)], 0)
            ang = np.arctan2(mv[1] - f[1], mv[0] - f[0])
            err = (phi - ang + np.pi / 2) % np.pi - np.pi / 2
            roll = float(np.clip(roll + err, self.ik.roll_lo, self.ik.roll_hi))
        return tgt, roll

    def roll_for(self, phi, xy):
        """wrist_roll that makes the jaws close along world direction phi (mod pi) at xy."""
        az = np.arctan2(xy[1], xy[0])
        r = (phi - az + np.pi / 2) % np.pi - np.pi / 2       # closing axis is radial at roll 0
        return float(r)

    def closing_dir(self):
        """World direction the moving jaw closes along (unit, horizontal), at the current pose."""
        f = np.mean([self.d.geom(f"fixed_jaw_sph_tip{i}").xpos for i in (1, 2, 3)], 0)
        mv = np.mean([self.d.geom(f"moving_jaw_sph_tip{i}").xpos for i in (1, 2, 3)], 0)
        v = (mv - f)[:2]
        return v / (np.linalg.norm(v) + 1e-9)

    def _ik(self, pos, roll):
        q, info = self.ik.solve(pos, -np.pi / 2, roll)
        for _ in range(3):
            if info["pos_err"] < 1e-3:
                break
            q, info = self.ik.solve(pos, -np.pi / 2, roll)
        return q, info

    def _move_line(self, p0, p1, roll, grip, speed=TIP_SPEED):
        n = max(int(np.ceil(np.linalg.norm(p1 - p0) / speed / DT)), 1)
        ok = True
        for k in range(1, n + 1):
            q, info = self._ik(p0 + (p1 - p0) * k / n, roll)
            ok &= info["pos_err"] < 4e-3
            self._tick(np.append(q, grip))
        return ok

    def clearance(self, q5, grip=GRIP_OPEN) -> float:
        """Lowest gap (m) between any arm/gripper part and the table at joint angles q5 (planning check)."""
        if not hasattr(self, "_chk"):
            self._chk = mujoco.MjData(self.m)
        d = self._chk
        d.qpos[:] = self.d.qpos
        d.qpos[self.sim.qadr] = np.append(q5[:5], grip)
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        best = 1.0
        for g in self.arm_geoms:
            if self.m.geom_contype[g] == 0 and self.m.geom_conaffinity[g] == 0:
                continue
            dist = mujoco.mj_geomDistance(self.m, d, g, self.floor, 0.05, None)
            best = min(best, dist)
        return float(best)

    def _descend(self, p0, p1, roll, speed=TIP_SPEED, stop_mm=8.0):
        """Straight down; stops early when the fingers sit on something (tip lags the goal)."""
        n = max(int(np.ceil(np.linalg.norm(p1 - p0) / speed / DT)), 1)
        for k in range(1, n + 1):
            p = p0 + (p1 - p0) * k / n
            q, _ = self._ik(p, roll)
            self._tick(np.append(q, GRIP_OPEN))
            lag = self.d.site("gripperframe").xpos[2] - p[2]
            if lag > stop_mm / 1000:                  # on the real arm: FK of Present_Position
                q_stop, _ = self._ik(self.d.site("gripperframe").xpos.copy(), roll)
                self._tick(np.append(q_stop, GRIP_OPEN))
                return True
        return False

    def go_look(self):
        self._move_joints(LOOK_Q)
        self.ik.q = LOOK_Q[:4].copy()
        self._hold(LOOK_Q, 0.3)

    # ------------------------------------------------------------------ one try
    def gripper_reading(self, seconds=0.3):
        loads, qs = [], []
        g = self.sim.goal.copy()
        for _ in range(int(round(seconds / DT))):
            self._tick(g)
            r = self.sim.read()
            loads.append(abs(r.load[5]))
            qs.append(r.q[5])
        return float(np.mean(loads)), float(np.mean(qs))

    def _phase(self, name):
        if self.phase_hook is not None:
            self.phase_hook(self, name)

    def attempt(self, xy, phi) -> Result:
        """Try one grasp at table point xy (m) with closing direction phi (rad). Ends at LOOK."""
        self._unsafe = ""
        xy = np.asarray(xy, float)
        site_low, roll = self._site_target(xy, phi, GRASP_Z)
        site_pre = site_low + np.array([0, 0, PRE_Z - GRASP_Z])
        r_xy = np.linalg.norm(site_low[:2])
        if not (0.12 < r_xy < 0.32) or np.linalg.norm(xy) > MAX_REACH:
            return Result(False, False, 0, 0, True, "out of reach", reached=False)
        # IK feasibility before moving anything
        self.ik.q = LOOK_Q[:4].copy()
        q_pre, i1 = self._ik(site_pre, roll)
        q_low, i2 = self._ik(site_low, roll)
        if i1["pos_err"] > 4e-3 or i2["pos_err"] > 4e-3:
            self.ik.q = LOOK_Q[:4].copy()
            return Result(False, False, 0, 0, True, "out of reach", reached=False)
        if self.clearance(q_low) < MIN_CLEARANCE:      # some part would come too close to the table
            self.ik.q = LOOK_Q[:4].copy()
            return Result(False, False, 0, 0, True, "would touch the table", reached=False)
        self.ik.q = q_pre[:4].copy()
        z0 = {n: self.obj_pos(n)[2] for n in self.actives}
        self._move_joints(np.append(q_pre, GRIP_OPEN))
        self._phase("above")
        blocked = self._descend(site_pre, site_low, roll)
        self._hold(np.append(self.sim.goal[:5], GRIP_OPEN), 0.1)
        # close
        q5 = self.sim.goal[:5].copy()
        for k in range(1, 16):
            self._tick(np.append(q5, GRIP_OPEN + (GRIP_CLOSED - GRIP_OPEN) * k / 15))
        self._hold(np.append(q5, GRIP_CLOSED), 0.4)
        self._phase("closed")
        site_lift = self.d.site("gripperframe").xpos.copy() if blocked else site_low.copy()
        site_low = site_lift.copy()
        site_lift[2] = LIFT_Z
        self._move_line(site_low, site_lift, roll, GRIP_CLOSED)
        self._hold(np.append(self.sim.goal[:5], GRIP_CLOSED), 0.3)
        load, qg = self.gripper_reading(0.3)
        self._phase("lifted")
        gap = qg - GRIP_CLOSED
        success = load > LOAD_THRESHOLD and gap > GAP_THRESHOLD
        truth = any(self.obj_pos(n)[2] > z0[n] + 0.04 for n in self.actives)
        # reset the scene: carry what we hold to a random spot and let go
        if success:
            drop = MAT_CENTRE + self.rng.uniform(-PLACE_HALF, PLACE_HALF)
            yaw = self.rng.uniform(-1.2, 1.2)
            q_drop, info = self._ik(np.array([drop[0], drop[1], 0.07]), yaw)
            if info["pos_err"] < 5e-3:
                self._move_joints(np.append(q_drop, GRIP_CLOSED))
            self._move_joints(np.append(self.sim.goal[:5], GRIP_OPEN), speed=2.0)
            self._hold(self.sim.goal, 0.3)
        else:
            self._move_joints(np.append(self.sim.goal[:5], GRIP_OPEN), speed=2.0)
        self.go_look()
        off = not self.obj_on_mat()
        return Result(bool(success), bool(truth), load, gap, not self._unsafe, self._unsafe, True, off)
