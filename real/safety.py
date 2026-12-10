"""Kinematic safety checks for real-arm motions (no physics).

clearance(q): lowest point of every moving link's mesh above the table (m), and which link.
manipulability(q): smallest singular value of the wrist-centre position Jacobian over
    shoulder_pan, shoulder_lift, elbow_flex (m/rad). Goes to 0 at a singularity
    (elbow straight, or wrist centre on the pan axis).
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FIXED = {"base"}  # links that sit on the table anyway


class Kin:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(ROOT / "model" / "scene.xml"))
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.qadr = [m.jnt_qposadr[m.joint(j).id] for j in JOINTS]
        self.dadr = [m.jnt_dofadr[m.joint(j).id] for j in JOINTS]
        self.lo, self.hi = m.jnt_range[[m.joint(j).id for j in JOINTS]].T
        self.wrist = m.body("wrist").id
        self.meshes = []  # (body id, body name, geom id, vertices in geom frame)
        for g in range(m.ngeom):
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            b = m.geom_bodyid[g]
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
            if name in FIXED:
                continue
            mid = m.geom_dataid[g]
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            self.meshes.append((name, g, m.mesh_vert[a:a + n].copy()))

    def set(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_forward(self.m, self.d)

    def clearance(self, q):
        self.set(q)
        best, who = np.inf, None
        for name, g, v in self.meshes:
            z = (v @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g])[:, 2].min()
            if z < best:
                best, who = z, name
        return float(best), who

    def manipulability(self, q):
        self.set(q)
        jp = np.zeros((3, self.m.nv))
        mujoco.mj_jacBody(self.m, self.d, jp, None, self.wrist)
        return float(np.linalg.svd(jp[:, self.dadr[:3]], compute_uv=False).min())

    def tip(self, q):
        self.set(q)
        return self.d.site("gripperframe").xpos.copy()
