"""See-through 'ghost' copies of the arm, drawn inside the same MuJoCo view.

Used by scripts/hand_teleop_real.py: the solid arm is what is being SENT (the smooth, delay-
compensated command), the grey ghost is the REAL arm (from its motor readings) and the blue ghost is
the EXACT copy of your hand. All three stand in the same place, so the gap between them is the delay.
"""

from __future__ import annotations

import mujoco
import numpy as np


class Ghost:
    def __init__(self, m: mujoco.MjModel, qadr, rgba):
        self.m = m
        self.d = mujoco.MjData(m)
        self.qadr = np.asarray(qadr)
        self.rgba = np.asarray(rgba, np.float32)
        self.opt = mujoco.MjvOption()
        self.pert = mujoco.MjvPerturb()
        # arm bodies = every body that one of the arm joints moves (and their children)
        jb = {int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_qposadr[j] in set(self.qadr.tolist())}
        arm = set()
        for b in range(m.nbody):
            p = b
            while p > 0:
                if p in jb:
                    arm.add(b)
                    break
                p = int(m.body_parentid[p])
        self.arm_bodies = arm

    def set(self, q):
        n = min(len(q), len(self.qadr))
        self.d.qpos[self.qadr[:n]] = q[:n]
        mujoco.mj_kinematics(self.m, self.d)

    def tip(self, site="gripperframe"):
        return self.d.site(site).xpos.copy()

    def draw(self, scn: mujoco.MjvScene):
        """Append this ghost's arm geoms to scn, recoloured and see-through."""
        start = scn.ngeom
        mujoco.mjv_addGeoms(self.m, self.d, self.opt, self.pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
        keep = start
        for i in range(start, scn.ngeom):
            g = scn.geoms[i]
            if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and int(self.m.geom_bodyid[g.objid]) in self.arm_bodies:
                if keep != i:
                    mujoco.mjv_initGeom(scn.geoms[keep], g.type, g.size, g.pos, g.mat, self.rgba)
                    dst = scn.geoms[keep]
                    dst.dataid, dst.objtype, dst.objid = g.dataid, g.objtype, g.objid
                else:
                    g.rgba[:] = self.rgba
                scn.geoms[keep].rgba[:] = self.rgba
                scn.geoms[keep].segid = -1
                keep += 1
        scn.ngeom = keep
