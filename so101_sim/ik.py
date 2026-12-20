"""Inverse kinematics for the SO-101 gripper tip (site "gripperframe").

The arm has 5 joints before the gripper. We ask for:
  * a tip position (3 numbers, metres, base frame),
  * an approach pitch: the direction the fingers point, in the vertical plane through the
    base (-90 deg = straight down, 0 = horizontal forward),
  * a wrist roll angle, which is copied straight to the wrist_roll joint.

Solved with prioritised damped least squares on the 4 joints pan / lift / elbow / wrist_flex
(position first, finger direction second, a comfortable posture third), warm
started from the last solution so the arm never jumps to a different elbow branch.
Damping grows near singular poses (arm fully stretched), so the arm slows down there
instead of flipping. The pitch is a soft goal: the SO-101 can only point straight down
below ~10 cm, so higher up the wrist tilts and the position still gets tracked.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]


@dataclass
class IKConfig:
    pos_weight: float = 1.0
    pitch_gain: float = 0.5         # how hard the finger direction is pulled each iteration
    damping: float = 0.01           # base DLS damping
    max_damping: float = 0.08       # damping right at a singular pose
    posture_gain: float = 0.02      # null-space pull towards a comfortable elbow-up pose
    iters: int = 12
    margin: float = 0.05            # rad kept away from every joint limit


# comfortable "ready" posture (rad): elbow up, gripper pointing down over the table
READY = np.array([0.0, -0.9, 0.9, 1.25, 0.0, 0.0])


class ArmIK:
    def __init__(self, xml: str | Path | None = None, cfg: IKConfig | None = None):
        self.m = mujoco.MjModel.from_xml_path(str(xml or MODEL_DIR / "so101.xml"))
        self.d = mujoco.MjData(self.m)
        self.cfg = cfg or IKConfig()
        self.jid = [self.m.joint(j).id for j in ARM]
        self.qadr = np.array([self.m.jnt_qposadr[j] for j in self.jid])
        self.dof = np.array([self.m.jnt_dofadr[j] for j in self.jid])
        self.roll_adr = self.m.jnt_qposadr[self.m.joint("wrist_roll").id]
        rng = self.m.jnt_range[self.jid]
        self.lo = rng[:, 0] + self.cfg.margin
        self.hi = rng[:, 1] - self.cfg.margin
        r = self.m.jnt_range[self.m.joint("wrist_roll").id]
        self.roll_lo, self.roll_hi = r[0] + self.cfg.margin, r[1] - self.cfg.margin
        self.site = self.m.site("gripperframe").id
        self.q = READY[:4].copy()

    # ------------------------------------------------------------------ forward
    def fk(self, q4, roll=0.0):
        self.d.qpos[:] = 0
        self.d.qpos[self.qadr] = q4
        self.d.qpos[self.roll_adr] = roll
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    @staticmethod
    def approach_dir(pos, pitch):
        """Unit vector the fingers should point along: in the vertical plane through the base."""
        az = np.arctan2(pos[1], pos[0])
        return np.array([np.cos(pitch) * np.cos(az), np.cos(pitch) * np.sin(az), np.sin(pitch)])

    # ------------------------------------------------------------------ inverse
    def _step(self, Jp, Jr, e_pos, e_rot, q, q_ready):
        c = self.cfg
        # damping grows as the smallest singular value of the position Jacobian shrinks
        smin = np.linalg.svd(Jp, compute_uv=False)[-1]
        lam = c.damping + (c.max_damping - c.damping) * np.clip(1 - smin / 0.05, 0, 1)
        # task 1: position (damped least squares)
        Jp_pinv = Jp.T @ np.linalg.inv(Jp @ Jp.T + lam ** 2 * np.eye(3))
        dq = Jp_pinv @ (c.pos_weight * e_pos)
        n = Jp.shape[1]
        N1 = np.eye(n) - np.linalg.pinv(Jp, rcond=1e-2) @ Jp     # exact null space of task 1
        # task 2: finger direction, only in what position leaves free
        Jr_n = Jr @ N1
        Jr_pinv = np.linalg.pinv(Jr_n, rcond=0.1)
        dq_null = N1 @ Jr_pinv @ (c.pitch_gain * e_rot - Jr @ dq)
        # task 3: posture pull keeps the elbow up and away from the limits
        N2 = N1 @ (np.eye(n) - Jr_pinv @ Jr_n)
        dq_null += N2 @ (c.posture_gain * (q_ready - q))
        return dq, dq_null

    def solve(self, pos, pitch=-np.pi / 2, roll=0.0, q_init=None):
        """Returns (q5, info). q5 = pan, lift, elbow, wrist_flex, wrist_roll (rad)."""
        c = self.cfg
        q = (self.q if q_init is None else np.asarray(q_init, float)[:4]).copy()
        pos = np.asarray(pos, float)
        a_des = self.approach_dir(pos, pitch)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        for _ in range(c.iters):
            p, R = self.fk(q)
            a = R[:, 0]                              # site x axis = finger direction
            e_pos = pos - p
            e_rot = np.cross(a, a_des)
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            free = np.ones(4, bool)
            for _pass in range(3):              # drop joints that sit on a limit and want to go past it
                dq_pos, dq_null = np.zeros(4), np.zeros(4)
                dq_pos[free], dq_null[free] = self._step(jp[:, self.dof][:, free], jr[:, self.dof][:, free],
                                                         e_pos, e_rot, q[free], READY[:4][free])
                # freeze a joint only if reaching the POSITION needs it past its limit
                hit = free & (((q <= self.lo + 1e-4) & (dq_pos < 0)) | ((q >= self.hi - 1e-4) & (dq_pos > 0)))
                if not hit.any():
                    break
                free &= ~hit
            dq_pos = np.clip(dq_pos, -0.3, 0.3)
            # the secondary tasks (pitch, posture) only get as much as the limits leave room for
            room_hi, room_lo = self.hi - (q + dq_pos), (q + dq_pos) - self.lo
            alpha = 1.0
            for k in range(4):
                if dq_null[k] > 1e-9:
                    alpha = min(alpha, max(room_hi[k], 0) / dq_null[k])
                elif dq_null[k] < -1e-9:
                    alpha = min(alpha, max(room_lo[k], 0) / -dq_null[k])
            q = np.clip(q + dq_pos + alpha * np.clip(dq_null, -0.3, 0.3), self.lo, self.hi)
        p, R = self.fk(q)
        self.q = q.copy()
        roll = float(np.clip(roll, self.roll_lo, self.roll_hi))
        err = float(np.linalg.norm(pos - p))
        pitch_err = float(np.degrees(np.arccos(np.clip(R[:, 0] @ a_des, -1, 1))))
        return np.append(q, roll), {"pos_err": err, "pitch_err_deg": pitch_err, "tip": p}
