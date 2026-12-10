"""SO-101 MuJoCo sim driven like the real arm: write Goal_Position, read registers."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .params import ServoParams, load_params
from .servo import STS3215

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
TICKS_PER_RAD = 4096 / (2 * np.pi)
CURRENT_UNIT_A = 0.0065  # one Present_Current unit, GUESS (6.5 mA)


@dataclass
class State:
    t: float
    q: np.ndarray        # rad
    qd: np.ndarray       # rad/s
    load: np.ndarray     # Present_Load, 0.1 % of full duty (-1000..1000)
    torque: np.ndarray   # true motor torque at the joint, N*m (not readable on the real arm)
    current: np.ndarray  # A, estimate


class SO101Sim:
    def __init__(self, params: ServoParams | str = "my_arm", timestep: float = 0.002,
                 scene: str | Path | None = None, seed: int = 0):
        self.p = load_params(params) if isinstance(params, str) else params
        self.m = mujoco.MjModel.from_xml_path(str(scene or MODEL_DIR / "scene.xml"))
        self.d = mujoco.MjData(self.m)
        self.m.opt.timestep = timestep
        self.rng = np.random.default_rng(seed)
        self.n = self.m.nu
        self.jids = [self.m.joint(j).id for j in JOINTS]
        self.dofs = np.array([self.m.jnt_dofadr[j] for j in self.jids])
        self.qadr = np.array([self.m.jnt_qposadr[j] for j in self.jids])

        self.native = self.p.native_position_actuator
        if not self.native:
            self._to_torque_motors()
        self.m.dof_armature[self.dofs] = self.p.arr("armature")
        self.m.dof_frictionloss[self.dofs] = self.p.arr("frictionloss")

        self.servo = STS3215(self.p, self.n)
        self._push: list[tuple[int, np.ndarray, np.ndarray]] = []
        self.reset()

    def _to_torque_motors(self) -> None:
        """Turn the stock position actuators into plain torque motors; our servo model does the rest."""
        self.m.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
        self.m.actuator_gainprm[:, :] = 0
        self.m.actuator_gainprm[:, 0] = 1
        self.m.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_NONE
        self.m.actuator_biasprm[:, :] = 0
        self.m.actuator_ctrllimited[:] = 0
        self.m.actuator_forcelimited[:] = 0

    # ------------------------------------------------------------------ setup
    def reset(self, q0=None) -> State:
        mujoco.mj_resetData(self.m, self.d)
        q0 = np.zeros(self.n) if q0 is None else np.asarray(q0, float)
        self.d.qpos[self.qadr] = q0
        mujoco.mj_forward(self.m, self.d)
        self.servo.reset(q0)
        self.goal = q0.copy()
        self._cmd_queue: deque = deque()
        self._history: deque = deque()
        self.set_torque(True)
        self._record()
        return self.read()

    def set_torque(self, on, joints=None) -> None:
        idx = slice(None) if joints is None else [JOINTS.index(j) for j in joints]
        self.servo.enabled[idx] = on
        if on:
            self.servo.setpoint[idx] = self.d.qpos[self.qadr][idx]  # real servos hold where they are
        damp = self.p.arr("passive_damping") + np.where(self.servo.enabled, self.p.arr("k_emf"), 0.0)
        self.m.dof_damping[self.dofs] = damp

    # ------------------------------------------------------------------ I/O like the real bus
    def command(self, goal_rad) -> None:
        """Sync-write Goal_Position. Takes effect after cmd_delay."""
        self._cmd_queue.append((self.d.time + self.p.cmd_delay, np.array(goal_rad, float)))

    def read(self) -> State:
        """Sync-read. Returns what the servos sampled obs_delay ago."""
        target = self.d.time - self.p.obs_delay
        while len(self._history) > 1 and self._history[1].t <= target:
            self._history.popleft()
        s = self._history[0]
        load = s.load
        if self.p.load_noise > 0:
            load = load + self.rng.normal(0, self.p.load_noise, self.n)
        return State(s.t, s.q.copy(), s.qd.copy(), np.round(np.clip(load, -1000, 1000)), s.torque.copy(), s.current.copy())

    def read_registers(self) -> dict[str, np.ndarray]:
        """Same numbers the real servos report (sign already decoded)."""
        s = self.read()
        return {
            "Present_Position": np.round(2048 + s.q * TICKS_PER_RAD).astype(int),
            "Present_Speed": np.round(s.qd * TICKS_PER_RAD).astype(int),
            "Present_Load": (self.p.load_sign * s.load).astype(int),  # same sign as the real servos
            "Present_Current": np.round(s.current / CURRENT_UNIT_A).astype(int),
        }

    # ------------------------------------------------------------------ external forces
    def push(self, body: str, force_world, point_world=None) -> None:
        """Apply a constant force (N, world frame) on a body until clear_push()."""
        bid = self.m.body(body).id
        pt = self.d.xipos[bid].copy() if point_world is None else np.asarray(point_world, float)
        self._push.append((bid, np.asarray(force_world, float), pt))

    def clear_push(self) -> None:
        self._push.clear()

    # ------------------------------------------------------------------ stepping
    def step(self, duration: float) -> None:
        nsteps = max(1, int(round(duration / self.m.opt.timestep)))
        for _ in range(nsteps):
            while self._cmd_queue and self._cmd_queue[0][0] <= self.d.time + 1e-12:
                self.goal = self._cmd_queue.popleft()[1]
            q = self.d.qpos[self.qadr]
            qd = self.d.qvel[self.dofs]
            if self.native:
                self.d.ctrl[:] = self.goal
            else:
                self.d.ctrl[:] = self.servo.step(self.goal, q, qd, self.m.opt.timestep)
            self.d.qfrc_applied[:] = 0
            for bid, f, pt in self._push:
                mujoco.mj_applyFT(self.m, self.d, f, np.zeros(3), pt, bid, self.d.qfrc_applied)
            mujoco.mj_step(self.m, self.d)
            if self.native:  # report the stock actuator's force as if it were the servo
                self.servo.torque = self.d.actuator_force.copy()
                self.servo.duty = np.clip(self.servo.torque / self.p.arr("tau_full_duty"), -1, 1)
            self._record()

    def _record(self) -> None:
        s = self.servo
        self._history.append(State(
            self.d.time, self.d.qpos[self.qadr].copy(), self.d.qvel[self.dofs].copy(),
            s.duty * 1000.0, s.torque.copy(), np.abs(s.torque) / self.p.arr("kt"),
        ))
        horizon = self.p.obs_delay + 0.05
        while len(self._history) > 2 and self._history[1].t < self.d.time - horizon:
            self._history.popleft()

    # ------------------------------------------------------------------ helpers
    def gravity_torque(self) -> np.ndarray:
        """Torque gravity puts on each joint at the current pose (N*m)."""
        return self.d.qfrc_bias[self.dofs].copy()  # at zero velocity this is gravity only

    def site_pos(self, name: str = "gripperframe") -> np.ndarray:
        return self.d.site(name).xpos.copy()
