"""STS3215 firmware + motor model, vectorised over joints.

Per physics step:
  1. The firmware moves an internal setpoint toward Goal_Position, limited by
     speed (v_max) and acceleration (a_max) when those are set.
  2. Position loop: duty = clip(kp*(setpoint - q) - kd*qd, -1, 1), with a dead zone.
  3. Motor: torque = tau_full_duty*duty - k_emf*qd, clipped by the current limit.
     The -k_emf*qd part is applied by MuJoCo as joint damping (implicit, stable),
     so this function returns only the remainder.
  4. Present_Load is the duty the driver actually applied, in 0.1 % units.
"""

from __future__ import annotations

import numpy as np

from .params import ServoParams


class STS3215:
    def __init__(self, p: ServoParams, n: int = 6):
        self.p = p
        self.n = n
        self.kp = p.arr("kp_duty")
        self.kd = p.arr("kd_duty")
        self.db = p.arr("deadband")
        self.vmax = p.arr("v_max")
        self.amax = p.arr("a_max")
        self.tau_v = p.arr("tau_full_duty")
        self.kemf = p.arr("k_emf")
        self.tlim = p.arr("tau_limit")
        self.enabled = np.ones(n, dtype=bool)
        self.setpoint = np.zeros(n)
        self.setpoint_vel = np.zeros(n)
        self.duty = np.zeros(n)
        self.torque = np.zeros(n)   # net motor torque at the joint (incl. back-EMF)

    def reset(self, q: np.ndarray) -> None:
        self.setpoint = np.array(q, dtype=float)
        self.setpoint_vel[:] = 0.0

    def _profile(self, goal: np.ndarray, dt: float) -> None:
        err = goal - self.setpoint
        no_limit = (self.vmax <= 0) & (self.amax <= 0)
        v_des = err / dt
        if np.any(self.amax > 0):
            # Brake in time: speed that can still stop at the goal.
            v_stop = np.sqrt(2 * np.maximum(self.amax, 1e-9) * np.abs(err)) * np.sign(err)
            v_des = np.where(self.amax > 0, np.sign(v_des) * np.minimum(np.abs(v_des), np.abs(v_stop)), v_des)
        v_des = np.where(self.vmax > 0, np.clip(v_des, -self.vmax, self.vmax), v_des)
        dv = v_des - self.setpoint_vel
        dv = np.where(self.amax > 0, np.clip(dv, -self.amax * dt, self.amax * dt), dv)
        v = self.setpoint_vel + dv
        self.setpoint_vel = np.where(no_limit, 0.0, v)
        self.setpoint = np.where(no_limit, goal, self.setpoint + v * dt)
        # Don't overshoot the goal because of the discrete step.
        overshoot = np.sign(goal - self.setpoint) != np.sign(err)
        self.setpoint = np.where(overshoot & ~no_limit, goal, self.setpoint)
        self.setpoint_vel = np.where(overshoot & ~no_limit, 0.0, self.setpoint_vel)

    def step(self, goal: np.ndarray, q: np.ndarray, qd: np.ndarray, dt: float) -> np.ndarray:
        """Returns the torque to add on top of MuJoCo's joint damping (which holds -k_emf*qd)."""
        self._profile(goal, dt)
        e = self.setpoint - q
        e = np.sign(e) * np.maximum(np.abs(e) - self.db, 0.0)
        duty = np.clip(self.kp * e - self.kd * qd, -1.0, 1.0)
        tau = self.tau_v * duty - self.kemf * qd
        tau = np.clip(tau, -self.tlim, self.tlim)
        tau = np.where(self.enabled, tau, 0.0)
        # Duty the driver really applied after current limiting -> Present_Load.
        applied = np.where(self.tau_v > 0, (tau + self.kemf * qd) / self.tau_v, 0.0)
        self.duty = np.where(self.enabled, np.clip(applied, -1.0, 1.0), 0.0)
        self.torque = tau
        # MuJoCo damping applies -k_emf*qd when enabled, so hand back the rest.
        return tau + np.where(self.enabled, self.kemf * qd, 0.0)
