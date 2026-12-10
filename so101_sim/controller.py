"""Push-reaction (admittance) controller for the SO-101. Same code for the sim and the real arm.

Idea, per joint, every 20 ms:
  1. Read Present_Load (servo duty) and the joint angles.
  2. Work out the load the servo *should* need right now just to hold the arm against gravity,
     from the MuJoCo model at the measured pose.
  3. The difference is the push from the person (in N*m at the joint). Ignore it below a small
     dead zone (friction and sensor noise live there).
  4. Feed that push into a virtual spring-damper-mass attached to the home pose:
         M * a + D * v + K * x = push
     x is how far the goal is moved away from home. A push makes x grow (the arm gives way);
     when the push stops, the spring pulls x back to 0 and the damper makes that slow and smooth.
  5. Send home + x as the new Goal_Position. Clamp it to joint limits, a speed limit and a
     table-clearance check, so a push can never drive the arm into the table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
MODEL = Path(__file__).resolve().parent.parent / "model" / "scene.xml"


def _v(x, n=6):
    return np.broadcast_to(np.asarray(x, float), (n,)).copy()


@dataclass
class AdmittanceConfig:
    active: list = field(default_factory=lambda: [True, True, True, True, True, False])  # gripper stays put
    M: list = field(default_factory=lambda: _v([0.06, 0.08, 0.06, 0.03, 0.02, 1]))   # virtual inertia, kg m^2
    D: list = field(default_factory=lambda: _v([0.8, 1.0, 0.8, 0.4, 0.3, 1]))       # damping, N m s/rad
    K: list = field(default_factory=lambda: _v([1.2, 1.6, 1.2, 0.6, 0.4, 1]))       # spring back to home, N m/rad
    # Must exceed each joint's static friction (fitted: 0.10, 0.26, 0.28, 0.23, 0.13 N m): while friction
    # holds the joint, Present_Load can sit anywhere inside +-friction and would look like a push.
    deadband: list = field(default_factory=lambda: _v([0.16, 0.37, 0.40, 0.33, 0.19, 1]))  # N m
    max_offset: list = field(default_factory=lambda: _v(np.radians([60, 35, 40, 45, 60, 0])))
    # Friction feed-forward while the reference itself moves (dance): expected load gets
    # +-friction in the direction of motion, so moving through friction isn't read as a push.
    friction: list = field(default_factory=lambda: _v([0.10, 0.26, 0.28, 0.23, 0.13, 0]))  # N m (fitted)
    # Back-EMF: to move at speed v the servo needs extra duty k_emf*v/tau_full even with nobody pushing.
    # Without this, the dance's own motion reads as a push (fitted values from my_arm.json).
    k_emf: list = field(default_factory=lambda: _v([1.56, 1.64, 1.33, 1.22, 1.42, 0]))  # N m s/rad
    max_speed: float = np.radians(90)   # rad/s, goal never moves faster
    min_clearance: float = 0.04         # m, lowest checked point above the table
    load_filter_hz: float = 8.0         # low-pass on the load signal
    # Damping on the way back. None = same as D. Set it higher than D for "yield easily, return gently":
    # D applies while someone is pushing, D_return once they let go.
    D_return: list | None = None
    # Soft start above the dead zone: excess e becomes e^2/(e+soft_knee) instead of e, so a push that
    # barely crosses the threshold (or a noise spike) gives a tiny force, not a sudden one. 0 = hard.
    soft_knee: float = 0.0              # N m
    # Critically damped 2nd-order smoothing of the goal sent to the servos (Hz). 0 = off.
    goal_smooth_hz: float = 0.0
    # Optional load-model correction fitted on a real run (real/fit_push_noise.py): per joint, the
    # expected load gets c0 + c1*v + c2*tanh(v/0.05) + c3*a + c4*gravity for reference velocity v and
    # acceleration a. Shape (6, 5). Removes the part of the "push" signal that is really the motion.
    correction: list | None = None
    # Assist (0..1): when the arm is already giving way at speed v, the servo needs extra torque for
    # friction and back-EMF in that direction, which the push signal reads as the person easing off,
    # so a push felt heavy. Add this fraction of it back. Uses the controller's own give-way speed
    # (smooth, commanded), not the measured speed. 1.0 = full = positive feedback (run 1 wobble).
    assist_friction: float = 0.0
    assist_emf: float = 0.0


class GravityModel:
    """Expected holding torque from the MuJoCo model (kinematics + masses only)."""

    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(MODEL))
        self.d = mujoco.MjData(self.m)
        self.qadr = [self.m.jnt_qposadr[self.m.joint(j).id] for j in JOINTS]
        self.dof = [self.m.jnt_dofadr[self.m.joint(j).id] for j in JOINTS]
        self.check_bodies = [self.m.body(b).id for b in ("lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")]
        self.tip = self.m.site("gripperframe").id

    def torque(self, q):
        self.d.qpos[self.qadr] = q
        self.d.qvel[:] = 0
        mujoco.mj_forward(self.m, self.d)
        return self.d.qfrc_bias[self.dof].copy()  # what the servos must supply to hold still

    def clearance(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        zs = [self.d.xpos[b][2] for b in self.check_bodies] + [self.d.site_xpos[self.tip][2]]
        return min(zs)


class PushAdmittance:
    def __init__(self, home, tau_full_duty, load_sign=1.0, cfg: AdmittanceConfig | None = None, dt=0.02):
        """home: rad (6). tau_full_duty: N m at 100 % duty per joint (from the fitted servo model).
        load_sign: multiply Present_Load by this to get duty in the sim's joint direction (your arm: -1)."""
        self.cfg = cfg or AdmittanceConfig()
        c = self.cfg
        self.home = np.asarray(home, float)
        self.tau_full = _v(tau_full_duty)
        self.load_sign = load_sign
        self.dt = dt
        self.active = np.asarray(c.active, bool)
        self.M, self.D, self.K = (np.asarray(x, float) for x in (c.M, c.D, c.K))
        self.db = np.asarray(c.deadband, float)
        self.maxoff = np.asarray(c.max_offset, float)
        self.grav = GravityModel()
        self.x = np.zeros(6)
        self.v = np.zeros(6)
        self.push_f = np.zeros(6)
        self.alpha = 1 - np.exp(-2 * np.pi * c.load_filter_hz * dt)
        self.blocked = False
        self._g = None
        self.mute = np.zeros(6, bool)
        self.bias = np.zeros(6)  # steady leftover with nobody pushing (set by a calibration, if any)
        home_clear = self.grav.clearance(self.home)
        self.min_clear = min(c.min_clearance, home_clear - 0.01)

    def update(self, q, present_load, home=None, home_vel=None, home_acc=None, expected_override=None):
        """q: measured angles (rad). present_load: raw Present_Load registers.
        home / home_vel: optional moving reference (e.g. a dance) and its velocity. Returns the goal (rad)."""
        if home is not None:
            self.home = np.asarray(home, float)
        hv = np.zeros(6) if home_vel is None else np.asarray(home_vel, float)
        duty = self.load_sign * np.asarray(present_load, float) / 1000.0
        servo_tau = duty * self.tau_full                       # torque the servo is producing
        expected = self.grav.torque(q)                         # torque needed for gravity alone
        grav = expected.copy()
        vel = hv  # reference (dance) velocity only: adding the give-way speed here is positive feedback
        expected += np.asarray(self.cfg.friction) * np.tanh(vel / np.radians(3))  # + friction if moving
        expected += np.asarray(self.cfg.k_emf) * vel           # + back-EMF if moving
        if self.cfg.correction is not None:
            ha = np.zeros(6) if home_acc is None else np.asarray(home_acc, float)
            feats = np.stack([np.ones(6), vel, np.tanh(vel / 0.05), ha, grav], axis=1)
            expected -= (np.asarray(self.cfg.correction) * feats).sum(1)  # remove motion-explained "push"
        if expected_override is not None:                      # e.g. the learned noise filter
            expected = np.asarray(expected_override, float)
        if self.cfg.assist_friction or self.cfg.assist_emf:
            gv = np.where(self.active & ~self.mute, self.v, 0.0)
            expected = expected + self.cfg.assist_friction * np.asarray(self.cfg.friction) * np.tanh(gv / np.radians(3))
            expected = expected + self.cfg.assist_emf * np.asarray(self.cfg.k_emf) * gv
        push = -(servo_tau - expected) - self.bias             # the rest is someone pushing
        self.push_f += self.alpha * (push - self.push_f)       # smooth it
        e = np.maximum(np.abs(self.push_f) - self.db, 0.0)
        if self.cfg.soft_knee > 0:
            e = e * e / (e + self.cfg.soft_knee)
        f = np.sign(self.push_f) * e
        f = np.where(self.active & ~self.mute, f, 0.0)  # muted joints (wobble guard) ignore pushes

        D = self.D
        if self.cfg.D_return is not None:  # low damping while pushed, higher on the way back
            w = np.abs(f) / (np.abs(f) + 0.03)
            D = w * self.D + (1 - w) * np.asarray(self.cfg.D_return, float)
        Dr = np.asarray(self.cfg.D_return, float) if self.cfg.D_return is not None else self.D
        D = np.where(self.mute, 3 * Dr, D)                   # ... and settle back, heavily damped
        a = (f - D * self.v - self.K * self.x) / self.M
        v_new = np.clip(self.v + a * self.dt, -self.cfg.max_speed, self.cfg.max_speed)
        x_new = np.clip(self.x + v_new * self.dt, -self.maxoff, self.maxoff)
        v_new = np.where(np.abs(x_new) >= self.maxoff, 0.0, v_new)

        goal = self.home + np.where(self.active, x_new, 0.0)
        lo, hi = self.grav.m.jnt_range[[self.grav.m.joint(j).id for j in JOINTS]].T
        goal = np.clip(goal, lo + 0.05, hi - 0.05)
        # Never let a push take the arm into the table: if the new goal is too low, stay put.
        self.blocked = self.grav.clearance(goal) < self.min_clear
        if self.blocked:
            v_new = np.zeros(6)
            x_new = self.x
            goal = self.home + np.where(self.active, self.x, 0.0)
        self.x, self.v = x_new, v_new
        if self.cfg.goal_smooth_hz > 0:
            w = 2 * np.pi * self.cfg.goal_smooth_hz
            if self._g is None:
                self._g, self._gv = goal.copy(), np.zeros(6)
            self._gv += (w * w * (goal - self._g) - 2 * w * self._gv) * self.dt
            self._g = self._g + self._gv * self.dt
            goal = np.where(self.active, self._g, goal)
        return goal


# ----------------------------------------------------------------------------- hold and yield
@dataclass
class YieldConfig:
    """Hold a pose; a push bends the (softened) servo away from its goal, the goal follows the arm to where
    it is pushed, and after the push it waits a moment and drifts slowly back. The push is read from the
    joint angle (deflection from the goal), not from Present_Load: with the arm still, the angle is clean
    (0.09 deg ticks) while the load reading jitters by 0.2 - 0.4 N m."""
    active: list = field(default_factory=lambda: [True, True, True, True, True, False])
    on_deg: list = field(default_factory=lambda: _v([0.5, 0.5, 0.5, 0.5, 0.5, 99]))  # deflection = a push (deg)
    off_frac: float = 0.5           # push ends when the deflection drops below off_frac x on (hysteresis)
    follow_hz: float = 10.0         # goal chases the pushed arm at this rate (1/s): higher = lighter to push
    max_speed_deg: float = 120.0    # goal speed limit while following
    # While pushed the goal also moves with the arm's own measured speed (x ff_gain), so moving the arm
    # doesn't need a big bend (= servo push-back). < 1 so the arm coasts to a stop after release.
    ff_gain: float = 0.0
    ff_tau: float = 0.06            # smoothing of the measured arm speed (s)
    ff_keep_deg: float = 3.0        # a push lasts while the arm still moves this fast (deg/s) the same way
    hold_s: float = 0.8             # after a push: stay put this long ...
    return_tau: float = 2.0         # ... then drift back with this time constant (s)
    return_speed_deg: float = 15.0  # and never faster than this (deg/s)
    return_acc_deg: float = 30.0    # smooth start/stop of the drift (deg/s^2)
    lag_s: float = 0.12             # the servo trails a moving goal by ~this x its speed: not a push
    # Static friction / servo stiffness (deg): a joint can stop anywhere this far short of its goal. While
    # drifting back, a lag up to this is stiction, not a push away (otherwise: stick, "push", follow, stop).
    band_deg: list = field(default_factory=lambda: _v([0.6, 1.45, 1.9, 1.2, 0.8, 0]))
    debounce_s: float = 0.1         # during the drift back a push must last this long
    blip_s: float = 0.25            # a "push" shorter than this does not restart the pause before drifting back
    settle_s: float = 2.0           # after arriving home: re-measure the resting bend this long
    baseline_tau: float = 3.0       # leftover sag error with nobody pushing, tracked slowly (s)
    # The re-measured resting bend may drift at most this x the push threshold from the hands-off
    # calibration: a wrong baseline bigger than the threshold would make the arm creep away by itself.
    bias_lim_frac: float = 99.0
    # Punching-bag mode: let go and the arm keeps swinging with the speed your hand gave it, slows on a
    # virtual spring, swings back past home a little and settles (no pause, no slow drift).
    bag: bool = False
    bag_hz: float = 0.35            # natural swing frequency (a full swing out and back ~1/bag_hz s)
    bag_zeta: float = 0.35          # damping ratio: lower = more swinging past home
    bag_carry: float = 1.0          # share of the arm's release speed the swing starts with
    bag_max_speed_deg: float = 90.0
    max_offset: list = field(default_factory=lambda: _v(np.radians([60, 35, 40, 45, 60, 0])))
    min_clearance: float = 0.04


class YieldController:
    """Same interface as PushAdmittance where dance_push.py needs it: update() -> goal, and x (offset from
    home), v (goal speed), push_f (deflection, rad), db (threshold, rad), bias, active, mute."""

    def __init__(self, home, cfg: YieldConfig | None = None, dt=0.02):
        self.cfg = c = cfg or YieldConfig()
        self.home = np.asarray(home, float)
        self.dt = dt
        self.active = np.asarray(c.active, bool)
        self.maxoff = np.asarray(c.max_offset, float)
        self.grav = GravityModel()
        self.x = np.zeros(6)
        self.v = np.zeros(6)
        self.push_f = np.zeros(6)
        self.q_prev = None
        self.qv = np.zeros(6)           # measured arm speed (rad/s), smoothed
        self.on = np.radians(np.asarray(c.on_deg, float))
        self.band = np.radians(np.asarray(c.band_deg, float))
        self.db = self.on.copy()
        self.bias0 = np.zeros(6)
        self.bias = np.zeros(6)         # deflection with nobody pushing (sag-compensation error, friction)
        self.mute = np.zeros(6, bool)
        self.pushed = np.zeros(6, bool)
        self.since = np.full(6, 1e9)    # s since the last push ended
        self.settle = np.zeros(6)       # s left of re-measuring the resting bend
        self.away = np.zeros(6, bool)   # off home (pushed or on the way back)
        self.over_t = np.zeros(6)       # s the bend has been over the threshold
        self.push_t = np.zeros(6)       # s the current push has lasted
        self.last_push_t = np.zeros(6)
        self.returning = np.zeros(6, bool)
        self.goal = self.home.copy()
        self.blocked = False
        self.min_clear = min(c.min_clearance, self.grav.clearance(self.home) - 0.01)
        lo, hi = self.grav.m.jnt_range[[self.grav.m.joint(j).id for j in JOINTS]].T
        self.lo, self.hi = lo + 0.05, hi - 0.05

    def calibrate(self, d_samples, factor=3.0, min_deg=0.6):
        """d_samples: deflections (rad) recorded hands-off. Sets the baseline and the push threshold."""
        d = np.asarray(d_samples)
        self.bias = np.median(d, axis=0)
        self.bias0 = self.bias.copy()
        noise = np.percentile(np.abs(d - self.bias), 99, axis=0)
        self.on = np.maximum(self.on, np.maximum(factor * noise, np.radians(min_deg)))
        return self.on

    def update(self, q, present_load=None, home=None, **_):
        c, dt = self.cfg, self.dt
        if home is not None:
            self.home = np.asarray(home, float)
        q = np.asarray(q, float)
        if self.q_prev is not None:
            self.qv += min(dt / c.ff_tau, 1.0) * ((q - self.q_prev) / dt - self.qv)
        self.q_prev = q.copy()
        raw = q - self.goal
        d = raw - self.bias                                  # how far the person bends the arm
        self.push_f = d
        returning = ~self.pushed & (self.since >= c.hold_s) & self.away
        toward_home = np.where(np.abs(self.v) > np.radians(1.0), np.sign(d) == np.sign(self.v),
                               np.sign(d) == -np.sign(self.x))   # arm ahead of its goal: not lag
        # On the way home the arm trails its goal (servo lag ~lag_s x speed, and stick-slip up to ~2x the
        # friction band) and can overshoot a little when it breaks free: neither is a person. A push during
        # the drift must clear that envelope and last debounce_s.
        lag_side = self.on + 2.0 * self.band + c.lag_s * np.abs(self.v)
        home_side = self.on + np.radians(0.5)
        allow = np.where(returning, np.where(toward_home, home_side, lag_side), self.on)
        # just arrived home: friction may leave the joint resting anywhere within its band; not a push
        allow = np.where(self.settle > 0, self.on + self.band, allow)
        # At the give-way limit the goal can't follow the arm any more, so friction leaves a small bend
        # there for good: only a clear shove into the limit counts as a push (else it never drifts back).
        at_lim = (np.abs(self.x) >= self.maxoff - 1e-6) & (np.sign(d) == np.sign(self.x))
        allow = np.where(at_lim, np.maximum(allow, self.on + 2.0 * self.band), allow)
        self.db = allow
        over = np.abs(d) > allow
        self.over_t = np.where(over, self.over_t + dt, 0.0)
        start = over & np.where(returning, self.over_t >= c.debounce_s, True)
        keep = self.pushed & (np.abs(d) > np.where(at_lim, self.on + 2.0 * self.band, c.off_frac * self.on))
        if c.ff_gain > 0:   # still being carried along by the hand
            keep |= self.pushed & ~at_lim & (np.abs(self.qv) > np.radians(c.ff_keep_deg)) & (np.sign(self.qv) == np.sign(self.v))
        pushed = (start | keep) & self.active & ~self.mute
        self.push_t = np.where(pushed, self.push_t + dt, 0.0)
        # the pause before drifting back only after a real push (not a blip of a few steps)
        ended = self.pushed & ~pushed
        self.since = np.where(pushed, self.since, np.where(ended & (self.last_push_t < c.blip_s), c.hold_s, self.since + dt))
        self.since = np.where(pushed, 0.0, self.since)
        self.last_push_t = np.where(pushed, self.push_t, self.last_push_t)
        self.bias = np.where(pushed & ~self.pushed, self.bias0, self.bias)
        self.pushed = pushed
        vmax = np.radians(c.max_speed_deg)
        v_follow = np.clip(c.follow_hz * d + c.ff_gain * self.qv, -vmax, vmax)
        # drift back: speed toward home, smoothed by an acceleration limit (no jolt at the start or end)
        v_ret = np.clip(-self.x / c.return_tau, -np.radians(c.return_speed_deg), np.radians(c.return_speed_deg))
        v_ret = np.where(self.since < c.hold_s, 0.0, v_ret)
        a = np.radians(c.return_acc_deg) * dt
        v_ret = self.v + np.clip(v_ret - self.v, -a, a)
        if c.bag:
            w = 2 * np.pi * c.bag_hz
            vb = np.where(ended & (self.last_push_t >= c.blip_s),
                          np.clip(c.bag_carry * self.qv, -np.radians(c.bag_max_speed_deg), np.radians(c.bag_max_speed_deg)),
                          self.v)
            vb = vb + dt * (-w * w * self.x - 2 * c.bag_zeta * w * vb)
            v_ret = np.clip(vb, -np.radians(c.bag_max_speed_deg), np.radians(c.bag_max_speed_deg))
        v = np.where(pushed, v_follow, v_ret)
        v = np.where(self.active, v, 0.0)
        x = np.clip(self.x + v * dt, -self.maxoff, self.maxoff)
        v = np.where(np.abs(x) >= self.maxoff, 0.0, v)
        # arrived home: snap there and re-measure where friction left the joint resting
        arrived = self.away & ~pushed & (np.abs(x) < np.radians(0.3)) & (np.abs(v) < np.radians(1.0))
        x = np.where(arrived, 0.0, x); v = np.where(arrived, 0.0, v)
        self.settle = np.where(arrived, c.settle_s, np.maximum(self.settle - dt, 0.0))
        self.away = (self.away | pushed) & ~arrived
        goal = np.clip(self.home + x, self.lo, self.hi)
        # friction can leave the joint stuck a little short of home: that bend is the new resting bend
        self.bias = np.where(arrived, np.clip(q - goal, self.bias0 - 3 * self.band, self.bias0 + 3 * self.band), self.bias)
        self.blocked = self.grav.clearance(goal) < self.min_clear
        if self.blocked:   # never follow a push into the table
            x, v = self.x, np.zeros(6)
            goal = np.clip(self.home + x, self.lo, self.hi)
        # baseline: faster while re-measuring after arrival, slow while resting, frozen otherwise; never
        # learn a bend bigger than friction can explain (that would be a push, and it would make the goal run)
        tau = np.where(self.settle > 0, 0.4, c.baseline_tau)
        quiet = ~pushed & ~self.away & (np.abs(v) < np.radians(1.0)) & (np.abs(raw - self.bias) < self.on + self.band)
        quiet &= np.abs(self.qv) < np.radians(0.5)            # a slowly growing push is not a resting bend
        self.bias = np.where(quiet, self.bias + dt / tau * (raw - self.bias), self.bias)
        lim = np.minimum(c.bias_lim_frac * self.on, 3 * self.band)
        self.bias = np.clip(self.bias, self.bias0 - lim, self.bias0 + lim)
        self.x, self.v, self.goal = x, v, goal
        self.returning = self.away & ~pushed & (np.abs(v) > 1e-4)   # drifting home: worth a friction lead
        return goal
