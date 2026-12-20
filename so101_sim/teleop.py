"""Hand -> arm retargeting. No camera code here, so it runs in tests and in the trainer.

Pipeline, once per camera frame:
    HandObs (from hand.py)  ->  relative mapping  ->  OneEuro filter  ->  workspace clamp
    ->  MotionShaper (speed + acceleration caps)  ->  ArmIK  ->  joint speed cap
    ->  tip speed guard (the joints may never make the tip faster than max_speed)
    ->  goal positions for the 6 servos

Mapping (relative, like a mouse): when the hand is first seen, or reappears, or you
release the clutch, the current hand pose is tied to the current gripper target. After
that, moving the hand moves the target by the same amount times a gain. So the arm
never jumps when tracking starts or the hand comes back into view.

Default camera layout: a laptop/desk webcam facing you, image mirrored like a selfie.
    hand right / left        -> gripper right / left   (robot -y / +y)
    hand up / down           -> gripper up / down      (robot +z / -z)
    hand towards the camera  -> gripper forward        (robot +x), from apparent hand size
    turn the hand (roll)     -> wrist_roll
    open hand / fist         -> gripper open / closed
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .ik import READY, ArmIK


# ----------------------------------------------------------------------------- data
@dataclass
class HandObs:
    t: float                 # seconds
    u: float                 # palm centre, 0..1 left->right in the MIRRORED image
    v: float                 # palm centre, 0..1 top->bottom
    size: float              # palm size, fraction of the image width (bigger = closer)
    roll: float              # rad, angle of the knuckle line in the image
    openness: float          # ~0.9 fist ... ~2.0 flat open hand (fingertip reach / palm size)
    score: float = 1.0
    n_hands: int = 1
    both_up: bool = False    # both hands raised = go home


# ----------------------------------------------------------------------------- filters
class OneEuro:
    """One Euro filter (Casiez 2012): heavy smoothing when still, little lag when moving fast."""

    def __init__(self, min_cutoff=1.0, beta=0.5, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = None
        self.dx = None
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self, x=None, t=None):
        self.x = None if x is None else np.array(x, float)
        self.dx = None if x is None else np.zeros_like(self.x)
        self.t = t

    def __call__(self, x, t):
        x = np.asarray(x, float)
        if self.x is None or self.t is None or t <= self.t:
            self.reset(x, t)
            return x.copy()
        dt = t - self.t
        self.t = t
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        return self.x.copy()


class GripperSwitch:
    """Open hand -> open, fist -> closed. Two thresholds plus a short hold stop flicker."""

    def __init__(self, close_below=1.25, open_above=1.55, hold_frames=3):
        self.close_below, self.open_above, self.hold = close_below, open_above, hold_frames
        self.closed = False
        self._count = 0

    def __call__(self, openness):
        want_closed = (openness < self.close_below) if not self.closed else not (openness > self.open_above)
        if want_closed != self.closed:
            self._count += 1
            if self._count >= self.hold:
                self.closed, self._count = want_closed, 0
        else:
            self._count = 0
        return self.closed


# ----------------------------------------------------------------------------- config
@dataclass
class TeleopConfig:
    # hand -> robot gains
    gain_lateral: float = 0.45       # metres of gripper motion per full image width
    gain_vertical: float = 0.35      # metres per full image height
    gain_depth: float = 0.25         # metres per doubling of hand size (log2)
    gain_roll: float = 1.0           # wrist_roll rad per rad of hand roll
    signs: tuple = (1.0, 1.0, 1.0)   # flip x (depth), y (lateral), z (vertical) if your camera sits elsewhere
    use_roll: bool = True
    # workspace (base frame, metres). z_min keeps the fingertips off the table.
    x_range: tuple = (0.14, 0.32)
    y_range: tuple = (-0.22, 0.22)
    z_range: tuple = (0.018, 0.22)    # 18 mm: with sag, a weak servo and a block the jaws still clear the table
    r_min: float = 0.14              # keep this far from the base column
    r_max: float = 0.34              # stay short of full stretch (singular)
    pitch_low: float = -math.pi / 2  # fingers straight down near the table ...
    pitch_high: float = -0.6         # ... tilting forward higher up, where straight down is out of reach
    pitch_blend_z: tuple = (0.06, 0.18)
    # smoothing
    # One Euro per axis: x (depth, from hand size, the noisiest), y, z, roll
    min_cutoff: tuple = (0.4, 1.2, 1.2, 1.0)   # Hz when the hand is still
    beta: tuple = (2.0, 4.0, 4.0, 3.0)         # how fast the cutoff opens up when the hand moves
    # motion shaper: the gripper chases your hand target, but never faster than these.
    # These are SAFETY CAPS: training (stage 2) may only pick values at or below them.
    max_speed: float = 0.20          # m/s, gripper tip (raised from 0.12 on 2026-12-20, sim; the real-arm script still caps at 0.12)
    max_accel: float = 0.5           # m/s^2
    follow_gain: float = 4.0         # 1/s, how hard it chases the target (time constant 0.25 s)
    max_roll_speed: float = 1.5      # rad/s
    max_roll_accel: float = 6.0      # rad/s^2
    max_joint_speed: float = 1.0     # rad/s, per joint, last line of defence after IK
    max_gripper_speed: float = 0.6     # rad/s: open->closed (1 rad) takes ~1.7 s, a gentle squeeze
    grip_close_below: float = 1.25   # openness below this closes the gripper
    grip_open_above: float = 1.55    # ... above this opens it again
    grip_hold_frames: int = 3        # frames the new state must last before the gripper switches
    gripper_open: float = 0.9        # rad (about 65 mm between the jaws)
    gripper_closed: float = -0.1     # rad: squeezes; the servo current limit sets the grip force
    # stillness: small hand wobble does not move the arm at all
    still_radius: float = 0.015      # m: the hand target must leave this ball before the arm follows
    still_roll: float = 0.10         # rad, same for the wrist roll
    still_speed: float = 0.02        # m/s: hand target slower than this counts as "still" ...
    still_settle_s: float = 0.3      # ... for this long -> the arm locks where it is
    grasp_freeze_s: float = 0.7      # s: arm holds still after the gripper switches ...
    grasp_rate: float = 2.0          # ... and while the hand is opening/closing faster than this (openness/s)
    home_hold_s: float = 0.5         # both hands up this long -> arm goes home
    lost_hold_s: float = 0.4         # hand lost for longer than this -> re-anchor when it comes back
    lost_home_s: float = 3.0         # hand out of view this long -> arm drives slowly to the safe home pose (0 = off)
    # delay compensation: chase where the hand WILL be in lead_s seconds (velocity extrapolation),
    # so the slow, capped arm lags less. The speed/accel caps still apply to what the arm does.
    lead_s: float = 0.0
    lead_cutoff: float = 2.0         # Hz, low-pass on the hand velocity used for the prediction
    lead_max: float = 0.03           # m: the look-ahead is never longer than this
    start_target: tuple = (0.20, 0.0, 0.10)


class MotionShaper:
    """Smooth chase of a moving target with speed and acceleration caps (per vector norm).

    Fast or jerky hand -> the arm still moves smoothly: speed ramps up and down at most
    max_accel, and never exceeds max_speed. It slows down before it arrives, so it does
    not overshoot.
    """

    def __init__(self, x0, max_speed, max_accel, gain):
        self.x = np.array(x0, float)
        self.v = np.zeros_like(self.x)
        self.vmax, self.amax, self.k = max_speed, max_accel, gain

    def reset(self, x0):
        self.x = np.array(x0, float)
        self.v[:] = 0

    def __call__(self, target, dt):
        e = np.asarray(target, float) - self.x
        dist = np.linalg.norm(e)
        # speed we may have and still stop in time: v^2 = 2*a*d
        v_stop = math.sqrt(2 * self.amax * dist)
        v_des_mag = min(self.vmax, self.k * dist, v_stop)
        v_des = e / dist * v_des_mag if dist > 1e-9 else np.zeros_like(e)
        dv = v_des - self.v
        n = np.linalg.norm(dv)
        if n > self.amax * dt:
            dv *= self.amax * dt / n
        self.v = self.v + dv
        self.x = self.x + self.v * dt
        return self.x.copy()


@dataclass
class TeleopState:
    target: np.ndarray = field(default_factory=lambda: np.zeros(3))   # where your hand points
    cmd: np.ndarray = field(default_factory=lambda: np.zeros(3))      # where the gripper is sent (smoothed)
    cmd_roll: float = 0.0
    roll: float = 0.0
    q_goal: np.ndarray = field(default_factory=lambda: READY.copy())
    gripper_closed: bool = False
    tracking: bool = False
    clutch: bool = False
    homing: bool = False
    frozen: bool = False             # holding still for a grasp
    ik_err: float = 0.0
    aim: np.ndarray = field(default_factory=lambda: np.zeros(3))      # target + delay-compensation lead


class HandTeleop:
    """Turn a stream of HandObs into servo goal positions (rad, 6 joints)."""

    def __init__(self, cfg: TeleopConfig | None = None, ik: ArmIK | None = None):
        self.cfg = cfg or TeleopConfig()
        self.ik = ik or ArmIK()
        self.grip = GripperSwitch(self.cfg.grip_close_below, self.cfg.grip_open_above,
                                  int(round(self.cfg.grip_hold_frames)))
        self.filt = OneEuro(np.array(self.cfg.min_cutoff), np.array(self.cfg.beta))
        c = self.cfg
        self.s = TeleopState(target=np.array(c.start_target, float), cmd=np.array(c.start_target, float))
        self.shape_pos = MotionShaper(c.start_target, c.max_speed, c.max_accel, c.follow_gain)
        self.shape_roll = MotionShaper([0.0], c.max_roll_speed, c.max_roll_accel, c.follow_gain)
        self._anchor = None          # (hand_vec, target_at_anchor, roll_at_anchor)
        self._last_seen = -1e9
        self._both_up_since = None
        self._held = None                # held target (position, roll) for the stillness dead zone
        self._open_prev = None
        self._open_rate = 0.0
        self._toggle_t = -1e9
        self._t_last = None
        self._lead_prev = None
        self._lead_v = np.zeros(3)
        q, _ = self.ik.solve(self.s.target, self.pitch_for(self.s.target[2]), 0.0)
        for _ in range(5):
            q, _ = self.ik.solve(self.s.target, self.pitch_for(self.s.target[2]), 0.0)
        self.s.q_goal = np.append(q, self.cfg.gripper_open)

    # ------------------------------------------------------------------ helpers
    def pitch_for(self, z):
        c = self.cfg
        k = np.clip((z - c.pitch_blend_z[0]) / (c.pitch_blend_z[1] - c.pitch_blend_z[0]), 0, 1)
        k = k * k * (3 - 2 * k)  # smoothstep
        return (1 - k) * c.pitch_low + k * c.pitch_high

    def clamp(self, p):
        c = self.cfg
        p = np.array([np.clip(p[0], *c.x_range), np.clip(p[1], *c.y_range), np.clip(p[2], *c.z_range)])
        r = math.hypot(p[0], p[1])
        if r < c.r_min or r > c.r_max:
            k = np.clip(r, c.r_min, c.r_max) / max(r, 1e-6)
            p[:2] *= k
        return p

    def hand_vec(self, h: HandObs):
        """Hand pose in robot-aligned metres (before the anchor offset)."""
        c = self.cfg
        sx, sy, sz = c.signs
        return np.array([
            sx * c.gain_depth * math.log2(max(h.size, 1e-4)),
            sy * -c.gain_lateral * h.u,
            sz * -c.gain_vertical * h.v,
        ])

    def go_home(self):
        """Send the gripper back to the start pose, open, wrist straight. Smooth: same speed caps."""
        self.s.homing = True
        self.s.target = np.array(self.cfg.start_target, float)
        self.s.roll = 0.0
        self.s.gripper_closed = False
        self._held = None
        self._anchor = None              # when the hand takes over again it is re-anchored: no jump

    def set_clutch(self, on: bool):
        """While the clutch is held the arm freezes; on release the hand is re-anchored."""
        self.s.clutch = on
        if on:
            self._anchor = None

    # ------------------------------------------------------------------ main step
    def update(self, h: HandObs | None, t: float) -> np.ndarray:
        c = self.cfg
        dt = 0.033 if self._t_last is None else min(0.1, max(1e-3, t - self._t_last))  # a stall is not one big step
        self._t_last = t
        if h is not None and h.both_up:
            self._both_up_since = t if self._both_up_since is None else self._both_up_since
            if t - self._both_up_since >= c.home_hold_s:
                self.go_home()
            h = None                     # never steer with a raised hand
        else:
            self._both_up_since = None
            if h is not None and self.s.homing:
                self.s.homing = False    # one hand back in view: it takes over from home
        if h is not None and not self.s.clutch:
            if self._anchor is None or t - self._last_seen > c.lost_hold_s:
                self._anchor = (self.hand_vec(h), self.s.target.copy(), h.roll, self.s.roll)
                self.filt.reset()
            self._last_seen = t
            hv0, tgt0, roll0, wr0 = self._anchor
            raw = tgt0 + (self.hand_vec(h) - hv0)
            raw_roll = wr0 + (c.gain_roll * (h.roll - roll0) if c.use_roll else 0.0)
            f = self.filt(np.append(raw, raw_roll), t)
            tgt = self.clamp(f[:3])
            if not np.allclose(tgt, f[:3]):           # pin the anchor at the wall so leaving the
                hv, t0, r0, w0 = self._anchor        # workspace doesn't build up a dead zone
                self._anchor = (hv, t0 + (tgt - f[:3]), r0, w0)
                self.filt.x[:3] = tgt
            # grasp freeze: closing a fist moves the palm, so hold the arm while the hand changes
            if self._open_prev is not None:
                rate = (h.openness - self._open_prev) / dt
                self._open_rate = 0.7 * self._open_rate + 0.3 * rate
            self._open_prev = h.openness
            was = self.s.gripper_closed
            self.s.gripper_closed = self.grip(h.openness)
            if self.s.gripper_closed != was:
                self._toggle_t = t
            freeze = (t - self._toggle_t < c.grasp_freeze_s) or abs(self._open_rate) > c.grasp_rate
            # stillness: HOLD until the hand leaves a small ball, then FOLLOW exactly (no offset),
            # and HOLD again once the hand has been nearly still for a moment
            if self._held is None:
                self._held = [self.s.target.copy(), self.s.roll]
                self._following = False
                self._calm_t = 0.0
                self._tgt_prev = tgt.copy()
            v = float(np.linalg.norm(tgt - self._tgt_prev)) / dt
            self._tgt_prev = tgt.copy()
            self._hand_speed = 0.8 * getattr(self, "_hand_speed", 0.0) + 0.2 * v
            if not freeze:
                far = (np.linalg.norm(tgt - self._held[0]) > c.still_radius
                       or abs(float(f[3]) - self._held[1]) > c.still_roll)
                if self._following:
                    self._held = [tgt.copy(), float(f[3])]
                    self._calm_t = self._calm_t + dt if self._hand_speed < c.still_speed else 0.0
                    if self._calm_t > c.still_settle_s:
                        self._following = False
                elif far:
                    self._following = True
                    self._calm_t = 0.0
            else:
                self._following = False
            self.s.frozen = freeze
            self.s.target, self.s.roll = self._held[0].copy(), float(self._held[1])
            self.s.tracking = True
        else:
            self.s.tracking = False
            if (c.lost_home_s > 0 and not self.s.homing and not self.s.clutch and self._last_seen > -1e8
                    and t - self._last_seen > c.lost_home_s):
                self.go_home()           # hand gone: drive slowly to the safe pose and wait there

        # delay compensation: lead the target along the hand's (smoothed) velocity
        tv_raw = (self.s.target - self._lead_prev) / dt if self._lead_prev is not None else np.zeros(3)
        self._lead_prev = self.s.target.copy()
        a = 1.0 - math.exp(-2 * math.pi * c.lead_cutoff * dt)
        self._lead_v = self._lead_v + a * (tv_raw - self._lead_v)
        aim = self.s.target
        if c.lead_s > 0 and self.s.tracking and not self.s.frozen and getattr(self, "_following", False):
            lead = c.lead_s * self._lead_v
            lead[2] = max(lead[2], 0.0)          # never aim ahead toward the table
            n = float(np.linalg.norm(lead))
            if n > c.lead_max:                   # and never more than a few cm ahead
                lead *= c.lead_max / n
            aim = self.clamp(self.s.target + lead)
        self.s.aim = aim
        self.s.cmd = self.clamp(self.shape_pos(aim, dt))
        self.s.cmd_roll = float(self.shape_roll([self.s.roll], dt)[0])
        q_ik, info = self.ik.solve(self.s.cmd, self.pitch_for(self.s.cmd[2]), self.s.cmd_roll)
        self.s.ik_err = info["pos_err"]
        g = c.gripper_closed if self.s.gripper_closed else c.gripper_open
        want = np.append(q_ik, g)
        step = np.append(np.full(5, c.max_joint_speed), c.max_gripper_speed) * dt
        dq = np.clip(want - self.s.q_goal, -step, step)
        # final guard: the TIP may never move faster than max_speed, even when the IK solution
        # has to swing the joints (e.g. the wrist tilting as the gripper rises)
        p_now = self.ik.fk(self.s.q_goal[:4], self.s.q_goal[4])[0]
        for _ in range(3):
            d = np.linalg.norm(self.ik.fk(self.s.q_goal[:4] + dq[:4], self.s.q_goal[4])[0] - p_now)
            if d <= c.max_speed * dt * 1.02:
                break
            dq[:5] *= c.max_speed * dt / d
        self.s.q_goal = self.s.q_goal + dq
        return self.s.q_goal.copy()
