"""The arm dances slowly; push it and it gives way, then drifts smoothly back into the dance.

    python real\\dance_push.py                        # SIM preview with scripted pushes (default)
    python real\\dance_push.py --video                # + results\\dance_push_sim.mp4
    python real\\dance_push.py --real --port COM11    # real arm: starts and ends folded at rest

Real run: rest -> work pose (slow ramp) -> dance fades in over 3 s -> dance + push-reaction for
--seconds (default 60) -> dance fades out -> fold back to rest -> torque off.
The dance is a moving "home" for the push controller (so101_sim/controller.py):
goal = dance(t) + x, where x is the give-way offset of the virtual spring-damper.
Safety, every 20 ms: the goal is checked in MuJoCo (mesh clearance above the table, singularity,
wrist over the base axis, servo limits); a goal that fails is not sent (the previous one is kept).
Abort (freeze, fold back slowly, torque off) on: load > 85 % for 0.3 s, tracking error, temperature,
low voltage (debounced against single bad reads), bus errors, or Ctrl+C.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real"))

from so101_sim import PRESETS  # noqa: E402
from so101_sim.controller import AdmittanceConfig, PushAdmittance, YieldConfig, YieldController  # noqa: E402
from sysid_run import (ABORT_LOAD, ABORT_LOAD_TIME, ABORT_TEMP, ABORT_TRACK_DEG, ABORT_VOLT,  # noqa: E402
                       DT, IDS, JOINTS, LIMIT_MARGIN, MIN_CLEARANCE, MIN_SIGMA, MIN_WRIST_RADIUS,
                       REST_DEG, WORK_DEG, RealArm, SafetyModel, load_map, ramp, to_rad, to_ticks)

DEBOUNCE = {"temp": 5, "volt": 5, "track": 3}
HOLD = False  # --hold: stand still in the work pose; a push moves it, then it drifts slowly back (YieldController)
HOLD_CAL = (1.0, 5.0)  # s: hands off while it measures how still the joints are
# Light feel (2026-11-29, after "I have to push extremely hard"): a 0.3 deg bend is a push (the joints are
# dead still at rest), the goal also moves with the arm's measured speed so the servo barely pushes back
# while it yields, and the resting-bend baseline can never drift by more than half the threshold.
HOLD_LIGHT = {"on_deg": [0.3] * 5 + [99], "ff_gain": 0.5, "bias_lim_frac": 0.45}
HOLD_MIN_DEG = 0.3
# --bag: punching-bag feel (2026-11-30): let go and it swings on with the speed you gave it, swings back past
# home a little and settles, instead of pausing and drifting back slowly.
HOLD_BAG = {"bag": True, "hold_s": 0.0}
BAG = False
USE_LEARNED = False  # set in main(): real arm uses the learned noise filter if it exists (--no-learned: off)
HANDS_OFF = False  # --hands-off: record data for the learned noise filter (pushes ignored, nobody touches)
SIM_HARSH = True  # sim preview uses real-arm-like load noise and delays (the gentle sim hid a wobble)
# With the softened servos a hand push physically deflects the arm away from its goal (that is the point),
# so the tracking-error abort is looser than in sysid_run (25 deg). Still catches a stall or a collision.
TRACK_ABORT_DEG = 45
SIM_LIMITS = (np.array([1036, 1015, 766, 960, 0, 2044]), np.array([3199, 3182, 2970, 2931, 4095, 3219]))

# ----------------------------------------------------------------------------- the dance
# Each joint is a blend of two slow waves at unrelated frequencies, so the pattern never quite
# repeats and the joints drift in and out of step: closer to swaying than to a metronome.
# (amplitude deg, frequency Hz, phase rad) per wave, around WORK_DEG.
DANCE = [
    [(18, 0.07, 0.0), (8, 0.17, 1.0)],           # shoulder_pan: slow sway
    [(4, 0.11, 0.0), (2, 0.23, 2.0)],            # shoulder_lift: gentle breathing
    [(6, 0.11, np.pi / 2), (3, 0.19, 0.5)],      # elbow_flex: follows the lift a quarter wave behind
    [(8, 0.13, 0.0), (4, 0.29, 1.5)],            # wrist_flex: nod (servo upper limit ~76 deg, peak 72)
    [(20, 0.09, 0.0), (10, 0.21, 2.5)],          # wrist_roll: twist
    [],                                          # gripper: still
]
FADE = 8.0  # s, dance amplitude fades in/out
TEMPO = 0.6  # all dance frequencies scaled by this (slower = smoother)
# Noise calibration: while the dance fades in and nobody touches the arm, measure how much "push" the
# controller sees anyway, and set each joint's dead zone just above that (at most 2.5x the default).
CAL_START, CAL_END = 2.0, 14.0     # s of dance time; hands off the arm until then
# dead zone = cal_factor (push policy, below) x the 99th-percentile noise
CAL_MIN_DB = 0.08                   # N m
# Wobble guard: the give-way offset reversing direction again and again (>= WOBBLE_FLIPS times within
# WOBBLE_WINDOW s, each swing > WOBBLE_DEG) is a shake, not a person. That joint's push response is
# muted for a few seconds and settles back, heavily damped.
WOBBLE_DEG = 1.5         # run 5 swung 3-8 deg; noise and single pushes stay below
WOBBLE_FLIPS = 4
WOBBLE_WINDOW = 1.5
WOBBLE_HOLD = 3.0         # s muted
WOBBLE_STOP = 4           # this many wobble events -> stop the dance and fold back

# Servo feel. The stiffness and the snappy, jerky motion come from the servos' own position loop:
# P_Coefficient (register 21, factory 16) and Acceleration (register 41, 254 = as fast as possible).
# During the dance we lower both, so the arm itself is softer to push and ramps its speed smoothly,
# and put them back afterwards. The softer loop sags more under gravity, so the goal is raised by the
# expected sag (gravity torque / servo stiffness from the fitted model).
SERVO_P_FACTORY = 16
SERVO_P = 8            # half the stiffness
SERVO_ACC = 150        # x100 steps/s^2 ~ 23 rad/s^2 (was 254 ~ 39). Sim: below ~70 the push loop starts to oscillate
ACC_RAD = SERVO_ACC * 100 * 2 * np.pi / 4096
SAG_MAX = np.radians(10)
FRICTION_LEAD = 1.0    # x (friction / servo stiffness), see friction_lead()
LEAD_V0_DEG = 1.0      # deg/s, speed at which the lead is ~76 % on


def dance(t, t_end, base):
    """Dance pose, velocity and acceleration at time t (starts at 0 offset, fully gone at t_end)."""
    off, vel, acc = np.zeros(6), np.zeros(6), np.zeros(6)
    for j, waves in enumerate(DANCE):
        for A, f, ph in waves:
            A, w = np.radians(A), 2 * np.pi * f * TEMPO
            off[j] += A * (np.sin(w * t + ph) - np.sin(ph))
            vel[j] += A * w * np.cos(w * t + ph)
            acc[j] -= A * w * w * np.sin(w * t + ph)
    # smoothstep envelope: 0 -> 1 over FADE, 1 -> 0 over the last FADE seconds
    u = np.clip(min(t, t_end - t) / FADE, 0, 1)
    env = u * u * (3 - 2 * u)
    sgn = 1 if t < FADE else -1 if t > t_end - FADE else 0
    denv = 6 * u * (1 - u) / FADE * sgn
    return base + env * off, env * vel + denv * off, env * acc + 2 * denv * vel


POLICY_FILE = ROOT / "so101_sim" / "push_policy.json"
USE_POLICY = True  # --no-policy: today's hand-tuned setting instead of the one trained in the sim
# Settings of the push response (scales are relative to fit_push_noise.soft_config). These are the
# hand-tuned values of run 8; real/train_push.py searches them in the sim with the real arm's noise and
# writes push_policy.json, which replaces them when it exists.
POLICY_DEFAULT = {"cal_factor": 1.3, "floor_mult": 1.0, "soft_knee": 0.04, "load_filter_hz": 5.0,
                  "K_scale": 1.0, "D_scale": 1.0, "D_return_scale": 1.0, "M_scale": 1.0,
                  "max_speed_deg": 60.0, "assist_friction": 0.0, "assist_emf": 0.0, "speed_dz": 0.0}


def noise_floor(noise_model):
    """Per-joint p99 of the learned filter's leftover over whole dances (N m, 5 joints), or None.
    Prefer so101_sim/real_noise.npz (leave-one-run-out, i.e. what a new run sees; written by
    real/train_push.py --noise-from), else the filter's own held-out number."""
    if noise_model is None:
        return None
    f = ROOT / "so101_sim" / "real_noise.npz"
    if f.exists():
        return np.load(f)["p99"][:5]
    return noise_model.a["noise_p99"][:5] if "noise_p99" in noise_model.a else None


MIN_DB_MULT = 0.75


def beep(n=2):
    """Audible cue on the PC (the terminal is not always in view): n short beeps = ready for pushes."""
    try:
        import winsound
        for _ in range(n):
            winsound.Beep(1200, 180)
            time.sleep(0.08)
    except Exception:
        print("\a" * n, end="", flush=True)


class DeadZone:
    """Per-joint push dead zone. Set once after the hands-off calibration (2-14 s), then every step.

    constant (run 8): max(cal_factor x p99 of the calibration noise, floor_mult x whole-dance p99).
    speed-aware (policy speed_dz=1, needs the learned filter and so101_sim/real_noise.npz): the filter's
      leftover is large where the dance turns round (stiction) and small while a joint moves, so the dead
      zone follows the planned speed: scale x curve(|v_plan|), curve fitted on the real runs
      (real/train_push.py). The calibration only sets the scale: max(cal_factor x p99 of noise/curve,
      floor_mult), at most 2.5."""

    def __init__(self, policy, noise_model, curve=None, floor=None):
        self.cal_factor, self.floor_mult = policy["cal_factor"], policy["floor_mult"]
        f = ROOT / "so101_sim" / "real_noise.npz"
        if (curve is None or floor is None) and noise_model is not None and f.exists():
            z = np.load(f)
            curve = z["curve"] if curve is None and "curve" in z.files else curve
            floor = z["p99"][:5] if floor is None else floor
        if floor is None:
            floor = noise_floor(noise_model)
        self.curve, self.floor = curve, floor
        # hard minimum per joint: the learned filter's own whole-dance noise x MIN_DB_MULT (the elbow moved
        # by itself at 0.18 N m in run 7 and was still in run 8 at 0.40)
        self.min_db = (MIN_DB_MULT * noise_model.a["noise_p99"][:5]
                       if noise_model is not None and "noise_p99" in noise_model.a else np.full(5, CAL_MIN_DB))
        self.mode = "speed-aware" if (policy.get("speed_dz", 0) >= 0.5 and curve is not None) else "constant"
        self.scale = np.ones(5)

    def shape(self, speed_deg):
        c = np.asarray(self.curve, float)
        return c[:, 0] + c[:, 1] * np.exp(-np.abs(speed_deg[:5]) / c[:, 2])

    def calibrate(self, cal, cal_v, ctrl):
        bias = np.median(cal, axis=0)
        ctrl.bias += np.where(ctrl.active, bias, 0.0)
        ctrl.push_f -= bias
        c = cal - bias
        if self.mode == "constant":
            # both ways: lower if the arm is quiet, higher if it is noisy (run 5 was capped at the default
            # while its real noise was above it, so noise leaked through as "pushes")
            db = np.clip(self.cal_factor * np.percentile(np.abs(c), 99, axis=0), CAL_MIN_DB, 2.5 * ctrl.db)
            # never below the filter's own noise over whole dances: the first 14 s are the quiet fade-in,
            # and run 7 calibrated the elbow at 0.18 N m and moved by itself later
            if self.floor is not None:
                db[:5] = np.maximum(db[:5], self.floor_mult * np.asarray(self.floor)[:5])
            ctrl.db = np.where(ctrl.active, db, ctrl.db)
        else:
            ratio = np.abs(c[:, :5]) / np.array([self.shape(v) for v in cal_v])
            self.scale = np.clip(self.cal_factor * np.percentile(ratio, 99, axis=0), self.floor_mult, 2.5)

    def update(self, ctrl, ref_v):
        if self.mode == "speed-aware":
            db = np.maximum(self.scale * self.shape(np.degrees(ref_v)), self.min_db)
            ctrl.db[:5] = np.where(ctrl.active[:5], db, ctrl.db[:5])

    def describe(self):
        if self.mode == "constant":
            return "constant dead zone"
        lo = self.scale * self.shape(np.full(5, 20.0)); hi = self.scale * self.shape(np.zeros(5))
        return (f"speed-aware dead zone (N m): moving {lo.round(2).tolist()}, at turning points {hi.round(2).tolist()}")


def load_policy():
    if USE_POLICY and POLICY_FILE.exists():
        return {**POLICY_DEFAULT, **json.loads(POLICY_FILE.read_text())["params"]}
    return dict(POLICY_DEFAULT)


def apply_policy(c, th):
    """Scale the soft profile by a policy (dict as in POLICY_DEFAULT). Gripper entries stay 1."""
    for name, key in (("M", "M_scale"), ("D", "D_scale"), ("D_return", "D_return_scale"), ("K", "K_scale")):
        a = np.asarray(getattr(c, name), float) * th[key]
        a[5] = 1.0
        setattr(c, name, a)
    c.soft_knee = th["soft_knee"]
    c.load_filter_hz = th["load_filter_hz"]
    c.max_speed = np.radians(th["max_speed_deg"])
    c.assist_friction = th["assist_friction"]
    c.assist_emf = th["assist_emf"]
    return c


def controller_cfg(real, policy=None):
    """Soft profile: yields to a light push, floats back over ~1-2 s. On the real arm it also uses the
    load correction fitted from the first real run (real/fit_push_noise.py), which lets the dead zone
    shrink; the sim has no such model error, so it runs without."""
    from fit_push_noise import load_correction, soft_config
    c = soft_config(load_correction() if real else None)
    c.max_offset = np.radians([45, 20, 25, 30, 45, 0])
    return apply_policy(c, policy if policy is not None else load_policy())


# ----------------------------------------------------------------------------- safety
class GoalGuard:
    """Checks each goal in MuJoCo before it is sent."""

    def __init__(self, limits, jmap):
        self.sm = SafetyModel()
        self.lo, self.hi = limits
        self.jmap = jmap
        self.rejected = 0
        self.worst = {"clearance": 9.0, "sigma": 9.0, "radius": 9.0}

    def ok(self, q):
        z, s, r, _ = self.sm.check(q)
        t = to_ticks(q, self.jmap)
        lim = all(self.lo[i] + LIMIT_MARGIN <= t[i] <= self.hi[i] - LIMIT_MARGIN for i in range(5))
        self.worst = {k: min(self.worst[k], v) for k, v in (("clearance", z), ("sigma", s), ("radius", r))}
        good = z >= MIN_CLEARANCE and s >= MIN_SIGMA and r >= MIN_WRIST_RADIUS and lim
        self.rejected += not good
        return good


def precheck(base, t_end, guard, cfg, n_random=1500, seed=0):
    """Dance path alone, plus random give-way offsets around it (within max_offset)."""
    problems = []
    for t in np.arange(0, t_end, DT):
        if not guard.ok(dance(t, t_end, base)[0]):
            problems.append(f"dance path fails at t={t:.2f}s")
            break
    rng = np.random.default_rng(seed)
    bad = 0
    for _ in range(n_random):
        q = dance(rng.uniform(0, t_end), t_end, base)[0] + rng.uniform(-1, 1, 6) * np.asarray(cfg.max_offset)
        bad += not guard.ok(q)
    guard.rejected = 0
    guard.worst = {"clearance": 9.0, "sigma": 9.0, "radius": 9.0}
    return problems, bad / n_random


# ----------------------------------------------------------------------------- backends
class SimBackend:
    """SO101Sim behind the same read/goal interface as the real arm, with scripted pushes."""

    PUSHES = [  # (t start, t end in dance time, force N world, label)
        (16.0, 18.0, [0, 1.0, 0], "1 N light push"),
        (22.0, 24.0, [-1.5, 0, 0], "1.5 N light push back"),
        (32.0, 34.0, [0, 3.0, 0], "3 N push"),
        (42.0, 43.0, [0, -6.0, 0], "6 N shove"),
        (50.0, 50.25, [0, 8.0, 0], "8 N tap"),
    ]
    HOLD_PUSHES = [  # hold mode: hits from a few directions, in seconds after "Push away!"
        (12.0, 12.6, [0, 4.0, 0], "sideways hit"),
        (22.0, 22.6, [0, 0, 5.0], "upward hit"),
        (32.0, 32.8, [-4.0, 0, 0], "push back"),
        (42.0, 42.3, [0, -8.0, 0], "hard sideways slap"),
    ]

    def __init__(self, jmap, frames=None):
        import dataclasses
        from so101_sim import SO101Sim
        base_p = PRESETS["my_arm"]
        kp = base_p.arr("kp_duty").copy()
        kp[:5] *= SERVO_P / SERVO_P_FACTORY
        self.p = dataclasses.replace(base_p, kp_duty=list(kp), a_max=[ACC_RAD] * 6)
        if SIM_HARSH:  # closer to the real arm: its Present_Load jitters by ~40 units, and bus lag
            self.p = dataclasses.replace(self.p, load_noise=40.0, cmd_delay=0.03, obs_delay=0.02)
        self.sim = SO101Sim(self.p, seed=2)
        self.sim.reset(np.radians(REST_DEG))
        self.jmap = jmap
        self.dance_t0 = None
        self.label = ""
        self.force = None
        self.frames = frames

    def read(self):
        st = self.sim.read()
        r = self.sim.read_registers()
        return to_ticks(st.q, self.jmap), r["Present_Load"], 12.3, np.full(6, 30)

    def goal(self, ticks, t_now, phase):
        self.sim.clear_push()
        self.force, self.label = None, ""
        if phase == "dance":
            for a, b, f, lab in (self.HOLD_PUSHES if HOLD else self.PUSHES):
                if a <= t_now < b:
                    self.force, self.label = np.array(f, float), lab
                    self.sim.push("gripper", self.force, self.sim.site_pos())
        self.sim.command(to_rad(ticks, self.jmap))
        self.sim.step(DT)
        if self.frames:
            self.frames(self.sim, t_now, phase, self.label, self.force)

    def wait(self, _):
        pass

    def torque(self, on):
        self.sim.set_torque(on)


class RealBackend:
    def __init__(self, arm: RealArm):
        self.arm = arm
        self.t0 = None

    def read(self):
        s = self.arm.read()
        if s is None:
            return None
        pos, spd, load, volt, temp, cur = s
        return pos, load, volt, temp

    def goal(self, ticks, t_now, phase):
        self.arm.goal(ticks)

    def wait(self, until):
        sleep = until - time.perf_counter()
        if sleep > 0:
            time.sleep(sleep)

    def torque(self, on):
        self.arm.torque(on)


# ----------------------------------------------------------------------------- live MuJoCo view
class LiveView:
    """MuJoCo window running alongside the hardware: the arm as measured, plus markers at the
    gripper tip for the dance target (green) and the goal actually sent (orange)."""

    def __init__(self):
        import mujoco
        import mujoco.viewer
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(ROOT / "model" / "scene.xml"))
        self.d = mujoco.MjData(self.m)
        self.d_ref = mujoco.MjData(self.m)
        self.qadr = [self.m.jnt_qposadr[self.m.joint(j).id] for j in JOINTS]
        self.tip = self.m.site("gripperframe").id
        self.v = mujoco.viewer.launch_passive(self.m, self.d, show_left_ui=False, show_right_ui=False)
        self.v.cam.lookat[:] = [0.15, 0.0, 0.12]
        self.v.cam.distance, self.v.cam.azimuth, self.v.cam.elevation = 0.8, 135, -20
        self.n = 0

    def _tip(self, q):
        self.d_ref.qpos[self.qadr] = q
        self.mj.mj_kinematics(self.m, self.d_ref)
        return self.d_ref.site_xpos[self.tip].copy()

    def update(self, q_meas, ref=None, goal=None):
        self.n += 1
        if self.n % 2 or not self.v.is_running():   # 25 Hz is plenty and keeps the 50 Hz loop on time
            return
        mj = self.mj
        self.d.qpos[self.qadr] = q_meas
        mj.mj_kinematics(self.m, self.d)
        with self.v.lock():
            sc = self.v.user_scn
            sc.ngeom = 0
            for q, rgba in ((ref, [0.2, 0.9, 0.3, 0.8]), (goal, [1.0, 0.55, 0.1, 0.8])):
                if q is None or sc.ngeom >= sc.maxgeom:
                    continue
                mj.mjv_initGeom(sc.geoms[sc.ngeom], mj.mjtGeom.mjGEOM_SPHERE, np.array([0.012, 0, 0]),
                                self._tip(q), np.eye(3).flatten(), np.array(rgba, np.float32))
                sc.ngeom += 1
        self.v.sync()

    def close(self):
        # never let the window hold up the script (the arm is already folded and off by now)
        import threading
        t = threading.Thread(target=self.v.close, daemon=True)
        t.start()
        t.join(2.0)


# ----------------------------------------------------------------------------- the run
def run(backend, jmap, limits, seconds, out_csv, real, view=None):
    p = PRESETS["my_arm"]
    lo, hi = limits
    guard = GoalGuard(limits, jmap)
    from so101_sim.controller import GravityModel
    gm = GravityModel()
    stiff = p.arr("kp_duty") * p.arr("tau_full_duty") * SERVO_P / SERVO_P_FACTORY  # N m per rad of error

    def sag_comp(goal):
        """Goal raised by the gravity sag the softened servo loop will have there."""
        off = np.clip(gm.torque(goal) / stiff, -SAG_MAX, SAG_MAX)
        off[5] = 0.0
        return goal + off

    # Stick-slip: at the slow dance speeds the softened servo sticks on friction until its error is big
    # enough, then jumps (the real log showed stalls of up to 2 s followed by multi-tick jumps). Leading
    # the goal by friction/stiffness in the direction of motion lets the servo push through friction
    # continuously instead.
    fric = np.asarray(AdmittanceConfig().friction)
    lead_max = np.where(stiff > 0, fric / np.maximum(stiff, 1e-6), 0.0) * FRICTION_LEAD
    lead_state = {"prev": None, "v": np.zeros(6)}

    def friction_lead(goal, plan):
        # Velocity of the PLAN (approach ramp or dance), never of the push response: a lead that follows
        # the arm's own motion is positive feedback and made the real arm wobble at 2-3 Hz (run 5).
        if lead_state["prev"] is not None:
            v = (plan - lead_state["prev"]) / DT
            lead_state["v"] += 0.2 * (v - lead_state["v"])
        lead_state["prev"] = plan.copy()
        off = lead_max * np.tanh(lead_state["v"] / np.radians(LEAD_V0_DEG))
        off[5] = 0.0
        return goal + off
    policy = load_policy()
    cfg = controller_cfg(real, policy)
    print("push response:", "trained in the sim (so101_sim/push_policy.json)" if (USE_POLICY and POLICY_FILE.exists())
          else "hand-tuned (run 8)", {k: round(v, 3) for k, v in policy.items()})

    s = backend.read() or backend.read()
    start = to_rad(s[0], jmap)
    base = np.radians(WORK_DEG)
    base[5] = start[5]
    t_end = seconds + 2 * FADE

    problems, frac_bad = precheck(base, t_end, guard, cfg)
    print(f"dance pre-check: path {'OK' if not problems else problems}; "
          f"{frac_bad*100:.1f} % of random give-way poses would be refused by the live check")
    if problems:
        sys.exit("DANCE REJECTED")

    def clip_rest(g):  # rest pose sits slightly past some limits; the servo clamps the same way
        return np.where(np.arange(6) < 5, to_rad(np.clip(to_ticks(g, jmap), lo, hi), jmap), g)

    approach = [clip_rest(g) for g in ramp(start, base)]
    ctrl = PushAdmittance(base, p.arr("tau_full_duty"), load_sign=p.load_sign, cfg=cfg, dt=DT)
    if HOLD:
        ctrl = YieldController(base, YieldConfig(**(HOLD_LIGHT if HOLD_MIN_DEG < 0.6 else {}),
                                                 **(HOLD_BAG if BAG else {})), dt=DT)
        print("hold-and-yield mode: standing still; push it and it follows, then drifts back")
    noise_model = None
    if USE_LEARNED and not HOLD and (ROOT / "so101_sim" / "noise_model.npz").exists():
        from learn_noise import NoiseModel
        noise_model = NoiseModel(servo_p=SERVO_P)
        print("using the learned noise filter (so101_sim/noise_model.npz)")

    f = open(out_csv, "w", newline="")
    w = csv.writer(f)
    w.writerow(["t", "phase", "push_label"] + [f"dance_{j}" for j in JOINTS] + [f"goal_{j}" for j in JOINTS]
               + [f"pos_{j}" for j in JOINTS] + [f"load_{j}" for j in JOINTS] + [f"x_{j}" for j in JOINTS]
               + ["refused", "volt", "tmax"])
    streak = {"temp": 0, "volt": 0, "track": 0}
    high_since = np.full(6, np.nan)
    last_goal = start.copy()
    t0 = time.perf_counter()
    k = 0
    status = "completed"
    stats = {"max_x_deg": np.zeros(6), "max_x_nopush_deg": np.zeros(6)}

    def watchdog(now, goal, pos_t, load, volt, temp):
        nonlocal high_since
        reasons = []
        hi_l = np.abs(load) > ABORT_LOAD
        high_since = np.where(hi_l, np.where(np.isnan(high_since), now, high_since), np.nan)
        if np.any(now - high_since > ABORT_LOAD_TIME):
            reasons.append(f"high load {list(load)}")
        err = np.degrees(np.abs(goal - to_rad(pos_t, jmap)))[:5]
        bad = {"track": bool(np.any(err > TRACK_ABORT_DEG)), "temp": bool(np.max(temp) > ABORT_TEMP),
               "volt": bool(volt < ABORT_VOLT)}
        for key, b in bad.items():
            streak[key] = streak[key] + 1 if b else 0
            if streak[key] >= DEBOUNCE[key]:
                reasons.append(f"{key} bad for {streak[key]} samples (err {err.round(1).tolist()}, "
                               f"temp {list(temp)}, volt {volt})")
        if reasons:
            raise RuntimeError("; ".join(reasons))

    ref = None

    def tick(goal, phase, now):
        nonlocal k, last_goal
        plan = ref if (phase == "dance" and ref is not None) else goal
        if HOLD and phase == "dance":
            # friction lead only while drifting home (a planned motion), never while following a push
            prev = lead_state["prev"] if lead_state["prev"] is not None else goal
            plan = np.where(ctrl.returning, goal, prev)
        send = friction_lead(sag_comp(goal), plan) if phase in ("approach", "settle", "dance") else goal
        backend.goal(to_ticks(np.clip(send, to_rad(lo, jmap), to_rad(hi, jmap)), jmap), now, phase)
        last_goal = goal
        k += 1
        backend.wait(t0 + k * DT)
        r = backend.read()
        if view is not None and r is not None:
            view.update(to_rad(r[0], jmap), ref if phase == "dance" else None, goal)
        return r

    try:
        # 1) unfold to the work pose
        s = None
        for g in approach:
            s = tick(g, "approach", k * DT) or s
        for _ in range(int(1.5 / DT)):
            s = tick(base, "settle", k * DT) or s
        # 2) dance + push reaction
        cal_lo, cal_hi = HOLD_CAL if HOLD else (CAL_START, CAL_END)
        if HOLD:
            print(f"holding still for {seconds:.0f} s. Ctrl+C stops.")
        else:
            print(f"dancing for {seconds:.0f} s (+{FADE:.0f} s fade in/out). Push it any time. Ctrl+C stops.")
        print(f"hands off for the first {cal_hi:.0f} s while it measures its own noise (two beeps = ready)")
        td0 = k * DT
        cal, cal_v, calibrated = [], [], False
        dz = DeadZone(policy, noise_model)
        wob = {"sgn": np.zeros(6), "x_at_flip": np.zeros(6), "flips": [[] for _ in range(6)],
               "until": np.zeros(6), "events": 0}
        while True:
            td = k * DT - td0
            if td >= t_end:
                break
            ref, ref_v, ref_a = (base, np.zeros(6), np.zeros(6)) if HOLD else dance(td, t_end, base)
            if s is None:
                goal = last_goal
            else:
                pos_t, load, volt, temp = s
                q = to_rad(pos_t, jmap)
                watchdog(k * DT, last_goal, pos_t, load, volt, temp)
                exp = noise_model.expected(ref, last_goal) if noise_model is not None else None
                goal = ctrl.update(q, load, home=ref, home_vel=ref_v, home_acc=ref_a, expected_override=exp)
                if cal_lo <= td < cal_hi:
                    cal.append(ctrl.push_f + ctrl.bias)
                    cal_v.append(np.degrees(ref_v[:5]))
                elif td >= cal_hi and not calibrated and HOLD:
                    calibrated = True
                    on = ctrl.calibrate(np.array(cal), min_deg=HOLD_MIN_DEG)
                    stats["deadzone_mode"] = "hold: deflection"
                    stats["push_threshold_deg"] = np.degrees(on[:5]).round(2).tolist()
                    print(f"\nstill-noise measured: a push is a bend of more than {np.degrees(on[:5]).round(1).tolist()} deg. "
                          "Push away!")
                    if real:
                        beep(2)
                elif td >= cal_hi and not calibrated:
                    calibrated = True
                    dz.calibrate(np.array(cal), np.array(cal_v), ctrl)
                    stats["deadzone_mode"] = dz.mode
                    stats["calibrated_deadband"] = ctrl.db[:5].round(3).tolist()
                    stats["calibrated_bias"] = ctrl.bias[:5].round(3).tolist()
                    print(f"\nnoise calibrated ({dz.describe()}), bias {ctrl.bias[:5].round(2).tolist()}. "
                          + ("Hands-off recording: keep NOT touching it." if HANDS_OFF else "Push away!"))
                    if real:
                        beep(2 if not HANDS_OFF else 1)
                if calibrated and not HOLD:
                    dz.update(ctrl, ref_v)
                if not guard.ok(goal):
                    goal = last_goal if guard.ok(last_goal) else ref
                    ctrl.v[:] = 0
                    if HOLD:  # the controller must measure the bend against the goal really sent
                        ctrl.goal = goal.copy()
                        ctrl.x = np.where(ctrl.active, goal - ref, 0.0)
                # wobble guard: count direction reversals of the offset with a real swing between them
                xd = np.degrees(ctrl.x)
                sgn = np.sign(ctrl.v)
                flip = (sgn != 0) & (sgn != wob["sgn"]) & (np.abs(xd - wob["x_at_flip"]) > WOBBLE_DEG)
                for i in np.flatnonzero(flip):
                    wob["flips"][i] = [tt for tt in wob["flips"][i] if td - tt < WOBBLE_WINDOW] + [td]
                    wob["x_at_flip"][i] = xd[i]
                wob["sgn"] = np.where(sgn != 0, sgn, wob["sgn"])
                shaking = np.array([len([tt for tt in f if td - tt < WOBBLE_WINDOW]) >= WOBBLE_FLIPS
                                    for f in wob["flips"]]) & ctrl.active & ~ctrl.mute
                if np.any(shaking):
                    wob["events"] += 1
                    wob["until"] = np.where(shaking, td + WOBBLE_HOLD, wob["until"])
                    for i in np.flatnonzero(shaking):
                        wob["flips"][i] = []
                    print(f"\nwobble on {[JOINTS[i] for i in np.flatnonzero(shaking)]} at {td:.1f}s: "
                          f"muting push response for {WOBBLE_HOLD:.0f} s")
                    if wob["events"] >= WOBBLE_STOP:
                        raise RuntimeError(f"wobble guard tripped {wob['events']} times")
                ctrl.mute = (td < wob["until"]) | HANDS_OFF
                stats["wobble_events"] = wob["events"]
                xdeg = np.degrees(np.abs(ctrl.x))
                stats["max_x_deg"] = np.maximum(stats["max_x_deg"], xdeg)
                label = getattr(backend, "label", "")
                w.writerow([f"{k*DT:.3f}", "dance", label] + list(np.degrees(ref).round(3))
                           + list(np.degrees(goal).round(3)) + list(np.degrees(q).round(3)) + list(load)
                           + list(np.degrees(ctrl.x).round(3)) + [int(guard.rejected), volt, int(np.max(temp))])
            if real and k % 50 == 0:
                print(f"\r t={td:5.1f}s  give-way (deg) {np.degrees(ctrl.x[:5]).round(0).tolist()}   ", end="")
            s = tick(goal, "dance", td) or s
        print()
    except (RuntimeError, KeyboardInterrupt, IOError) as e:
        status = f"ABORTED: {e!r}"
        print("\n" + status)
        if real:
            try:
                reads = [r[0] for r in (backend.read() for _ in range(5)) if r is not None][:3]
                here = np.median(np.array(reads), axis=0).round().astype(int)
                backend.goal(here, 0, "freeze")
                time.sleep(1.5)
                last_goal = to_rad(here, jmap)
            except Exception as e2:  # noqa: BLE001
                print("could not read position:", e2, "- arm holding last goal; support it and power off")
                f.close()
                return status, stats, guard

    # 3) fold back to rest, then torque off
    rest = np.radians(REST_DEG) * np.array([1, 1, 1, 1, 1, 0]) + np.eye(6)[5] * start[5]
    for g in ramp(last_goal, rest, speed=np.radians(15)):
        tick(clip_rest(g), "return", k * DT)
    for _ in range(int(1.0 / DT)):
        tick(clip_rest(rest), "rest", k * DT)
    f.close()
    backend.torque(False)
    print("folded back, torque off")
    return status, stats, guard


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="move the real arm")
    ap.add_argument("--port", default="COM11")
    ap.add_argument("--seconds", type=float, default=60.0, help="dance time (plus the fade in and out)")
    ap.add_argument("--video", action="store_true", help="sim only: render results/dance_push_sim.mp4")
    ap.add_argument("--no-viewer", action="store_true", help="no live MuJoCo window (on by default with --real)")
    ap.add_argument("--viewer", action="store_true", help="sim preview: also show the live window")
    ap.add_argument("--hands-off", action="store_true",
                    help="record training data for real/learn_noise.py: push response off, do not touch the arm")
    ap.add_argument("--tempo", type=float, default=None, help="dance speed factor (default 0.6)")
    ap.add_argument("--no-learned", action="store_true", help="real arm: don't use the learned noise filter")
    ap.add_argument("--hold", action="store_true",
                    help="no dance: stand still, a push moves it where you push, then it drifts slowly back")
    ap.add_argument("--bag", action="store_true", help="hold mode, punching-bag feel: swings on and back after a push")
    ap.add_argument("--hold-firm", action="store_true", help="hold mode as in test 2 (0.6 deg, no speed follow)")
    ap.add_argument("--no-policy", action="store_true", help="hand-tuned push response instead of the sim-trained one")
    a = ap.parse_args()
    global HANDS_OFF, TEMPO, USE_LEARNED, USE_POLICY, HOLD
    HANDS_OFF = a.hands_off
    HOLD = a.hold or a.bag
    global BAG
    BAG = a.bag
    if a.hold_firm:
        global HOLD_MIN_DEG
        HOLD_MIN_DEG = 0.6
    USE_POLICY = not a.no_policy
    USE_LEARNED = a.real and not a.no_learned
    if a.tempo is not None:
        TEMPO = a.tempo
    jmap = load_map()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")

    if a.real:
        arm = RealArm(a.port)
        s = arm.read() or arm.read()
        start = to_rad(s[0], jmap)
        if np.any(np.abs(np.degrees(start - np.radians(REST_DEG)))[:5] > 8):
            sys.exit(f"Arm is not at the folded rest pose (deg {np.degrees(start).round(1).tolist()}). Fold it first.")
        limits = arm.limits()
        p_before = [arm.ph.read1ByteTxRx(arm.port, i, 21)[0] for i in IDS[:5]]
        print("servo P before:", p_before)
        if any(pb != SERVO_P_FACTORY for pb in p_before):
            sys.exit(f"unexpected P_Coefficient {p_before} (expected {SERVO_P_FACTORY}); not changing anything")
        for i in IDS:
            arm.w1(i, 41, SERVO_ACC if i <= 5 else 254)
            arm.w2(i, 46, 0)
            arm.w2(i, 48, 500 if i == 6 else 1000)
        arm.goal(s[0])
        time.sleep(0.01)
        try:
            arm.torque(True)
        except IOError as e:
            try:
                arm.torque(False)
            finally:
                sys.exit(f"could not enable torque ({e}); torque switched off again, arm not moved")
        backend = RealBackend(arm)
        csv_path = out / (f"handsoff_real_{stamp}_tempo{TEMPO:g}.csv" if HANDS_OFF
                          else f"hold_real_{stamp}.csv" if HOLD else f"dance_real_{stamp}.csv")

        def restore_servos():
            for i in IDS[:5]:
                try:
                    arm.w1(i, 21, SERVO_P_FACTORY)
                    arm.w1(i, 41, 254)
                except IOError as e:
                    print(f"could not restore servo {i}: {e}")
            print("servo P now:", [arm.ph.read1ByteTxRx(arm.port, i, 21)[0] for i in IDS[:5]])
        # soften the servo loops (gains are applied while holding the current pose: goal = here)
        for i in IDS[:5]:
            arm.w1(i, 21, SERVO_P)
        print("servo P during the dance:", [arm.ph.read1ByteTxRx(arm.port, i, 21)[0] for i in IDS[:5]])
    else:
        limits = SIM_LIMITS
        frames = None
        if a.video:
            frames = VideoFrames(out / "dance_push_sim.mp4")
        backend = SimBackend(jmap, frames)
        csv_path = out / ("hold_push_sim.csv" if HOLD else "dance_push_sim.csv")

    view = None
    if (a.real and not a.no_viewer) or a.viewer:
        try:
            view = LiveView()
        except Exception as e:  # noqa: BLE001  the arm must not depend on the window
            print("live MuJoCo view not available:", e)
    try:
        status, stats, guard = run(backend, jmap, limits, a.seconds, csv_path, a.real, view)
    finally:
        if a.real:
            restore_servos()  # P back to 16 and Acceleration back to 254, even after an abort
        if view is not None:
            view.close()
    if not a.real and a.video:
        backend.frames.close()
    summary = {"status": status, "max_give_way_deg": np.round(stats["max_x_deg"], 1).tolist(),
               "calibrated_deadband_Nm": stats.get("calibrated_deadband"), "wobble_events": stats.get("wobble_events", 0), "calibrated_bias_Nm": stats.get("calibrated_bias"),
               "goals_refused_by_safety_check": guard.rejected,
               "lowest_point_cm": round(guard.worst["clearance"] * 100, 1),
               "min_singularity_margin": round(guard.worst["sigma"], 3), "log": str(csv_path)}
    csv_path.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


class VideoFrames:
    """Sim preview video via ffmpeg (needs ffmpeg on PATH; headless Linux: MUJOCO_GL=egl)."""

    def __init__(self, path, fps=25, size=(960, 720)):
        import subprocess
        import mujoco
        self.mujoco = mujoco
        self.W, self.H = size
        self.ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                    "-s", f"{self.W}x{self.H}", "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p",
                                    "-vcodec", "libx264", "-crf", "23", str(path)], stdin=subprocess.PIPE)
        self.r = None
        self.n = 0
        self.every = int(round(1 / (fps * DT)))

    def __call__(self, sim, t, phase, label, force):
        self.n += 1
        if self.n % self.every:
            return
        mj = self.mujoco
        if self.r is None:
            sim.m.vis.global_.offwidth = self.W
            sim.m.vis.global_.offheight = self.H
            self.r = mj.Renderer(sim.m, self.H, self.W)
            self.cam = mj.MjvCamera()
            self.cam.lookat[:] = [0.15, 0.0, 0.12]
            self.cam.distance, self.cam.azimuth, self.cam.elevation = 0.75, 135, -20
        self.r.update_scene(sim.d, self.cam)
        if force is not None:  # the push as a red arrow pointing at the gripper
            sc = self.r.scene
            if sc.ngeom < sc.maxgeom:
                p0 = sim.site_pos()
                g = sc.geoms[sc.ngeom]
                mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                                np.array([1, 0.2, 0.2, 1], np.float32))
                mj.mjv_connector(g, mj.mjtGeom.mjGEOM_ARROW, 0.008,
                                 p0 - force / np.linalg.norm(force) * (0.05 + 0.015 * np.linalg.norm(force)), p0)
                sc.ngeom += 1
        from PIL import Image, ImageDraw
        img = Image.fromarray(self.r.render())
        ImageDraw.Draw(img).text((20, 20), f"{phase}  t = {t:5.1f} s   {('PUSH: ' + label) if label else ''}",
                                 fill=(255, 255, 255), font_size=28)
        self.ff.stdin.write(np.asarray(img).tobytes())

    def close(self):
        self.ff.stdin.close()
        self.ff.wait()


if __name__ == "__main__":
    main()
