"""Servo parameters, one value per joint.

Every number here is a starting point to be replaced by values fitted on the
real arm. The source of each preset is noted next to it.

Units: angles in rad, torques in N*m at the joint (after the gearbox).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

N = 6  # shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper


def _v(x):
    return list(np.broadcast_to(np.asarray(x, dtype=float), (N,)))


@dataclass
class ServoParams:
    # --- firmware position loop (works on PWM duty, -1..1) ---
    kp_duty: list = field(default_factory=lambda: _v(3.02))   # duty per rad of error
    kd_duty: list = field(default_factory=lambda: _v(0.0))    # duty per rad/s
    deadband: list = field(default_factory=lambda: _v(0.0))   # rad; firmware dead zone (about 1 tick by default)
    # --- setpoint profile the firmware applies to Goal_Position ---
    v_max: list = field(default_factory=lambda: _v(2.871))    # rad/s, 0 = off
    a_max: list = field(default_factory=lambda: _v(0.0))      # rad/s^2, 0 = off
    # --- motor + driver ---
    tau_full_duty: list = field(default_factory=lambda: _v(7.152))  # torque at 100 % duty, standstill
    k_emf: list = field(default_factory=lambda: _v(1.5616))         # back-EMF damping while torque is on
    tau_limit: list = field(default_factory=lambda: _v(7.152))      # current limit expressed as torque
    kt: list = field(default_factory=lambda: _v(1.09))              # N*m per A, only for Present_Current (GUESS)
    # --- mechanics (MuJoCo joint properties) ---
    armature: list = field(default_factory=lambda: _v(0.02392))
    frictionloss: list = field(default_factory=lambda: _v(0.1905))
    passive_damping: list = field(default_factory=lambda: _v(0.05))  # damping with torque off (GUESS)
    # --- bus and sensing ---
    cmd_delay: float = 0.0       # s, from write to the servo acting on it
    obs_delay: float = 0.0       # s, from the servo sampling to us receiving
    load_noise: float = 0.0      # std dev of Present_Load noise, in 0.1 % units
    load_sign: float = 1.0       # real Present_Load sign vs. sim joint direction (your arm: -1)
    native_position_actuator: bool = False  # True = keep MuJoCo's stock position actuators (comparison only)
    note: str = ""

    def arr(self, name: str) -> np.ndarray:
        return np.asarray(getattr(self, name), dtype=float)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    def replace(self, **kw) -> "ServoParams":
        d = asdict(self)
        for k, val in kw.items():
            d[k] = _v(val) if isinstance(getattr(self, k), list) else val
        return ServoParams(**d)


def load_params(path_or_name: str) -> ServoParams:
    if path_or_name in PRESETS:
        return PRESETS[path_or_name]
    d = json.loads(Path(path_or_name).read_text())
    known = {f.name for f in fields(ServoParams)}
    return ServoParams(**{k: val for k, val in d.items() if k in known})


# Menagerie issue #368 (fitted on 12 real SO-101 arms, 12 V, LeRobot P=16, Acc=254):
#   pid kp=21.61 slewmax=2.871 forcerange=+-7.152, joint damping=1.5616
#   frictionloss=0.1905 armature=0.02392. kp_duty = 21.61 / 7.152.
MENAGERIE_368 = ServoParams(note="Menagerie #368 values, unchanged (no current limit).")

# Same, plus a current limit at the bench-measured static hold (35 kg*cm = 3.43 N*m).
# HYPOTHESIS: #368's 7.15 N*m at standstill is more than twice the 2.94 N*m
# datasheet stall torque. A current limit explains both the fast tracking and the
# lower real holding torque. To be checked with the known-weight test.
DEFAULT_12V = MENAGERIE_368.replace(
    tau_limit=3.43,
    deadband=2 * np.pi / 4096,
    cmd_delay=0.010,
    obs_delay=0.005,
    load_noise=3.0,
    note="Default: #368 values + 3.43 N*m current limit + small bus delays (guesses).",
)

# Isaac Lab issue #9064, per joint (pan, lift, elbow, wrist_flex, wrist_roll), gripper copies wrist_roll.
_stiff = np.array([18.20, 20.79, 20.56, 20.23, 12.31, 12.31])
_sat = np.array([7.152, 6.891, 7.138, 7.152, 7.152, 7.152])
ISAAC_9064 = ServoParams(
    kp_duty=list(_stiff / _sat),
    v_max=_v(0.0),
    tau_full_duty=list(_sat),
    tau_limit=list(_sat),
    k_emf=[1.651, 1.874, 1.846, 1.843, 1.129, 1.129],
    armature=[0.0487, 0.05775, 0.05319, 0.05468, 0.0351, 0.0351],
    frictionloss=[0.1569, 0.2969, 0.2809, 0.2056, 0.105, 0.105],
    note="Isaac Lab #9064 DC-motor values, per joint.",
)

# Stock Menagerie so101.xml: position actuator kp=998.22 kv=2.731 forcerange=+-2.94,
# joint damping 0.6 (always on), frictionloss 0.052, armature 0.028.
MENAGERIE_STOCK = ServoParams(
    kp_duty=_v(998.22 / 2.94),
    kd_duty=_v(2.731 / 2.94),
    v_max=_v(0.0),
    tau_full_duty=_v(2.94),
    tau_limit=_v(2.94),
    k_emf=_v(0.0),
    passive_damping=_v(0.6),
    armature=_v(0.028),
    frictionloss=_v(0.052),
    native_position_actuator=True,
    note="Stock Menagerie so101.xml actuator, for comparison. Runs MuJoCo's own position actuators.",
)

_d = json.loads(Path(__file__).with_name("my_arm.json").read_text())
MY_ARM = ServoParams(**{k: v for k, v in _d.items() if k in {f.name for f in fields(ServoParams)}})

PRESETS = {
    "my_arm": MY_ARM,
    "default_12v": DEFAULT_12V,
    "menagerie_368": MENAGERIE_368,
    "isaac_9064": ISAAC_9064,
    "menagerie_stock": MENAGERIE_STOCK,
}
