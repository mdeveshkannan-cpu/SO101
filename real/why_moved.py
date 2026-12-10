"""Why did a joint give way with nobody pushing? Replays the push signal of a real log offline.

    python real/why_moved.py results/dance_real_XXXX.csv [joint_index=2]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "real"))
from so101_sim import PRESETS  # noqa: E402
from learn_noise import NoiseModel, J, DT  # noqa: E402

log = Path(sys.argv[1]); ji = int(sys.argv[2]) if len(sys.argv) > 2 else 2
d = pd.read_csv(log)
p = PRESETS["my_arm"]
ref = np.radians(d[[f"dance_{j}" for j in J]].values)
goal = np.radians(d[[f"goal_{j}" for j in J]].values)
prev_goal = np.vstack([goal[:1], goal[:-1]])
load = d[[f"load_{j}" for j in J]].values.astype(float)
x = d[[f"x_{j}" for j in J]].values
servo = p.load_sign * load / 1000 * p.arr("tau_full_duty")
td = d.t.values - d.t.values[0]

def push_f(goals):
    nm = NoiseModel(servo_p=8)
    exp = np.array([nm.expected(r, g) for r, g in zip(ref, goals)])
    raw = exp - servo
    a = 1 - np.exp(-2 * np.pi * 5.0 * DT)
    y = np.zeros_like(raw)
    for k in range(1, len(raw)):
        y[k] = y[k - 1] + a * (raw[k] - y[k - 1])
    return y, exp

live, exp_live = push_f(prev_goal)      # what the controller saw (model input includes its own give-way)
cf, exp_cf = push_f(ref)                # counterfactual: model fed the plan instead of the goal
cal = (td >= 2) & (td < 14)
bias = np.median(live[cal], 0)
print(f"log {log.name}, {len(d)} samples, dance time 0..{td[-1]:.0f} s")
print("p99 |push - bias| (N m) per dance-time window, joints pan lift elbow wflex roll:")
for a_, b_ in ((2, 14), (14, 30), (30, 45), (45, 60), (60, 75), (75, td[-1])):
    m = (td >= a_) & (td < b_)
    print(f"  {a_:4.0f}-{b_:4.0f} s  live {np.percentile(abs(live[m] - bias), 99, 0)[:5].round(2)}"
          f"   plan-fed {np.percentile(abs(cf[m] - bias), 99, 0)[:5].round(2)}")
print(f"\njoint {J[ji]}: every 0.5 s where |x| > 0.5 deg (and 2 s around)")
print("   td     ref    goal-ref   x     push_f  plan-fed  servo_tau  expected  load")
show = np.convolve((abs(x[:, ji]) > 0.5).astype(float), np.ones(200), "same") > 0
for k in np.flatnonzero(show)[::25]:
    print(f"{td[k]:6.1f} {np.degrees(ref[k, ji]):7.1f} {np.degrees(goal[k, ji] - ref[k, ji]):8.2f} {x[k, ji]:6.2f}"
          f" {live[k, ji] - bias[ji]:8.3f} {cf[k, ji] - bias[ji]:8.3f} {servo[k, ji]:9.3f} {exp_live[k, ji]:9.3f}"
          f" {load[k, ji]:6.0f}")
