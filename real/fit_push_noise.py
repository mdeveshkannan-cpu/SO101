"""Fit the push-signal correction from a real dance run, and replay a controller setting on that log.

    python real/fit_push_noise.py results/dance_real_XXXX.csv            # fit + write so101_sim/push_correction.json
    python real/fit_push_noise.py results/dance_real_XXXX.csv --replay   # also replay the soft profile

The controller reads a push as (expected load) - (measured load). During the dance part of that
difference is not a person at all but the motion itself (model error in back-EMF, friction,
inertia, gravity). Here we take the stretches of the run where nobody pushed, and fit per joint
    leftover = c0 + c1*v + c2*tanh(v/0.05) + c3*a + c4*gravity
(v, a: dance reference velocity and acceleration). The controller subtracts this, so the dead zone
can be smaller and a lighter push gets through. Fit on the first half, checked on the second half.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from so101_sim import PRESETS  # noqa: E402
from so101_sim.controller import AdmittanceConfig, GravityModel, PushAdmittance  # noqa: E402

J = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
OUT = ROOT / "so101_sim" / "push_correction.json"


def load_log(path):
    import pandas as pd  # only needed for fitting from a log, not by dance_push.py
    d = pd.read_csv(path)
    t = d.t.values - d.t.values[0]
    q = np.radians(d[[f"pos_{j}" for j in J]].values)
    ref = np.radians(d[[f"dance_{j}" for j in J]].values)
    load = d[[f"load_{j}" for j in J]].values.astype(float)
    hv = np.gradient(ref, t, axis=0)
    ha = np.gradient(hv, t, axis=0)
    x = d[[f"x_{j}" for j in J]].abs().values
    quiet = np.convolve((x[:, :5].max(1) > 2).astype(float), np.ones(100), "same") == 0  # 1 s around pushes
    return t, q, ref, load, hv, ha, quiet


def raw_push(q, load, hv, cfg, p):
    g = GravityModel()
    tf = p.arr("tau_full_duty")
    G = np.array([g.torque(qq) for qq in q])
    exp = G + np.asarray(cfg.friction) * np.tanh(hv / np.radians(3)) + np.asarray(cfg.k_emf) * hv
    return exp - p.load_sign * load / 1000 * tf, G


def feats(hv, ha, G, i):
    return np.c_[np.ones(len(hv)), hv[:, i], np.tanh(hv[:, i] / 0.05), ha[:, i], G[:, i]]


def lowpass(x, hz, dt=0.02):
    a = 1 - np.exp(-2 * np.pi * hz * dt)
    y = np.zeros_like(x)
    for k in range(1, len(x)):
        y[k] = y[k - 1] + a * (x[k] - y[k - 1])
    return y


def soft_config(correction=None):
    """'Yield easily, return gently': soft spring, little damping while pushed, more on the way back."""
    c = AdmittanceConfig()
    c.M = np.array([0.04, 0.06, 0.04, 0.02, 0.016, 1])        # 2x run 5: lower loop bandwidth
    c.D = np.array([0.30, 0.38, 0.30, 0.15, 0.12, 1])          # while pushed (1.5x run 5)
    c.D_return = np.array([1.0, 1.5, 1.1, 0.6, 0.45, 1])       # on the way back (time constant D/K ~2.5 s)
    c.K = np.array([0.4, 0.6, 0.45, 0.25, 0.18, 1])           # soft spring: more give per N m
    c.load_filter_hz = 5.0
    c.max_speed = np.radians(60)  # give-way never faster than this (was 90): calmer
    c.soft_knee = 0.04          # pushes fade in instead of switching on at the threshold
    c.goal_smooth_hz = 0.0      # off: the measured jerk was servo stick-slip, not the goal; a filter only adds lag
    c.correction = correction
    if correction is not None:
        c.deadband = np.array([0.24, 0.28, 0.32, 0.31, 0.22, 1])  # ~1.1x held-out p99 noise
    else:
        c.deadband = np.array([0.22, 0.34, 0.38, 0.30, 0.22, 1])
    return c


def load_correction():
    if OUT.exists():
        return np.array(json.loads(OUT.read_text())["coef"])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--replay", action="store_true")
    a = ap.parse_args()
    p = PRESETS["my_arm"]
    t, q, ref, load, hv, ha, quiet = load_log(a.log)
    push, G = raw_push(q, load, hv, AdmittanceConfig(), p)
    n = len(t)
    first = quiet & (np.arange(n) < n // 2)
    second = quiet & (np.arange(n) >= n // 2)
    coef = np.zeros((6, 5))
    print(f"quiet samples: {quiet.sum()} of {n}")
    print("joint           p99 |push| when nobody pushes (N m), 5 Hz filtered: before -> after (held-out half)")
    for i in range(5):
        A = feats(hv, ha, G, i)
        c, *_ = np.linalg.lstsq(A[first], push[first, i], rcond=None)
        coef[i] = c
        before = lowpass(push[:, i], 5)[second]
        after = lowpass(push[:, i] - A @ c, 5)[second]
        print(f"{J[i]:15s} {np.percentile(abs(before), 99):.3f} -> {np.percentile(abs(after), 99):.3f}")
    # final fit on all quiet data
    for i in range(5):
        A = feats(hv, ha, G, i)
        coef[i], *_ = np.linalg.lstsq(A[quiet], push[quiet, i], rcond=None)
    OUT.write_text(json.dumps({"from_log": Path(a.log).name, "features": ["1", "v", "tanh(v/0.05)", "a", "gravity"],
                               "coef": coef.round(4).tolist()}, indent=2))
    print("wrote", OUT)

    if a.replay:
        # Open-loop replay: the same measured loads through each setting. Not exact (the arm would
        # have moved differently) but shows how much each one drifts with nobody pushing.
        for name, cfg in (("old (run 1)", AdmittanceConfig()), ("soft, no correction", soft_config()),
                          ("soft + correction", soft_config(coef))):
            ctrl = PushAdmittance(ref[0], p.arr("tau_full_duty"), p.load_sign, cfg)
            xs = np.array([ctrl.update(q[k], load[k], ref[k], hv[k], ha[k]) - ref[k] for k in range(n)])
            xs = np.degrees(np.abs(xs))
            print(f"{name:22s} drift with nobody pushing (p99 deg): {np.percentile(xs[quiet, :5], 99, axis=0).round(1)}"
                  f" | during pushes max: {xs[~quiet, :5].max(0).round(0)}")


if __name__ == "__main__":
    main()
