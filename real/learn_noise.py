"""Learned noise filter for push detection (supervised learning on hands-off data from the real arm).

    python real/learn_noise.py results/dance_real_A.csv results/dance_real_B.csv ...   # train + report
    python real/learn_noise.py ... --save                                              # also write the model

The arm detects a push as (servo torque it should need) - (servo torque it reports). With nobody touching
it, that difference is not zero: friction, stick-slip, servo lag and model error all show up. Much of
that is predictable from what the arm was *told* to do. This learns, per joint,

    servo torque with nobody touching  =  f(planned pose, speed, acceleration, direction, recent commands)

from the stretches of real runs where nobody pushed. Inputs are only the plan and the commands, never the
measured joint angles: a push bends the measured angles, and a model that saw them could learn to
"predict" the push away. The leftover after subtracting f is the push.
Gradient-boosted trees (scikit-learn), one model per joint. Checked on a held-out part of the data.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from so101_sim import PRESETS  # noqa: E402
from so101_sim.controller import AdmittanceConfig, GravityModel  # noqa: E402

J = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
OUT = ROOT / "so101_sim" / "noise_model.pkl"
OUT_NPZ = ROOT / "so101_sim" / "noise_model.npz"
LAGS = (1, 2, 4, 8)     # samples (20 ms) of command-velocity history: servo lag and stick-slip memory
DT = 0.02


class FeatureBuilder:
    """Turns the stream of (plan, goal) into model inputs, one step at a time (same code live and offline)."""

    def __init__(self, servo_p=16):
        self.g = GravityModel()
        self.servo_p = servo_p
        self.prev_ref = None
        self.prev_goal = None
        self.prev_ref_v = np.zeros(6)
        self.hist = [np.zeros(6) for _ in range(max(LAGS) + 1)]

    def step(self, ref, goal):
        # Plan only: the goal is ignored on purpose. The goal moves when the arm gives way, so a model that
        # reads it feeds its own give-way back into its "expected" torque (run 060241: 7 deg phantom jump
        # on the elbow). The goal columns are kept (equal to the plan) so the feature layout is unchanged.
        ref = np.asarray(ref, float)
        goal = ref
        ref_v = np.zeros(6) if self.prev_ref is None else (ref - self.prev_ref) / DT
        goal_v = np.zeros(6) if self.prev_goal is None else (goal - self.prev_goal) / DT
        ref_a = (ref_v - self.prev_ref_v) / DT
        self.prev_ref, self.prev_goal, self.prev_ref_v = ref, goal, ref_v
        self.hist = [goal_v] + self.hist[:-1]
        grav = self.g.torque(goal)
        lagged = np.concatenate([self.hist[k][:5] for k in LAGS])
        return np.concatenate([goal[:5], goal[:5] - ref[:5], ref_v[:5], np.tanh(ref_v[:5] / 0.02), ref_a[:5],
                               goal_v[:5], np.tanh(goal_v[:5] / 0.02), grav[:5], lagged, [self.servo_p]])


def compile_trees(models):
    """Pack the boosted trees of all joints into flat numpy arrays (fast at 50 Hz, no scikit-learn needed)."""
    trees, joint, base = [], [], []
    for i, m in enumerate(models):
        base.append(float(np.ravel(m._baseline_prediction)[0]))
        for pred in m._predictors:
            trees.append(pred[0].nodes)
            joint.append(i)
    T, N = len(trees), max(len(t) for t in trees)
    arr = {k: np.zeros((T, N), dt) for k, dt in (("feat", np.int32), ("thr", float), ("left", np.int32),
                                                    ("right", np.int32), ("leaf", bool), ("value", float),
                                                    ("nan_left", bool))}
    for t, nodes in enumerate(trees):
        n = len(nodes)
        arr["feat"][t, :n] = nodes["feature_idx"]
        arr["thr"][t, :n] = nodes["num_threshold"]
        arr["left"][t, :n] = nodes["left"]
        arr["right"][t, :n] = nodes["right"]
        arr["leaf"][t, :n] = nodes["is_leaf"]
        arr["value"][t, :n] = nodes["value"]
        arr["nan_left"][t, :n] = nodes["missing_go_to_left"]
    arr["joint"] = np.array(joint, np.int32)
    arr["base"] = np.array(base)
    return arr


class NoiseModel:
    """Live use: expected servo torque (N m, 6 joints) with nobody touching, from the plan and last goal.
    Runs the trees with plain numpy (well under 1 ms per step)."""

    def __init__(self, path=OUT_NPZ, servo_p=8):
        z = np.load(path)
        self.a = {k: z[k] for k in z.files}
        self.rows = np.arange(len(self.a["joint"]))
        self.fb = FeatureBuilder(servo_p)

    def predict(self, f):
        a, rows = self.a, self.rows
        node = np.zeros(len(rows), np.int32)
        for _ in range(64):
            leaf = a["leaf"][rows, node]
            if leaf.all():
                break
            x = f[a["feat"][rows, node]]
            go_left = np.where(np.isnan(x), a["nan_left"][rows, node], x <= a["thr"][rows, node])
            nxt = np.where(go_left, a["left"][rows, node], a["right"][rows, node])
            node = np.where(leaf, node, nxt)
        out = np.zeros(6)
        out[:5] = a["base"] + np.bincount(a["joint"], a["value"][rows, node], minlength=5)[:5]
        return out

    def expected(self, ref, prev_goal):
        return self.predict(self.fb.step(ref, prev_goal))


def load_run(path):
    import pandas as pd
    d = pd.read_csv(path)
    # servo P was the factory 16 only in the first two real runs; 8 (softened) from run 4 (05:20) on
    servo_p = 16 if ("_0446" in path.name or "_0510" in path.name) else 8
    ref = np.radians(d[[f"dance_{j}" for j in J]].values)
    goal = np.radians(d[[f"goal_{j}" for j in J]].values)
    # Causal: when the load of step k is read, the goal of step k is not computed yet; the newest goal the
    # controller knows is the one from step k-1. Train on exactly that.
    goal = np.vstack([goal[:1], goal[:-1]])
    load = d[[f"load_{j}" for j in J]].values.astype(float)
    x = d[[f"x_{j}" for j in J]].abs().values
    fb = FeatureBuilder(servo_p)
    X = np.array([fb.step(r, g) for r, g in zip(ref, goal)])
    p = PRESETS["my_arm"]
    servo_tau = p.load_sign * load / 1000 * p.arr("tau_full_duty")
    # hands-off: no give-way above 1 deg anywhere within +-1 s
    quiet = np.convolve((x[:, :5].max(1) > 1.0).astype(float), np.ones(100), "same") == 0
    quiet[:20] = False
    return X, servo_tau, quiet, fb


def physics_expected(X, i):
    """What the current hand-built controller expects (gravity + friction + back-EMF), for comparison."""
    c = AdmittanceConfig()
    grav, ref_v = X[:, 35 + i], X[:, 10 + i]
    return grav + c.friction[i] * np.tanh(ref_v / np.radians(3)) + c.k_emf[i] * ref_v


def lowpass(x, hz=5.0):
    a = 1 - np.exp(-2 * np.pi * hz * DT)
    y = np.zeros_like(x)
    for k in range(1, len(x)):
        y[k] = y[k - 1] + a * (x[k] - y[k - 1])
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    from sklearn.ensemble import HistGradientBoostingRegressor

    runs = [load_run(Path(p)) for p in a.logs]
    # hold out the last 30 % of every run (time-contiguous, so no leakage between neighbouring samples)
    tr_X, tr_y, te = [], [], []
    for X, y, q, _ in runs:
        n = len(X)
        cut = int(0.7 * n)
        m_tr = q.copy(); m_tr[cut:] = False
        m_te = q.copy(); m_te[:cut] = False
        tr_X.append(X[m_tr]); tr_y.append(y[m_tr])
        te.append((X, y, m_te))
    Xtr, ytr = np.vstack(tr_X), np.vstack(tr_y)
    print(f"training samples (hands-off): {len(Xtr)}, runs: {len(runs)}")
    models, p99s = [], []
    print("joint           leftover 'push' with nobody touching, p99 of 5 Hz filtered (N m), held-out data")
    print("                 physics model   learned filter   reduction")
    for i in range(5):
        mdl = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                            l2_regularization=1.0, random_state=0)
        mdl.fit(Xtr, ytr[:, i])
        models.append(mdl)
        before, after = [], []
        for X, y, m in te:
            phys = lowpass(physics_expected(X, i) - y[:, i])
            learn = lowpass(mdl.predict(X) - y[:, i])
            before.append(phys[m]); after.append(learn[m])
        b, f = np.concatenate(before), np.concatenate(after)
        pb, pf = np.percentile(np.abs(b - np.median(b)), 99), np.percentile(np.abs(f - np.median(f)), 99)
        p99s.append(pf)
        print(f"{J[i]:15s}  {pb:13.3f}   {pf:14.3f}   {pb / max(pf, 1e-9):6.1f}x")
    if a.save:
        OUT.write_bytes(pickle.dumps({"models": models, "lags": LAGS, "trained_on": [Path(p).name for p in a.logs]}))
        # noise_p99: held-out leftover over whole dances; dance_push.py never sets a dead zone below it
        np.savez(OUT_NPZ, **compile_trees(models), noise_p99=np.array(p99s))
        nm = NoiseModel(OUT_NPZ)  # check the compiled copy gives the same answers
        Xc = np.vstack([r[0][:200] for r in runs])
        err = max(abs(nm.predict(x)[i] - models[i].predict(x[None])[0]) for x in Xc[::10] for i in range(5))
        print(f"wrote {OUT_NPZ} (compiled trees, max difference to scikit-learn {err:.2e})")


if __name__ == "__main__":
    main()
