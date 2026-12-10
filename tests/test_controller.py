import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_sim import PRESETS, SO101Sim  # noqa: E402
from so101_sim.controller import PushAdmittance  # noqa: E402

HOME = np.radians([0, -20, 0, 60, 0, 0])


def run(push, T, compliant=True):
    p = PRESETS["my_arm"]
    sim = SO101Sim(p, seed=0)
    sim.reset(HOME)
    for _ in range(50):
        sim.command(HOME)
        sim.step(0.02)
    c = PushAdmittance(HOME, p.arr("tau_full_duty"), load_sign=p.load_sign)
    out = []
    for k in range(int(T / 0.02)):
        sim.clear_push()
        f = push(k * 0.02)
        if f is not None:
            sim.push("gripper", f, sim.site_pos())
        goal = c.update(sim.read().q, sim.read_registers()["Present_Load"]) if compliant else HOME
        sim.command(goal)
        sim.step(0.02)
        out.append(sim.read().q.copy())
    return np.array(out)


def test_no_push_no_drift():
    q = run(lambda t: None, 5.0)
    assert np.degrees(np.abs(q[-1] - q[0])).max() < 1.0


def test_push_yields_more_than_stiff_and_returns():
    push = lambda t: [0, 3.0, 0] if 0.5 <= t < 2.5 else None  # noqa: E731
    qc, qs = run(push, 8.0), run(push, 8.0, compliant=False)
    k = int(2.5 / 0.02)
    assert abs(np.degrees(qc[k, 0] - HOME[0])) > 3 * abs(np.degrees(qs[k, 0] - HOME[0]))
    assert abs(np.degrees(qc[-1, 0] - HOME[0])) < 1.5  # back home after release
