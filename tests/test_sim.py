import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_sim import PRESETS, SO101Sim  # noqa: E402
from so101_sim.params import ServoParams  # noqa: E402
from so101_sim.servo import STS3215  # noqa: E402

REACH = np.array([0, 1.0, -1.0, 0, 0, 0])


def hold(sim, pose, T):
    for _ in range(int(T / 0.02)):
        sim.command(pose)
        sim.step(0.02)
    return sim.read()


def test_setpoint_profile_respects_speed_limit():
    s = STS3215(ServoParams(v_max=[1.0] * 6, a_max=[0.0] * 6))
    s.reset(np.zeros(6))
    for _ in range(100):  # 0.1 s
        s.step(np.ones(6), np.zeros(6), np.zeros(6), 0.001)
    assert np.allclose(s.setpoint, 0.1, atol=1e-6)


def test_torque_never_exceeds_current_limit():
    s = STS3215(ServoParams(tau_limit=[2.0] * 6))
    s.reset(np.zeros(6))
    s.step(np.full(6, 1.0), np.zeros(6), np.zeros(6), 0.002)
    assert np.all(np.abs(s.torque) <= 2.0 + 1e-9)
    assert np.all(s.duty <= 1.0)


@pytest.mark.parametrize("preset", ["default_12v", "menagerie_368", "isaac_9064"])
def test_gravity_sag_matches_real_arm_range(preset):
    """Real 12 V arms sag 1.8-2.6 deg under load; the stiff stock model sags ~0.05."""
    sim = SO101Sim(preset)
    sim.reset(REACH)
    st = hold(sim, REACH, 2.0)
    sag = np.degrees(abs(REACH[1] - st.q[1]))
    assert 1.5 < sag < 3.0


def test_torque_off_lets_arm_fall():
    sim = SO101Sim("default_12v")
    sim.reset(REACH)
    sim.set_torque(False)
    st = hold(sim, REACH, 1.0)
    assert abs(st.q[1] - REACH[1]) > 0.3
    assert np.all(np.abs(st.load) < 20)  # only noise left


def test_push_shows_up_in_present_load():
    sim = SO101Sim("default_12v")
    sim.reset(np.zeros(6))
    before = hold(sim, np.zeros(6), 0.5).load[0]
    sim.push("gripper", [0, 3.0, 0])
    during = hold(sim, np.zeros(6), 0.5).load[0]
    assert abs(during - before) > 50  # >5 % duty, well above the ~3-unit noise


def test_all_presets_load():
    for name in PRESETS:
        SO101Sim(name).step(0.1)
