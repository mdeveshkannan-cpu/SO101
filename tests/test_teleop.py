import numpy as np

from so101_sim.hand import landmarks_to_obs
from so101_sim.ik import ArmIK
from so101_sim.teleop import GripperSwitch, HandObs, HandTeleop, OneEuro


def test_ik_reaches_table_points_pointing_down():
    ik = ArmIK()
    for p in ([0.20, 0.0, 0.016], [0.22, 0.10, 0.016], [0.22, -0.15, 0.06], [0.28, 0.05, 0.03]):
        for _ in range(6):
            q, info = ik.solve(p)
        assert info["pos_err"] < 0.002, (p, info)
        assert info["pitch_err_deg"] < 3, (p, info)
        assert np.all(q[:4] >= ik.lo - 1e-9) and np.all(q[:4] <= ik.hi + 1e-9)


def test_ik_high_target_tilts_but_tracks_position():
    ik = ArmIK()
    for _ in range(8):
        q, info = ik.solve([0.22, 0.0, 0.18], pitch=-0.9)
    assert info["pos_err"] < 0.003


def test_one_euro_smooths_noise():
    f = OneEuro(1.0, 0.0)
    rng = np.random.default_rng(0)
    out = [f(np.array([1.0 + rng.normal(0, 0.01)]), t * 0.033)[0] for t in range(200)]
    assert np.std(out[100:]) < 0.004


def test_gripper_switch_hysteresis():
    g = GripperSwitch(1.25, 1.55, hold_frames=3)
    seq = [2.0] * 5 + [1.4] * 5 + [1.0] * 5 + [1.4] * 5 + [1.9] * 5
    states = [g(x) for x in seq]
    assert states[9] is False          # 1.4 is between thresholds: stays open
    assert states[14] is True          # fist closes it (after 3 frames)
    assert states[19] is True          # 1.4 again: stays closed
    assert states[24] is False         # open hand opens


def test_landmarks_to_obs_open_vs_fist():
    # flat open hand: fingertips far from the wrist
    wrist = np.array([0.5, 0.8])
    pts = np.tile(wrist, (21, 1)).astype(float)
    pts[5], pts[9], pts[13], pts[17] = [0.45, 0.65], [0.5, 0.64], [0.54, 0.65], [0.58, 0.67]
    pts[[8, 12, 16, 20]] = [[0.43, 0.45], [0.5, 0.43], [0.56, 0.45], [0.61, 0.5]]
    pts[4] = [0.36, 0.62]
    open_obs = landmarks_to_obs(pts, 0.0, 640, 480)
    fist = pts.copy()
    fist[[8, 12, 16, 20]] = [[0.46, 0.7], [0.5, 0.7], [0.54, 0.7], [0.57, 0.71]]
    fist[4] = [0.47, 0.68]
    fist_obs = landmarks_to_obs(fist, 0.0, 640, 480)
    assert open_obs.openness > 1.55 > 1.25 > fist_obs.openness


def test_teleop_no_jump_on_first_frame_and_follows():
    tele = HandTeleop()
    q0 = tele.s.q_goal.copy()
    t0 = tele.s.target.copy()
    tele.update(HandObs(0.0, 0.8, 0.2, 0.3, 1.0, 2.0), 0.0)   # far from centre: must not jump
    assert np.allclose(tele.s.target, t0, atol=1e-6)
    assert np.allclose(tele.s.q_goal, q0, atol=0.05)
    for k in range(1, 90):                                     # hand moves left by 0.15 image widths
        tele.update(HandObs(k * 0.033, 0.65, 0.2, 0.3, 1.0, 2.0), k * 0.033)
    assert tele.s.target[1] > t0[1] + 0.03                     # gripper moved to robot +y (left)


def test_teleop_workspace_clamp_keeps_off_table():
    tele = HandTeleop()
    tele.update(HandObs(0.0, 0.5, 0.5, 0.12, 0.0, 2.0), 0.0)
    for k in range(1, 120):                                    # hand way down
        tele.update(HandObs(k * 0.033, 0.5, 1.5, 0.12, 0.0, 2.0), k * 0.033)
    assert tele.s.target[2] >= tele.cfg.z_range[0] - 1e-9


def _rot(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def test_palm_roll_3d_tracks_doorknob_turn():
    from so101_sim.hand import palm_roll_3d
    # hand pointing up (image -y), palm facing the camera
    w = np.zeros((21, 3))
    w[0] = [0, 0.05, 0]
    w[9] = [0, -0.04, 0]
    w[5] = [-0.03, -0.035, 0]
    w[17] = [0.03, -0.03, 0]
    axis = w[9] - w[0]
    base = palm_roll_3d(w)
    for deg in (30, 60, 90, 120):
        r = (_rot(axis, np.radians(deg)) @ w.T).T
        d = (palm_roll_3d(r) - base + np.pi) % (2 * np.pi) - np.pi
        assert abs(abs(np.degrees(d)) - deg) < 1.0, deg


def test_both_hands_up_sends_arm_home_smoothly_then_hand_takes_over():
    tele = HandTeleop()
    home = np.array(tele.cfg.start_target)
    t = 0.0
    tele.update(HandObs(t, 0.5, 0.5, 0.12, 0.0, 2.0), t)
    for _ in range(150):                                   # drive the arm away (hand right + down)
        t += 0.033
        tele.update(HandObs(t, 0.25, 0.65, 0.12, 0.0, 1.0), t)   # fist: gripper closed
    assert np.linalg.norm(tele.s.cmd - home) > 0.05 and tele.s.gripper_closed
    tips = []
    for _ in range(150):                                   # both hands up for 5 s
        t += 0.033
        h = HandObs(t, 0.3, 0.2, 0.12, 0.0, 2.0, n_hands=2, both_up=True)
        q = tele.update(h, t)
        tips.append(tele.ik.fk(q[:4], q[4])[0])
    assert tele.s.homing and not tele.s.gripper_closed
    assert np.linalg.norm(tele.s.cmd - home) < 0.005
    sp = np.linalg.norm(np.diff(tips, axis=0), axis=1) / 0.033
    assert sp.max() <= tele.cfg.max_speed * 1.05           # homing obeys the speed cap
    before = tele.s.cmd.copy()
    t += 0.033
    tele.update(HandObs(t, 0.9, 0.9, 0.2, 0.5, 2.0), t)  # one hand back, somewhere else: no jump
    assert not tele.s.homing
    assert np.linalg.norm(tele.s.cmd - before) < 0.01


def test_both_hands_up_detector():
    from so101_sim.hand import both_hands_up
    up = np.full((21, 2), 0.3)
    up[0] = [0.3, 0.4]
    up[9] = [0.3, 0.25]
    down = up.copy()
    down[:, 1] += 0.4
    assert both_hands_up([up, up + [0.4, 0]])
    assert not both_hands_up([up])
    assert not both_hands_up([up, down])


def test_small_wobble_keeps_arm_still_big_move_follows():
    tele = HandTeleop()
    rng = np.random.default_rng(0)
    t = 0.0
    tele.update(HandObs(t, 0.5, 0.5, 0.12, 0.0, 2.0), t)
    start = tele.s.cmd.copy()
    for _ in range(150):                       # 5 s of wobble, +-1 cm at the gripper
        t += 0.033
        tele.update(HandObs(t, 0.5 + rng.normal(0, 0.012), 0.5 + rng.normal(0, 0.015), 0.12, 0.0, 2.0), t)
    assert np.linalg.norm(tele.s.cmd - start) < 0.004
    for _ in range(150):                       # a real move: 0.2 image widths = 9 cm
        t += 0.033
        tele.update(HandObs(t, 0.3, 0.5, 0.12, 0.0, 2.0), t)
    assert tele.s.cmd[1] - start[1] > 0.07                     # follows fully, no 1.5 cm lag left


def test_closing_fist_does_not_move_arm():
    tele = HandTeleop()
    t = 0.0
    tele.update(HandObs(t, 0.5, 0.5, 0.12, 0.0, 2.0), t)
    for _ in range(30):
        t += 0.033
        tele.update(HandObs(t, 0.5, 0.5, 0.12, 0.0, 2.0), t)
    start = tele.s.cmd.copy()
    for k in range(10):                        # fist closes over 0.3 s; palm centre drops 3 cm, size shrinks
        t += 0.033
        a = (k + 1) / 10
        tele.update(HandObs(t, 0.5, 0.5 + 0.08 * a, 0.12 * (1 - 0.1 * a), 0.0, 2.0 - 1.1 * a), t)
    for _ in range(15):
        t += 0.033
        tele.update(HandObs(t, 0.5, 0.58, 0.108, 0.0, 0.9), t)
    assert tele.s.gripper_closed
    assert np.linalg.norm(tele.s.cmd - start) < 0.01


def test_hand_lost_goes_home_slowly():
    from so101_sim.teleop import HandObs, HandTeleop, TeleopConfig
    tele = HandTeleop(TeleopConfig())
    t = 0.0
    for k in range(60):                      # hand moves the target away from home
        t += 0.02
        tele.update(HandObs(t, 0.5 + 0.004 * k, 0.5, 0.18, 0.0, 2.0, 0.9), t)
    moved = tele.s.target.copy()
    assert np.linalg.norm(moved - np.array(tele.cfg.start_target)) > 0.02
    for _ in range(int(2.0 / 0.02)):         # 2 s without a hand: hold where it is
        t += 0.02
        tele.update(None, t)
    assert not tele.s.homing
    for _ in range(int(2.0 / 0.02)):         # past 3 s: go home, still speed-capped
        t += 0.02
        prev = tele.s.cmd.copy()
        tele.update(None, t)
        assert np.linalg.norm(tele.s.cmd - prev) <= tele.cfg.max_speed * 0.02 * 1.05
    assert tele.s.homing


def test_lead_reduces_lag_and_keeps_caps():
    from so101_sim.teleop import HandObs, HandTeleop, TeleopConfig
    lags = []
    for lead in (0.0, 0.25):
        tele = HandTeleop(TeleopConfig(lead_s=lead, still_radius=0.0))
        t, lag = 0.0, []
        for k in range(400):
            t += 0.02
            u = 0.5 + 0.15 * np.sin(2 * np.pi * 0.25 * t)
            prev = tele.s.cmd.copy()
            tele.update(HandObs(t, u, 0.5, 0.18, 0.0, 2.0, 0.9), t)
            assert np.linalg.norm(tele.s.cmd - prev) <= tele.cfg.max_speed * 0.02 * 1.05
            if k > 100:
                lag.append(np.linalg.norm(tele.s.cmd - tele.s.target))
        lags.append(np.mean(lag))
    assert lags[1] < lags[0]


def test_clutch_pause_holds_still_away_from_home():
    tele = HandTeleop()
    dt, t = 0.02, 0.0
    for k in range(300):                     # 6 s: drive well away from home and settle there
        t = k * dt
        tele.update(HandObs(t, 0.5 + 0.25 * min(1.0, t / 2), 0.5, 0.18, 0.0, 1.8), t)
    tele.set_clutch(True)
    q0 = tele.s.q_goal.copy()
    tip0 = tele.ik.fk(q0[:4], q0[4])[0]
    assert np.linalg.norm(tip0 - np.array(tele.cfg.start_target)) > 0.05
    for k in range(500):                     # paused 10 s, hand in view then gone
        t += dt
        h = HandObs(t, 0.3, 0.3, 0.18, 0.0, 1.8) if k < 250 else None
        q = tele.update(h, t)
        assert not tele.s.homing
        assert np.linalg.norm(tele.ik.fk(q[:4], q[4])[0] - tip0) < 0.005
