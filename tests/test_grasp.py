"""Self-taught grasping: world, servo-load label, grasp-map geometry."""

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "glfw")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

torch = pytest.importorskip("torch")

from so101_sim.grasp_net import N_ROT, GraspPredictor  # noqa: E402
from so101_sim.grasp_world import GraspWorld, ObjSpec  # noqa: E402


@pytest.fixture(scope="module")
def world():
    return GraspWorld(seed=0, render=False)


def _yaw(w):
    q = w.d.xquat[w.obj_body[w.active]]
    return 2 * math.atan2(q[3], q[0])


def test_good_grasp_is_labelled_success_by_servo_load(world):
    world.new_object(ObjSpec("box", np.array([0.015, 0.035, 0.016])))
    p = world.obj_pos()
    r = world.attempt(p[:2], _yaw(world))          # jaws across the short side
    assert r.success and r.truth and r.safe
    assert r.load > 300


def test_miss_is_labelled_failure(world):
    world.new_object(ObjSpec("box", np.array([0.015, 0.035, 0.016])))
    p = world.obj_pos()
    away = p[:2] + np.array([0.0, 0.06]) * np.sign(-p[1] + 1e-9)
    r = world.attempt(away, 0.0)
    assert not r.success and not r.truth and r.safe
    assert r.load < 100


def test_too_wide_grasp_fails_safely(world):
    world.new_object(ObjSpec("box", np.array([0.015, 0.04, 0.016])))   # 80 mm long, jaws open 55 mm
    p = world.obj_pos()
    r = world.attempt(p[:2], _yaw(world) + math.pi / 2)                  # jaws along the long side
    assert not r.success and r.safe


def test_predicted_map_matches_training_lookup():
    net = GraspPredictor(width=8)
    net.net.eval()
    img = (np.random.default_rng(0).random((120, 160, 3)) * 255).astype(np.uint8)
    q = net.predict(img)
    ks, uv = np.array([0, 5, 11]), np.array([[80, 60], [20, 100], [150, 15]])
    with torch.no_grad():
        p = torch.sigmoid(net._logits_at([img] * 3, ks, uv, train_aug=False)).numpy()
    np.testing.assert_allclose(p, [q[k, v, u] for k, (u, v) in zip(ks, uv)], atol=1e-5)
    assert q.shape == (N_ROT, 120, 160)


def test_pixel_table_round_trip():
    w = GraspWorld(seed=1, render=False)
    for xyz in ([0.21, 0.0, 0.02], [0.18, 0.06, 0.02], [0.25, -0.08, 0.02]):
        uv = w.table_to_pixel(xyz)
        back = w.pixel_to_table(*uv, z_plane=0.02)
        np.testing.assert_allclose(back, xyz, atol=1e-6)


def test_clutter_scene_objects_on_mat_and_not_overlapping():
    w = GraspWorld(seed=3, render=False)
    for _ in range(5):
        w.new_scene(4)
        assert 1 <= len(w.actives) <= 4
        assert w.obj_on_mat()
        for i, n in enumerate(w.actives):
            assert not w._touching(n, w.actives[:i] + w.actives[i + 1:])
