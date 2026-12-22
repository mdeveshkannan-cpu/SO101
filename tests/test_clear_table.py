import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_sim.detector import clean
from so101_sim.table_map import common_outline, find_grips, inside, triangulate, workspace_from_markers


def rect(cx, cy, w, h, yaw=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    p = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2
    return p @ np.array([[c, s], [-s, c]]) + (cx, cy)


def test_grips_across_the_narrow_side():
    yaw = 0.6
    g = find_grips(rect(0.24, 0, 0.03, 0.10, yaw), [], 0.118)[0]
    assert abs(math.sin(g["phi"] - yaw)) < 0.2
    assert abs(g["width"] - 0.03) < 0.006
    assert np.linalg.norm(g["xy"] - (0.24, 0)) < 0.01


def test_neighbour_blocks_that_side():
    a, b = rect(0.24, 0, 0.03, 0.03), rect(0.24, 0.035, 0.03, 0.03)     # 5 mm apart along y
    g = find_grips(a, [b], 0.118)
    assert g and all(abs(math.cos(k["phi"])) > 0.7 for k in g[:3])       # closes along x
    walls = [rect(0.24 + dx, dy, 0.03, 0.03) for dx in (-.034, 0, .034) for dy in (-.034, 0, .034) if dx or dy]
    assert not find_grips(a, walls, 0.118)


def test_too_wide():
    assert not find_grips(rect(0.24, 0, 0.12, 0.13), [], 0.118)


def test_height_from_two_views():
    p = np.array([0.24, 0.01, 0.035])
    rays = [(o, (p - o) / np.linalg.norm(p - o)) for o in (np.array([0.21, 0.04, 0.17]), np.array([0.21, -0.03, 0.17]))]
    x, miss = triangulate(rays)
    assert np.allclose(x, p, atol=1e-6) and miss < 1e-6


def test_workspace():
    m = {0: np.array([.18, -.1, 0]), 1: np.array([.28, -.1, 0]), 2: np.array([.28, .1, 0]), 3: np.array([.18, .1, 0])}
    poly = workspace_from_markers(m)
    assert inside(poly, (.23, 0)) and not inside(poly, (.23, .15))
    assert workspace_from_markers({0: m[0], 1: m[1]}) is None


def test_clean_drops_jaws_and_doubles():
    jaw = np.zeros((480, 640), np.uint8)
    jaw[330:, 100:300] = 1
    a, b = np.zeros_like(jaw), np.zeros_like(jaw)
    a[100:200, 300:400] = 1
    b[102:200, 300:398] = 1
    d = clean([{"name": n, "score": s, "mask": m} for n, s, m in (("arm", .9, jaw), ("mug", .5, a), ("cup", .4, b))], jaw)
    assert [x["name"] for x in d] == ["mug"]


def test_common_outline():
    o = common_outline(rect(0.24, 0.005, 0.03, 0.04), rect(0.24, -0.005, 0.03, 0.04))
    assert np.allclose(np.ptp(o, 0), (0.03, 0.03), atol=0.005)
    far = rect(0.24, 0.1, 0.03, 0.03)
    assert common_outline(rect(0.24, 0, 0.03, 0.03), far).max() < 0.26      # no overlap: keeps the first


def test_teal_jaws_are_masked_but_blue_item_is_not():
    import cv2
    from so101_sim.detector import arm_mask
    hsv = np.full((480, 640, 3), (0, 0, 190), np.uint8)
    hsv[330:480, 330:460] = (95, 230, 95)       # jaw, reaches the lower edge
    hsv[150:200, 140:200] = (105, 227, 141)     # blue battery
    hsv[50:120, 400:480] = (95, 230, 95)        # teal item away from the jaws
    m = arm_mask(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
    assert m[400, 400] and not m[175, 170] and not m[80, 440]


def test_taught_name_is_kept_and_forgotten(tmp_path):
    from so101_sim.detector import Taught
    img = np.full((480, 640, 3), 200, np.uint8)
    img[100:160, 100:200] = (200, 60, 20)
    img[300:360, 300:400] = (20, 20, 220)
    rng = np.random.default_rng(0)
    va, vb = rng.normal(size=47), rng.normal(size=47)

    def dets():
        out = []
        for (y, x), v in (((100, 100), va), ((300, 300), vb)):
            m = np.zeros((480, 640), np.uint8)
            m[y:y + 60, x:x + 100] = 1
            out.append({"name": "glue stick", "score": 0.5, "mask": m, "vec": v})
        return out
    t = Taught(tmp_path / "items.json")
    t.teach(lambda im: [], img, dets()[0], "battery")
    t = Taught(tmp_path / "items.json")
    assert [d["name"] for d in t.name(img, dets())] == ["battery", "glue stick"]
    t.forget("battery")
    assert [d["name"] for d in Taught(tmp_path / "items.json").name(img, dets())] == ["glue stick"] * 2
