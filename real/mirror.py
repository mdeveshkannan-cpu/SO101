"""Show the real arm's pose in MuJoCo, live. Read-only: never enables torque or writes registers.

    python real\\mirror.py                    # auto-detect port
    python real\\mirror.py --port COM11
    python real\\mirror.py --map real\\joint_map.json

Move the arm by hand (torque is off) and the sim arm follows.
The tick->angle map is a first guess: angle = sign * (ticks - zero) * 2*pi/4096,
with zero = 2048 and sign = +1 for every joint. If a sim joint turns the wrong way or
sits at the wrong angle, edit joint_map.json (written on first run) and restart.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real"))
from probe import IDS, JOINTS, LIVE, Bus, decode, find_port  # noqa: E402

DEFAULT_MAP = {j: {"zero_tick": 2048, "sign": 1} for j in JOINTS}


def ticks_to_rad(ticks, jmap):
    return np.array([jmap[j]["sign"] * (t - jmap[j]["zero_tick"]) * 2 * np.pi / 4096
                     for j, t in zip(JOINTS, ticks)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--map", default=str(ROOT / "real" / "joint_map.json"))
    ap.add_argument("--once", action="store_true", help="read one pose, print it, save a snapshot, exit")
    a = ap.parse_args()

    mp = Path(a.map)
    if not mp.exists():
        mp.write_text(json.dumps(DEFAULT_MAP, indent=2))
    jmap = json.loads(mp.read_text())

    port = a.port or find_port()
    bus = Bus(port)
    present = [i for i in IDS if bus.ping(i)]
    if present != IDS:
        print(f"WARNING: only servos {present} answer; missing joints stay at 0 in the sim")

    m = mujoco.MjModel.from_xml_path(str(ROOT / "model" / "scene.xml"))
    d = mujoco.MjData(m)
    qadr = [m.jnt_qposadr[m.joint(j).id] for j in JOINTS]
    lo, hi = m.jnt_range[[m.joint(j).id for j in JOINTS]].T

    def read_ticks():
        ticks = []
        for i in IDS:
            if i in present:
                ticks.append(decode(bus.read_block(i, 56, 15), 56, LIVE["Present_Position"]))
            else:
                ticks.append(jmap[JOINTS[i - 1]]["zero_tick"])
        return np.array(ticks)

    def show(ticks):
        q = ticks_to_rad(ticks, jmap)
        d.qpos[qadr] = q
        mujoco.mj_forward(m, d)  # kinematics only, no physics
        return q

    ticks = read_ticks()
    q = show(ticks)
    print("joint            ticks    angle(deg)   sim range(deg)")
    for j, t, qq, l, h in zip(JOINTS, ticks, np.degrees(q), np.degrees(lo), np.degrees(hi)):
        flag = "  <-- outside sim range" if not (l - 1 <= qq <= h + 1) else ""
        print(f"{j:<15} {t:6d}   {qq:+8.1f}     [{l:+.0f}, {h:+.0f}]{flag}")

    if a.once:
        try:
            m.vis.global_.offwidth, m.vis.global_.offheight = 800, 600
            r = mujoco.Renderer(m, 600, 800)
            cam = mujoco.MjvCamera()
            cam.azimuth, cam.elevation, cam.distance = 120, -20, 0.8
            cam.lookat[:] = [0.15, 0, 0.15]
            r.update_scene(d, cam)
            from PIL import Image
            out = ROOT / "results" / "real_pose.png"
            out.parent.mkdir(exist_ok=True)
            Image.fromarray(r.render()).save(out)
            print("saved", out)
        except Exception as e:  # rendering is optional
            print("snapshot skipped:", e)
        json.dump({"ticks": ticks.tolist(), "deg": np.degrees(q).round(2).tolist()},
                  open(ROOT / "results" / "real_pose.json", "w"), indent=2)
        bus.close()
        return

    sel = {"j": JOINTS.index("shoulder_lift")}
    step_ticks = round(4096 / 360)  # about 1 degree

    def on_key(key):
        j = JOINTS[sel["j"]]
        if key == ord(","):
            sel["j"] = (sel["j"] - 1) % len(JOINTS)
        elif key == ord("."):
            sel["j"] = (sel["j"] + 1) % len(JOINTS)
        elif key in (ord("-"), ord("=")):
            # Raising zero_tick lowers the angle for sign +1, so flip the step to match the key.
            delta = step_ticks if key == ord("-") else -step_ticks
            jmap[j]["zero_tick"] += delta * jmap[j]["sign"]
            mp.write_text(json.dumps(jmap, indent=2))
        else:
            return
        jj = JOINTS[sel["j"]]
        print(f"\nselected {jj}: zero_tick {jmap[jj]['zero_tick']} (saved)")

    print("\nViewer open. Move the arm by hand; close the window to stop.")
    print("Keys: , . select joint   - = nudge 1 degree   (selected: shoulder_lift)")
    with mujoco.viewer.launch_passive(m, d, key_callback=on_key) as v:
        while v.is_running():
            ticks = read_ticks()
            q = show(ticks)
            v.sync()
            print("deg " + "  ".join(f"{j[:6]} {x:+6.1f}" for j, x in zip(JOINTS, np.degrees(q))), end="\r")
            time.sleep(1 / 30)
    bus.close()


if __name__ == "__main__":
    main()
