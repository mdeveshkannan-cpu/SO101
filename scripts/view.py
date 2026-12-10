"""Interactive viewer: the arm holds a pose and you push it with the mouse.

    python scripts/view.py                     # hold the home pose
    python scripts/view.py --pose reach        # arm stretched forward
    python scripts/view.py --preset isaac_9064

In the MuJoCo window: double-click a link to select it, then Ctrl + right-drag
to push it (Ctrl + left-drag twists). The terminal prints Present_Load per
joint, which is the signal the push-reaction controller will use.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_sim import JOINTS, SO101Sim  # noqa: E402

POSES = {"home": np.zeros(6), "reach": np.array([0, 1.0, -1.0, 0, 0, 0])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="my_arm")
    ap.add_argument("--pose", default="home", choices=list(POSES))
    args = ap.parse_args()

    sim = SO101Sim(args.preset)
    pose = POSES[args.pose]
    sim.reset(pose)
    dt = 0.02
    print("joint order:", ", ".join(JOINTS))
    with mujoco.viewer.launch_passive(sim.m, sim.d) as v:
        next_t, last_print = time.perf_counter(), 0.0
        while v.is_running():
            sim.command(pose)
            sim.step(dt)
            v.sync()  # also applies your mouse push to the model
            if sim.d.time - last_print > 0.25:
                r = sim.read_registers()
                print("load", np.array2string(r["Present_Load"], formatter={"int": "{:5d}".format}),
                      "  deg", np.array2string(np.degrees(sim.read().q), precision=1, suppress_small=True), end="\r")
                last_print = sim.d.time
            next_t += dt
            time.sleep(max(0.0, next_t - time.perf_counter()))


if __name__ == "__main__":
    main()
