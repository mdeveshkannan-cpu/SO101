"""Drive the SO-101 in MuJoCo with your hand (webcam + MediaPipe). Native Windows, no WSL/ROS.

    python scripts\\hand_teleop.py                  # webcam 0, pick-and-place table
    python scripts\\hand_teleop.py --camera 1       # another camera
    python scripts\\hand_teleop.py --scene empty    # just the arm
    python scripts\\hand_teleop.py --replay results\\hand_rec_XXXX.npz   # no camera: replay a recording
    python scripts\\hand_teleop.py --replay rec.npz --video out.mp4 # render instead of a window

A third window, "gripper camera", shows what the camera on the gripper sees (sim render of the
wrist camera mount). Green cross = where the jaws close; it also shows the height above the
table and OPEN / CLOSED / HOLDING.

Controls (click the camera window first so it gets the keys):
    SPACE   clutch: hold the arm still, move your hand, release (press again) to carry on
            (like lifting a mouse off the desk to re-centre it)
    R       start / stop recording your hand motion to results\\hand_rec_<time>.npz
            (those recordings train the smoothing in stage 2)
    H       arm goes home (same as raising BOTH hands for half a second)
    B       put the blocks back
    Q/ESC   quit

In the MuJoCo window: white dot = where your hand points, green dot = where the gripper is
being sent. The green dot chases the white one at most 12 cm/s with gentle acceleration, so
fast hand moves never become fast arm moves.

Hand -> arm:
    move hand left/right/up/down    -> gripper follows
    hand closer to / further from the camera -> gripper forward / back
    turn your hand like a doorknob  -> wrist roll (3D, works with the palm facing you or down)
    open hand -> gripper opens, fist -> gripper closes (the arm holds still while your hand
        opens/closes, so closing your fist doesn't knock the gripper off the block)
    small hand wobble (under 1.5 cm) doesn't move the arm at all
    raise BOTH hands (half a second) -> arm drives smoothly back home, gripper open.
        Lower one hand and show it again to take over from home.
The camera window shows "openness"; if open/close don't switch cleanly, set
--close-below / --open-above around the numbers you see for a fist and an open hand.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from so101_sim import SO101Sim  # noqa: E402
from so101_sim.teleop import HandObs, HandTeleop, TeleopConfig  # noqa: E402

SCENES = {"pick": ROOT / "model" / "pick_scene.xml", "empty": ROOT / "model" / "scene.xml"}
DT = 0.02  # 50 Hz, same as the real servo bus


def obs_to_row(o: HandObs | None, t):
    if o is None:
        return [t, np.nan, np.nan, np.nan, np.nan, np.nan, 0.0, 0.0]
    return [t, o.u, o.v, o.size, o.roll, o.openness, o.score, float(o.both_up)]


def row_to_obs(r):
    if np.isnan(r[1]):
        return None
    o = HandObs(float(r[0]), *map(float, r[1:7]))
    o.both_up = len(r) > 7 and r[7] > 0.5
    return o


def overlay(frame, tele: HandTeleop, obs, fps, recording):
    s = tele.s
    lines = [
        f"cam {fps:4.1f} fps   {'TRACKING' if s.tracking else 'no hand'}   {'CLUTCH' if s.clutch else ''}"
        f"   {'GOING HOME' if s.homing else ''}   {'HOLD STILL (grasp)' if s.frozen else ''}",
        f"openness {obs.openness:4.2f}  ->  gripper {'CLOSED' if s.gripper_closed else 'open'}" if obs else "",
        f"target x {s.target[0]*100:5.1f}  y {s.target[1]*100:5.1f}  z {s.target[2]*100:5.1f} cm"
        f"   roll {np.degrees(s.roll):5.0f} deg   ik err {s.ik_err*1000:4.1f} mm",
        "REC" if recording else "",
    ]
    for i, txt in enumerate(lines):
        if txt:
            cv2.putText(frame, txt, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(frame, txt, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 0, 255) if txt == "REC" else (255, 255, 255), 1)
    return frame


def make_teleop(a) -> HandTeleop:
    cfg = TeleopConfig()
    if not a.no_policy:
        from train_smooth import POLICY, load_policy
        if POLICY.exists():
            cfg = load_policy(cfg)
            print(f"smoothing from {POLICY.name}: max speed {cfg.max_speed:.3f} m/s, accel {cfg.max_accel:.2f} m/s^2")
    cfg.use_roll = not a.no_roll
    cfg.gain_roll = a.roll_gain
    cfg.max_gripper_speed = a.grip_speed
    cfg.still_radius = a.still
    cfg.max_speed = min(a.max_speed, cfg.max_speed)   # can only be lowered from the command line
    tele = HandTeleop(cfg)
    tele.grip.close_below, tele.grip.open_above = a.close_below, a.open_above
    return tele


def run_live(a):
    from so101_sim.hand import HandTracker
    import mujoco.viewer

    tele = make_teleop(a)
    sim = SO101Sim(a.preset, scene=SCENES[a.scene])
    sim.reset(tele.s.q_goal)
    tracker = HandTracker(camera=a.camera)
    wcam = None
    if not a.no_wrist_cam:
        try:
            from so101_sim.wristcam import WristCam
            wcam = WristCam(sim.m)
        except Exception as e:  # noqa: BLE001  (an OpenGL problem must not stop the teleop)
            print(f"gripper camera view off: {e}")
    rec, recording = [], False
    step_i = 0
    print(__doc__.split("Controls")[1])
    with mujoco.viewer.launch_passive(sim.m, sim.d) as viewer:
        viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 200, -30, 0.75
        viewer.cam.lookat[:] = [0.18, 0.0, 0.05]
        t0 = time.perf_counter()
        next_t = t0
        while viewer.is_running():
            t = time.perf_counter() - t0
            obs, frame = tracker.latest()
            q = tele.update(obs, t)
            sim.command(q)
            sim.step(DT)
            with viewer.lock():
                viewer.user_scn.ngeom = 0
                for pos, rgba in ((tele.s.target, (1, 1, 1, 0.5)), (tele.s.cmd, (0, 1, 0, 0.8))):
                    g = viewer.user_scn.geoms[viewer.user_scn.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, [0.008, 0, 0], np.asarray(pos, float),
                                        np.eye(3).flatten(), np.asarray(rgba, np.float32))
                    viewer.user_scn.ngeom += 1
            viewer.sync()
            if recording:
                rec.append(obs_to_row(obs, t))
            if frame is not None:
                cv2.imshow("hand (SPACE clutch, R record, B blocks, Q quit)",
                           overlay(frame, tele, obs, tracker.fps, recording))
            step_i += 1
            if wcam is not None and step_i % 2 == 0:          # 25 fps is plenty
                cv2.imshow("gripper camera", wcam.render(sim.d, tele.s.gripper_closed, tele.cfg.gripper_closed))
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord(" "):
                tele.set_clutch(not tele.s.clutch)
            if k == ord("h"):
                tele.go_home()
            if k == ord("b"):
                q_now = sim.read().q
                sim.reset(q_now)
                sim.command(q_now)
            if k == ord("r"):
                recording = not recording
                if not recording and rec:
                    out = ROOT / "results" / time.strftime("hand_rec_%Y%m%d_%H%M%S.npz")
                    np.savez(out, rows=np.array(rec), columns="t,u,v,size,roll,openness,score,both_up")
                    print(f"saved {len(rec)} samples ({rec[-1][0]-rec[0][0]:.0f} s) to {out}")
                    rec = []
            next_t += DT
            time.sleep(max(0.0, next_t - time.perf_counter()))
    tracker.close()
    cv2.destroyAllWindows()


def run_replay(a):
    rows = np.load(a.replay)["rows"]
    tele = make_teleop(a)
    sim = SO101Sim(a.preset, scene=SCENES[a.scene])
    sim.reset(tele.s.q_goal)
    renderer, cam, frames_dir = None, None, None
    wcam = None
    if a.video:
        renderer = mujoco.Renderer(sim.m, 480, 640)
        if not a.no_wrist_cam:
            from so101_sim.wristcam import WristCam
            wcam = WristCam(sim.m, 240, 180)
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = 200, -30, 0.7
        cam.lookat[:] = [0.18, -0.02, 0.05]
        frames = []
    t_end = rows[-1, 0]
    i, t, log = 0, rows[0, 0], []
    while t <= t_end:
        obs = None
        while i + 1 < len(rows) and rows[i + 1, 0] <= t:
            i += 1
        if rows[i, 0] <= t:
            obs = row_to_obs(rows[i])
        q = tele.update(obs, t)
        sim.command(q)
        sim.step(DT)
        log.append(np.concatenate([[t], tele.s.target, q, sim.read().q, sim.site_pos()]))
        if renderer is not None and len(log) % 2 == 0:   # 25 fps
            renderer.update_scene(sim.d, cam)
            img = renderer.render().copy()
            g = "CLOSED" if tele.s.gripper_closed else "open"
            extra = "   BOTH HANDS UP -> GOING HOME" if tele.s.homing else ""
            cv2.putText(img, f"t {t:4.1f}s  gripper {g}{extra}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2)
            if wcam is not None:                                 # gripper camera, bottom right
                inset = wcam.render(sim.d, tele.s.gripper_closed, tele.cfg.gripper_closed)[:, :, ::-1]
                h2, w2 = inset.shape[:2]
                img[-h2 - 6:-6, -w2 - 6:-6] = inset
                cv2.rectangle(img, (img.shape[1] - w2 - 7, img.shape[0] - h2 - 7),
                              (img.shape[1] - 6, img.shape[0] - 6), (255, 255, 255), 1)
            frames.append(img)
        t += DT
    log = np.array(log)
    if renderer is not None:
        out = Path(a.video)
        h, w = frames[0].shape[:2]
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                              "-s", f"{w}x{h}", "-r", "25", "-i", "-", "-pix_fmt", "yuv420p", str(out)],
                             stdin=subprocess.PIPE)
        for f in frames:
            p.stdin.write(f.tobytes())
        p.stdin.close()
        p.wait()
        print(f"video: {out}")
    return sim, log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--scene", choices=list(SCENES), default="pick")
    ap.add_argument("--preset", default="my_arm", help="servo model preset (my_arm = fitted to your arm)")
    ap.add_argument("--replay", help="drive from a recording instead of the camera")
    ap.add_argument("--video", help="with --replay: render an mp4 instead of opening a window")
    ap.add_argument("--no-policy", action="store_true", help="ignore so101_sim/smooth_policy.json")
    ap.add_argument("--still", type=float, default=0.015,
                    help="hand wobble smaller than this (m) does not move the arm (0 = off)")
    ap.add_argument("--grip-speed", type=float, default=0.6,
                    help="gripper open/close speed, rad/s (0.6 = about 1.7 s from open to closed)")
    ap.add_argument("--no-wrist-cam", action="store_true", help="don't show the gripper camera view")
    ap.add_argument("--no-roll", action="store_true", help="ignore hand roll (keep the wrist straight)")
    ap.add_argument("--roll-gain", type=float, default=1.0,
                    help="wrist roll per hand roll; -1 if the robot wrist turns the wrong way")
    ap.add_argument("--max-speed", type=float, default=0.12, help="gripper speed cap, m/s (max 0.12)")
    ap.add_argument("--close-below", type=float, default=1.25, help="openness below this closes the gripper")
    ap.add_argument("--open-above", type=float, default=1.55, help="openness above this opens it again")
    a = ap.parse_args()
    if a.replay:
        run_replay(a)
    else:
        run_live(a)


if __name__ == "__main__":
    main()
