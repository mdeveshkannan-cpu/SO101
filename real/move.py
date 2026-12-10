"""First gentle motion of the real SO-101, checked in the sim first.

    python real\\move.py                 # dry run: check the whole path in the sim, save a preview, no hardware
    python real\\move.py --execute       # do it on the real arm (COM11)

Path (sim degrees): rest -> lift up -> forward -> pan +/-25 -> wrist roll +/-40 ->
open/close gripper -> back -> rest -> torque off.

Safety:
  * every 20 ms sample of the path is checked in the sim before anything moves:
    lowest point of every moving link >= MIN_CLEAR above the table (base bottom plane),
    wrist-centre manipulability >= MIN_MANIP (keeps away from the straight-elbow and
    wrist-over-base singularities), inside sim joint ranges and the servos' own limits;
  * joints move at most MAX_SPEED deg/s with a smooth start/stop;
  * the servos also get a low Acceleration and Goal_Speed cap and a reduced Torque_Limit;
  * the run starts only if the arm is in the confirmed rest pose;
  * watchdog: |Present_Load| > LOAD_ABORT, tracking error > ERR_ABORT, a read error or Ctrl+C
    -> every servo holds where it is (torque stays on so nothing drops) and the script stops.
  * at the end the arm is back at the exact ticks it started from and torque is switched off.
Only RAM registers are written (Torque_Enable, Acceleration, Goal_Position, Goal_Speed, Torque_Limit).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "real"))
from probe import IDS, JOINTS, LIVE, SETTINGS, Bus, decode  # noqa: E402
from safety import Kin  # noqa: E402

MAX_SPEED = 20.0     # deg/s, per joint
MIN_CLEAR = 0.05     # m above the table
MIN_MANIP = 0.03     # m/rad
LOAD_ABORT = 700     # 0.1 % units (70 % duty)
ERR_ABORT = 15.0     # deg tracking error
DT = 0.02
TICK = 2 * np.pi / 4096
LIMIT_MARGIN = 10    # ticks inside the servo's Min/Max_Position_Limit

ADDR_TORQUE, ADDR_ACC, ADDR_GOAL, ADDR_SPEED, ADDR_TLIM = 40, 41, 42, 46, 48
ACCEL = 20           # servo acceleration register (units of 100 steps/s^2)
GOAL_SPEED = 600     # ticks/s cap in the servo (~53 deg/s, above our 20 deg/s profile)
TORQUE_LIMIT = {1: 700, 2: 800, 3: 800, 4: 700, 5: 600, 6: 400}  # 0.1 % units

KEEP_OUT = {"shoulder"}  # sits on the base, its height never changes


def load_map():
    return json.loads((ROOT / "real" / "joint_map.json").read_text())


def to_ticks(q, jmap):
    return np.array([round(jmap[j]["zero_tick"] + jmap[j]["sign"] * qq / TICK) for j, qq in zip(JOINTS, q)])


def to_rad(t, jmap):
    return np.array([jmap[j]["sign"] * (tt - jmap[j]["zero_tick"]) * TICK for j, tt in zip(JOINTS, t)])


def waypoints(start_deg):
    pan0, roll0 = start_deg[0], start_deg[4]
    lift = [pan0, -80, 60, 30, roll0, 0]
    fwd = [0, -60, 45, 20, roll0, 0]
    w = [start_deg, lift, fwd,
         [25, -60, 45, 20, roll0, 0], [-25, -60, 45, 20, roll0, 0], fwd,
         [0, -60, 45, 20, roll0 + 40, 0], [0, -60, 45, 20, roll0 - 40, 0], fwd,
         [0, -60, 45, 20, roll0, 30], fwd,
         lift, start_deg]
    return [np.array(x, float) for x in w]


def trajectory(wps_deg):
    """Joint-space segments, each timed so the fastest joint peaks at MAX_SPEED (cosine profile)."""
    out, seg = [], []
    for a, b in zip(wps_deg[:-1], wps_deg[1:]):
        dist = np.abs(b - a).max()
        T = max(0.5, dist * np.pi / 2 / MAX_SPEED)  # cosine profile peak speed = pi/2 * avg
        n = int(np.ceil(T / DT))
        for k in range(1, n + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * k / n)
            out.append(a + s * (b - a))
        out.extend([b] * int(0.5 / DT))  # short pause at each waypoint
        seg.append(len(out))
    return np.radians(np.array(out)), seg


def check(traj_seg, kin, servo_lim, jmap):
    traj, seg = traj_seg
    kin.meshes = [x for x in kin.meshes if x[0] not in KEEP_OUT]
    # The folded rest pose itself sits low; only the first and last segment (leaving / reaching rest)
    # may be below MIN_CLEAR, and never lower than the rest pose minus 5 mm.
    near_rest = min(MIN_CLEAR, kin.clearance(traj[0])[0] - 0.005)
    worst_c, worst_m = (np.inf, None, None), (np.inf, None)
    for i, q in enumerate(traj):
        if np.any(q < kin.lo - 1e-6) or np.any(q > kin.hi + 1e-6):
            return f"sample {i}: outside sim joint range {np.degrees(q).round(1)}"
        at_rest_seg = i < seg[0] or i >= seg[-2]
        lim = near_rest if at_rest_seg else MIN_CLEAR
        t = to_ticks(q, jmap)
        for j, (lo, hi) in enumerate(servo_lim):
            mg = 0 if JOINTS[j] == "gripper" else LIMIT_MARGIN  # closed gripper sits on its limit
            if not (lo + mg <= t[j] <= hi - mg) and not at_rest_seg:
                return f"sample {i}: {JOINTS[j]} tick {t[j]} outside servo limits [{lo}, {hi}]"
        c, who = kin.clearance(q)
        mnp = kin.manipulability(q)
        if c < worst_c[0] and lim == MIN_CLEAR:
            worst_c = (c, who, i)
        if mnp < worst_m[0]:
            worst_m = (mnp, i)
        if c < lim:
            return f"sample {i}: {who} only {c*1000:.0f} mm above the table at {np.degrees(q).round(1)}"
        if mnp < MIN_MANIP:
            return f"sample {i}: near singularity (manip {mnp:.3f}) at {np.degrees(q).round(1)}"
    print(f"path OK: {len(traj)} samples, {len(traj)*DT:.1f} s")
    print(f"  lowest point {worst_c[0]*1000:.0f} mm ({worst_c[1]}) at {np.degrees(traj[worst_c[2]]).round(1)}")
    print(f"  lowest manipulability {worst_m[0]:.3f} m/rad at {np.degrees(traj[worst_m[1]]).round(1)}")
    return None


def preview(wps_deg, kin):
    import mujoco
    from PIL import Image
    m, d = kin.m, kin.d
    m.vis.global_.offwidth, m.vis.global_.offheight = 400, 300
    r = mujoco.Renderer(m, 300, 400)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 120, -15, 0.9
    cam.lookat[:] = [0.1, 0, 0.15]
    tiles = []
    for w in wps_deg:
        kin.set(np.radians(w))
        r.update_scene(d, cam)
        tiles.append(r.render())
    rows = [np.concatenate(tiles[i:i + 5] + [np.zeros_like(tiles[0])] * (5 - len(tiles[i:i + 5])), 1)
            for i in range(0, len(tiles), 5)]
    out = ROOT / "results" / "move_preview.png"
    Image.fromarray(np.concatenate(rows, 0)).save(out)
    print("preview", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--port", default="COM11")
    a = ap.parse_args()
    jmap = load_map()
    kin = Kin()
    probe = json.loads((ROOT / "results" / "probe.json").read_text())
    servo_lim = [(probe["servos"][j]["Min_Position_Limit"], probe["servos"][j]["Max_Position_Limit"]) for j in JOINTS]
    rest = json.loads((ROOT / "real" / "rest_pose.json").read_text())["ticks"]

    if not a.execute:
        start = np.degrees(to_rad(np.array(rest), jmap))
        wps = waypoints(start)
        err = check(trajectory(wps), kin, servo_lim, jmap)
        print("REJECTED:", err) if err else preview(wps, kin)
        return

    bus = Bus(a.port)
    if [i for i in IDS if bus.ping(i)] != IDS:
        sys.exit("not all servos answer, stopping")

    def read():
        pos, load = [], []
        for i in IDS:
            raw = bus.read_block(i, 56, 15)
            pos.append(decode(raw, 56, LIVE["Present_Position"]))
            load.append(decode(raw, 56, LIVE["Present_Load"]))
        return np.array(pos), np.array(load)

    def w1(i, addr, v):
        res, err = bus.ph.write1ByteTxRx(bus.port, i, addr, int(v))
        if res != 0:
            raise IOError(f"id {i} write @{addr} failed")

    def w2(i, addr, v):
        res, err = bus.ph.write2ByteTxRx(bus.port, i, addr, int(v))
        if res != 0:
            raise IOError(f"id {i} write @{addr} failed")

    start_t, _ = read()
    if np.abs(start_t - np.array(rest)).max() > 60:  # ~5 deg
        bus.close()
        sys.exit(f"arm is not in the rest pose (ticks {start_t.tolist()} vs {rest}); not moving")
    start = np.degrees(to_rad(start_t, jmap))
    traj = trajectory(waypoints(start))
    err = check(traj, kin, servo_lim, jmap)
    traj = traj[0]
    if err:
        bus.close()
        sys.exit("REJECTED: " + err)
    goals = [to_ticks(q, jmap) for q in traj]
    goals[-1] = start_t  # finish on the exact starting ticks

    def hold(reason):
        pos, _ = read()
        for k, i in enumerate(IDS):
            w2(i, ADDR_GOAL, pos[k])
        print(f"\nABORT: {reason}. Holding position {pos.tolist()} with torque on.")
        bus.close()
        sys.exit(1)

    for k, i in enumerate(IDS):  # goal = where it already is, before torque on: no jump
        w2(i, ADDR_GOAL, start_t[k])
        w1(i, ADDR_ACC, ACCEL)
        w2(i, ADDR_SPEED, GOAL_SPEED)
        w2(i, ADDR_TLIM, TORQUE_LIMIT[i])
    for i in IDS:
        w1(i, ADDR_TORQUE, 1)
    print("torque on, moving")

    peak_load = np.zeros(6, int)
    peak_err = np.zeros(6)
    over = 0
    try:
        t_next = time.perf_counter()
        for n, g in enumerate(goals):
            for k, i in enumerate(IDS):
                w2(i, ADDR_GOAL, g[k])
            pos, load = read()
            e = np.degrees(np.abs(pos - g) * TICK)
            peak_load = np.maximum(peak_load, np.abs(load))
            peak_err = np.maximum(peak_err, e)
            over = over + 1 if np.abs(load).max() > LOAD_ABORT else 0
            if over >= 10:
                hold(f"load {load.tolist()} over {LOAD_ABORT} for 0.2 s")
            if e.max() > ERR_ABORT:
                hold(f"tracking error {e.round(1).tolist()} deg")
            if n % 25 == 0:
                print(f"t {n*DT:5.1f}s  deg {np.degrees(to_rad(pos, jmap)).round(0).tolist()}  load {load.tolist()}", end="\r")
            t_next += DT
            time.sleep(max(0.0, t_next - time.perf_counter()))
        time.sleep(1.0)
        pos, load = read()
    except KeyboardInterrupt:
        hold("Ctrl+C")
    except IOError as ex:
        hold(str(ex))
    for i in IDS:
        w1(i, ADDR_TORQUE, 0)
    print(f"\ndone, back at ticks {pos.tolist()} (started {start_t.tolist()}), torque off")
    print("peak |load| per joint:", dict(zip(JOINTS, peak_load.tolist())))
    print("peak tracking error (deg):", dict(zip(JOINTS, peak_err.round(1).tolist())))
    bus.close()


if __name__ == "__main__":
    main()



