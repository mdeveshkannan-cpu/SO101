"""Servo identification moves for the real SO-101, with a sim safety check first.

    python real\\sysid_run.py                     # DRY RUN (default): check plan in sim, write predicted log
    python real\\sysid_run.py --video             # dry run + preview video results\\sysid_preview.mp4
    python real\\sysid_run.py --real --port COM11 # move the real arm (starts and ends folded at rest)

Plan: rest -> work pose (slowly) -> for each of 5 joints: hold, small steps (5 and 10 deg),
slow sweeps (+-10 deg at 10 deg/s), a small chirp (5 deg, 0.2-2 Hz) -> back to rest -> torque off.
Every 20 ms goal of the whole plan is checked in MuJoCo before anything moves:
  - every arm mesh vertex stays >= 3 cm above the table (except near the folded rest pose),
  - no new self-contacts,
  - away from singularities (stretched arm / wrist over the base axis),
  - inside each servo's calibrated position limits with a margin.
While moving, it aborts (holds, then folds back slowly and turns torque off) on:
  high load for 0.3 s, large tracking error, temperature, low voltage, bus errors, or Ctrl+C.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real"))

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
IDS = [1, 2, 3, 4, 5, 6]
DT = 0.02  # 50 Hz, like LeRobot
TPR = 4096 / (2 * np.pi)  # ticks per rad
REST_DEG = np.array([4.2, -99.7, 80.8, 80.8, -90.9, 0.0])  # confirmed folded pose (sim angles)
WORK_DEG = np.array([0.0, -20.0, 0.0, 60.0, 0.0, 0.0])     # mid-air, tip ~19 cm above the table
TEST_JOINTS = [0, 1, 2, 3, 4]
MAX_MOVE_SPEED = np.radians(20)  # rad/s for big moves (rest <-> work)

# safety thresholds
MIN_CLEARANCE = 0.03       # m above the table
MIN_SIGMA = 0.05           # m/rad, smallest singular value of the tip position Jacobian
MIN_WRIST_RADIUS = 0.06    # m, wrist centre away from the base rotation axis
LIMIT_MARGIN = 30          # ticks inside Min/Max_Position_Limit
ABORT_LOAD = 850           # Present_Load units (85 % duty) ...
ABORT_LOAD_TIME = 0.3      # ... held this long
ABORT_TRACK_DEG = 25       # goal - present
ABORT_TEMP = 55            # deg C
ABORT_VOLT = 10.5          # V


# ----------------------------------------------------------------------------- plan
def ramp(a, b, speed=MAX_MOVE_SPEED):
    """Smooth joint-space move a->b, slowest joint limited to `speed` (peak ~1.5x mean for smoothstep)."""
    T = max(0.5, 1.5 * np.max(np.abs(b - a)) / speed)
    n = int(np.ceil(T / DT))
    s = np.linspace(0, 1, n + 1)[1:]
    s = s * s * (3 - 2 * s)
    return a + np.outer(s, b - a)


def hold(q, T):
    return np.repeat(q[None], int(round(T / DT)), axis=0)


def build_plan(start_rad):
    work = np.radians(WORK_DEG)
    work[5] = start_rad[5]  # leave the gripper where it is
    segs: list[tuple[str, np.ndarray]] = []
    segs.append(("approach", ramp(start_rad, work)))
    segs.append(("settle", hold(work, 2.0)))
    for j in TEST_JOINTS:
        name = JOINTS[j]
        e = np.eye(6)[j]
        segs.append((f"{name}:hold", hold(work, 3.0)))
        q = work.copy()
        for deg in [5, 0, -5, 0, 10, 0, -10, 0]:
            target = work + e * np.radians(deg)
            segs.append((f"{name}:step{deg:+d}", hold(target, 1.5)))
        # slow triangle sweeps, 10 deg/s, two cycles
        amp, v = np.radians(10), np.radians(10)
        t = np.arange(0, 4 * 2 * amp / v, DT)
        tri = amp * (2 / np.pi) * np.arcsin(np.sin(2 * np.pi * t / (4 * amp / v)))
        segs.append((f"{name}:sweep", work + np.outer(tri, e)))
        # chirp 0.2 -> 2 Hz over 12 s, 5 deg, with 1 s fade in/out
        t = np.arange(0, 12, DT)
        f0, f1 = 0.2, 2.0
        phase = 2 * np.pi * (f0 * t + (f1 - f0) * t**2 / (2 * 12))
        env = np.clip(np.minimum(t, 12 - t) / 1.0, 0, 1)
        segs.append((f"{name}:chirp", work + np.outer(np.radians(5) * env * np.sin(phase), e)))
        segs.append((f"{name}:back", hold(work, 1.0)))
    segs.append(("return", ramp(work, np.radians(REST_DEG) * np.array([1, 1, 1, 1, 1, 0]) + np.eye(6)[5] * start_rad[5])))
    segs.append(("rest", hold(segs[-1][1][-1], 1.0)))
    labels = sum(([n] * len(g) for n, g in segs), [])
    goals = np.vstack([g for _, g in segs])
    return goals, labels


# ----------------------------------------------------------------------------- safety check in MuJoCo
class SafetyModel:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(ROOT / "model" / "scene.xml"))
        self.d = mujoco.MjData(self.m)
        self.qadr = [self.m.jnt_qposadr[self.m.joint(j).id] for j in JOINTS]
        floor = self.m.geom("floor").id
        # The shoulder body only turns about the vertical axis, so its height never changes:
        # check everything from the upper arm outward.
        fixed = {0, self.m.body("base").id, self.m.body("shoulder").id}
        self.geoms = [g for g in range(self.m.ngeom)
                      if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and self.m.geom_bodyid[g] not in fixed]
        self.floor = floor
        self.tip = self.m.site("gripperframe").id
        self.jp = np.zeros((3, self.m.nv))
        self.base_contacts = None

    def _verts(self, g):
        mid = self.m.geom_dataid[g]
        a, n = self.m.mesh_vertadr[mid], self.m.mesh_vertnum[mid]
        v = self.m.mesh_vert[a:a + n]
        return v @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]

    def check(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_forward(self.m, self.d)
        zmin = min(self._verts(g)[:, 2].min() for g in self.geoms)
        mujoco.mj_jacSite(self.m, self.d, self.jp, None, self.tip)
        sigma = np.linalg.svd(self.jp[:, :4], compute_uv=False).min()
        wrist = self.d.body("wrist").xpos
        radius = np.hypot(wrist[0] - self.d.body("shoulder").xpos[0], wrist[1] - self.d.body("shoulder").xpos[1])
        contacts = {(min(c.geom1, c.geom2), max(c.geom1, c.geom2)) for c in self.d.contact[: self.d.ncon]
                    if self.floor not in (c.geom1, c.geom2)}
        return zmin, sigma, radius, contacts


def check_plan(goals, labels, start_rad, limits_ticks, jmap):
    sm = SafetyModel()
    z_rest, *_ = sm.check(start_rad)
    _, _, _, rest_contacts = sm.check(start_rad)
    problems, worst = [], {"clearance": 9.0, "sigma": 9.0, "radius": 9.0}
    for k, q in enumerate(goals):
        z, s, r, c = sm.check(q)
        near_rest = labels[k] in ("approach", "return", "rest")
        floor_ok = z >= (min(MIN_CLEARANCE, z_rest - 0.005) if near_rest else MIN_CLEARANCE)
        if not floor_ok:
            problems.append(f"step {k} ({labels[k]}): {z*100:.1f} cm above table")
        if not near_rest:
            worst["clearance"] = min(worst["clearance"], z)
            worst["sigma"] = min(worst["sigma"], s)
            worst["radius"] = min(worst["radius"], r)
            if s < MIN_SIGMA:
                problems.append(f"step {k} ({labels[k]}): near singular (sigma {s:.3f})")
            if r < MIN_WRIST_RADIUS:
                problems.append(f"step {k} ({labels[k]}): wrist over the base axis ({r*100:.1f} cm)")
        new = c - rest_contacts
        if new:
            problems.append(f"step {k} ({labels[k]}): self-contact {sorted(new)}")
        if limits_ticks is not None:
            t = to_ticks(q, jmap)
            lo, hi = limits_ticks
            bad = [JOINTS[i] for i in range(5) if not (lo[i] + LIMIT_MARGIN <= t[i] <= hi[i] - LIMIT_MARGIN)
                   and not (near_rest and lo[i] <= t[i] <= hi[i])]
            if bad:
                problems.append(f"step {k} ({labels[k]}): outside servo limits {bad} ticks {t.tolist()}")
        if len(problems) > 20:
            break
    return problems, worst


# ----------------------------------------------------------------------------- tick mapping
def load_map():
    p = ROOT / "real" / "joint_map.json"
    if p.exists():
        return json.loads(p.read_text())
    return {j: {"zero_tick": 2153 if j == "shoulder_lift" else 2048, "sign": 1} for j in JOINTS}


def to_ticks(q, jmap):
    return np.array([int(round(jmap[j]["zero_tick"] + jmap[j]["sign"] * qq * TPR)) for j, qq in zip(JOINTS, q)])


def to_rad(ticks, jmap):
    return np.array([jmap[j]["sign"] * (t - jmap[j]["zero_tick"]) / TPR for j, t in zip(JOINTS, ticks)])


# ----------------------------------------------------------------------------- logging
HEADER = (["t", "segment"] + [f"goal_{j}" for j in JOINTS] + [f"pos_{j}" for j in JOINTS]
          + [f"speed_{j}" for j in JOINTS] + [f"load_{j}" for j in JOINTS] + [f"temp_{j}" for j in JOINTS]
          + [f"current_{j}" for j in JOINTS] + ["volt"])


# ----------------------------------------------------------------------------- dry run
def dry_run(goals, labels, jmap, out_csv, video=None):
    from so101_sim import SO101Sim
    sim = SO101Sim("default_12v")
    sim.reset(goals[0])
    renderer = ff = None
    if video:
        import subprocess
        W, H = 800, 600
        sim.m.vis.global_.offwidth, sim.m.vis.global_.offheight = W, H
        renderer = mujoco.Renderer(sim.m, H, W)
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = 140, -18, 0.75
        cam.lookat[:] = [0.12, 0, 0.12]
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", f"{W}x{H}", "-r", "25", "-i", "-", "-pix_fmt", "yuv420p", "-vcodec", "libx264",
                               "-vf", "setpts=0.5*PTS", "-r", "25", str(video)], stdin=subprocess.PIPE)
        from PIL import Image, ImageDraw, ImageFont
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 20)
        except OSError:
            font = ImageFont.load_default()
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for k, (g, lab) in enumerate(zip(goals, labels)):
            sim.command(g)
            sim.step(DT)
            r = sim.read_registers()
            pos = to_ticks(sim.read().q, jmap)
            w.writerow([f"{sim.d.time:.4f}", lab] + to_ticks(g, jmap).tolist() + pos.tolist()
                       + r["Present_Speed"].tolist() + r["Present_Load"].tolist() + [25] * 6
                       + r["Present_Current"].tolist() + [12.4])
            if ff and k % 2 == 0:
                renderer.update_scene(sim.d, cam)
                img = Image.fromarray(renderer.render())
                ImageDraw.Draw(img).text((14, 12), f"PREVIEW (sim)  t={k*DT:5.1f}s  {lab}", fill=(255, 255, 255), font=font)
                ff.stdin.write(np.asarray(img).tobytes())
    if ff:
        ff.stdin.close()
        ff.wait()


# ----------------------------------------------------------------------------- real run
class RealArm:
    def __init__(self, port):
        import scservo_sdk as scs
        self.scs = scs
        self.port = scs.PortHandler(port)
        self.ph = scs.PacketHandler(0)
        if not self.port.openPort() or not self.port.setBaudRate(1_000_000):
            raise SystemExit(f"cannot open {port}")
        missing = [i for i in IDS if self.ph.ping(self.port, i)[1] != scs.COMM_SUCCESS]
        if missing:
            raise SystemExit(f"servo ids {missing} not answering")
        self.reader = scs.GroupSyncRead(self.port, self.ph, 56, 15)
        for i in IDS:
            self.reader.addParam(i)
        self.writer = scs.GroupSyncWrite(self.port, self.ph, 42, 2)
        self.fails = 0

    def w1(self, i, addr, v):
        for _ in range(3):  # retry: a single lost reply on the bus is not a reason to stop
            res, _ = self.ph.write1ByteTxRx(self.port, i, addr, int(v))
            if res == self.scs.COMM_SUCCESS:
                return
        raise IOError(f"write id {i} @{addr} failed: {self.ph.getTxRxResult(res)}")

    def w2(self, i, addr, v):
        for _ in range(3):
            res, _ = self.ph.write2ByteTxRx(self.port, i, addr, int(v))
            if res == self.scs.COMM_SUCCESS:
                return
        raise IOError(f"write id {i} @{addr} failed: {self.ph.getTxRxResult(res)}")

    def r2(self, i, addr):
        v, res, _ = self.ph.read2ByteTxRx(self.port, i, addr)
        if res != self.scs.COMM_SUCCESS:
            raise IOError(f"read id {i} @{addr} failed")
        return v

    def limits(self):
        return np.array([self.r2(i, 9) for i in IDS]), np.array([self.r2(i, 11) for i in IDS])

    def read(self):
        res = self.reader.txRxPacket()
        if res != self.scs.COMM_SUCCESS:
            self.fails += 1
            if self.fails > 5:
                raise IOError("bus read failed 5 times in a row")
            return None
        self.fails = 0
        sm = lambda v, b: -(v & ~(1 << b)) if v & (1 << b) else v  # noqa: E731
        g = self.reader.getData
        pos = np.array([sm(g(i, 56, 2), 15) for i in IDS])
        spd = np.array([sm(g(i, 58, 2), 15) for i in IDS])
        load = np.array([sm(g(i, 60, 2), 10) for i in IDS])
        volt = min(g(i, 62, 1) for i in IDS) / 10
        temp = np.array([g(i, 63, 1) for i in IDS])
        cur = np.array([sm(g(i, 69, 2), 15) for i in IDS])
        return pos, spd, load, volt, temp, cur

    def goal(self, ticks):
        self.writer.clearParam()
        for i, t in zip(IDS, ticks):
            t = int(t)
            self.writer.addParam(i, [t & 0xFF, (t >> 8) & 0xFF])
        self.writer.txPacket()

    def torque(self, on):
        for i in IDS:
            self.w1(i, 40, 1 if on else 0)


DEBOUNCE = {"temp": 5, "volt": 5, "track": 3}  # consecutive bad samples before aborting


def real_run(goals, labels, jmap, arm: RealArm, out_csv):
    suspect = {"count": 0}

    def stream(goal_ticks_seq, seg_labels, w, check=True):
        t0 = time.perf_counter()
        high_load_since = np.full(6, np.nan)
        streak = {"temp": 0, "volt": 0, "track": 0}
        for k, (gt, lab) in enumerate(zip(goal_ticks_seq, seg_labels)):
            arm.goal(gt)
            s = arm.read()
            now = time.perf_counter() - t0
            if s is not None:
                pos, spd, load, volt, temp, cur = s
                w.writerow([f"{now:.4f}", lab] + list(gt) + pos.tolist() + spd.tolist() + load.tolist()
                           + temp.tolist() + cur.tolist() + [volt])
                if check:
                    hi = np.abs(load) > ABORT_LOAD
                    high_load_since = np.where(hi, np.where(np.isnan(high_load_since), now, high_load_since), np.nan)
                    reasons = []
                    if np.any(now - high_load_since > ABORT_LOAD_TIME):
                        reasons.append(f"high load {load.tolist()}")
                    err = np.degrees(np.abs(to_rad(gt, jmap) - to_rad(pos, jmap)))[:5]
                    bad = {"track": bool(np.any(err > ABORT_TRACK_DEG)),
                           "temp": bool(temp.max() > ABORT_TEMP),
                           "volt": bool(volt < ABORT_VOLT)}
                    text = {"track": f"tracking error {err.round(1).tolist()} deg",
                            "temp": f"temperature {temp.tolist()}",
                            "volt": f"voltage {volt}"}
                    for key, is_bad in bad.items():
                        streak[key] = streak[key] + 1 if is_bad else 0
                        if streak[key] >= DEBOUNCE[key]:
                            reasons.append(f"{text[key]} for {streak[key]} samples")
                        elif is_bad:
                            suspect["count"] += 1
                            print(f"\n[t={now:.2f}s {lab}] likely bad read, ignored for now: {text[key]}")
                    if reasons:
                        raise RuntimeError("; ".join(reasons))
            sleep = t0 + (k + 1) * DT - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)

    goal_ticks = [to_ticks(g, jmap) for g in goals]
    f = open(out_csv, "w", newline="")
    w = csv.writer(f)
    w.writerow(HEADER)
    status = "completed"
    try:
        stream(goal_ticks, labels, w)
    except (RuntimeError, KeyboardInterrupt, IOError) as e:
        status = f"ABORTED: {e!r}"
        print("\n" + status)
        try:
            # median of 3 reads, so one corrupted position byte can't send the fold-back somewhere odd
            reads = [r[0] for r in (arm.read() for _ in range(5)) if r is not None][:3]
            here = np.median(np.array(reads), axis=0).round().astype(int)
            arm.goal(here)               # freeze where it is
            time.sleep(1.5)
            back = ramp(to_rad(here, jmap), goals[-1], speed=np.radians(10))
            print("folding back slowly to rest ...")
            stream([to_ticks(g, jmap) for g in back], ["abort_return"] * len(back), w, check=False)
            time.sleep(1.0)
        except Exception as e2:  # noqa: BLE001
            print("could not fold back:", e2, "- arm is holding; turn torque off by hand-support + power off")
            f.close()
            return status
    f.close()
    arm.torque(False)
    print("torque off")
    print(f"samples rejected as likely bad reads: {suspect['count']}")
    return status


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="move the real arm")
    ap.add_argument("--port", default="COM11")
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()
    jmap = load_map()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")

    arm = None
    limits = None
    if a.real:
        arm = RealArm(a.port)
        s = arm.read() or arm.read()
        start = to_rad(s[0], jmap)
        if np.any(np.abs(np.degrees(start - np.radians(REST_DEG)))[:5] > 8):
            sys.exit(f"Arm is not at the folded rest pose (deg {np.degrees(start).round(1).tolist()}). Fold it first.")
        limits = arm.limits()
    else:
        start = np.radians(REST_DEG)
        # Min/Max_Position_Limit read from the real arm on 2026-11-29 (probe.py)
        limits = (np.array([1036, 1015, 766, 960, 0, 2044]), np.array([3199, 3182, 2970, 2931, 4095, 3219]))

    goals, labels = build_plan(start)
    # The folded rest pose sits slightly past some calibrated limits (e.g. wrist_flex 2967 > 2931).
    # The servo clamps goals to its limits anyway; do the same here so the plan is what really happens.
    lo, hi = limits
    goals = np.array([np.where(np.arange(6) < 5, to_rad(np.clip(to_ticks(g, jmap), lo, hi), jmap), g) for g in goals])
    print(f"plan: {len(goals)} steps = {len(goals)*DT:.0f} s")
    problems, worst = check_plan(goals, labels, start, limits, jmap)
    sm = SafetyModel()
    z_path = [sm.check(g)[0] for g, l in zip(goals, labels) if l in ("approach", "return")]
    print(f"rest pose lowest point {sm.check(start)[0]*100:.1f} cm; lowest on the way up/down {min(z_path)*100:.1f} cm")
    print(f"sim safety check: lowest point {worst['clearance']*100:.1f} cm above table, "
          f"singularity margin {worst['sigma']:.3f} m/rad, wrist from base axis {worst['radius']*100:.1f} cm")
    if problems:
        print("PLAN REJECTED:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("plan passes all checks")

    if not a.real:
        csv_path = out / "sysid_predicted.csv"
        dry_run(goals, labels, jmap, csv_path, out / "sysid_preview.mp4" if a.video else None)
        print("dry run only; predicted log:", csv_path)
        return

    # Known RAM settings for the measurement (earlier scripts may have changed them; they reset on power-off).
    for i in IDS:
        arm.w1(i, 41, 254)                         # Acceleration, as LeRobot sets it
        arm.w2(i, 46, 0)                           # Goal_Speed 0 = no extra speed cap
        arm.w2(i, 48, 500 if i == 6 else 1000)     # Torque_Limit = EEPROM default (gripper 50 %)
    s = arm.read() or arm.read()
    arm.goal(s[0])                       # goal = where it is, so enabling torque doesn't jump
    time.sleep(0.01)                     # let the bus go quiet after the no-reply sync write
    try:
        arm.torque(True)
    except IOError as e:
        try:
            arm.torque(False)
        finally:
            sys.exit(f"could not enable torque ({e}); torque switched off again, arm not moved")
    csv_path = out / f"sysid_real_{stamp}.csv"
    status = real_run(goals, labels, jmap, arm, csv_path)
    (out / f"sysid_real_{stamp}.json").write_text(json.dumps(
        {"status": status, "joint_map": jmap, "dt": DT, "work_deg": WORK_DEG.tolist(), "rest_deg": REST_DEG.tolist()}, indent=2))
    print("log:", csv_path, "|", status)


if __name__ == "__main__":
    main()
