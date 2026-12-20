# Hand-tracking teleop (stage 1)

Your hand drives the SO-101 in MuJoCo through a webcam. Native Windows Python, no WSL, no ROS.

## Install (once, in the existing .venv)

```powershell
cd D:\SO101_pUSH\so101-sim
.venv\Scripts\activate
pip install -r requirements-hand.txt
python -m pytest -q tests          # 17 tests, all should pass
```

The first run downloads MediaPipe's hand model (7.8 MB) into `model\`.

## Run

```powershell
python scripts\hand_teleop.py               # webcam 0, table with 3 blocks and a box
python scripts\hand_teleop.py --camera 1    # if 0 is the wrong camera
```

Three windows open: the camera with your hand skeleton and the numbers, the MuJoCo viewer, and
"gripper camera": what the camera on the gripper mount sees, with a green cross where the jaws
close, the height above the table and OPEN / CLOSED / HOLDING (`--no-wrist-cam` hides it).
Click the camera window so it gets the keys.

| You do | The arm does |
|---|---|
| move hand left / right / up / down | gripper follows (about 45 cm per image width) |
| hand closer to / further from the camera | gripper forward / back |
| turn the hand like a doorknob | wrist roll, from the 3D hand pose (`--no-roll` turns it off, `--roll-gain -1` flips it) |
| open hand / fist | gripper opens / closes |
| raise BOTH hands for half a second (or press H) | arm drives smoothly back home, gripper open; show one hand again to take over (no jump) |
| SPACE | clutch: arm holds still while you re-centre your hand, SPACE again to carry on |
| R | start / stop recording your hand to `results\hand_rec_<time>.npz` |
| B | put the blocks back |
| Q | quit |

**Safety: the arm is always slower than your hand.** The gripper chases where your hand
points, at most 12 cm/s and 0.5 m/s² (the trained policy picks gentler values, never faster).
In the MuJoCo window the white dot is where your hand points and the green dot is where the
gripper is being sent. `--max-speed 0.06` makes it slower still; it can't be raised above 0.12.

Mapping is relative, like a mouse: when your hand appears, the arm stays where it is and
then follows how your hand moves. Hand out of view for 0.4 s = arm holds; when the hand comes
back it is re-anchored, so the arm never jumps.

If open/close doesn't switch cleanly, look at "openness" in the camera window for a fist and
for an open hand and set e.g. `--close-below 1.2 --open-above 1.6` between them.

## How it works

1. `so101_sim/hand.py`: camera thread, MediaPipe Hand Landmarker (21 points per frame).
   Palm centre gives left/right/up/down, palm size in the image gives depth, the knuckle
   line gives roll, fingertip reach / palm length gives "openness".
2. `so101_sim/teleop.py`: relative mapping, One Euro filter per axis (depth filtered
   hardest, it's the noisiest), workspace clamp (gripper point at least 18 mm above the table,
   14-34 cm from the base so it never stretches out to the singular pose), gripper switch
   with hysteresis, then a motion shaper (speed + acceleration caps, slows down before it
   arrives) and a 1 rad/s cap per joint after IK.
3. `so101_sim/ik.py`: prioritised damped least squares on pan / lift / elbow / wrist_flex.
   Position first, then "fingers point straight down", then a comfortable elbow-up posture.
   The SO-101 can only point straight down below ~10 cm, so above that the wrist tilts
   forward on its own.
4. The goals go to the same STS3215 servo model (`my_arm`, fitted to your arm) at 50 Hz,
   just like the real bus.

Grasp tip: in the top-down pose the fixed jaw is the one nearer the base. Bring the
block just in front of it and make a fist; the moving jaw pushes the block onto it.

## Without a camera

```powershell
python scripts\hand_synth.py                    # fake recording: pick red block -> box
python scripts\hand_teleop.py --replay results\hand_synth.npz
```

## Stage 2: many arms learn the smoothing

```powershell
python scripts\train_smooth.py            # all results\hand_rec_*.npz, 50 arms, 12 generations
python scripts\train_smooth.py --show     # also shows the arm farm live in MuJoCo
```

50 SO-101s replay your recorded hand motion through the full pipeline (filter, shaper, IK,
your fitted servo model), each with its own smoothing settings. An evolution strategy keeps
the best and tries new ones around them. Score: lag behind your hand + shaking + jerk.
The result goes to `so101_sim\smooth_policy.json` and hand_teleop.py uses it from then on.
Pictures: `results\train_smooth.png` (green = best arm, red = worst), `train_smooth.mp4`,
`train_smooth_curve.png`. Without recordings it trains on fake hand motion.
Record a few minutes of normal pick-and-place movement with R, then rerun it.

## Safety training: 100 arms, 100 risky hand motions

```powershell
python scripts\train_safety.py                       # ~25 min on 4 cores
python scripts\train_safety.py --eval-only --tag now # just check + screenshot the current settings
```

10 kinds of risky hand motion x 10 levels (fast jerks, tremor, sudden stops, diving into the
table, tracking dropouts, out of reach, fast wrist flicks, gripper flicker, depth noise, shaking),
in `scripts\safety_scenarios.py`. Every arm also gets its own dose of the real-arm problems from
the push project: P16 vs P32, weak/unknown holding torque, 12 V sag, shoulder_pan stiction,
dead zone, slow bus, dropped writes, a block in the gripper. Checks: tip speed, acceleration,
jaws above the table, joint limits, gripper chatter, plus the real scripts' abort rules
(overload 85 % for 0.3 s, tracking error 25 deg, singularity).
Result 2026-12-19: 92/100 safe before, 98/100 after training, 100/100 after raising the floor
to 18 mm. Report: `results\safety100_report.md`, pictures `results\safety100_*.png`.
