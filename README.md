# SO-101 MuJoCo sim with an STS3215 (12 V) servo model

A MuJoCo simulation of the SO-101 follower arm that behaves like the real servos,
not like an ideal stiff position actuator. You drive it the same way as the real arm:
write goal positions at 50 Hz and read back position, speed and **Present_Load**.

On top of it: a real SO-101 that clears a table by itself with its wrist camera, and that follows your hand from a webcam, with every goal checked in
MuJoCo before it is sent, a live "ghost" view of the delays, and delay compensation.

## Results: the real arm clears a table by itself (22 Dec 2026)

![Two failed tries and the one that worked](docs/img/clear_table/pens_before_after.gif)

The arm looks around with its gripper camera, outlines what lies on the table, picks the items one by one and
carries them to a drop spot. No markers and no fixed camera: only the wrist camera and the servos' own readings.
After every grip, the gripper servo says whether something is held.

![Items in the gripper](docs/img/clear_table/held.jpg)

### Why the pens failed first, and what fixed them

The duck and the battery worked in the first full run. The two pens took an evening. All three causes were found in
the runs' own video and servo logs:

| What went wrong | How it showed | Fix |
|---|---|---|
| **It let go of a pen it was holding** | A held pen keeps the jaws 0.07 rad open; the "holding" limit was 0.08 | Limit set from measured grips: 0.010 rad above an empty close |
| **The jaws came down beside the pen** | Jaw outlines and items seen from 14 arm poses did not match the model | Fitted the camera pose and the gripper zero (about 3 px error): the jaws open 11° less than the model said and the camera is turned about 4°. That moved the grip by 1.5-2 cm |
| **One pen was half hidden by a finger** | The outline was cut off at the jaw | The camera tilts so that the item stays clear of the jaws |

| Real runs with the two pens | Tries | Pens cleared |
|---|---|---|
| Before the fix (19:12) | 4 | 0 of 2 |
| After the fix (19:23) | 2 | 2 of 2 |

That is one run each, not a success rate. A missed item is now tried again at another spot, angle or height until it
works or the time is up. Whole runs at 4x speed: [the failed one](docs/img/clear_table/failed_run.mp4),
[the one that worked](docs/img/clear_table/working_run.mp4).

<!-- PHONE CLIPS: put the muted third-person clips in docs/img/clear_table/ and show them here -->

Limits: items 20-30 cm from the base, up to 7 cm tall, light. Item names are often wrong from above; the outline is
what drives the grip. How to run it: [CLEAR_TABLE.md](CLEAR_TABLE.md).

**In simulation, 100 arms also taught themselves to clear desks** with only the gripper servo as teacher: 92 of 100
unseen desks fully cleared and 98 % of the items, without touching the table. This network does not run on the real
arm yet. See [TRAIN_CLEAR.md](TRAIN_CLEAR.md).

## Results: the real arm following my hand (21 Dec 2026)

![Hand tracking session](docs/img/hand_tracking_demo.gif)

A live session, screen-recorded. The webcam window shows MediaPipe's 21 hand keypoints, and
the arm in MuJoCo follows the hand: open hand = gripper open, fist = gripper closed. The top-left
window is the gripper camera. Full clip: [docs/img/hand_tracking_demo.mp4](docs/img/hand_tracking_demo.mp4)
(24 s). Still frame: [docs/img/hand_tracking.jpg](docs/img/hand_tracking.jpg).

![Ghost view](docs/img/teleop_ghosts.png)

One moment from the real run, replayed from its log. **Solid arm** = the command being sent
(smoothed, delay-compensated). **Grey ghost** = the real arm, from its motor readings.
**Blue ghost** = an exact copy of my hand. The gaps between them are the delays. The same
three arms are drawn live in the MuJoCo window while you drive. The hand window also shows
`behind your hand: sent X cm, real Y cm`.

![Lag over time](docs/img/teleop_lag.png)

Real 6.4-minute run, 12 cm/s speed cap, delay compensation on (0.26 s look-ahead along the
hand's velocity, at most 3 cm ahead; 100/100 safety scenarios passed in sim first):

| While following my hand | mean | median | 95 % of the time under |
|---|---|---|---|
| sent arm behind my hand | 4.9 cm | 3.9 cm | 12.5 cm |
| real arm behind my hand | 5.7 cm | 4.7 cm | 13.7 cm |
| real arm behind the sent arm | 1.4 cm | | |

Most of the gap is the deliberate speed cap and smoothing. The servos themselves add only
about 1.4 cm. Safety: 3 goals blocked by the MuJoCo check (wrist over the base axis), 0 aborts,
servos 34–43 °C, 11.6–12.3 V. Both figures come from `scripts/make_lag_figures.py <log.csv>`.

**Grasping:** the real arm has also picked up its first object by camera, see
[GRASP.md, "Real arm: first grasp"](GRASP.md#real-arm-first-grasp-2026-12-21).

## Start here: drive the arm with your hand

Windows PowerShell, from the project folder:

```powershell
cd D:\SO101_pUSH\so101-sim
```

First time on a new PC only (Python 3.12 or newer):

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-hand.txt
```

### 1. Practice without the arm

```powershell
.venv\Scripts\python.exe scripts\hand_teleop_real.py --fake-arm
```

Same windows and keys, but a simulated arm stands in. Nothing real moves.

### 2. Before starting the real arm

- The arm is **folded at rest**. The script refuses to start otherwise.
- Nothing and nobody is within the arm's reach.
- You can reach the arm's **power switch** the whole time.
- 12 V power is on and the USB cable is plugged in.
- No other program is using the arm or the webcam.

The arm is normally on COM11. To list the ports:

```powershell
[System.IO.Ports.SerialPort]::GetPortNames()
```

### 3. Start the real arm

**This command turns the motors on.** There is no countdown.

```powershell
.venv\Scripts\python.exe scripts\hand_teleop_real.py --real --port COM11 --confirm-clear
```

It unfolds slowly (about 14 s). When the terminal says `FOLLOWING YOUR HAND`, show one hand to
the webcam and move slowly.

| You do | The arm does |
|---|---|
| move your hand left / right / up / down | gripper follows |
| hand closer to / further from the camera | gripper forward / back |
| turn your hand | gripper turns |
| open hand / fist | gripper opens / closes |
| both hands up for half a second, or **H** | goes back to the start pose |
| **SPACE** | pauses; SPACE again carries on |
| **Q** | folds back, motors off |

Click the hand camera window first, or the keys do nothing.

### 4. Stop

Click the hand camera window and press **Q**. Wait for `folded at rest, motors OFF` in the
terminal before you touch the arm or switch the power off.

The arm first **holds still for about 8 seconds** while it checks the way back. That is normal. Folding
then takes up to about 40 seconds.

- **Don't close the terminal or kill Python while the arm is unfolded.** The motors can stay on
  and hold the last pose.
- **Emergency, or the script crashed:** support the arm by hand, then switch the power off.
  Without power the arm drops.
- The automatic stop rules (high load, position error, temperature, voltage) are **off while the
  arm folds back**, so keep clear until it has finished.

### If it doesn't work

| Message or problem | What to do |
|---|---|
| `cannot open COM11` | check the USB cable and the port number, and close other programs using the arm |
| `servo ids [...] not answering` | check the 12 V power and the servo cables |
| `arm is not folded at rest` | with the power off, fold it by hand, then switch on and try again |
| `start/stop path refused by the sim check` | the motors were not turned on; don't raise the servo limits to get past it |
| wrong camera | add `--camera 1` |
| gripper camera window shows the wrong camera | add `--wrist-cam 0`, or `--wrist-cam -1` for the simulated view |
| `BLOCKED` in the camera window | that move was unsafe, so the arm holds still; move your hand back towards the middle |
| too fast | add `--max-speed 0.06` |

All options: `.venv\Scripts\python.exe scripts\hand_teleop_real.py --help`.
Each run is logged to `results\teleop_real_<time>.csv`. More detail: [HAND_TELEOP.md](HAND_TELEOP.md).

## What is modelled

| Effect | How | Default value (source) |
|---|---|---|
| Arm geometry, masses, joint limits | MuJoCo Menagerie `robotstudio_so101` (unchanged) | CAD |
| Servo position loop | `duty = clip(kp*(setpoint - q) - kd*qd, ±1)` in firmware | kp 3.02/rad (= 21.61 N·m/rad ÷ 7.152, Menagerie #368) |
| Goal speed profile | setpoint moves at most `v_max` | 2.871 rad/s (#368 `slewmax`) |
| Motor | `torque = 7.152·duty − 1.5616·qd` | #368 |
| Current limit | torque clipped at `tau_limit` | **3.43 N·m, guess** (bench static hold 35 kg·cm) |
| Friction, rotor inertia | MuJoCo `frictionloss`, `armature` | 0.1905 N·m, 0.02392 kg·m² (#368) |
| Firmware dead zone | 1 encoder tick | guess |
| Bus delay | 10 ms command + 5 ms reading | **guess**, to be measured on your PC |
| Present_Load | duty actually applied, 0.1 % units, ±3 noise | register definition; noise is a guess |
| Torque off | motor torque 0, back-EMF braking off | |

The servo model is plain Python in `so101_sim/servo.py`, run every 2 ms physics step.

Presets in `so101_sim/params.py`: `default_12v` (above), `menagerie_368`, `isaac_9064`
(per-joint values from Isaac Lab #9064), `menagerie_stock` (original stiff actuator, for comparison).
Any preset can be saved with `params.to_json(...)`, edited, and loaded with `SO101Sim("my.json")`.

## Check results (`python scripts/check_model.py`)

| preset | 10° step 63% (ms) | sine lag (ms) | sag holding the stretched arm (°) | push 3 N → Present_Load |
|---|---|---|---|---|
| real 12 V arm (published) | – | 110–190 | 1.8–2.6 | (to measure) |
| default_12v | 140 | 98 | 2.34 | ≈ +100 |
| menagerie_368 | 120 | 80 | 2.25 | ≈ +100 |
| isaac_9064 | 120 | 104 | 2.26 | ≈ +100 |
| menagerie_stock | 80 | ~0 | 0.05 | ≈ +290 |

Full table and plots: `results/check_model.md`, `results/check_model.png`.
The identified models land in the real arm's range; the stock model is ~40× too stiff.
Lag is still a bit below the real range, which the bus delay (measured later) should close.

## Run it on Windows

```powershell
cd so101-sim
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python scripts\check_model.py        # numbers + plots in results\
python scripts\view.py               # push the arm with the mouse
python scripts\view.py --pose reach
python scripts\push_video.py        # scripted pushes -> results\push_demo.mp4 + .png
python -m pytest -q tests
```

In the viewer: double-click a link, then **Ctrl + right-drag** to push it. The terminal
shows Present_Load for each joint, the signal the push-reaction controller will use.

## Use from code

```python
from so101_sim import SO101Sim
sim = SO101Sim("default_12v")
sim.reset([0, 0, 0, 0, 0, 0])
sim.push("gripper", [0, 3.0, 0])     # 3 N sideways, world frame
for _ in range(50):                  # 1 s at 50 Hz
    sim.command([0, 0, 0, 0, 0, 0])
    sim.step(0.02)
    regs = sim.read_registers()      # Present_Position (ticks), Present_Speed, Present_Load, Present_Current
```

## Known gaps (to fix with data from your arm)

- **All values are from other people's arms.** The next step is a logger plus fitting
  script, so the parameters come from yours.
- The current limit (3.43 N·m) is a hypothesis to explain why #368 needs 7.15 N·m at full
  duty while real servos hold only ~3.4 N·m. A known-weight test on your arm settles it.
- Joint zero and direction follow Menagerie's "new calibration" (zero at mid-range).
  Whether each joint's sign matches your LeRobot calibration is not checked yet.
- Present_Current scale (6.5 mA/unit) and kt are guesses.
- No backlash and no load-dependent friction yet.
- The gripper uses the arm servo values.
- `scripts/view.py` needs a display, so it was not run in the cloud. Everything else was.
