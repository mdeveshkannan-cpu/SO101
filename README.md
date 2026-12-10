# SO-101 MuJoCo sim with an STS3215 (12 V) servo model

A MuJoCo simulation of the SO-101 follower arm that behaves like the real servos,
not like an ideal stiff position actuator. You drive it the same way as the real arm:
write goal positions at 50 Hz and read back position, speed and **Present_Load**.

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
