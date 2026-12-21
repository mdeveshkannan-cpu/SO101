# Self-taught grasping on the SO-101 (eye-in-hand, no human labels)

The SO-101 practises grasping on its own. It looks at the mat with its wrist camera, picks a
grasp from a dense grasp-success map, tries it, and **labels the try itself from the gripper
servo's Present_Load**. Then it trains on that label and tries again. Nobody labels anything,
there is no overhead camera and there are no object models. The only teacher is the
gripper servo.

![curve](docs/img/grasp/curve.png)

**Test:** 100 held-out clutter scenes with 1-4 objects (boxes, cylinders, capsules, pebbles, L and
T shapes), often touching, with random lighting and colours. Every policy sees the identical 100
scenes. The network checkpoint was picked on 50 separate validation scenes, never on the test.

| policy | all | 1 object | 2 | 3 | 4 | safe |
|---|---|---|---|---|---|---|
| random grasp on something | 19% | 12/29 | 3/37 | 2/21 | 2/13 | 100% |
| hand-coded vision: largest blob, centre, jaws across its short axis (PCA) | 60% | 26/29 | 20/37 | 10/21 | 4/13 | 100% |
| untrained network | 14% | | | | | 100% |
| **self-taught network (1,250 tries, checkpoint picked on validation)** | **94%** | **28/29** | **35/37** | **21/21** | **10/13** | **100%** |

- The held-out test success went 14% → 93% after only 250 tries, then held at 91-95% up to 1,500 tries.
- The servo's verdict matched the truth on **99.4%** of the 1,500 practice tries (5 false
  positives, 4 false negatives). The sim knows whether an object really left the table, but that
  check only measures the label and is never used for training.
- In its own practice scenes (where it can knock things over), its own choices succeeded on 89% of
  the last 500 tries.
- Practice took 78 min of CPU time in the sim. On the real arm, at ~15 s a try, 1,250 tries is
  about 5 hours: one night.

![grasp maps](docs/img/grasp/grasp_maps.png)

*Wrist-camera views of unseen test scenes, with the learned grasp map on top (bright = likely to
hold) and the chosen grasp (green = held according to the servo).*

Videos: `results/grasp/timelapse.mp4` shows every practice try with a live success curve, and
`results/grasp/before_after.mp4` shows untrained tries next to trained tries in real time, with
the wrist view and grasp map.

## How it works

```
 LOOK pose            grasp map                     try                       label            learn
 wrist camera  ->  FCN scores every pixel  ->  reach, descend, close,  ->  |Present_Load|  ->  SGD on the
 straight down     at 16 jaw angles            lift 10 cm                  high and jaws       tried pixel
 120 x 160 RGB     (rotate image, not net)                                held apart?          and angle
```

**Perception: dense grasp maps.** This follows the fully convolutional, rotation-by-input
grasping used in Zeng et al. 2018 ("Learning Synergies between Pushing and Grasping",
the VPG paper) and the Transporter / FC-GQ-CNN line. The wrist image is rotated to 16 angles,
so a small residual FCN only ever judges one case: jaws closing left to right. One pass gives
P(success) for every pixel × angle, which is 307,200 grasp candidates. The best one is
executed. The net has 0.28 M parameters and scores all 16 angles in about 0.2 s on a laptop CPU
(`so101_sim/grasp_net.py`).

**Self-supervision from servo load** (`so101_sim/grasp_world.py`). The gripper is commanded to
`GRIP_CLOSED`, just short of the jaws touching. An empty gripper reaches that angle with almost
no load (|load| ≈ 10). A gripper holding something is blocked short of it, and the STS3215
position loop pushes at its current limit (|load| ≈ 480). After lifting 10 cm the label is
`|Present_Load| > 150 and gripper angle > closed + 0.06 rad`. The rule only reads registers the
real STS3215 reports, so it can run on the real arm too. Its thresholds still have to be measured
on the real gripper (see below).

**Learning loop** (`scripts/self_grasp.py`). The first 60 tries are pure exploration, picking
random grasps on whatever differs from an empty-mat reference picture. After that it is
ε-greedy with ε decaying from 0.6 to 0.1. Each try is followed by 3 SGD steps on a replay batch:
the newest try plus random older ones. Positives are up-weighted while they are rare, and a
grasp rotated by 180° counts as the same grasp. Only the tried pixel and angle get a loss
(sparse supervision, as in VPG).

**Self-reset.** After a successful grasp the arm carries the object to a random spot on the mat
and drops it, so the next try sees a new pose. This is how the real arm can practise
unattended. A new random scene is set up after 30% of tries: 1-4 objects (box, upright or lying
cylinder, capsule, flat pebble, L, T; 2.4-9 cm, 20-80 g, friction 0.6-1.2), placed next to each
other 60% of the time but never overlapping. The robot also has a "stuck" rule: after 4 misses in
a row it tries something new, which usually moves the objects.

**Sim-to-real measures.** These come from the earlier sim work on this arm: the STS3215 servo
model fitted to this arm (`my_arm.json`: P-gain, current limit, friction, back-EMF, bus delay,
load noise), the real camera mount geometry, and domain randomisation of lighting, mat and
table colours, field of view and sensor noise on every scene.

**Safety, checked on every try.** Before anything moves, the planned grasp pose is checked for
reach (grasp point within 31 cm of the base axis) and for ≥ 6 mm clearance between every arm part
and the table. Otherwise the grasp is refused and counted as a failure (free negative data). The descent stops by itself if the
fingers land on the object (the tip lags its goal by > 8 mm). Joint speed is capped at 1 rad/s
and tip speed at 10 cm/s, the same as the hand teleop. A try is marked unsafe if any arm part
touches the table or a joint comes within 0.02 rad of its limit. All 700 test tries (7 checkpoints × 100)
were safe. In practice, 1 of 1,500 tries touched: at 32 cm reach, the fully stretched arm sags
about 9 mm under the fitted servo model, more than the planned clearance. The 31 cm reach cap
was added for that. The selected model scored the same 94% with the cap.

## What went wrong on the way (and what fixed it)

| run | problem found | fix |
|---|---|---|
| 1 | 2 of 500 far-reach tries brushed the table (servo sag) | clearance check before moving; grasp 9 mm higher (the lowest jaw part sits 8 mm below the finger-tip frame) |
| 2 | held-out success peaked at 87%, then fell to 76% (late training unstable, overfitting the replay) | cosine learning-rate decay, stronger weight decay, ±4 px shift augmentation, checkpoint picked on separate validation scenes |
| 3 | objects in the lower-left of the wrist image were missed again and again: the fixed jaw hides that corner of the view | moved the practice mat into the clear part of the image |
| 4 | single objects were then too easy: hand-coded vision got 95%, nothing left to learn | cluttered scenes of 1-4 touching objects plus L/T shapes (hand-coded drops to 60%, 31% with 4 objects) |
| 5 | final run, results above; 1 practice touch at 32 cm reach | 31 cm reach cap |

## Files

| file | what |
|---|---|
| `model/grasp_scene.xml` | table, practice mat, 4 re-shapeable object bodies, overview camera |
| `so101_sim/grasp_world.py` | one practice try: look, reach, descend, close, lift, load label, self-reset, safety |
| `so101_sim/grasp_net.py` | dense grasp-map FCN (PyTorch), rotation by input rotation, sparse training |
| `scripts/self_grasp.py` | the overnight loop, baselines, held-out tests, logs |
| `scripts/grasp_video.py` | curve, timelapse, before/after video, grasp-map figure |
| `tests/test_grasp.py` | servo label on a good grasp, a miss and a too-wide grasp; map/training consistency; camera geometry; clutter scenes on the mat without overlaps |
| `results/grasp/` | `log.csv` (every try), `eval.csv`, `baselines.json`, `selected.json`, `model_best.pt` (the selected model), `model.pt` (last), `curve.png`, `grasp_maps.png`, `timelapse.mp4`, `before_after.mp4` |

## Run it (Windows, native, same venv)

```powershell
cd D:\SO101_pUSH\so101-sim
.venv\Scripts\activate
pip install -r requirements-grasp.txt          # torch (CPU), pillow, imageio

python -m pytest -q tests\test_grasp.py
python scripts\self_grasp.py --tries 300       # quick: ~15 min
python scripts\self_grasp.py                   # full: 1,500 tries + 7 held-out tests, ~1.5-2 h
python scripts\grasp_video.py --all            # curve.png, grasp_maps.png, timelapse.mp4, before_after.mp4
```

Simulation only: none of these scripts open the serial port.

## Limitations (honest list)

- These are simulation results. The servo model is fitted to this arm, but the rendered camera is
  not a Pi camera: expect a drop on real images until the network is fine-tuned on them (step 3 below).
- Objects are rigid primitives. There are no soft, shiny, transparent or very thin objects, and no
  bin walls.
- The arm only grasps from straight above at one fixed height (17 mm). Tall objects get grasped near
  their base.
- With 4 touching objects it still misses 3 of 13. Pushing the objects apart first (the "push" half
  of Zeng et al.) is the natural next step.

## Real arm: original plan (first grasp done, see the last section)

1. Pi camera on the printed wrist mount, streamed to the PC (Pi → PC over Wi-Fi, MJPEG). Check
   the camera pose against `wrist_cam` in `so101.xml` with a printed checkerboard.
2. Measure the gripper label on the real servo: Present_Load and Present_Position with the
   gripper closing on nothing and on 5 objects, then set `LOAD_THRESHOLD` / `GAP_THRESHOLD`.
   Limit the stall time to 1 s per try so the gripper servo stays cool. Read the temperature
   register and pause above 50 °C.
3. Fine-tune the sim-trained network on the real arm overnight (same loop, real images). Before
   every run, the arm starts folded at rest and the area is clear. The abort rules from
   `real/sysid_run.py` stay on: load > 85% for 0.3 s, tracking error > 25°, temperature,
   voltage.
4. A shallow tray with sloped edges keeps objects in view; if no object is seen for 3 looks,
   the arm parks and waits.

## References

- A. Zeng et al., *Learning Synergies between Pushing and Grasping with Self-supervised Deep RL*, IROS 2018.
- L. Pinto, A. Gupta, *Supersizing Self-supervision: Learning to Grasp from 50K Tries and 700 Robot Hours*, ICRA 2016.
- S. Levine et al., *Learning Hand-Eye Coordination for Robotic Grasping with Deep Learning and Large-Scale Data Collection*, IJRR 2018.
- V. Satish et al., *On-Policy Dataset Synthesis for Learning Robot Grasping Policies Using Fully Convolutional Deep Networks* (FC-GQ-CNN), RA-L 2019.
- A. Zeng et al., *Transporter Networks*, CoRL 2020.

## Real arm: first grasp (2026-12-21)

The sim pipeline was moved to the real SO-101 with its gripper camera (USB, 640x480).
`real/self_grasp_real.py --real --confirm-clear --grasp` does one slow grasp:

1. unfolds to a look pose (camera ~17 cm above the table) and closes the gripper once on nothing
   as a reference;
2. finds the yellow object by colour and projects its outline onto the table through the MuJoCo
   camera model at the measured joint angles;
3. plans a top-down grasp across its short side. Every goal is checked in MuJoCo: clearance
   >= 1 cm, servo limits, self-contact;
4. descends at 2 cm/s with touch detection, closes, lifts, and labels the try from the gripper
   servo alone;
5. puts the object back and folds.

`real/live_view.py` shows the live camera (ArUco + object outline) next to a MuJoCo mirror of the
real arm, and saves an mp4 plus screenshots.

![First real grasp, video](docs/media/grasp_real_live.gif)

*The first real vision-based grasp at 1.5x speed: approach, close, lift, servo label SUCCESS.
[Full run at normal speed (mp4, 1:49)](docs/media/grasp_real_live.mp4).*

![First real grasp](docs/img/grasp_real/grasp_sequence.jpg)

*The first real grasp, gripper camera (left of each pair) and MuJoCo mirror (right). Top: descend,
close. Bottom: lifted, and back on the table just before the jaws open. The sim jaws and the
yellow disc are drawn from the servo readings and the camera outline.*

![Look pose](docs/img/grasp_real/1_look.jpg)

*The look pose: the duck outlined in the real picture, and the same outline on the sim table.*

**First success** (rubber duck, 59 x 72 mm, 23.5 cm out): jaws opened 89 mm, servo label SUCCESS
(jaws stopped 0.43 rad open vs 0.01 empty, load 200 vs 31 empty), no safety aborts. The lift goal
was 10 cm above the table; by the joint readings the jaws went from 3.4 to 8.8 cm, a rise of
about 5.4 cm.

Before it: 4 safe refusals (object partly out of view, too wide for the old 101 mm jaw limit, an
IK solve that did not converge at the wrist limit), each followed by a slow fold back.

This is one success on one object. It uses colour detection, not the self-taught network.

Next: self-taught practice on the real arm (repeat, label, retrain), the sim-trained grasp map on
real images, more objects.
