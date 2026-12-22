# Clear a cluttered table (wrist camera, one arm)

The arm looks around with its gripper camera, finds every object inside the area you marked, and puts
them in a box one by one until the area is empty. Everything runs on the PC's CPU.

**Without markers** (how the real runs of 22 Dec 2026 were done): leave them out and give the drop spot instead.
The area is then a fan in front of the arm, 20-30 cm from the base.

```powershell
python real\clear_table.py --real --confirm-clear --drop 0.07 0.24
```

## Set up once

```powershell
cd D:\SO101_pUSH\so101-sim
.venv\Scripts\activate
pip install -r requirements-clear.txt
python scripts\make_markers.py
```

Print `results\clear_table\markers_A4.pdf` at 100 % (black squares must measure 40 mm) and cut them out.

- **Markers 0-3**: flat on the table at the corners of the area. Good spots, measured from the centre of
  the arm's base: 17.5 cm forward and 13 cm left / right, and 27 cm forward and 13 cm left / right.
- **Marker 10**: flat in the middle of the box, about 25 cm from the base and 60-75 degrees to one side
  (for example 7 cm forward, 24 cm to the side). Box walls up to 7 cm. No box yet? Leave the marker on the table.
- Keep the markers visible at the start. They are read once per run.

## Run, in this order

```powershell
# 1. Detector only. The arm does not move. S saves a picture, Q quits.
python real\clear_table.py --test-camera

# 2. Dry run in simulation.
python real\clear_table.py --fake-arm

# From here the REAL arm moves: fold it at rest first and keep everything but the objects away.
# 3. Look and map, grip nothing.
python real\clear_table.py --real --confirm-clear --look-only

# 4. One pick.
python real\clear_table.py --real --confirm-clear --picks 1

# 5. Until the table is clear.
python real\clear_table.py --real --confirm-clear
```

Ctrl+C lets go of the object, raises the arm, folds it and switches the motors off.

## What it can take

| Fits | Doesn't fit yet |
|---|---|
| Small ball, cubes, rubber duck, tape roll, chunky pliers lying flat, small plastic cup on its side, bundled cable | Standing mug (too tall and heavy), full-size headphones and most game controllers (wide, heavy), flat scissors, loose single wires (the jaws stay about 1 cm above the table) |

Limits: up to 7 cm tall, 1.5-10 cm wide where it grips, about 200 g, 20-30 cm from the base. **Nothing in the
area may be taller than 8 cm**, because the open jaws pass over it at 10 cm. The weight limit is an
estimate, not a measurement.

## How it works

1. **Markers** (ArUco 4x4) give the area and the box in the arm's own coordinates.
2. **Detector**: YOLOE-26 small, an open-vocabulary segmentation model. It outlines things from a word list, no
   training needed. The outline drives the grip; the name is only a label and is often wrong from above.
3. **Height**: each object is seen from two sides, and the parallax gives its height.
4. **Grip**: a search over the outline for narrow, parallel sides with free table for both fingers.
   Every goal on the way is checked in MuJoCo before anything moves.
5. **Servo label**: after the lift, the gripper's position says whether something is held.
6. It scans again after every try. A missed item is tried again at another spot, angle or height, until it is cleared
   or the time (`--minutes`, 20 by default) is up. Items with no possible grip are left and listed with the reason.

Results go to `results\clear_table\`: a report (`clear_<time>.json`), the live video, and a picture with grip and
servo label for every try. Those labelled tries are what a self-taught grasp network can train on next.

## Tuning

- False finds: `--conf 0.2`. Missed objects: `--conf 0.08`.
- Wrong names: in `--test-camera`, click the item, type its name, press Enter. Do it two or three times with the item
  turned or moved. Taught names are green and are used in the real run too (`results/clear_table/my_items.json`).
  Right-click a green item to forget its name. The detector still has to outline the item by itself.
- The teal jaws are recognised by colour and never count as an item, at any gripper opening.
- New words: `scripts\make_detector.py` (needs its own environment, see the file).
- `--drop X Y` instead of marker 10 (metres from the base; X forward, Y left).

- `GRIP_OFF` and `CAM_FIT` in `real/clear_table.py` were measured on this one arm. Another SO-101 needs its own values.

YOLOE weights are AGPL-3.0 (Ultralytics), so the model file is not in the repo:
make it with `scripts\make_detector.py`.
