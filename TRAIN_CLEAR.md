# 100 arms teach themselves to clear a desk (simulation)

```powershell
cd D:\SO101_pUSH\so101-sim
.venv\Scripts\activate
pip install -r requirements-grasp.txt
python scripts\train_clear.py
```

It runs by itself, only in simulation: the real arm is not used and can stay unplugged. Stop it with Ctrl+C at any
time; finished rounds are saved, and the same command goes on from there. Keep the PC from going to sleep.
Too slow or too hot? `--workers 4`. More training later: `--rounds 80`.

One round = 100 arms, each with its own desk of 3-6 items, 20-36 cm from the base and 75 degrees to each side. The arm
looks in three directions, the shared network picks a grasp, and the gripper servo says if it holds something. That
is the only teacher. After each round the network learns from all tries so far.

Watch all 100 arms live: `python scripts\train_clear.py --live`. White edge = moving now, green = cleared, orange = items
left, dimmed = waiting. A few desks move at a time. Q closes the window and the training goes on. Already training without it? Press Ctrl+C right after
a `round ...` line appears, then start it again with `--live`.

Results in `results\clear_train\`:

- `round_001.png` ...: all 100 desks after each round. Green edge = cleared, red to yellow = items left.
- `video_round_001.mp4` ...: nine arms at work, in round 1 and every fifth round.
- `learning.mp4`: the round pictures in a row.
- `curve.png`, `log.csv`: progress, with a score on the same 40 validation desks every fifth round.
- `model_best.pt`: the best network on those desks.

Final score on 100 desks it has never seen, with a video: `python scripts\train_clear.py --test`

What is simplified: carrying to the box is not simulated (the item is removed once it is held and lifted), the camera
picture of an empty desk is known, and objects are plain shapes. The sag of the stretched arm comes from the servo
model, not from a measurement. The trained network is not connected to `real\clear_table.py` yet.

## Result (22 Dec 2026)

![Training curve](docs/img/clear_table/training_curve.png)

40 rounds. On the same 40 validation desks, fully cleared desks went from 50 % to 95 %, flat after about round 15. The
best network then cleared 92 of 100 desks it had never seen (98 % of the items) with 0 table touches in 797 tries.
