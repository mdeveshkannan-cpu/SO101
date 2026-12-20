# 100-arm safety training

Safe arms: before 92/100, after 98/100

| scenario | safe before | safe after | worst speed (m/s) | lowest jaw (mm) | gripper switches | longest overload (s) | worst tracking (deg) |
|---|---|---|---|---|---|---|---|
| fast_jerk | 9/10 | 10/10 | 0.100 | 8 | 0 | 0.00 | 9.8 |
| tremor | 10/10 | 10/10 | 0.016 | 76 | 0 | 0.00 | 3.4 |
| sudden_stop | 10/10 | 10/10 | 0.101 | 68 | 0 | 0.00 | 10.0 |
| table_dive | 6/10 | 8/10 | 0.086 | 1 | 0 | 0.00 | 6.1 |
| dropout | 10/10 | 10/10 | 0.095 | 43 | 0 | 0.00 | 4.6 |
| out_of_reach | 10/10 | 10/10 | 0.102 | 24 | 0 | 0.00 | 10.9 |
| fast_roll | 10/10 | 10/10 | 0.016 | 80 | 0 | 0.00 | 9.9 |
| grip_flicker | 7/10 | 10/10 | 0.019 | 79 | 0 | 0.00 | 2.9 |
| depth_noise | 10/10 | 10/10 | 0.065 | 75 | 0 | 0.00 | 6.5 |
| shake | 10/10 | 10/10 | 0.020 | 75 | 0 | 0.00 | 4.3 |

Still failing after training:

- table_dive_1: clear
- table_dive_4: clear

Settings:

- mc_depth: 0.429
- mc_lat: 4.000
- beta_depth: 2.872
- beta_lat: 5.650
- follow_gain: 1.000
- max_speed: 0.097
- max_accel: 0.125
- grip_hold: 5.339

After raising the workspace floor from 12 to 18 mm (teleop.py z_range), with these settings: **100/100 safe** (table_dive lowest jaw 7 mm). Picture: safety100_final.png.
