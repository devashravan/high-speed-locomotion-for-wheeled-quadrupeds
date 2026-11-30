# Facts for planning: use the legs on slopes (1 Dec 2026)

Owner goal: on slope terrain the robot does not use its legs while climbing or descending. Legs should help it climb
faster, hold speed on the descent, and stay stable. Standing rules: gait must not degrade, flat margins (dash, mid-speed
tracking, launch, pushes, lateral, stand, obstacles, payload) must hold; target delay 15 - 20 ms; measure before
changing anything. The exported network (360 obs -> 16 actions, actor obs layout) cannot change.

Compute: server GPUs 0 and 3 (A6000) are idle now; GPU 2 is ~50 % used by someone else; GPU 1 is busy. A 90-update
stage takes ~17 min of training at 4096 envs; a full gate (run_gate.py, CPU, ~14 jobs) takes several minutes per
checkpoint.

## Method in use

PPO + BC (lambda 100) to a frozen anchor (previous checkpoint). Chain r4s -> r5t -> r6a -> r6a2 -> r7t2 (current
candidate, r7t2 @70). r8s (running, from r7t2 @70): slope tiles 15 % of envs (pyramids, 10.5 m of slope per side,
20 -> 25 deg with terrain row, wheel friction on these columns U[0.75, 1.5]); moving slope rows get vx U(3, cap_env),
straight; per-env cap starts 3.0, +0.25 at reset if the episode's climbing steps (world vz > 0.3, at least 50) average
>= 0.6 of the command and no failure, -0.25 if failed or < 0.4; progress reward min(v, cmd)/cmd weight 1; overspeed
penalty r6b_over weight 2; BC x 0.25 on moving slope rows (XT_R6B_BC, rl/r6b_bc.py), full elsewhere.
r8s result so far: caps stuck (mean 3.09, max 3.75 at update 65), climb speeds unchanged at updates 20 / 30; slope
tiles ~34 - 36 % failed episodes in training.

## Measured on r7t2 @70 (gate slope cases: 2 m ramps, flip law, mu 0.8, robot 22.9 kg; climb / descent by sign of vz)

| case | seg | v along slope | body pitch | leg net W | leg + W | wheel net W | rim m/s | wheel target / actual rad/s | wheel tau / curve avail N m |
|---|---|---|---|---|---|---|---|---|---|
| 25 deg cmd 3 | climb | 1.84 | -13 deg | -5 | 12 | 336 | 2.39 | 33.9 / 27.8 | 3.06 / 5.34 |
| 25 deg cmd 4 | climb | 2.27 | -12 | 3 | 38 | 368 | 2.68 | 37.2 / 31.2 | 3.01 / 4.30 |
| 20 deg cmd 4 | climb | 2.76 | -9 | | | | 2.87 | 38.6 / 33.3 | 2.66 / 3.63 |
| 25 deg cmd 3 | descent | 3.35 | +16 | -51 | 7 | 159 | 3.00 | 37.3 / 34.9 | 1.15 / 3.13 |
| 30 deg cmd 3 | descent | | +20 | -70 | 16 | 135 | | | |
| flat vx3 | level | 2.89 | +2 | 0 | 2 | 281 | 3.06 | 39.5 / 35.6 | 1.98 / 2.93 |

- Climb: legs do ~0 net work. Leg joints move more than on flat (rms joint speed 0.9 - 2 rad/s vs 0.17; thigh
  oscillation 0.06 - 0.09 rad at 0.6 - 2 Hz), not propulsive. Posture: front calves more bent (-1.48 vs -1.38 flat),
  rear calves straighter (-0.97 vs -1.10), body pitch about half the grade.
- Wheel torque 3.0 N m vs ~5.3 N m available on the torque-speed curve; rims slip 25 - 30 %. Gravity along 25 deg needs
  95 N (2.0 N m per wheel); friction allows 0.8 x 204 N = 163 N. Wheel target only 34 rad/s on the climb vs 40 flat.
- Descent: legs absorb 50 - 70 W net; wheel torque ~1 - 1.5 N m (flipped braking law: braking is weak).
- Slope speeds (horizontal, m/s, climb / descent mean): 25 deg cmd 3 1.72 / 3.16, cmd 4 2.13 / 3.37; 20 deg cmd 4
  2.66 / 3.38; 25 deg cmd 1 0.75 / 1.64 (descent overspeed at low commands).

## Terms active on every row (r8s), possibly holding the legs

joint_pos_penalty -0.5 (L2 to default pose while moving), a20g_fore_aft -0.5 (fore-aft wheel spacing), d_calf -4,
d_tuckx -3, wheel_air_dwell -1 and s_flight -1 (wheel lift), wheel_clearance -1 / -2, action_rate -0.08,
smoothness -0.04, limb_contact -4, nose_down -0.4. base_height (-5) and flat_orientation (-2.5) are already
terrain-relative. Code: xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_r8_env_cfg.py (and parents
phase4_r6b_env_cfg.py, phase4_arm21s_env_cfg.py, phase4_arm20g_env_cfg.py), xterra_loco/mjlab/rl/r6b_bc.py,
eval_critic/run_gate.py.
