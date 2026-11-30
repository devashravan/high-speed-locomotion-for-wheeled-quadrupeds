# Phase 16i: p16h_1400 with legs at every speed, free launch, level trunk, 6.5 m/s and up

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16i`, launcher `scripts/train_phase16i.sh`,
checks `scripts/test_phase16i.py`, terms `xterra_loco/mjlab/tasks/velocity/mdp/phase16i.py`,
config `config/dhav1w/phase16i_{env,rl,tasks}.py`. Warm start: p16h `model_1400.pt`.

## Why

p16h_1400 (Blade Runner 137/150, ladder 40/40) holds almost exactly the commanded speed, but:

| Seen on p16h_1400 | Cause in 16h |
|---|---|
| Legs still up to ~3 m/s, wheels only | `gait_ref16h` starts at 3.5 m/s; nothing asks for a stride below it |
| Poor yaw, turns on the wheels | same; p16d turned with its legs because its walking cap limited the wheels |
| Body unstable at the start of a run | `launch_lock` held the legs at their launch angles for 1 s, stance band x6 at launch |
| Calf command before the run, downward-force imbalance at the start | the first 0.5 s after a reset was free (`stand_lock` settle window), and only joint *motion* cost, not the commanded targets |

## Changes

| # | Change | Term (weight) |
|---|---|---|
| 1 | Stride reference from 0.3 m/s: walking trot 2.4-3.4 Hz (thigh std 0.05-0.09, calf 0.04-0.10 rad) growing into 16h's 4.2 Hz sprint stride by 6 m/s; gated by effective speed \|vx\| + 0.6 \|wz\|, so turning on the spot asks for a stride | `gait_ref16i` (+2.5); 16h `gait_ref` off |
| 1 | Soft low-speed wheel cap: 2.5 rad/s + 60 % of the speed at <= 1 m/s, 100 % by 3.5 m/s, no limit above; squared cost above it. Turning on the spot allows 2.5 rad/s, so yaw needs the legs | `wheel_share` (-1) |
| 2 | No stance lock at launch: leg lock off, launch stance band x6 -> x1.5; only body bob and pitch / roll rate damped for 1 s | `launch_lock` 0, `launch_damp` (-1) |
| 3 | Quiet legs before the run: leg *target* changes cost from the first step until the launch (including the launch lane's hold) and for 0.15 s after it; the target before a reset counts as the default stance, so a calf command on step 1 costs in full | `leg_quiet` (-0.5); `stand_lock` -2 -> -1 |
| 4 | Trunk parallel to the ground: angle between the trunk's up axis and the terrain scan's mean normal (1.6 x 1.0 m) beyond 2 deg; on flat this is level | `surface_level` (-8); 16h `body_level` off |
| 5 | Speed: flat cap starts at 6.5 m/s (16h 6.0). The speed exam promotes it by 0.25 m/s whenever falls < 10 % and shortfall < 15 % (over >= 1000 s scored), up to 7.5; falls demote it, never below 6.5. Rough-tile ceilings unchanged (3-3.5 m/s). deploy.yaml lin_vel_x [-1, 7.5] | `speed_levels` |

Runner: 16h's network (mirror, 39.5 rad/s wheel cap, history 6) and AnchorPPO **without a teacher**
(an anchor to p1_2159 / p16h would pull back to the rolling-only low-speed gait); actor frozen 50
updates while the critic learns the new terms; lr 3e-5, KL 0.01, entropy 0.002, leg std floor
0.12; 1500 iterations, saved every 100.

## Knobs (env vars)

`XT16I_GAIT_W` 2.5, `XT16I_K_YAW` 0.6, `XT16I_SHARE_W` -1, `XT16I_SHARE_W0` 2.5 rad/s,
`XT16I_SHARE_LO` 0.6, `XT16I_SHARE_V_HI` 3.5, `XT16I_LAUNCH_GAIN` 1.5, `XT16I_DAMP_W` -1,
`XT16I_QUIET_W` -0.5, `XT16I_QUIET_AFTER` 0.15 s, `XT16I_STAND_W` -1, `XT16I_LEVEL_W` -8,
`XT16I_LEVEL_DB` 2 deg, `XT16I_VX_START` 6.5, `XT16I_VX_TOP` 7.5, `XT16I_LR` 3e-5, `XT16I_KL` 0.01,
`XT16I_ENTROPY` 0.002, `XT16I_STD_LEG_MIN` 0.12, `XT16I_ITERS` 1500, `XT16I_SAVE_EVERY` 100,
`XT16I_TEACHER` (none). All `XT16H_*` and older knobs apply underneath.

If it slows at 1-3 m/s (tracking drops): `XT16I_SHARE_LO=0.75` or `XT16I_SHARE_W=-0.5`.

## Run

```bash
DEVICE=cuda:2 WARM=path/to/model_1400.pt bash scripts/train_phase16i.sh
```

TensorBoard: `speed_levels/cap/flat` (6.5 -> up to 7.5), `gait_ref16i`, `wheel_share`, `leg_quiet`,
`surface_level`.

## Verified (CPU, Mac, 2026-11-29)

`scripts/test_phase16i.py` PASS: walking trot at 1 m/s pays 0.90, still legs at 2 m/s 0.04, spot
turn stepping 0.93 / still 0.00; wheel cost 0.18 for 1 m/s on wheels alone, 0 at 60 %, 1.21 for a
spot turn on wheels, 0 at 5 m/s; calf jump before the run 100 (clamped), slow ramp 1, while running
0; trunk 10 deg on flat 0.14 rad, parallel to a 10 deg slope 0. Two to three training iterations
on CPU (32-64 envs, no warm start) ran with all five terms live, flat cap 6.5, deploy lin_vel_x
[-1, 7.5]. The warm start from model_1400.pt was not run locally (checkpoint on DOD).

## Evaluate

Every 100 iterations: Blade Runner (150) + ladder + launch drop (`launch_check_dhav1w.py`, <= 2.5 cm),
plus leg amplitude at 1-3 m/s and the yaw turn (thigh / calf std, wheel speed at wz 1.5, vx 0),
against p16h_1400 and p16d_1600.
