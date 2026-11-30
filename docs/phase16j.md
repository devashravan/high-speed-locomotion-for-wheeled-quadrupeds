# Phase 16j: p16i_1000 + p16i_100's high-speed legs, level stance before the run, higher yaw steps, 6.5 -> 7.0 m/s

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16j`, launcher `scripts/train_phase16j.sh`,
checks `scripts/test_phase16j.py`, terms `xterra_loco/mjlab/tasks/velocity/mdp/phase16j.py`,
algorithm `xterra_loco/mjlab/rl/phase16j_model.py`, config `config/dhav1w/phase16j_{env,rl,tasks}.py`.
Warm start: p16i `model_1000.pt`.

## Why (measured in MuJoCo, 2026-11-29)

| | p16i_1000 | p16i_100 |
|---|---|---|
| Blade Runner / ladder / launch ok | 143 / 44/44 / 34/34 | 146 / 43/44 / 29/34 |
| Speed held at a 6 m/s command | 4.77 m/s | 5.74 m/s |
| Stride at 6 m/s, thigh / calf std (rad) | 0.118 / 0.190 | 0.178 / 0.248 |
| Leg torque saturation at 6 m/s | 6 % of the time | 33 % |
| Pitch standing before the run | **+9-10 deg nose-down** (front thigh 0.45, calf -1.68 vs default 0.65 / -1.44) | +4.7 |
| 2 m/s: thigh / calf std | 0.034 / 0.023 (legs and wheels) | 0.009 / 0.023 (rolling) |
| Spot turn wz 1.5: thigh / calf std | 0.046 / 0.099 | 0.079 / 0.177 |

The nose-down stance is the same in the training sim (`probe`: 10 deg at zero command), so it is a
learned stance, not a sim-to-sim gap; it snaps to -2 deg when the run starts (the dip you see).

## Changes

| # | Change | Term (weight) |
|---|---|---|
| 1 | High-speed legs from p16i_100: after every PPO update the actor's LEG actions are pulled toward p16i_100's, only where the command is >= 4 m/s (full from 5), the estimated speed is already >= 3 m/s (not the launch) and the turn is < 0.5 rad/s. Wheels are never copied. Weight 0.5 -> 0.1 over 600 updates | `DualAnchorPPO` (`XT16J_TEACHER_HI`) |
| 1 | Keep p16i_1000 below 3 m/s: all actions pulled toward p16i_1000 itself while walking / rolling straight at 0.3-3 m/s at speed (not standing, not launching, not turning). 16i's stride reference and low-speed wheel cap stay | `DualAnchorPPO` (`XT16J_TEACHER_LO`, 0.3); `gait_ref16i`, `wheel_share` |
| 2 | Torque: leg torque reserve from 85 % of the available torque (16i: 90 %), weight -0.5 -> -2 | `leg_torque_reserve` (-2) |
| 3 | Level before the run and through the launch: pitch (both ways) and roll beyond 1 deg cost ((a - 1)/3 deg)^2 while standing with zero command (also the launch lane's hold) and for 1 s after the launch; standing hold before a launch 0.8-2.0 s (16i 0.5-1.5) so it is trained | `prerun_level` (-3) |
| 4 | Yaw steps higher: in turns (\|wz\| >= 0.3, full from 0.8, \|vx\| <= 2) each wheel in the air paid for its height above the lowest wheel up to 6 cm | `turn_lift` (+1.5) |
| 4 | Yaw steps smoother: leg-target second difference squared in the same turns | `turn_smooth` (-0.1) |
| 6 | Ride height while running: p16i_1000 runs at 47-49 cm (training sim and MuJoCo; stands 42.4, member A all_obj runs 43.7). Above 45 cm costs ((h - 0.45)/0.02)^2 running on smooth tiles (from 1.5 m/s, full at 2.5); trunk vertical speed costs (vz/0.2)^2 running (less bounce, better COT). The stance band keeps it >= ~41.5 cm, so the target window is ~41.5-45 cm with room for the stride | `ride_cap` (-2), `run_bounce` (-0.3) |
| 5 | Flat cap starts at 6.5, the stability exam raises it 0.1 m/s at a time (16i 0.25), cooldown 1080 steps, up to 7.0; never below 6.5. deploy.yaml lin_vel_x [-1, 7.0] | `speed_levels` |

Stance, launch (no lock, quiet legs, launch damp), level-to-surface and wheel terms: as 16i.
Runner: 16i's network and settings (lr 3e-5, KL 0.01, entropy 0.002, leg std floor 0.12, actor
frozen 50 updates), 2500 iterations, saved every 100.

## Knobs

`XT16J_TEACHER_HI`, `XT16J_TEACHER_LO`, `XT16J_HI_W0` 0.5, `XT16J_HI_W1` 0.1, `XT16J_HI_FADE` 600,
`XT16J_HI_ON` 4.0, `XT16J_HI_FULL` 5.0, `XT16J_HI_VHAT` 3.0, `XT16J_LO_W` 0.3, `XT16J_LO_MAX` 3.0,
`XT16J_TORQUE_W` -2, `XT16J_TORQUE_U0` 0.85, `XT16J_PRELEVEL_W` -3, `XT16J_PRELEVEL_FREE` 1 deg,
`XT16J_LIFT_W` 1.5, `XT16J_LIFT_H` 0.06, `XT16J_SMOOTH_W` -0.1, `XT16J_HOLD_LO/HI` 0.8 / 2.0,
`XT16J_RIDE_W` -2, `XT16J_RIDE_MAX` 0.45, `XT16J_BOUNCE_W` -0.3, `XT16J_VX_START` 6.5, `XT16J_VX_TOP` 7.0, `XT16J_STEP_UP` 0.1, `XT16J_COOLDOWN` 1080, `XT16J_LR`,
`XT16J_KL`, `XT16J_ENTROPY`, `XT16J_FREEZE` 50, `XT16J_ITERS` 2500, `XT16J_SAVE_EVERY` 100.

If it crouches or the stride shortens (wheel scuffing, knee_fold up): `XT16J_RIDE_MAX=0.46` or `XT16J_RIDE_W=-1`. If low-speed rolling creeps back (2 m/s thigh std < 0.03): `XT16J_LO_W=0.6`. If the 6 m/s stride
saturates the motors (Blade Runner leg_sat up): `XT16J_HI_W0=0.3` or `XT16J_TORQUE_W=-4`.

## Run

DOD (single GPU): put `model_1000.pt`, `model_100_jit.pt`, `model_1000_jit.pt` in `~/inter_iit_mp1/p16i_run`, then `bash scripts/train_phase16j.sh` (no other settings). Elsewhere:

```bash
WARM=.../phase16i/.../model_1000.pt TEACHER_HI=.../model_100_jit.pt TEACHER_LO=.../model_1000_jit.pt \
  DEVICE=cuda:0 bash scripts/train_phase16j.sh
```

TensorBoard: `anchor_hi` / `anchor_hi_share`, `anchor_lo`, `prerun_level`, `turn_lift`,
`speed_levels/cap/flat` (6.5 -> up to 7.0).

## Verified (CPU, Mac, 2026-11-29)

`scripts/test_phase16j.py` PASS: 10 deg nose-down standing costs 9.0, level 0, 10 deg while running 0;
turn lift 0.5 for two wheels 6 cm up in a spot turn, 0 running straight; square-wave stepping costs
~300x a sine; anchor masks as designed. Three training iterations on CPU (64 envs, no warm start,
both teachers loaded, freeze 0) ran with both anchors and all new terms live, flat cap 6.5, deploy
lin_vel_x [-1, 7.0]. The warm start from model_1000.pt was not run locally (checkpoint on GPU host B).

## Evaluate

Every 100 iterations: Blade Runner (150) + ladder + launch, plus MuJoCo: pitch before the run (aim
< 2 deg), speed held at 6 / 7 m/s, stride at 6 m/s, leg_sat, 2 m/s leg std (must stay >= 0.03),
spot-turn leg lift. Compare with p16i_1000 and p16i_100.
