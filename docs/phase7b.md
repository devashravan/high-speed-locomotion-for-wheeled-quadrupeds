# Phase 7b: gait prior, narrow CaT, heading training, leg-speed exam

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase7b` · launcher `scripts/train_phase7b.sh` ·
checks `scripts/test_phase7b.py` · logs `logs/him_rsl_rl/mjlab/dhav1w/phase7b/`

## Why

Phase 7 `model_3000` (battery at full stick 4.0 m/s): zero falls, but legs locked (action change
rate 0.01 vs P5 0.27), top speed 3.1 m/s at any full-stick setting, 45 m / 63° drift over a 100 m dash.
Wheels alone top out at ~3.9 m/s, so the 6 m/s goal needs the legs to push.

## Changes

| # | Change | Where |
|---|---|---|
| 1 | **Gait clock + bound prior.** Per-env phase, f = 1.5 + 0.35·\|vx_cmd\| Hz (1.5–3.5). The policy sees [sin, cos]. `bound_gait_clock` rewards a bound contact schedule (front pair, rear pair half a cycle later, 35 % swing) above 3.2 m/s target speed (full at 4.2), weight 1.0. `beyond_roll_speed_linear` 1.5 → 2.5. Below 3.2 m/s nothing asks the legs to move. | `mdp/phase7b.py`, `rl/phase7b_model.py` |
| 4 | **Narrow CaT**: tilt and tumbling rate only (leg-link contact and torque rules removed); δ × 0.5 at 5 m/s. | `phase7b_env_cfg.py`, `mdp/phase7_rewards.py` |
| 5 | **Heading**: 45 % heading-controlled segments (was 30 %), per-env gain 0.8–2.5 (was a fixed 0.5), heading-target jumps ±0.6 rad every 2–5 s; `yaw_integral_tracking` +0.75; `heading_hold` −0.5 → −1.0. | `mdp/phase7b.py` |
| 7 | **Leg-speed exam** above 3.4 m/s: promote at rel err < 30 % (was 15 %), abs bar 0.8 + 0.15/(m/s); fall bars unchanged (raise < 5 %, lower > 12 %). Full-stick lane 30 % → 15 %, never on flat. | `phase7b_env_cfg.py` |

Deployment: the exported TorchScript carries its own gait clock (a `phase` buffer advanced on
every call, `reset()` zeroes it). Input/output and deploy.yaml are unchanged (verified: identical
observation block). It must be called **once per control step**, which is how our sim2sim and, we
assume, the evaluator run it. If it is never reset, the clock just starts at an arbitrary phase.

## Bugs fixed on the way (they also affected the Phase 7 run)

- **Warm start zeroed the wheel feed-forward** (`EstimatorPPO.load` restarts the blend at 0). A donor
  trained at 1.0 lost its nominal wheel speed and collapsed; a 3-iteration warm-started run fell at
  0.4 m in sim2sim. `AdaptivePPO.load` now keeps the donor's blend.
- **First update at learning rate 1e-3** moved a warm-started policy by KL ≈ 20. Phase 7/7b now start at 1e-5.
- `train.py` put `...-Phase7b` runs in `dhav1w/highspeed/`; the bucket rule now accepts `phaseNx`.

## Verified locally (CPU, mjlab 1.5.3 / rsl_rl 5.4.0)

`test_phase7.py` PASS, `test_phase7b.py` PASS:
- clock and obs exact;
- TorchScript with its own clock equals the model with the env clock over 80 real steps (max |Δa| 1.5e-7);
- full-stick lane never on flat; per-env heading gains;
- warm start from P7 `model_3000` → 3 iterations → export → sim2sim dash and steps course with no fall.

Whether a bound gait actually emerges is **not** known until the GPU run.

## What to watch

| Tag | Healthy |
|---|---|
| `Episode_Reward/bound_gait_clock` | rises once caps pass 3.2 m/s |
| `Curriculum/speed_levels/cap/flat/easy` | goes past 3.9 (the rolling limit) |
| `Episode_Reward/yaw_integral_tracking` | rises |
| falls (`Curriculum/terrain_levels/fall_frac/*`) | stay ≤ Phase 7's (2–14 %) |
| `Policy/mean_std` | not collapsing below ~0.3 early |

Check at ~2000 iterations by evaluating a checkpoint on the battery (dash top speed, action change
rate, heading drift). If no bound appears by 3000, raise `XT7B_GAIT_W` to 2.0; if falls climb, lower it to 0.5.
