# 43 facts: next stage on the best d1b checkpoint (5 Dec 2026)

## Owner's request (5 Dec, before going to sleep)

1. Find the best d1b checkpoint. Then plan the next stage on it, discuss with Codex, train, evaluate and report the
   final results.
2. "In the starting the bot is pitching down which should not be done."
3. Goals:
   - reach higher speeds with the available headroom and margin, considering all cases and the sim-to-real gap;
   - optimise the 100 m dash time on a football field, for hardware;
   - robustness in different cases;
   - high-speed 100 m dashes with payload too;
   - if possible, better velocity tracking (mean speed closer to the command);
   - **posture, stance and robustness must not be compromised.**
4. Use all GPUs (parallel runs on one GPU are fine). Keep the server disk under quota.

## Candidates

All measured with the same batteries (see `41_m36b_vs_d1b.md`, `41_hardware_speed_estimate.md`).

| | m36b @6997 | e1 @7196 (m36b + plan 41 randomisation) | d1b @199 (R33 + m36 0 ms labels) |
|---|---|---|---|
| 100 m on the 33-35 wheel at 0 / 20 ms (D33) | 18.0 / 19.2 s | 18.0 / 19.1 | 18.2 / 17.9 |
| Delay 25 / 30 ms, 12 runs | 19.5 / 21.5, contacts 1 / 4 | 19.0 / 20.1, clean | 17.6 / 17.9, wheel-wheel touches 7 / 12 |
| Random robots, unloaded: held median, falls | 4.95 m/s, 0 | 4.99, 0 | **5.33**, 1 |
| Random robots, loaded: falls | 2 | 1 | **12** (front load, at full speed, with sag) |
| Mid-speed tracking rms | 0.29 | 0.30 | **0.14** |
| Obstacles (multi-seed) | 23/36 | – | 15/36 |
| Soft ground at 20 ms | 1 contact | clean | contacts in every run |
| Battery sag ×0.7 | clean | clean | falls 4/4 at 0 ms |
| Grass (96 runs) | 0 falls, 6 contacts, held 5.4-6.1 | 0 / 15 | 0 / 17, held 5.6-6.6 |
| Slopes | – | – | climbs 0.15-0.5 m/s slower than m36b |

## Launch pitch

Positive = nose down; measured on CPU; the command steps to 7 at t = 1.0 s.

- **d1b** stands level (0.3°). About 0.7-0.9 s into the launch (vx about 2.4 m/s) it dips **2.6-3.3° nose-down**
  and drops 4 cm in height (0.44 → 0.40 m). With 10 kg on the front trunk corner the dip is **5.6°** (standing 2.8°).
- **m36b and e1** stand at 3.0-3.1° nose-down and reach 3.4-3.5° at the start of the launch. With a front payload,
  4.7° standing and 5.0° peak.
- **Existing rewards:** `nose_down` (`_pitch_cost`) is free up to 7° nose-down in the launch window and 12° otherwise,
  so the dip costs nothing. There are also `d_pitch`, `loaded_pitch_rate`, `fast_tilt_rate` and
  `forward_high_nose_down` (the last is removed in this lineage).

## What d1b's task already randomises

Task Phase4-R33 (r14d's task `phase4_r9_env_cfg` plus `wheel_plant`):
- friction 0.25-1.5 at startup;
- encoder bias ±0.015;
- payload and inertia: `base_inertia`, `payload_full_cases` (30 %, 10 kg, COM cases ±7 cm x / y, 14 cm z),
  `payload_ps_uniform` 10 %;
- 250 N pushes;
- yaw moment;
- measured leg law with `exact_frac 1.0` (nominal leg motor);
- `_r1_motor`: flip braking and leg kp ×U(0.85, 1.15) on 50 %;
- delay 0 / 10 / 15 / 20 / 30 ms;
- wheel plant 33-35 rad/s, 15 % hedge.

Not randomised: kd, leg torque, supply sag (motor speed axis), sensor delay, rolling resistance, ground softness.

## The trainer

R14BCPPO ← R7 (R6 + R5) ← R3 ← R2 ← R1 ← `joint_bc.TrackBCPPO`. This is NOT `joint_bc_m22.TrackBCPPO`, which carries
plan 41's `xt_dr` flag.
- `_r1_weights(obs)` returns per-output weights W [n, 16], targets and row sets (`r1_obst`, `r1_loaded`, `r1_stop`,
  `sprint`, `stand`, `r14_top_teach`, `r14_hold`).
- The anchor copy is lambda `XT_Y_BC` = 100.
- `XT_R14_HOLD_W` 3 holds obstacle and loaded-stop rows to the anchor.
- The per-episode delay reaches the trainer through `extras["r5_lag"]` → `xt_r5_lag`, the same pattern a plan-41-style
  flag would use.

## Plan 41 results (the randomisation recipe on m36b)

- `leg_motor_dr` at 70 % (kp ×0.75-1.2, kd ×0.7-1.3, sag ×0.85-0.95 on 50 %, torque ×0.8-1.0 on 25 %) with a 0.1 copy
  weight on randomised sprint rows, 200 updates:
  - random-robot failures 26 → 15;
  - 30 ms clean;
  - kd ×0.7 at 20 ms contacts 11 → 3 of 12;
  - speed unchanged;
  - low kp not fixed.
- The control arm (delay mix only) gained part of that.
- The rear-knee hinge at weight 0.5 did nothing.

## Hardware speed estimate

Model-based, not hardware-validated: `41_hardware_speed_estimate.md`.
- Expected unloaded held about 5.0 m/s for m36b / e1; d1b about 5.3.
- Sensitivity per unit: about −0.025 m/s per ms of delay, −0.3 m/s per 10 % sag.
- Long grass −0.4 to −0.6 m/s.
- The rear knee is past its zero-torque speed about 15 % of a command-7 dash.

## Best d1b checkpoint

Selection running: @40, 80, 120, 150, 170, 190 against @199 on delay 0-50 ms, payload 2.5-12.5 kg, stops and the
120 random robots. To be filled in.
