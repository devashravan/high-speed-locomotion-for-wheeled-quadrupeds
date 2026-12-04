# Model card — DHAV-Hy high-speed locomotion

A blind velocity-tracking policy for DHAV-Hy (forward, sideways and yaw): checkpoint 6997 of run `m36b`. It is
trained and tested under the organiser's actual wheel speed limit (33-35 rad/s, modelled as wheel-joint damping), the
measured leg torque-speed curve and braking = the flipped motoring curve. On flat ground at the top forward command
(7 m/s) it peaks at 6.37-6.49 m/s and covers 100 m from standing in 17.5-17.9 s (W 35 / 34 / 33). Every joint stays
at >= 95 % of its torque limit for at most ~35 % of the dash. It is a single trained network.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2`
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0) with a behaviour-cloning term
  (`TrackBCPPO`, copy from a rule-wrapped teacher on selected rows); actor MLP `[512, 256, 128]` fed by a
  velocity-estimator MLP `[256, 128]`, critic MLP `[512, 256, 128]`, ELU, fixed LR
- **Control:** 50 Hz. Leg joints take position targets, wheels take velocity
  targets. Action scales: hip 0.125, thigh/calf 0.25, wheel 5.0. Gains as in `deploy.yaml` (unchanged).

## Interfaces

**Actor observation — 360 dims.** A 6-frame history, **term-major**: each term
holds its own 6 frames contiguously, oldest first. Per frame, 60 dims:

| term | dims |
|---|---|
| velocity command | 3 |
| base angular velocity | 3 |
| projected gravity | 3 |
| joint positions (rel. to default, wheels zeroed) | 16 |
| joint velocities | 16 |
| last action | 16 |
| base-pose command (height, pitch, roll) | 3 |

Term-major matters. A step-major layout of the same numbers is a different
input and the policy will behave like noise with no error raised.

**Action — 16 dims**, interleaved per leg in order FL, FR, RL, RR; within each
leg hip, thigh, calf, wheel. The first three are position targets, the fourth
is a wheel velocity target.

**Critic observation — 414 dims**, privileged: proprioception plus true base
linear velocity, contacts, terrain features and payload. Not available at deploy time.

The authoritative machine-readable version of all of this is `deploy.yaml`.

## Training

- **Command:** `scripts/mjlab/train.py` (task above), `--num_envs 4096`, one run per stage
  (`bash train/run_stage.sh 66_m36b`; stage file `train/stages/66_m36b.env`; all 66 stages in `train/LINEAGE.md`).
- **Lineage:** ... → m22 @5342 (drifting delay) → m26 @6000 (wheel limit 33-35) → m34 → m35 @6698 (shake rule) →
  **m36b @6997**: 300 iterations from 6698.
- **Teacher of the last stage:** rt3r25 (`checkpoints/teachers/m36b_teacher.pt`, rebuilt by `train/teachers/build_teachers_58_66.sh`): model_5500 wrapped by the slope rule, a
  rough-ground speed-estimate bias, X6 command feedback, the proportional shake rule and motor-rule trims; copied on
  flat unloaded straight rows, true climbs and unloaded rough tiles; payload and steering rows held to m26.
- **PPO:** **num_steps_per_env** 48 · **LR** 2e-5 fixed · **epochs** 5 · **minibatches** 8 · **γ** 0.99 · **λ** 0.95 ·
  **entropy** 0.001 · **clip** 0.2 · wheel limit randomised 33-35 rad/s.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10.0, MuJoCo-Warp 3.10.0.3, Warp 1.15.0, rsl-rl-lib 5.4.0, PyTorch 2.13.0.

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript policy, iteration 6997 | `fec7bab4f2842e5df6b267cd9ca94c0a1bbef4e500185c6e9802725c824f8e38` |
| `final_weights.pt` | full checkpoint (actor, critic, estimator) = `checkpoints/66_m36b/model_6997.pt` | `64f841b58ae6669c8bb48b03ad79660d65cff357c7a11c5a6a30752202fc44f7` |
| `deploy.yaml` | action/observation/gain contract | `d039fa4b58240d32e46a317b8a875bebd036fe202fed7f76bf22f1904753c1e9` |
| `agent.yaml` | runner config | `3e763c7d23654b3ade0890508af052301fa3b33b8663238f1c9c75b6e830002d` |

## Evaluation

**1. Command sweep** — `scripts/eval_policy_dhav1w.py` as shipped (its own motor model), flat terrain, 8 s per
command, 2.5 s transient discarded (means include the acceleration for the fast rows). No run fell.

| Command | Measured mean | Height (m) |
|---|---|---|
| vx −1.00 | vx −0.969 | 0.466 |
| vx −0.50 | vx −0.481 | 0.455 |
| vx 0.00 | vx +0.000 | 0.437 |
| vx +0.50 | vx +0.461 | 0.432 |
| vx +1.00 | vx +0.932 | 0.442 |
| vx +2.00 | vx +1.929 | 0.461 |
| vx +3.00 | vx +2.828 | 0.458 |
| vx +4.00 | vx +3.819 | 0.457 |
| vx +5.00 | vx +4.607 | 0.446 |
| vx +6.00 | vx +5.323 | 0.428 |
| vx +7.00 | vx +6.196 | 0.395 |
| vy −1.00 | vy −0.911 | 0.471 |
| vy −0.50 | vy −0.517 | 0.459 |
| vy +0.50 | vy +0.517 | 0.459 |
| vy +1.00 | vy +0.915 | 0.471 |
| ωz −1.00 | ωz −0.895 | 0.447 |
| ωz −0.50 | ωz −0.445 | 0.435 |
| ωz +0.50 | ωz +0.446 | 0.435 |
| ωz +1.00 | ωz +0.895 | 0.447 |

**2. 100 m dash and robustness** — scenario evaluator (`eval/scenario/eval_obj4.py`, battery `eval/scenario/zero5.py`), measured leg curve,
braking = flipped curve, wheel limit W, observation noise, 12-36 seeds per cell (results: `logs/eval/m36b/`).

| | W 35 | W 34 | W 33 |
|---|---|---|---|
| 100 m dash, command 7 | 17.53 s | 17.72 s | 17.92 s |
| peak forward speed | 6.41-6.49 | 6.37-6.41 | 6.28-6.32 |
| same command, 20 ms action delay | peak 5.78, 18.9 s | 5.73, 19.1 s | 5.68, 19.2 s |

- Uneven ground at command 7: 2 / 4 / 6 / 8 cm → 4.98 / 4.03 / 3.05 / 2.50 m/s, no falls. Blocks 5 cm: 3.32 m/s.
  Blocks 10 cm: 14 failures in 108 runs (rolls at ~2.1 m/s).
- Slopes 15 / 25 deg uphill: 3.48 / 2.17 m/s. 10 kg payload, flat: 4.84 m/s. 250 N side push at top speed: 0 failures
  in 36 runs per W.
- Commands 5-6.5 (576 dashes, 0 / 20 ms): 0 falls or self-contacts; command 5.75 holds >= 5.2 m/s mean and >= 5.0 m/s
  over every 10 m.
- Motor rule (share of the dash at >= 95 % torque, < 35 %): knee 34.9 % at W 33 / 34, 35.1-35.3 % at W 35; others lower.

## Known limitations

- **Top speed is about 6.4 m/s** under the 33-35 rad/s wheel limit; the 7 m/s row of the sweep is a mean incl. acceleration.
- **Delay that changes during a run** (0-20 ms, held ~100 ms) makes same-side front and rear wheels touch in the
  sprint in 13-22 of 36 runs; fixed 0 or 20 ms and per-step jitter are clean.
- **10 cm blocks:** rolls at ~2 m/s and fails 14 of 108 runs.
- **Under-commanded tracking at high speed:** command 6 gives ~5.3-5.7 m/s, command 5 ~4.6-4.8 m/s.
- **Not hardware-validated.** Simulation only.

## Reproducing

```bash
scripts/eval_hs_dhav1w.sh submission/final.pt
```

## Provenance

Config and code: this repository. Robot description (MJCF/STL/URDF):
xTerra Robotics.
