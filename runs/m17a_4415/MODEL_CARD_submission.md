# Model card — DHAV-Hy high-speed locomotion

A velocity-tracking policy for DHAV-Hy (forward, sideways and yaw), checkpoint 4415
of run `m17a`. It reaches 6.90 m/s peak on flat ground (100 m from standing in 16.6 s).

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2`
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0) with a behaviour-cloning term
  (`TrackBCPPO`); actor MLP `[512, 256, 128]` fed by a velocity-estimator MLP
  `[256, 128]`, critic MLP `[512, 256, 128]`, ELU, fixed LR
- **Control:** 50 Hz. Leg joints take position targets, wheels take velocity
  targets. Action scales: hip 0.125, thigh/calf 0.25, wheel 5.0.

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

- **Command:** `scripts/mjlab/train.py` (task above), `--num_envs 4096`, one run per
  stage (`bash train/run_stage.sh 57_m17a` for the last one)
- **Stages:** 57 stages from scratch, each resumed from the previous one; the last
  runs 310 iterations from checkpoint 4106 to 4415, ~40 min wall clock.
- **Seed:** 42 · **num_steps_per_env:** 48 · **LR:** 2e-5 fixed · **epochs:** 5 ·
  **minibatches:** 8 · **γ** 0.99 · **λ** 0.95 · **entropy** 0.001 · **clip** 0.2
- **Curriculum:** terrain levels (distance-based); forward commands up to 7 m/s on
  flat, rough and obstacle terrain.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10.0, MuJoCo-Warp 3.10.0.3, Warp 1.15.0,
  rsl-rl-lib 5.4.0, PyTorch 2.13.0, NumPy 2.4.6, Python 3.12.7
- **Hardware:** 1× NVIDIA GeForce RTX 4070 SUPER (12 GB)

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | TorchScript policy, iteration 4415 | `ebeedd460de542ff49b0842cb12afd7721e61ca2c392dcd74f746e73e763683a` |
| `deploy.yaml` | action/observation/gain contract (schema v2) | `76a1c669be6cc558665f8a81cd7ff015f54953cec0aadcbeb03b93dd3c8a7f3d` |
| `agent.yaml` | runner config, incl. the activation function | `e1940f19371cd113d96d3f6c3fe9b3228b0fe61b75b43e1075a31698337b8c7f` |

## Evaluation

`scripts/eval_policy_dhav1w.py`, flat terrain, 8 s per command, 2.5 s
transient discarded. Nominal stance height 0.44049 m.

| Command | Measured | Height (m) | Fell |
|---|---|---|---|
| vx −1.00 | vx −0.980 (err 0.020) | 0.467 | no |
| vx −0.50 | vx −0.487 (err 0.013) | 0.455 | no |
| vx 0.00 | vx +0.001 (err 0.001) | 0.438 | no |
| vx +0.50 | vx +0.507 (err 0.007) | 0.435 | no |
| vx +1.00 | vx +0.991 (err 0.009) | 0.446 | no |
| vx +2.00 | vx +2.000 (err 0.000) | 0.465 | no |
| vx +3.00 | vx +2.916 (err 0.084) | 0.461 | no |
| vx +4.00 | vx +3.856 (err 0.144) | 0.459 | no |
| vx +5.00 | vx +4.972 (err 0.028) | 0.449 | no |
| vx +6.00 | vx +5.803 (err 0.197) | 0.423 | no |
| vx +7.00 | vx +6.176 (err 0.824) | 0.401 | no |
| vy −1.00 | vy −0.932 | 0.472 | no |
| vy −0.50 | vy −0.515 | 0.459 | no |
| vy +0.50 | vy +0.515 | 0.459 | no |
| vy +1.00 | vy +0.930 | 0.472 | no |
| ωz −1.00 | yaw err RMS 0.145 | 0.447 | no |
| ωz −0.50 | yaw err RMS 0.085 | 0.435 | no |
| ωz +0.50 | yaw err RMS 0.085 | 0.435 | no |
| ωz +1.00 | yaw err RMS 0.145 | 0.447 | no |

Aggregate over 19 runs: `vx_err_rms` 0.150 m/s, `track_lin_exp` 0.908,
CoT 1.10, `alive_frac` 1.00, no falls.

## Known limitations

- **Top speed is about 6.9 m/s** (100 m dash peak). The 7 m/s row above is an 8 s
  mean that still includes the acceleration.
- **Sideways and yaw are slightly under-tracked at ±1:** ±0.93 m/s and ±0.90 rad/s.
- **Slower on rough soft ground:** 100 m takes 19–23.5 s on mud, wood chips, farm
  field and long grass (16.6 s on flat).
- **Pushes at top speed** are not always recovered within the tolerance (none falls).
  At 30 ms action delay or 20 % higher joint gains a leg or wheel can touch another.
- **Not hardware-validated.** Simulation only.
- **Zero-command stance sits ~0.003 m below nominal** (0.438 vs 0.44049).

## Reproducing

```bash
scripts/eval_hs_dhav1w.sh submission/final.pt
```

## Provenance

Config and code: this repository. Robot description (MJCF/STL/URDF):
xTerra Robotics.
