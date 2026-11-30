# Model card — DHAV-Hy high-speed locomotion: p10_400

A blind velocity-tracking policy for DHAV-Hy: Phase 10, iteration 400. Phase 10 continues the
Phase 8 checkpoint `model_4400` with a mirror-symmetric actor trained in, leg-propulsion rewards, a
stricter fall exam and a flat-speed push. The fastest of our models on 10 of 12 terrains, with a
straight heading on flat, but 3 falls in 70 MuJoCo sprint runs (`runs/p8_4400_mirror` has none).

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase10`
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0) with `AdaptivePPO`
  (`xterra_loco/mjlab/rl/phase7_adaptive.py`): constraints as terminations (CaT), extrinsics
  regression from the sensor history, left-right mirror data augmentation, adaptive-KL LR schedule
- **Actor:** `MirrorPhaseAdaptiveModel` (`xterra_loco/mjlab/rl/phase10_model.py`). History encoder
  (1-D conv 64-64, kernels 5 and 3) → 32-d latent; velocity estimator MLP `[256, 128]` → 3; policy
  head MLP `[512, 256, 128]`, ELU, on the last 6 frames + latent + estimated velocity + trot clock
  (397 inputs); wheel feed-forward
- **Mirror:** the action is `μ(s) = ½ [ f(s) + M_a f(M_s s) ]`, in training and at deploy. `M_s`
  mirrors the input left ↔ right (the trot clock as `[sin, cos] → [−sin, −cos]`), `M_a` mirrors the
  16 actions, so a mirrored situation always gets the mirrored action
- **Critic:** MLP `[512, 256, 128]`, ELU
- **Control:** 50 Hz. Leg joints take position targets, wheels take velocity
  targets. Action scales: hip 0.125, thigh/calf 0.25, wheel 5.0.

## Interfaces

**Actor observation — 1440 dims.** A 24-frame history, **term-major**: each term
holds its own 24 frames contiguously, oldest first. Per frame, 60 dims:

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

The trot clock `[sin, cos]` (2 dims) is **not** part of the input: the TorchScript file keeps its own
phase, advanced from the commanded speed at `f = clip(1.6 + 0.4·|vx|, 2.0, 4.0)` Hz. Call the
module's `reset()` at the start of an episode.

**Action — 16 dims**, interleaved per leg in order FL, FR, RL, RR; within each
leg hip, thigh, calf, wheel. The first three are position targets, the fourth
is a wheel velocity target (clipped to ±45 rad/s).

**Critic observation — 414 dims**, privileged: proprioception plus true base
linear velocity and terrain features. Not available at deploy time.

The authoritative machine-readable version of all of this is `params/deploy.yaml` (identical to
the Phase 8 one).

## Training

- **Command:** `scripts/train_phase10.sh` (task above), `--num_envs 4096`
- **Stages:** Phase 8 `model_4400` (`runs/p8_4400/model_4400.pt`) → warm-started, with its speed
  limits and terrain levels carried over → 400 iterations of Phase 10. The run
  (`2026-11-12_20-54-15_p10`) went on to 4000; iteration 400 is the checkpoint kept.
- **Seed:** 42 · **num_steps_per_env:** 24 · **LR:** 1e-5 adaptive-KL
  (`desired_kl` 0.01) · **epochs:** 5 · **minibatches:** 8 · **γ** 0.99 ·
  **λ** 0.95 · **entropy** 0.001 · **clip** 0.2
- **Rewards added to Phase 8** (active above a 3.0–3.5 m/s target): `stance_retraction` +1.0,
  `wheel_brake` −0.003, `wheel_air_time` +1.0, `wheel_overspeed` −0.005, `flat_sprint` +1.5.
  Trot imitation at its relaxed weights from the first iteration.
- **Curriculum:** terrain levels (distance-based) over 13 terrain types × 20 rows, and a speed limit
  per terrain type × 4 difficulty bins. Exam: raise a limit below 1 % falls, lower it above 2.5 %,
  120 episodes per exam, each episode counted on the tile it ended on. At iteration 400 the easy
  limits averaged 5.16 m/s (flat 5.55) and the hard limits 2.3 m/s.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10, MuJoCo-Warp 3.10.0.3, Warp 1.15.0,
  rsl-rl-lib 5.4.0, PyTorch 2.13.0, NumPy 2.4.6, Python 3.12
- **Hardware:** 1× NVIDIA GeForce RTX 4070 SUPER (12 GB)

**Why iteration 400.** Seven checkpoints went through the evaluation below. After about iteration
600 the 2.5 % fall bar kept lowering the speed limits (easy average 5.19 → 4.64 m/s, hard limits to
the 0.8 m/s floor) and later checkpoints got slower with worse heading.

| Checkpoint | Fell | Trunk | Stall | Flat avg / top at 6 m/s | Terrain avg (m/s) | Heading mean / worst |
|---|---|---|---|---|---|---|
| **400** | 3 | 4 | 4 | **4.73 / 5.02** | **3.52** | **13°** / 137° |
| 1000 | 4 | 10 | 3 | 4.60 / 4.82 | 3.47 | 14° / 78° |
| 2000 | 3 | 5 | 2 | 4.46 / 4.70 | 3.20 | 24° / 196° |
| 2200 | 2 | 6 | 4 | 4.57 / 4.87 | 3.12 | 21° / 211° |
| 3000 | 7 | 4 | 1 | 4.43 / 4.68 | 3.19 | 23° / 139° |
| 3800 | 5 | 6 | 1 | 4.37 / 4.62 | 3.27 | 30° / 188° |
| 3999 | 4 | 4 | 2 | 4.70 / 5.01 | 3.34 | 28° / 120° |

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `model_400.pt` | rsl_rl checkpoint, iteration 400 | `63c29f5655b086dcd29592d32387adc101426107dec5de9837b7ecb8d36412fb` |
| `model_400_jit.pt` | TorchScript policy (gait clock and mirror inside) | `580a46a84c9a024cc0b0533844324d56de706d1be27ba82cf22d78bb3b82576b` |
| `params/deploy.yaml` | action/observation/gain contract (schema v2) | `a0577637535662e488d1345f5dc1da49f5d9ed8389131bf677f0e088bbde69ee` |
| `params/agent.yaml` | runner config, incl. the actor class and activation | `cbf81d11b0bf4932fea305466ebf46d28460e06bd960e04a90fd2d0033668f43` |
| `params/env.yaml` | environment config (rewards, terrains, curriculum) | `fa269cb31736034886c3c40bfa7462f675ddaa959ca46efeb6ff6f74e33d3922` |
| `tests/sprint_70.csv` | raw results of the evaluation below | — |

## Evaluation

`scripts/sprint_eval_dhav1w.py`, plain MuJoCo (sim2sim), defaults. Each run is a 100 m sprint from
standing at full stick (vx = 6 m/s, vy = ωz = 0; flat also at 4, 5 and 6.5 m/s) until 100 m, a fall
or 75 s. 11 terrain types × difficulty 0.5 / 1.0 × 3 seeds, 70 runs in all. "Trunk" = body touched
the ground; "stall" = did not reach 100 m in time.

| Run set | Runs | OK | Fell | Trunk | Stall | Avg (m/s) | Top (m/s) | Heading change |
|---|---|---|---|---|---|---|---|---|
| flat | 4 | 4 | 0 | 0 | 0 | 4.54 | 5.02 | 1° |
| random_rough d0.5 | 3 | 3 | 0 | 0 | 0 | 3.84 | 5.02 | 19° |
| random_rough d1 | 3 | 3 | 0 | 0 | 0 | 3.27 | 5.02 | 22° |
| slope d0.5 | 3 | 3 | 0 | 0 | 0 | 3.19 | 4.54 | 3° |
| slope d1 | 3 | 3 | 0 | 0 | 0 | 2.17 | 4.62 | 1° |
| obstacles d0.5 | 3 | 3 | 0 | 0 | 0 | 4.23 | 5.02 | 26° |
| obstacles d1 | 3 | 1 | 1 | 1 | 0 | 3.49 | 5.02 | 47° |
| stairs d0.5 | 3 | 1 | 0 | 0 | 2 | 1.85 | 5.02 | 11° |
| stairs d1 | 3 | 0 | 0 | 1 | 2 | 0.08 | 3.08 | 0° |
| waves d0.5 | 3 | 3 | 0 | 0 | 0 | 4.29 | 4.62 | 3° |
| waves d1 | 3 | 3 | 0 | 0 | 0 | 4.06 | 4.37 | 1° |
| perlin d0.5 | 3 | 3 | 0 | 0 | 0 | 4.44 | 4.75 | 10° |
| perlin d1 | 3 | 3 | 0 | 0 | 0 | 4.40 | 4.72 | 2° |
| steps d0.5 | 3 | 2 | 0 | 1 | 0 | 3.33 | 5.02 | 58° |
| steps d1 | 3 | 0 | 2 | 1 | 0 | 3.26 | 4.64 | 11° |
| washboard d0.5 | 3 | 3 | 0 | 0 | 0 | 4.33 | 5.02 | 25° |
| washboard d1 | 3 | 3 | 0 | 0 | 0 | 3.95 | 5.02 | 13° |
| rubble d0.5 | 3 | 3 | 0 | 0 | 0 | 4.31 | 5.02 | 15° |
| rubble d1 | 3 | 3 | 0 | 0 | 0 | 3.96 | 5.02 | 19° |
| side_slope d0.5 | 3 | 3 | 0 | 0 | 0 | 4.08 | 4.52 | 4° |
| side_slope d1 | 3 | 3 | 0 | 0 | 0 | 3.61 | 4.17 | 4° |
| ridges d0.5 | 3 | 3 | 0 | 0 | 0 | 3.88 | 4.31 | 4° |
| ridges d1 | 3 | 3 | 0 | 0 | 0 | 3.37 | 4.97 | 7° |

Aggregate over 70 runs: 3 falls, 4 trunk touches, 4 stalls. Flat at a 6 m/s stick: 4.73 m/s
average, 5.02 m/s top. Heading change 13° mean, 137° worst.

Against our other models and member A's soup on the same 70 runs:

| | p8_4400 | p8_4400_mirror | **p10_400** | member A soup |
|---|---|---|---|---|
| Fell | 4 | **0** | 3 | 6 |
| Trunk / stall | 2 / 6 | 3 / 5 | 4 / 4 | 13 / 3 |
| Flat avg / top at 6 m/s | 4.48 / 4.88 | 4.49 / 4.78 | 4.73 / 5.02 | **5.48 / 5.92** |
| Terrain average (m/s) | 3.37 | 3.27 | 3.52 | **3.60** |
| Heading mean / worst | 25° / 120° | **13° / 95°** | 13° / 137° | 28° / 300° |

## Known limitations

- **Falls on the hardest terrain.** One of three runs on obstacles d1 and two of three on steps d1
  fell; `p8_4400_mirror` did not fall there. Not falling is the first judging gate, so this is the
  model's main weakness.
- **Stairs are mostly not climbed at a 6 m/s stick.** One d0.5 staircase of three is climbed; the
  other five stair runs stall or touch the trunk.
- **Top speed is 5.0 m/s**, below the 6–7 m/s target and below the 6 m/s stick.
- **Heading changes up to 58° on steps and 47° on the hardest obstacles**, and 137° in the worst
  single run.
- **Short fine-tune.** 400 iterations after the warm start; the full run did not improve on it.
- **Lateral and yaw commands were not evaluated here.** The sprint test is straight-line only.
- **Not hardware-validated.** Simulation only.

## Reproducing

```bash
python scripts/sprint_eval_dhav1w.py -p runs/p10_400/model_400_jit.pt --vmax 6.0
```

One run in the viewer (macOS):

```bash
mjpython scripts/sprint_eval_dhav1w.py -p runs/p10_400/model_400_jit.pt --vmax 6.0 --viewer --only flat_v6
```

## Provenance

Config and code: this repository; what changed from Phase 8, and what the run did, is in
`Changes.md`. Mirror-symmetric actor and leg-propulsion rewards: methods from member A's Phase 3
policy. Robot description (MJCF/STL/URDF): xTerra Robotics.
