# Model card — DHAV-Hy high-speed locomotion: p8_4400_mirror

A blind velocity-tracking policy for DHAV-Hy: the Phase 8 checkpoint `model_4400` wrapped in a
mirror-symmetric actor, **with no further training**. The steadiest of our models: no falls in
70 MuJoCo sprint runs, and a straight heading on flat ground.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase8`
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0) with `AdaptivePPO`
  (`xterra_loco/mjlab/rl/phase7_adaptive.py`): constraints as terminations (CaT), extrinsics
  regression from the sensor history, left-right mirror data augmentation, adaptive-KL LR schedule
- **Actor:** `PhaseAdaptiveModel` weights inside `MirrorPhaseAdaptiveModel`
  (`xterra_loco/mjlab/rl/phase10_model.py`). History encoder (1-D conv 64-64, kernels 5 and 3) →
  32-d latent; velocity estimator MLP `[256, 128]` → 3; policy head MLP `[512, 256, 128]`, ELU, on
  the last 6 frames + latent + estimated velocity + trot clock (397 inputs); wheel feed-forward
- **Mirror:** the deployed action is `μ(s) = ½ [ f(s) + M_a f(M_s s) ]`. `M_s` mirrors the input
  left ↔ right (the trot clock as `[sin, cos] → [−sin, −cos]`), `M_a` mirrors the 16 actions, so a
  mirrored situation always gets the mirrored action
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

The authoritative machine-readable version of all of this is `params/deploy.yaml`.

## Training

No training was done for this model; the weights are `model_4400_mirror.pt`, a byte-for-byte copy of
`runs/p8_4400/model_4400.pt` (the mirror is added at export, not stored in the checkpoint). That run:

- **Command:** `scripts/train_phase8.sh` (task above), `--num_envs 4096`
- **Stages:** one stage, iteration 4400 of a run configured for 8000. Imitation of a hand-designed
  trot for 1000 iterations, relaxed by iteration 2500 (design in `docs/phase8.md`).
- **Seed:** 42 · **num_steps_per_env:** 24 · **LR:** 1e-5 adaptive-KL
  (`desired_kl` 0.01) · **epochs:** 5 · **minibatches:** 8 · **γ** 0.99 ·
  **λ** 0.95 · **entropy** 0.001 · **clip** 0.2
- **Curriculum:** terrain levels (distance-based) over 13 terrain types × 20 rows, and a speed limit
  per terrain type × 4 difficulty bins, raised or lowered by exams on tracking shortfall and falls.
  At iteration 4400 the flat limits were 5.4 / 5.1 / 4.8 / 3.93 m/s (easy → hard).
- **Stack:** mjlab 1.5.3, MuJoCo 3.10, MuJoCo-Warp 3.10.0.3, Warp 1.15.0,
  rsl-rl-lib 5.4.0, PyTorch 2.13.0, NumPy 2.4.6, Python 3.12
- **Hardware:** 1× NVIDIA GeForce RTX 4070 SUPER (12 GB)

The mirror export was built with:

```bash
python scripts/test_phase10.py --ckpt runs/p8_4400_mirror/model_4400_mirror.pt --export runs/p8_4400_mirror/model_4400_mirror_jit.pt
```

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `model_4400_mirror_jit.pt` | TorchScript policy (gait clock and mirror inside) | `4fe9b2797b7fc1f556c004c775149e942b1db8ad77839d964265f3c83cbdcb74` |
| `params/deploy.yaml` | action/observation/gain contract (schema v2) | `a0577637535662e488d1345f5dc1da49f5d9ed8389131bf677f0e088bbde69ee` |
| `params/agent.yaml` | runner config of the Phase 8 run | `a374c3568271528ce5aa19cfbd00cbe74730216b5f2b011c2440825655b91fe9` |
| `params/env.yaml` | environment config of the Phase 8 run | `bf77649e61e5f11e816bf43502cd27e90256a330f2eb11e6b29626b308a551d0` |
| `tests/sprint_70.csv` | raw results of the evaluation below | — |
| `model_4400_mirror.pt` | rsl_rl checkpoint, iteration 4400 (copy of `../p8_4400/model_4400.pt`) | `ab5c08d53db6266dec9b8416c0805265282fd8f48451b9be23a02535cbec1b95` |

## Evaluation

`scripts/sprint_eval_dhav1w.py`, plain MuJoCo (sim2sim), defaults. Each run is a 100 m sprint from
standing at full stick (vx = 6 m/s, vy = ωz = 0; flat also at 4, 5 and 6.5 m/s) until 100 m, a fall
or 75 s. 11 terrain types × difficulty 0.5 / 1.0 × 3 seeds, 70 runs in all. "Trunk" = body touched
the ground; "stall" = did not reach 100 m in time.

| Run set | Runs | OK | Fell | Trunk | Stall | Avg (m/s) | Top (m/s) | Heading change |
|---|---|---|---|---|---|---|---|---|
| flat | 4 | 4 | 0 | 0 | 0 | 4.28 | 4.78 | 0° |
| random_rough d0.5 | 3 | 3 | 0 | 0 | 0 | 3.71 | 4.79 | 11° |
| random_rough d1 | 3 | 3 | 0 | 0 | 0 | 2.59 | 4.78 | 24° |
| slope d0.5 | 3 | 3 | 0 | 0 | 0 | 2.92 | 3.80 | 0° |
| slope d1 | 3 | 3 | 0 | 0 | 0 | 2.35 | 4.63 | 1° |
| obstacles d0.5 | 3 | 3 | 0 | 0 | 0 | 3.60 | 4.54 | 14° |
| obstacles d1 | 3 | 2 | 0 | 1 | 0 | 3.46 | 4.79 | 53° |
| stairs d0.5 | 3 | 0 | 0 | 0 | 3 | 0.20 | 3.03 | 0° |
| stairs d1 | 3 | 0 | 0 | 1 | 2 | 0.08 | 3.03 | 0° |
| waves d0.5 | 3 | 3 | 0 | 0 | 0 | 4.13 | 4.42 | 7° |
| waves d1 | 3 | 3 | 0 | 0 | 0 | 3.87 | 4.17 | 3° |
| perlin d0.5 | 3 | 3 | 0 | 0 | 0 | 4.32 | 4.63 | 8° |
| perlin d1 | 3 | 3 | 0 | 0 | 0 | 4.26 | 4.59 | 8° |
| steps d0.5 | 3 | 3 | 0 | 0 | 0 | 3.87 | 4.79 | 8° |
| steps d1 | 3 | 2 | 0 | 1 | 0 | 3.05 | 4.78 | 57° |
| washboard d0.5 | 3 | 3 | 0 | 0 | 0 | 4.12 | 4.41 | 2° |
| washboard d1 | 3 | 3 | 0 | 0 | 0 | 3.79 | 4.03 | 2° |
| rubble d0.5 | 3 | 3 | 0 | 0 | 0 | 4.08 | 4.78 | 10° |
| rubble d1 | 3 | 3 | 0 | 0 | 0 | 3.71 | 4.78 | 13° |
| side_slope d0.5 | 3 | 3 | 0 | 0 | 0 | 3.91 | 4.33 | 1° |
| side_slope d1 | 3 | 3 | 0 | 0 | 0 | 3.01 | 4.80 | 67° |
| ridges d0.5 | 3 | 3 | 0 | 0 | 0 | 3.74 | 4.74 | 13° |
| ridges d1 | 3 | 3 | 0 | 0 | 0 | 3.12 | 3.61 | 8° |

Aggregate over 70 runs: 0 falls, 3 trunk touches, 5 stalls. Flat at a 6 m/s stick: 4.49 m/s
average, 4.78 m/s top. Heading change 13° mean, 95° worst.

Against the same weights without the mirror (`runs/p8_4400`): falls 4 → 0, flat heading change
42–78° → 0–1°, hardest slope 3 / 3 fell → 3 / 3 finished, flat speed unchanged.

## Known limitations

- **Stairs are not climbed at a 6 m/s stick.** All six stair runs stall at the first steps (one
  with a trunk touch).
- **Heading still changes 53–67° on the hardest obstacles, steps and side slope.** The mirror
  removes the policy's own left-right bias, not the push of an asymmetric terrain.
- **Top speed is about 4.8 m/s**, below the 6–7 m/s target and below the 6 m/s stick.
- **Three trunk touches** on the hardest obstacles, steps and stairs.
- **Lateral and yaw commands were not evaluated here.** The sprint test is straight-line only.
- **Not hardware-validated.** Simulation only.

## Reproducing

```bash
python scripts/sprint_eval_dhav1w.py -p runs/p8_4400_mirror/model_4400_mirror_jit.pt --vmax 6.0
```

One run in the viewer (macOS):

```bash
mjpython scripts/sprint_eval_dhav1w.py -p runs/p8_4400_mirror/model_4400_mirror_jit.pt --vmax 6.0 --viewer --only flat_v6
```

## Provenance

Config and code: this repository; what changed from Phase 8 is in `Changes.md`. Mirror-symmetric
actor: method from member A's Phase 3 policy. Robot description (MJCF/STL/URDF): xTerra Robotics.
