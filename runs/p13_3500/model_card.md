# Model card — DHAV-Hy high-speed locomotion: p13_3500

A blind velocity-tracking policy for DHAV-Hy, trained from `p8_4400_mirror` on the competition's terrain with
the evaluator's wheel contact (Phase 13, iteration 3500). Our fastest model in the scenario sweep: **5.80 m/s held
on the flat 100 m dash (18.3 s)**, 102 / 114 sweep runs passed, about 1.0–1.7 m/s faster than
`p8_4400_mirror` on every terrain.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase13`
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0) with `AdaptivePPO`
  (`xterra_loco/mjlab/rl/phase7_adaptive.py`): constraints as terminations (CaT, tilt / tumbling only, ≤ 0.05),
  extrinsics regression from the sensor history, left-right mirror data augmentation, adaptive-KL LR schedule
- **Actor:** `MirrorPhaseAdaptiveModel` (`xterra_loco/mjlab/rl/phase10_model.py`), same architecture as
  `p8_4400_mirror`. History encoder (1-D conv 64-64, kernels 5 and 3) → 32-d latent; velocity estimator MLP
  `[256, 128]` → 3; policy head MLP `[512, 256, 128]`, ELU, on the last 6 frames + latent + estimated velocity +
  trot clock (397 inputs); wheel feed-forward
- **Mirror:** the deployed action is `μ(s) = ½ [ f(s) + M_a f(M_s s) ]`. `M_s` mirrors the input
  left ↔ right (the trot clock as `[sin, cos] → [−sin, −cos]`), `M_a` mirrors the 16 actions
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
phase, advanced from the commanded speed at `f = clip(1.6 + 0.4·|vx|, 2.0, 5.2)` Hz (Phase 8: capped at
4.0 Hz). Call the module's `reset()` at the start of an episode.

**Action — 16 dims**, interleaved per leg in order FL, FR, RL, RR; within each
leg hip, thigh, calf, wheel. The first three are position targets, the fourth
is a wheel velocity target (clipped to ±45 rad/s).

**Critic observation**, privileged: proprioception plus true base linear velocity and terrain features. Not
available at deploy time.

The authoritative machine-readable version of all of this is `params/deploy.yaml`.

**Forward command limit.** `params/deploy.yaml` is the trained one: `lin_vel_x` [−1.0, 9.5] m/s. The policy
holds about 5.8 m/s on flat ground at that stick; a full-stick command simply runs at the policy's own top speed.
A lower limit (≈ 6 m/s) has **not** been evaluated.

## Training

- **Command:** `scripts/train_phase13.sh` (task above), `--num_envs 4096`, warm start
  `runs/p8_4400_mirror/model_4400_mirror.pt`. This checkpoint is iteration 3500 of a 6000-iteration run
  (5.6 h). What changed from Phase 8 is in `Changes.md`.
- **Seed:** 42 · **num_steps_per_env:** 24 · **LR:** 1e-4 adaptive-KL (`desired_kl` 0.01) · **epochs:** 5 ·
  **minibatches:** 8 · **γ** 0.99 · **λ** 0.95 · **entropy** 0.002 · **clip** 0.2 · action noise capped at
  0.5 (legs) / 0.4 (wheels)
- **Terrain:** 8 types up to 10 cm, difficulty 0 → 1 over 10 rows, type and row redrawn every reset: flat 0.55,
  random rough 0.12, obstacles 0.07, steps 0.07, ridges 0.06, rubble 0.06, washboard 0.04, waves 0.03. No
  slopes or stairs.
- **Wheels:** as `xmls/dhav1w.xml` — condim 6, friction 0.8 / 0.02 / 0.01, rolling coefficient randomized
  0.005–0.015 per robot.
- **Curriculum:** a speed limit per terrain type, raised below a 10 % fall chance per 15 s run, lowered above
  20 %. At iteration 3500 the limits were flat 7.0, random rough 5.75, obstacles / ridges / rubble 6.0,
  steps / washboard / waves 6.25 m/s; measured flat dash speed in training 5.6 m/s.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10, rsl-rl-lib 5.4.0, PyTorch, Python 3.12
- **Hardware:** 1× NVIDIA GeForce RTX 5090

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `model_3500_jit.pt` | TorchScript policy (gait clock and mirror inside) | `f5b6b3bca22a40f39830f8f6d0e9b477648388cec163880f4fe2b42e477b5aae` |
| `params/deploy.yaml` | action/observation/gain contract (schema v2) | `1b80c6be39079dbf9960e0ffc235630a8547881c9b5f6bb4b97539c8bc87c31e` |
| `params/agent.yaml` | runner config of the Phase 13 run | `6b828cbbb375ea0e82febc1cc43501920443a6bb6a724bb214e1991ed9fee968` |
| `params/env.yaml` | environment config of the Phase 13 run | `be8bc5515720462508da41417496f049ed7a3ee0633a4a6ff317b4048d95b25d` |
| `model_3500.pt` | rsl_rl checkpoint, iteration 3500 | `8734c95485ee00e6c42c36d5e5f6e375f7dadaa420d63fdbe8e17faa07118554` |
| `tests/sweep_114.csv` | raw results of the sweep below | — |
| `tests/sweep_114_p8_4400_mirror_v9.csv` | same sweep, `p8_4400_mirror` at its 9.0 m/s limit | — |
| `tests/sweep_ACEH_p8_4400_mirror_v6.csv` | groups A, C, E, H, `p8_4400_mirror` at a 6.0 m/s limit | — |

## Evaluation

`scripts/eval_scenario_dhav1w.sh` (the team's scenario sweep from the problem statement), plain MuJoCo on the
official robot file, 3 seeds where a case is random, 114 runs. Every speed command is the deploy.yaml maximum
(9.5 m/s). A run passes when it does not fall (70° roll / pitch or trunk contact), completes its distance or
duration, and has no self-collision. Speeds are held m/s.

| Group | What | Passed | Held speed |
|---|---|---|---|
| A | 100 m dash, flat and uneven 6 cm | 4 / 4 | flat **5.80** (18.3 s), uneven 4.93 |
| B | drift, spin, turns, backward, lateral, stop, random commands | 11 / 11 | — |
| C | payload 10–25 kg × COM shift | 26 / 28 | 4.65 |
| D | 250 N pushes: standing, half and full speed, turns, braking | 23 / 23 | 5.13 |
| E | uneven 4 / 8 cm, bars / blocks / step 10 cm, mixed | 14 / 18 | 4.65 |
| F | friction 0.3–1.2, patches, split-μ, drop and brake | 10 / 10 | 5.67 |
| G | latency 10–30 ms, noise + encoder bias, Kp / Kd / torque scaling | 11 / 11 | 5.84 |
| H | stacked worst cases: 10 kg corner + 3 pushes + random μ + 20 ms + noise | 3 / 9 | 4.52 |
| **All** | | **102 / 114** | |

Against `p8_4400_mirror` (same sweep; p8m also at a 6.0 m/s limit, the top of its training range, since at
9.0 it runs out of distribution at 3.16 m/s):

| Scenario | p8m @ 9.0 | p8m @ 6.0 | **p13_3500** |
|---|---|---|---|
| Sweep passed | 98 / 114 | — | **102 / 114** |
| Flat dash | 3.16 | 4.76 | **5.80** |
| Uneven 4 cm | 3.04 | 4.38 | **5.26** |
| Uneven 8 cm | 2.98 | 3.94 | **4.71** |
| Bars 10 cm | 3.03 (0 / 3) | 3.11 (3 / 3) | **3.58 (3 / 3)** |
| Blocks 10 cm | 3.26 (0 / 3) | 3.81 (2 / 3) | **4.93 (2 / 3)** |
| Step 10 cm | 3.03 (3 / 3) | 3.58 (3 / 3) | 4.07 **(0 / 3)** |
| Mixed | 3.05 | 4.11 | **5.36** |
| Payload (C) | 24 / 28 | 19 / 28 | **26 / 28** |
| Stacked (H) | 3 / 9 | 0 / 9 | 3 / 9 |

Other Phase 13 checkpoints from the same run, same sweep: 1000 → 94 / 114 (5.58 flat), 4000 → 99 / 114
(5.42), 5999 → 91 / 114 (5.75). 3500 is the best on both passes and speed.

## Known limitations

- **The 10 cm step fails 3 / 3** (trunk hits the ground at ~4 m/s). `p8_4400_mirror` clears it.
- **Stacked worst cases on uneven ground and 10 cm bars fail 6 / 6** (falls and self-collisions).
- **Self-collision in 6 sweep runs** (p8m: 3), including one 10 cm blocks run.
- **25 kg with a forward or corner COM shift** runs too slowly to finish in time (2 runs).
- **Top speed ≈ 5.8 m/s** against a 9.5 m/s command limit; the speed limits stopped rising at iteration ~2500.
- **Not hardware-validated.** Simulation only.

## Reproducing

```bash
scripts/eval_scenario_dhav1w.sh runs/p13_3500/model_3500_jit.pt
```

(Needs bash ≥ 4; on macOS's bash 3.2 the script stops on an empty argument list.) One dash:

```bash
python scripts/eval_scenario_dhav1w.py --policy runs/p13_3500/model_3500_jit.pt --cmd-vel max 0 0 --distance 100 --heading-hold line
```

## Provenance

Config and code: this repository; changes from `p8_4400_mirror` are in `Changes.md`. Warm start:
`runs/p8_4400_mirror`. Terrain, evaluator wheels, loose speed exam and signed stance stroke follow the team's
`speed-run` branch. Mirror-symmetric actor: method from member A's Phase 3 policy. Robot description
(MJCF/STL/URDF): xTerra Robotics.
