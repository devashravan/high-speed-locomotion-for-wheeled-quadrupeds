# Model card — DHAV-Hy high-speed locomotion: p14_1500

A blind velocity-tracking policy for DHAV-Hy, warm-started from `p13_3500` (Phase 14, iteration 1500). It adds
sharp-edged curbs, a stacked worst-case payload, stance-geometry terms and smaller action noise. It is the best
model in the scenario sweep: **105 / 114 runs passed** (p13_3500: 102). It now clears the 10 cm step 3 / 3
(p13_3500: 0 / 3), with **5.75 m/s held on the flat 100 m dash (18.5 s)**, about the same as p13_3500
(5.80 m/s).

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase14`
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0) with `AdaptivePPO`
  (`xterra_loco/mjlab/rl/phase7_adaptive.py`):
  - constraints as terminations (CaT, tilt / tumbling only, ≤ 0.05);
  - extrinsics regression from the sensor history;
  - left-right mirror data augmentation;
  - adaptive-KL LR schedule.
- **Actor:** `MirrorPhaseAdaptiveModel` (`xterra_loco/mjlab/rl/phase10_model.py`), same architecture as
  `p13_3500` and `p8_4400_mirror`:
  - history encoder: 1-D conv 64-64, kernels 5 and 3 → 32-d latent;
  - velocity estimator MLP `[256, 128]` → 3;
  - policy head MLP `[512, 256, 128]`, ELU. Its input is the last 6 frames, the latent, the estimated
    velocity and the trot clock (397 inputs);
  - wheel feed-forward.
- **Mirror:** the deployed action is `μ(s) = ½ [ f(s) + M_a f(M_s s) ]`.
  - `M_s` mirrors the input left ↔ right; the trot clock mirrors as `[sin, cos] → [−sin, −cos]`.
  - `M_a` mirrors the 16 actions.
- **Critic:** MLP `[512, 256, 128]`, ELU
- **Control:** 50 Hz. Leg joints take position targets, wheels take velocity
  targets. Action scales: hip 0.125, thigh/calf 0.25, wheel 5.0.

## Interfaces

Unchanged from `p13_3500`; `params/deploy.yaml` is byte-identical.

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

The trot clock `[sin, cos]` (2 dims) is **not** part of the input. The TorchScript file keeps its own phase,
advanced from the commanded speed at `f = clip(1.6 + 0.4·|vx|, 2.0, 5.2)` Hz. Call the module's `reset()` at
the start of an episode.

**Action — 16 dims**, interleaved per leg in order FL, FR, RL, RR; within each
leg hip, thigh, calf, wheel. The first three are position targets, the fourth
is a wheel velocity target (clipped to ±45 rad/s).

**Critic observation**, privileged: proprioception plus true base linear velocity and terrain features. Not
available at deploy time.

The authoritative machine-readable version of all of this is `params/deploy.yaml`.

**Forward command limit.** `lin_vel_x` is [−1.0, 9.5] m/s in `params/deploy.yaml`, as trained. The policy
holds about 5.75 m/s on flat ground at that stick; a full-stick command simply runs at the policy's own top
speed. A lower limit (≈ 6 m/s) has **not** been evaluated.

## Training

- **Command:** `scripts/train_phase14.sh` (task above), `--num_envs 4096`, warm start
  `runs/p13_3500/model_3500.pt`. This checkpoint is iteration 1500 of a 2500-iteration run (2.4 h). What
  changed from Phase 13 is in `Changes.md`.
- **Seed:** 42 · **num_steps_per_env:** 24 · **LR:** 1e-4 adaptive-KL (`desired_kl` 0.01) · **epochs:** 5 ·
  **minibatches:** 8 · **γ** 0.99 · **λ** 0.95 · **entropy** 0.0003 · **clip** 0.2 · action noise capped at
  0.35 (legs) / 0.25 (wheels)
- **Terrain:** 9 types up to 12 cm, difficulty 0 → 1 over 10 rows, type and row redrawn every reset:

  | type | share |
  |---|---|
  | flat | 0.48 |
  | random rough | 0.12 |
  | **curbs** (new) | 0.08 |
  | obstacles | 0.07 |
  | ridges | 0.06 |
  | rubble | 0.06 |
  | steps | 0.05 |
  | washboard | 0.05 |
  | waves | 0.03 |

  The **curbs** are full-width box decks 4–12 cm tall with vertical edges. There are no slopes or stairs.
- **Payload:** 15 % of resets carry a stacked worst case: trunk 14.7–19.1 kg, CoM 5–7 cm into a random corner
  and 10–14 cm up. This comes on top of the pushes, friction and actuator randomization.
- **Wheels:** as `xmls/dhav1w.xml` — condim 6, friction 0.8 / 0.02 / 0.01, rolling coefficient randomized
  0.005–0.015 per robot.
- **Curriculum:** a speed limit per terrain type. It is carried over by name from `p13_3500` (flat 7.0,
  random rough 5.75, obstacles / ridges / rubble 6.0, steps / washboard / waves 6.25 m/s); curbs start at
  4.0. The limit rises below a 10 % fall chance per 15 s run and falls above 20 %. At iteration 1500:
  - the limits were unchanged and curbs had dropped to 1.08;
  - the measured flat dash speed in training was 5.5 m/s;
  - leg action noise was 0.23 and entropy −0.5 (p13_3500: 0.42 and 8.8).
- **Stack:** mjlab 1.5.3, MuJoCo 3.10, rsl-rl-lib 5.4.0, PyTorch, Python 3.12
- **Hardware:** 1× NVIDIA GeForce RTX 5090

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `model_1500_jit.pt` | TorchScript policy (gait clock and mirror inside) | `2d95623c43be2f0a93a0841687172a25f94905ff0e56cf0153e5a7f0c0f5ceb4` |
| `params/deploy.yaml` | action/observation/gain contract (schema v2), same as `p13_3500` | `1b80c6be39079dbf9960e0ffc235630a8547881c9b5f6bb4b97539c8bc87c31e` |
| `params/agent.yaml` | runner config of the Phase 14 run | `a6a6276e6d659e47395ebe9fbde7a6bf0868d62aca1f02914afdee4d3db37407` |
| `params/env.yaml` | environment config of the Phase 14 run | `f080fe71b6157d4cc8b15f4d984eeb6f9b38cc8a6d84cba8eb86e26cb4820dd4` |
| `model_1500.pt` | rsl_rl checkpoint, iteration 1500 | `80e02a16676ac39b95e1cd4d96425f3a5931c5221dc8c4387237343a73048920` |
| `tests/sweep_114.csv` | raw results of the sweep below | — |

## Evaluation

The sweep is `scripts/eval_scenario_dhav1w.sh`, the team's scenario sweep from the problem statement:
- plain MuJoCo on the official robot file;
- 3 seeds where a case is random, 114 runs;
- every speed command is the deploy.yaml maximum (9.5 m/s).

A run passes when the robot doesn't fall (70° roll / pitch, or trunk contact), completes its distance or
duration, and has no self-collision. Speeds are held m/s.

| Group | What | Passed | Held speed |
|---|---|---|---|
| A | 100 m dash, flat and uneven 6 cm | 4 / 4 | flat **5.75** (18.5 s), uneven 4.76 |
| B | drift, spin, turns, backward, lateral, stop, random commands | 11 / 11 | — |
| C | payload 10–25 kg × COM shift | **27 / 28** | 4.79 |
| D | 250 N pushes: standing, half and full speed, turns, braking | 23 / 23 | 5.05 |
| E | uneven 4 / 8 cm, bars / blocks / step 10 cm, mixed | **16 / 18** | 4.40 |
| F | friction 0.3–1.2, patches, split-μ, drop and brake | 10 / 10 | 5.54 |
| G | latency 10–30 ms, noise + encoder bias, Kp / Kd / torque scaling | 11 / 11 | 5.72 |
| H | stacked worst cases: 10 kg corner + 3 pushes + random μ + 20 ms + noise | 3 / 9 | 4.27 |
| **All** | | **105 / 114** | |

Against `p13_3500` (same sweep, same 9.5 m/s limit):

| Scenario | p13_3500 | **p14_1500** |
|---|---|---|
| Sweep passed | 102 / 114 | **105 / 114** |
| Flat dash | **5.80** (18.3 s) | 5.75 (18.5 s) |
| Uneven 6 cm (A) | **4.93** | 4.76 |
| Uneven 4 cm | **5.26** | 5.13 |
| Uneven 8 cm | **4.71** | 4.62 |
| Bars 10 cm | 3.58 (3 / 3) | 3.54 (3 / 3) |
| Blocks 10 cm | **4.93** (2 / 3) | 4.30 (2 / 3) |
| Step 10 cm | 4.07 (0 / 3) | **4.12 (3 / 3)** |
| Mixed | **5.36 (3 / 3)** | 4.67 (2 / 3) |
| Payload (C) | 26 / 28 | **27 / 28** |
| Stacked (H) | 3 / 9 | 3 / 9 |
| Runs with a fall | 8 | 9 |
| Runs with self-collision | 6 | 6 |

Other checkpoints from the same Phase 14 run, same sweep:

| Checkpoint | Passed | Flat dash |
|---|---|---|
| 500 | 92 / 114 | 5.58 |
| 1000 | 93 / 114 | 5.42 |
| **1500** | **105 / 114** | **5.75** |
| 2000 | 57 / 114 | 4.82 |
| 2499 | 89 / 114 | 5.48 |

1500 is clearly the best.

## Known limitations

- **Stacked worst cases on uneven ground and 10 cm bars fail 6 / 6.** The front calf touches its own hip
  (knee over-fold) as the robot goes down. No leg ever touches another leg in any run.
- **10 cm blocks seed 0 and mixed seed 0 fall.** A single front wheel strikes a sharp block face at about
  4 m/s (8.5 kN peak) while the front wheels are tucked under the trunk (x ≈ +0.02 m, +0.23 m standing).
  Then the nose dives. The training obstacles are heightfield ramps, not sharp boxes.
- **25 kg with a corner COM shift falls** (1 run).
- **Running stance is still narrow:**
  - wheels 0.115 m off the centre line on the flat dash (0.198 m standing; p13_3500: 0.124 m);
  - the front wheels come within about 7 cm of each other.

  The stance penalties were paid rather than obeyed.
- **Top speed ≈ 5.75 m/s** against a 9.5 m/s command limit. Wheel torque is saturated almost the whole run.
- **Checkpoint-to-checkpoint variance is large** (57–105 passes at 500-iteration spacing).
- **Not hardware-validated.** Simulation only.

## Reproducing

```bash
scripts/eval_scenario_dhav1w.sh runs/p14_1500/model_1500_jit.pt
```

(Needs bash ≥ 4; on macOS's bash 3.2 the script stops on an empty argument list.) One dash:

```bash
python scripts/eval_scenario_dhav1w.py --policy runs/p14_1500/model_1500_jit.pt --cmd-vel max 0 0 --distance 100 --heading-hold line
```

## Provenance

Config and code: this repository. Changes from `p13_3500` are in `Changes.md`. Warm start: `runs/p13_3500`.

Methods taken from others:
- the terrain set, evaluator wheels, loose speed exam and signed stance stroke follow the team's `speed-run`
  branch;
- the mirror-symmetric actor is the method from member A's Phase 3 policy.

Robot description (MJCF/STL/URDF): xTerra Robotics.
