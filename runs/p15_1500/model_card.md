# Model card — DHAV-Hy high-speed locomotion: p15_1500

A blind velocity-tracking policy for DHAV-Hy. It is iteration 1500 of Phase 15, warm-started from `p14_1500`.

Phase 15 is the **deployability** phase from XTerra's review meeting. It adds:
- a level body and hips at 0;
- wheels under the front of the body and a safe gap between legs, as penalties and as constraints (CaT);
- a box-built blocks tile with a wheel-impact penalty;
- the sweep's own payload model;
- a knee-fold limit.

In the scenario sweep it passes **107 / 114 runs** (p14_1500: 105), including **all 28 payload runs** and the 25 kg
corner run that p14_1500 fails. It holds **5.43 m/s on the flat 100 m dash (19.9 s)**, against p14_1500's 5.75.
Against p14_1500 above 3 m/s:
- hips 0.24 → 0.09–0.13 rad;
- pitch at walking speed +4–5° → +2.8–2.9°.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase15`
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0) with `AdaptivePPO`
  (`xterra_loco/mjlab/rl/phase7_adaptive.py`):
  - constraints as terminations (CaT: tilt / tumbling, plus the stance constraints, ≤ 0.06);
  - extrinsics regression from the sensor history;
  - left-right mirror data augmentation;
  - adaptive-KL LR schedule.
- **Actor:** `MirrorPhaseAdaptiveModel` (`xterra_loco/mjlab/rl/phase10_model.py`), same architecture as
  `p14_1500` and `p13_3500`:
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

Unchanged from `p14_1500`; `params/deploy.yaml` is byte-identical.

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

**Forward command limit.** `lin_vel_x` is [−1.0, 9.5] m/s in `params/deploy.yaml`, as trained. The policy holds
about 5.4 m/s on flat ground at that stick; a full-stick command simply runs at the policy's own top speed.

## Training

- **Command:** `scripts/train_phase15.sh` (task above), `--num_envs 4096`, warm start
  `runs/p14_1500/model_1500.pt`. This checkpoint is iteration 1500 of a 2000-iteration run (2.3 h). What changed
  from Phase 14 is in `Changes.md`.
- **Seed:** 42 · **num_steps_per_env:** 24 · **LR:** 1e-4 adaptive-KL (`desired_kl` 0.01) · **epochs:** 5 ·
  **minibatches:** 8 · **γ** 0.99 · **λ** 0.95 · **entropy** 0.0003 · **clip** 0.2 · action noise capped at
  0.35 (legs) / 0.25 (wheels)
- **Terrain:** 10 types up to 12 cm, difficulty 0 → 1 over 10 rows, type and row redrawn every reset:

  | type | share |
  |---|---|
  | flat | 0.45 |
  | random rough | 0.12 |
  | **blocks** (new) | 0.08 |
  | curbs | 0.07 |
  | ridges | 0.06 |
  | rubble | 0.06 |
  | obstacles | 0.05 |
  | steps | 0.04 |
  | washboard | 0.04 |
  | waves | 0.03 |

  The **blocks** are 0.3–0.6 m boxes, 5 → 12 cm tall by difficulty, with vertical faces, scattered so that usually
  one wheel hits. There are no slopes or stairs.
- **Payload:** the sweep's own model, on 25 % of resets:
  - 6–12 kg (70 %) or 12–25 kg (30 %);
  - placed so the whole-robot CoM moves exactly like the sweep's, 60 % to a corner (±5–7 cm, +10–14 cm up);
  - merged into the trunk with exact parallel-axis inertia.
- **Other randomization:** pushes of 150–250 N every 5–10 s; wheel friction 0.25–1.5; leg Kp ×0.8–1.2 and
  Kd ×0.75–1.25; leg strength ×0.8–1.1; actuator delay of 1–4 physics steps; observation noise and encoder bias.
- **Wheels:** as `xmls/dhav1w.xml` — condim 6, friction 0.8 / 0.02 / 0.01, rolling coefficient randomized
  0.005–0.015 per robot.
- **Curriculum:** a speed limit per terrain type, carried over by name from `p14_1500`; blocks start at 3.0 m/s.
  Around iteration 1500 the limits were flat 6.5, blocks 2.75 and curbs 2.25 m/s. In training at that point:
  - flat dash 5.08 m/s measured;
  - flat falls 2.3 % per 15 s run;
  - self-collision terminations 0.11;
  - CaT violations 7.0 %;
  - action noise 0.19, entropy −4.3.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10, rsl-rl-lib 5.4.0, PyTorch, Python 3.12
- **Hardware:** 1× NVIDIA GeForce RTX 5090

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `model_1500_jit.pt` | TorchScript policy (gait clock and mirror inside) | `13782b33772a8fa1faefea10c076bd9f86f5c39e58edf6f4efe515026b406315` |
| `params/deploy.yaml` | action/observation/gain contract (schema v2), same as `p14_1500` | `1b80c6be39079dbf9960e0ffc235630a8547881c9b5f6bb4b97539c8bc87c31e` |
| `params/agent.yaml` | runner config of the Phase 15 run | `89328528ad6fdcc95da6d081e935744131b0f21cd2e319f008adaa31a2803829` |
| `params/env.yaml` | environment config of the Phase 15 run | `f1cc4a09ad12e14cd73769220d07f3e6fcb9979ac6570bbdd3ec582f9b957560` |
| `model_1500.pt` | rsl_rl checkpoint, iteration 1500 | `c19b4b92da0c9b7d94d8bab86d929867d6576ccc019fa655a4b50a44326cf58a` |
| `tests/sweep_114.csv` | raw results of the sweep below | — |
| `tests/sweep_114_latest_eval.csv` | raw results with the latest evaluator (measured leg curve) | — |

## Evaluation

The sweep is `scripts/eval_scenario_dhav1w.sh`, the team's scenario sweep from the problem statement:
- plain MuJoCo on the official robot file;
- 3 seeds where a case is random, 114 runs;
- every speed command is the deploy.yaml maximum (9.5 m/s).

A run passes when the robot doesn't fall (70° roll / pitch, or trunk contact), completes its distance or
duration, and has no self-collision. Speeds are held m/s.

| Group | What | Passed | Held speed |
|---|---|---|---|
| A | 100 m dash, flat and uneven 6 cm | 4 / 4 | flat **5.43** (19.9 s), uneven 4.22 |
| B | drift, spin, turns, backward, lateral, stop, random commands | 11 / 11 | — |
| C | payload 10–25 kg × COM shift | **28 / 28** | 4.67 |
| D | 250 N pushes: standing, half and full speed, turns, braking | 23 / 23 | 4.72 |
| E | uneven 4 / 8 cm, bars / blocks / step 10 cm, mixed | 17 / 18 | 4.03 |
| F | friction 0.3–1.2, patches, split-μ, drop and brake | 10 / 10 | 5.01 |
| G | latency 10–30 ms, noise + encoder bias, Kp / Kd / torque scaling | 11 / 11 | 5.24 |
| H | stacked worst cases: 10 kg corner + 3 pushes + random μ + 20 ms + noise | 3 / 9 | 4.23 |
| **All** | | **107 / 114** | |

Without the seven 25 kg runs (team decision, 24 Nov) it is **100 / 107**.

Against `p14_1500` and `p15_1000` (same run, iteration 1000; not in this repository). Same sweep, same 9.5 m/s
limit:

| Scenario | p14_1500 | p15_1000 | **p15_1500** |
|---|---|---|---|
| Sweep passed (114) | 105 | 107 | **107** |
| Sweep passed (107, no 25 kg) | 99 | **101** | 100 |
| Flat dash | **5.75** (18.5 s) | 5.26 (20.0 s) | 5.43 (19.9 s) |
| Uneven 6 cm (A) | **4.76** | 4.53 | 4.22 |
| Uneven 4 cm | **5.13** | 4.79 | 4.62 |
| Uneven 8 cm | **4.62** | 4.12 | 4.05 |
| Bars 10 cm | **3.54** (3 / 3) | 3.36 (3 / 3) | 3.42 (3 / 3) |
| Blocks 10 cm | **4.30** (2 / 3) | 4.11 (**3 / 3**) | 4.18 (2 / 3) |
| Step 10 cm | **4.12** (3 / 3) | 3.88 (3 / 3) | 3.63 (3 / 3) |
| Mixed | 4.67 (2 / 3) | 4.48 (3 / 3) | 4.30 (**3 / 3**) |
| Payload (C) | 27 / 28 | 27 / 28 | **28 / 28** |
| Stacked (H) | 3 / 9 | 3 / 9 | 3 / 9 |
| Runs with a fall | 9 | 7 | 7 |
| Runs with self-collision | 6 | 6 | **3** |

**Latest evaluator** (the team's `origin/split-arch`, 23 Nov):
- it applies the **measured leg torque-speed curve** to every checkpoint: 38.71 Nm up to 9.9 rad/s, 0 at
  24.3 rad/s, knee ×2 / ÷2;
- a run must also recover from every push within its window and never leave the track.

| | Passed (114) | Passed (107, no 25 kg) | Flat dash | Uneven | C | D | E | F | G | H |
|---|---|---|---|---|---|---|---|---|---|---|
| p15_1000 | 100 | 94 | 5.38 (19.6 s) | **4.54** | **5.00** | 4.75 | **4.14** | 5.23 | 5.46 | 4.14 |
| **p15_1500** | **102** | **96** | 5.59 (19.1 s) | 4.24 | 4.94 | 4.88 | 4.02 | 5.34 | 5.49 | 4.44 |
| p16_1000 (for reference) | 101 | 95 | **5.67** (18.6 s) | 4.71 | 5.10 | **4.97** | 4.31 | **5.53** | **5.78** | **4.64** |

The 11 runs p15_1500 fails there:

| Run | Why |
|---|---|
| `half_left` s0, s1, `half_right` s0, s1 (push at 4.75 m/s) | push not recovered in the window (0.6 m sideways) |
| `stack_flat` s2 | left the track (2.0 m); no fall |
| `stack_uneven` s1, s2 | left the track (10–22 m); no fall |
| `stack_uneven` s0 | fell (roll) at 71 m |
| `stack_bars` ×3 | falls within 6–10 m |

With the measured leg curve it passes all 18 terrain runs, including `blocks_10cm_s2`, which fails with the older
evaluator.

**Posture by speed** (flat and control runs, logged joints):

| \|vx\| band | Pitch | Hip \|q\| | Front axle vs hip | Closest front-to-rear wheel gap |
|---|---|---|---|---|
| 0–0.3 m/s | 2.8° | 0.03 rad | +1.0 cm | 0.23 m |
| 0.3–1.5 m/s | 2.9° | 0.04 rad | +2.7 cm | 0.24 m |
| 1.5–3 m/s | 4.9° | 0.06 rad | +1.2 cm | 0.14 m |
| 3–4.5 m/s | 2.8° | 0.09 rad | −8.7 cm | 0.12 m |
| above 4.5 m/s | 1.3° | 0.13 rad | −11.7 cm | 0.14 m |

p14_1500 above 3 m/s had hips at 0.24 rad and the front axle 16 cm behind its hip. Compared with p15_1000:
- hips at or below p15_1000's at every speed;
- wider wheel gaps;
- front axle further behind its hip at top speed (11.7 cm against 8.0);
- 1.5–3 m/s pitch up to 4.9° (p15_1000: 3.8°).

Other checkpoints from the same Phase 15 run, same sweep (114 runs):

| 600 | 800 | 1000 | 1200 | 1400 | **1500** | 1600 | 1999 |
|---|---|---|---|---|---|---|---|
| 100 | 102 | 107 | 103 | 103 | **107** | 104 | 103 |

1000 and 1500 tie at 107 / 114. 1500 is faster on the flat (5.43 against 5.26 m/s), passes all 28 payload runs and
has half the self-collisions. 1000 passes all terrain runs (1500 falls on `blocks_10cm_s2`).

## Known limitations

- **Stacked worst cases on uneven ground and 10 cm bars fail 6 / 6.** Taken one factor at a time on bars with
  p15_1000, the 10 kg corner payload alone knocks it over.
- **One 10 cm blocks seed falls** (`blocks_10cm_s2`, trunk contact).
- **Front axle 12 cm behind the hip at top speed**, against Phase 15's 5 cm target.
- **Pitch near 5° at 1.5–3 m/s.**
- **Top speed ≈ 5.4 m/s** against a 9.5 m/s command limit. The wheels are torque-saturated for most of the dash.
- **Exploration had collapsed by this point** (entropy −4.3); the run's measured speed sagged after 1400.
- **Trained on the old linear leg motor curve** (40 Nm → 0 at 19.03 rad/s). The measured motors are stronger at
  speed.
- **Not hardware-validated.** Simulation only.

## Reproducing

```bash
scripts/eval_scenario_dhav1w.sh runs/p15_1500/model_1500_jit.pt
```

(Needs bash ≥ 4; on macOS's bash 3.2 the script stops on an empty argument list.) One dash:

```bash
python scripts/eval_scenario_dhav1w.py --policy runs/p15_1500/model_1500_jit.pt --cmd-vel max 0 0 --distance 100 --heading-hold line
```

## Provenance

Config and code: this repository. Changes from `p14_1500` are in `Changes.md`. Warm start: `runs/p14_1500`.

Methods taken from others:
- the terrain set, evaluator wheels, loose speed exam and signed stance stroke follow the team's `speed-run`
  branch;
- the mirror-symmetric actor is the method from member A's Phase 3 policy;
- the posture terms follow XTerra's review meeting (23 Nov).

Robot description (MJCF/STL/URDF): xTerra Robotics.
