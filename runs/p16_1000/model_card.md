# Model card — DHAV-Hy high-speed locomotion: p16_1000

A blind velocity-tracking policy for DHAV-Hy. It is iteration 1000 of Phase 16, warm-started from `p15_1000`.

Phase 16 aimed for more speed while keeping the deployability gate that Phase 15 added. It added:
- leg drive from 3.3 m/s;
- a front-wheel rule averaged over the stride;
- a touchdown-reach reward;
- a sprint-first terrain mix;
- a floor on leg exploration;
- at most 10 cm features and 20 kg payloads, by team decision.

Results in the scenario sweep, scored on the 107 runs without the seven 25 kg ones (team decision):
- **100 / 107 passed** (p15_1000: 101);
- **flat 100 m dash at 5.54 m/s held (19.0 s)**, against p15_1000's 5.26;
- faster in every group.

The latest evaluator (Deva, 23 Nov) uses the measured leg torque-speed curve and also judges push recovery and
staying on the track. With it, p16_1000 scores **95 / 107 with 5.67 m/s on the flat**.

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16`
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0) with `AdaptivePPO`
  (`xterra_loco/mjlab/rl/phase7_adaptive.py`):
  - constraints as terminations (CaT: tilt / tumbling plus the Phase 15 stance constraints, ≤ 0.06);
  - extrinsics regression from the sensor history;
  - left-right mirror data augmentation;
  - adaptive-KL LR schedule.
- **Actor:** `MirrorPhaseAdaptiveModel` (`xterra_loco/mjlab/rl/phase10_model.py`), same architecture as
  `p15_1000`, `p14_1500` and `p13_3500`:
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

Unchanged from `p15_1000` and `p14_1500`; `params/deploy.yaml` is byte-identical.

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
about 5.5–5.7 m/s on flat ground at that stick; a full-stick command simply runs at the policy's own top speed.

**Actuator model in `deploy.yaml`.** It is the old linear DC curve the policy was trained with: legs 40 Nm → 0 at
19.03 rad/s, knee ×2 / ÷2. The latest evaluator ignores it for the legs and uses the measured curve instead (see
Evaluation).

## Training

- **Command:** `scripts/train_phase16.sh` (task above), `--num_envs 4096`, warm start `p15_1000`
  (Phase 15 iteration 1000; not in this repository, `runs/p15_1500` is from the same Phase 15 run). This checkpoint is iteration 1000 of a 5000-iteration run (6.0 h in total;
  iteration 1000 at 1 h 21 min). What changed from Phase 15 is in `Changes.md`.
- **Seed:** 42 · **num_steps_per_env:** 24 · **LR:** 1e-4 adaptive-KL (`desired_kl` 0.01) · **epochs:** 5 ·
  **minibatches:** 8 · **γ** 0.99 · **λ** 0.95 · **entropy** 0.0005 · **clip** 0.2 · action noise: legs
  **0.20–0.35** (new floor), wheels ≤ 0.25
- **Terrain:** the same 10 types as Phase 15, every feature capped at **10 cm** (curbs 4–10 cm, blocks 5–10 cm).
  - **Sprint mix until iteration 1500** (this checkpoint was trained only on it):

    | type | share |
    |---|---|
    | flat | 0.70 |
    | random rough | 0.10 |
    | washboard | 0.05 |
    | waves | 0.05 |
    | ridges | 0.03 |
    | rubble | 0.02 |
    | obstacles | 0.02 |
    | steps | 0.01 |
    | curbs | 0.01 |
    | blocks | 0.01 |

  - It was blended into Phase 15's full mix by iteration 2000: flat 0.45, rough 0.12, blocks 0.08, curbs 0.07,
    ridges 0.06, rubble 0.06, obstacles 0.05, steps 0.04, washboard 0.04, waves 0.03.
- **Payload:** the sweep's own model:
  - 6–12 kg (70 %) or 12–**20** kg (30 %);
  - whole-robot CoM moved 5–7 cm to a corner and 10–14 cm up (60 %), else along one axis;
  - drawn on 25 % of resets on easy tiles and **50 %** on rough tiles (ridges, obstacles, blocks, rubble, curbs,
    steps).
- **Other randomization:** pushes of 150–250 N every 5–10 s; wheel friction 0.25–1.5; leg Kp ×0.8–1.2 and
  Kd ×0.75–1.25; leg strength ×0.8–1.1; actuator delay of 1–4 physics steps; observation noise and encoder bias.
- **Wheels:** as `xmls/dhav1w.xml` — condim 6, friction 0.8 / 0.02 / 0.01, rolling coefficient randomized
  0.005–0.015 per robot.
- **Curriculum:** a speed limit per terrain type, carried over by name from `p15_1000`. Around iteration 1000 the
  limits were flat 6.75, blocks 1.75 and curbs 1.25 m/s. In training at that point:
  - flat dash 5.28 m/s measured;
  - flat falls 1.4 % per 15 s run, all 10 types 8.8 %;
  - self-collision terminations 0.07;
  - leg action noise 0.21, entropy −2.0.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10, rsl-rl-lib 5.4.0, PyTorch, Python 3.12
- **Hardware:** 1× NVIDIA GeForce RTX 5090

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `model_1000_jit.pt` | TorchScript policy (gait clock and mirror inside) | `265f55a90c1d6e2fce30410a88baca4a6377191fdecbc6a3385cd0a4c7b49c53` |
| `params/deploy.yaml` | action/observation/gain contract (schema v2), same as `p15_1000` | `1b80c6be39079dbf9960e0ffc235630a8547881c9b5f6bb4b97539c8bc87c31e` |
| `params/agent.yaml` | runner config of the Phase 16 run | `c4201710f4d56bc52d36395f2368098564708e1d9519b25c0c9a0c0a5bd9bf32` |
| `params/env.yaml` | environment config of the Phase 16 run | `e193ec830683cd5c79aa302af9289de2fb07ed66fe24fa6fdc78d82c3426cfaa` |
| `model_1000.pt` | rsl_rl checkpoint, iteration 1000 | `66f8c1fd8ee2a04da94567b25fb73deb908ab3e85ab5dbb5c526b944f90084f3` |
| `tests/sweep_114.csv` | raw results of the sweep below (evaluator as used for p14 / p15) | — |
| `tests/sweep_114_latest_eval.csv` | raw results with the latest evaluator (measured leg curve) | — |

## Evaluation

The sweep is `scripts/eval_scenario_dhav1w.sh`, Deva's scenario sweep from the problem statement:
- plain MuJoCo on the official robot file;
- 3 seeds where a case is random, 114 runs;
- every speed command is the deploy.yaml maximum (9.5 m/s).

By team decision (24 Nov) the score leaves out the seven 25 kg runs (C `m25_*`), so it is **out of 107**.

A run passes when the robot doesn't fall (70° roll / pitch, or trunk contact), completes its distance or
duration, and has no self-collision. Speeds are held m/s.

| Group | What | Passed | Held speed |
|---|---|---|---|
| A | 100 m dash, flat and uneven 6 cm | 4 / 4 | flat **5.54** (19.0 s), uneven 4.73 |
| B | drift, spin, turns, backward, lateral, stop, random commands | 11 / 11 | — |
| C | payload 10–20 kg × COM shift | 21 / 21 | 4.77 |
| D | 250 N pushes: standing, half and full speed, turns, braking | 23 / 23 | 4.89 |
| E | uneven 4 / 8 cm, bars / blocks / step 10 cm, mixed | **17 / 18** | 4.21 |
| F | friction 0.3–1.2, patches, split-μ, drop and brake | 10 / 10 | 5.40 |
| G | latency 10–30 ms, noise + encoder bias, Kp / Kd / torque scaling | 11 / 11 | 5.59 |
| H | stacked worst cases: 10 kg corner + 3 pushes + random μ + 20 ms + noise | 3 / 9 | 4.50 |
| **All (no 25 kg)** | | **100 / 107** | |

Including the 25 kg runs it is 105 / 114; it fails `m25_none` and `m25_corner`.

Against `p14_1500`, `p15_1000` (the warm start) and `p15_1500` (same sweep, same 9.5 m/s limit, 107 runs):

| Scenario | p14_1500 | p15_1000 | p15_1500 | **p16_1000** |
|---|---|---|---|---|
| Sweep passed (107) | 99 | **101** | 100 | 100 |
| Flat dash | **5.75** (18.5 s) | 5.26 (20.0 s) | 5.43 (19.9 s) | 5.54 (19.0 s) |
| Uneven 6 cm (A) | **4.76** | 4.53 | 4.22 | 4.73 |
| Uneven 4 cm | **5.13** | 4.79 | 4.62 | 5.06 |
| Uneven 8 cm | **4.62** | 4.12 | 4.05 | 4.29 |
| Bars 10 cm | 3.54 (3 / 3) | 3.36 (3 / 3) | 3.42 (3 / 3) | **3.58 (3 / 3)** |
| Blocks 10 cm | 4.30 (2 / 3) | **4.11 (3 / 3)** | 4.18 (2 / 3) | 3.94 (2 / 3) |
| Step 10 cm | **4.12 (3 / 3)** | 3.88 (3 / 3) | 3.63 (3 / 3) | 3.80 (3 / 3) |
| Mixed | 4.67 (2 / 3) | 4.48 (3 / 3) | 4.30 (3 / 3) | **4.60 (3 / 3)** |
| Stacked (H) | 3 / 9 | 3 / 9 | 3 / 9 | 3 / 9 |
| Runs with a fall (114) | 9 | 7 | 7 | 7 |
| Runs with self-collision (114) | 6 | 6 | **3** | **3** |

**Latest evaluator** (`origin/shravan-split-arch`, 23 Nov). It applies the **measured leg torque-speed curve** to
every checkpoint, whatever it was trained with: 38.71 Nm up to 9.9 rad/s, 0 at 24.3 rad/s, knee ×2 / ÷2. A run
must also recover from every push within its window and never leave the track.

| | Passed (107) | Flat dash | Uneven | C | D | E | F | G | H |
|---|---|---|---|---|---|---|---|---|---|
| p15_1000 | 94 | 5.38 (19.6 s) | 4.54 | 5.00 | 4.75 | 4.14 | 5.23 | 5.46 | 4.14 |
| p15_1500 | **96** | 5.59 (19.1 s) | 4.24 | 4.94 | 4.88 | 4.02 | 5.34 | 5.49 | 4.44 |
| **p16_1000** | **95** | **5.67** (18.6 s) | **4.71** | **5.10** | **4.97** | **4.31** | **5.53** | **5.78** | **4.64** |

p15_1000 also drifts 30–40 m off the line in all three `stack_flat` runs; p16_1000 passes them. p15_1500 passes one more
run than p16_1000 here (it holds the line in more stacked runs), but p16_1000 is faster in every group except C.

The 12 runs it fails there:

| Run | Why |
|---|---|
| `half_left` s1, s2, `half_right` s1 (push at 4.75 m/s) | push not recovered in the window (0.5–0.7 m sideways) |
| `max_three` s0 | left the track (2.1 m) |
| `blocks_10cm` s1, s2 | left the track (2.6–2.9 m); no fall |
| `stack_uneven` ×3, `stack_bars` ×3 | falls, as in the older evaluator |

**Posture by speed** (flat and control runs, logged joints):

| \|vx\| band | Pitch | Hip \|q\| | Front axle vs hip | Closest wheel gap |
|---|---|---|---|---|
| 0–0.3 m/s | 2.2° | 0.04 rad | +1.2 cm | 0.27 m |
| 0.3–1.5 m/s | 3.6° | 0.06 rad | +1.9 cm | 0.28 m |
| 1.5–3 m/s | 2.9° | 0.06 rad | +3.7 cm | 0.14 m |
| 3–4.5 m/s | 2.7° | 0.08 rad | −7.1 cm | 0.13 m |
| above 4.5 m/s | 2.4° | 0.10 rad | −9.5 cm | 0.14 m |

Compared with p15_1000:
- hips 0.04–0.10 rad (p15: 0.04–0.13);
- wheel gaps wider at every speed;
- front axle 9.5 cm behind the hip at top speed (p15: 8.0), inside Phase 16's 12 cm allowance at speed;
- pitch about 1° more nose-down at 0.3–1.5 m/s and at top speed.

**Yaw at speed** (latest evaluator, 10 s turns at the ±1 rad/s limit):

| Command | Speed held | Yaw rate reached |
|---|---|---|
| 3 m/s | 2.59 m/s (2.8 going straight) | 0.79 rad/s |
| 4 m/s | 3.92 m/s (4.2 going straight) | 0.59 rad/s |

No falls and no self-collision; roll under 7°.

Other checkpoints from the same Phase 16 run, same sweep:

| Checkpoint | Passed (107) | Flat dash |
|---|---|---|
| **1000** | **100** | **5.54** |
| 2500 | 71 (35 runs stuck near 3.3 m/s) | 3.30 |
| 2600 | 93 | 5.08 |
| 3800 | 97 | 5.51 |

1000 is clearly the best. The later checkpoints looked more stable in training but not in the sweep.

## Known limitations

- **Stacked worst cases on uneven ground and 10 cm bars still fail 6 / 6.**
  - On bars the robot pitches over within the first 5–6 m, with the legs torque-saturated 36 % of the time.
  - On uneven ground there are brief self-contacts (0.02–0.04 s) and one fall.
- **One 10 cm blocks seed falls** (s1, at 58 m). With the measured leg curve it no longer falls, but two seeds
  drift off the track.
- **Push recovery and line holding** fail 4 runs in the latest evaluator.
- **Yaw tracking at speed is weak:** 59 % of the commanded rate at 4 m/s, 79 % at 3 m/s.
- **Slightly short of 3 m/s:** at a 3 m/s command it holds about 2.8 m/s. This is just below where the leg drive
  starts (3.3 m/s).
- **Top speed ≈ 5.5–5.7 m/s** against a 9.5 m/s command limit. The wheels are torque-saturated for most of the
  dash, and the extra speed comes from the leg stroke.
- **25 kg payloads fall** (`m25_none`, `m25_corner`). They were outside training (≤ 20 kg) by decision.
- **Trained on the old linear leg motor curve.** The measured motors are stronger at speed (27.5 vs 8.5 Nm at
  15 rad/s), so it may behave slightly differently on hardware.
- **Not hardware-validated.** Simulation only.

## Reproducing

```bash
scripts/eval_scenario_dhav1w.sh runs/p16_1000/model_1000_jit.pt
```

(Needs bash ≥ 4; on macOS's bash 3.2 the script stops on an empty argument list.) One dash:

```bash
python scripts/eval_scenario_dhav1w.py --policy runs/p16_1000/model_1000_jit.pt --cmd-vel max 0 0 --distance 100 --heading-hold line
```

## Provenance

Config and code: this repository. Changes from `p15_1000` are in `Changes.md`. Warm start: `p15_1000`, iteration 1000 of
the Phase 15 run whose iteration 1500 is in `runs/p15_1500`.

Methods taken from others:
- the terrain set, evaluator wheels, loose speed exam and signed stance stroke follow the team's `rith-run`
  branch;
- the mirror-symmetric actor is the method from Soumil's Phase 3 policy;
- the latest evaluator and measured leg curve are from Deva's `shravan-split-arch` branch.

Robot description (MJCF/STL/URDF): xTerra Robotics.
