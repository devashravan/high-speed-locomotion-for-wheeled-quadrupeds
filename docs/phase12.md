# Phase 12: high speed, trained from scratch

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase12` · launcher `scripts/train_phase12.sh` ·
checks `scripts/test_phase12.py` · logs `logs/him_rsl_rl/mjlab/dhav1w/phase12/`

Phase 12 starts from **random weights**. There is no warm start from `p8_4400_mirror` or any other run;
the runner refuses `--warm_start`. The deploy contract is the same as Phases 8–11:
- a blind 60 × 24 input (term-major) and 16 actions;
- one TorchScript file that runs its own gait clock and the left/right mirror.

The goal is a policy that is fast on every terrain and never falls or self-collides. Safety is examined
strictly; speed rises only after a terrain passes its exam at the current speed limit.

## Code

| File | What |
|---|---|
| `xterra_loco/mjlab/tasks/velocity/mdp/phase12.py` | schedules, CaT with self-collision, self-collision termination, terrain sampler (row unlock + learning progress), motor reserve |
| `config/dhav1w/phase12_env_cfg.py` | the env, built on the Phase 11 env |
| `config/dhav1w/phase12_rl_cfg.py` | runner: fresh mirror-symmetric actor, PPO from scratch, warm start refused |
| `config/dhav1w/phase12_tasks.py` | registration (imported at the end of `phase11_tasks.py`) |

Phase 12 reuses the Phase 7–11 stack:
- the 13 terrain types;
- sensors and randomization (payload, COM, friction, actuators, encoder, latency, 150–250 N pushes, kicks);
- the command lanes (straight, heading, sweep, full stick, running starts, commands near the current speed);
- the per-terrain speed exam;
- the leg-drive rewards;
- the actor: history encoder → latent, velocity estimate and extrinsics regression, gait clock, mirror.

**The training machine needs the Phase 7–11 code plus the Phase 12 files.**

## Design

### 1. Policy (DreamWaQ / robot_lab / Lee et al. 2024)

Asymmetric actor–critic:
- **Critic:** privileged — true velocity, height scan, contacts and forces.
- **Actor:** blind. A temporal conv encoder over 24 frames produces a latent, trained to regress body
  velocity (DreamWaQ's estimator) and the extrinsics (payload, friction, push, contacts, height scan).

The actor also reads a gait clock and is exactly left/right symmetric: mean = ½[f(s) + M f(M s)]. All
of it starts from random weights. Action std is capped at 0.8 for the legs and 0.4 for the wheels.
PPO uses learning rate 1e-3 with the adaptive-KL schedule (desired KL 0.01) and entropy 0.005.

### 2. Terrain curriculum (LP-ACRL)

- **Rows:** 10 rows over the full difficulty range 0 → 1. At d1: obstacles 18 cm, stairs 15 cm, rubble
  18 cm, slopes ~25°.
- **Unlocking:** robots start on rows 0–2. `terrain_sampler12` opens the next row once the share of
  finished episodes that ended in a failure stays under 8 %. It closes a row above 20 %. A decision needs
  ≥ 3000 episodes and ≥ 150 iterations since the last change.
- **Failures:** any fall, trunk contact, bad state or self-collision.
- **Terrain type:** drawn from the base shares (flat 0.25, rough 0.20, …) mixed 50/50 with learning
  progress:
  - progress = |fast EMA − slow EMA| of each type's score, where score = speed limit / 10.5 ×
    (1 − fall probability per run);
  - types that are improving get more robots; plateaued types keep at least half their base share.
  - LP-ACRL uses a softmax over reward change; this uses a proportional mix, so it needs no
    temperature to tune.

### 3. Speed curriculum (Rapid Locomotion grid, BlackPanther2 commands)

- **Start:** every terrain starts at 1.0 m/s (flat 1.5, stairs 0.8).
- **Exam:** each +0.25 m/s must be earned on the Phase 11 exam:
  - the failure hazard on that terrain while asked for ≥ 70 % of its limit, as the probability of a
    failure during one 15 s run;
  - raise when it is under **1.5 %** and the robot reaches the speed;
  - lower when it is over 4 % on two exams in a row, or over 10 % at once.

  Self-collisions are terminations, so they count here exactly like falls.
- **Ceilings:** flat 10.5, rough 10.0, other terrains 8.5, stairs 1.5 m/s. Full-stick lane up to
  10 m/s.
- **Commands:**
  - running starts (25 % of resets, KAIST Hound);
  - commands within [v − 1, v + 1.5] m/s of the current speed (25 % of segments, BlackPanther2's
    adaptive command scheduling);
  - 20 s episodes.

### 4. Strict on falls and collisions, phased in

| Mechanism | When |
|---|---|
| Fall (70° tilt), trunk contact, bad state: hard termination | always |
| **Self-collision** (leg on body or leg, > 5 N): hard termination | from iteration 300 |
| `termination_penalty` −200 (× dt = −4 per failure) | always |
| `self_collision` penalty −5 per contact (was −1) | always |
| CaT soft termination: tilt, tumbling rate, **self-collision (p 0.5)**, **leg–terrain contact (p 0.15)** | ramps 0 → full over iterations 0–1000 |
| Speed raise only below 1.5 % failure per run | always |

The policy is first allowed to learn to stand and roll; the soft terminations then tighten over
1000 iterations. After that, a collision costs as much as a fall.

### 5. Gait (Walk These Ways, IRRL)

- **Clock:** trot clock `f = clip(1.6 + 0.4·|vx|, 2, 6)` Hz: 2 Hz up to 1 m/s, 4 Hz at 6 m/s,
  6 Hz at 11 m/s. The exported TorchScript runs the same clock.
- **IRRL schedule:** trot imitation weight 3.0 for 2000 iterations, then relaxed to 0.75 over 2000
  (contact clock 1.0 → 0.5). Imitation is on above 3 m/s target and faded out at 5.5–7 m/s.
- **Leg drive above 3–3.5 m/s:**
  - `stance_retraction`: the stance leg sweeps back, paid up to 5 m/s (Phase 11: 4.5);
  - `swing_protraction`;
  - `wheel_air_time`;
  - `easy_sprint` on flat and rough to 10.5 m/s.
- **Below 3 m/s:** the robot rolls, and nothing asks the legs to step.

### 6. Motors (HOUND)

`leg_torque_reserve` (−1) penalizes leg torque above 90 % of what the DC motor can give at its current
speed. The motoring bound is sat·(1 − |ω|/ω_nl). Phase 11's `model_1300` ran its leg motors saturated
63 % of the time, against 3 % for p8_4400_mirror; this term stops the policy depending on the
saturation corner.

### 7. Penalties in two stages (BlackPanther2)

The speed-growing penalties hold their stage-A values (half strength) for 3000 iterations, then ramp to
their final values by 6000. These are: pitch/roll rate gain, orientation gain, straight-line yaw rate,
CoT, energy, wheel brake, torques and the action-rate fade.

### Schedule at a glance

| Iteration | What happens |
|---|---|
| 0–300 | stand and roll at ≤ 1.5 m/s on rows 0–2; self-collision penalized, not yet terminal |
| 300 | self-collision becomes a hard termination |
| 0–1000 | CaT ramps to full strength |
| 0–2000 | trot imitation strong; limits climb as exams pass; rows open as failures stay < 8 % |
| 2000–4000 | imitation relaxed to 0.75; leg drive takes over above 5.5 m/s |
| 3000–6000 | penalties ramp to final |
| 6000–12000 | all at final values; limits and rows keep moving with the exam |

## Speed: what to expect

Rolling alone tops out at 40 rad/s × 0.086 m = **3.44 m/s**. Everything above that comes from the legs:
- the stance leg sweeping back faster than the wheel rolls;
- the swing leg recovering.

The leg motors limit this, at 19 rad/s no-load for the hip and thigh and 9.5 rad/s for the knee, with
torque falling linearly to zero at those speeds. Earlier phases reached about 5.3 m/s at a 6–7.5 m/s
stick. The leaderboard's best teams are at 7.4–8.4 m/s.

The ceilings (10.5 flat) leave room for 9–10 m/s, but **whether this robot model can hold 9–10 m/s on
average is not known**. The exam will stop raising a terrain's limit at the speed where it can no longer
stay under 1.5 % failures. That speed is the honest top speed for that terrain.

## Run

```bash
bash scripts/train_phase12.sh
```

The launcher runs `test_phase12.py` (~1 min), then trains 12000 iterations from scratch. The default is
8192 environments. On the RTX 5090 (32 GB), try `NUM_ENVS=16384`: more robots per iteration means faster
exams and steadier gradients.

To continue an interrupted run (weights, optimizer, iteration, speed limits, open rows and learning
progress are all restored):

```bash
RESUME=/abs/path/logs/him_rsl_rl/mjlab/dhav1w/phase12/<run>/model_N.pt bash scripts/train_phase12.sh
```

## What to watch (TensorBoard)

| Tag | Healthy |
|---|---|
| `Curriculum/terrain_sampler/rows_open` | 2 at the start, rising toward 9 by ~3000–5000 iterations |
| `Curriculum/terrain_sampler/episode_fail_share` | under 0.08 most of the time |
| `Curriculum/speed_levels/cap/flat`, `cap/random_rough` | climbing steadily, past 3.5 by ~1500 and still rising after 4000 |
| `Curriculum/speed_levels/p_fall_run/<terrain>`, `/worst` | mostly under 0.015 / under 0.10 |
| `Curriculum/speed_levels/measured/flat_dash` | follows `cap/flat` within ~0.7 m/s |
| `Episode_Termination/self_collision` | near 0 after iteration ~500 |
| `Episode_Termination/fell_over`, `base_contact` | falling over the first 1000 iterations, then flat |
| `Curriculum/stages/relax`, `penalty_stage`, `cat_scale` | 0→1 at 2000–4000, 3000–6000, 0–1000 |
| `Episode_Reward/leg_torque_reserve` | small (near 0); a large negative value means saturated leg motors |
| `Curriculum/terrain_sampler/share/<type>` | moves as types improve; none below half its base share |

**Knobs if needed:**

| Symptom | Change |
|---|---|
| Rows not opening | `XT12_UNLOCK_FAIL=0.10` |
| Limits stuck early | `XT12_FALL_UP=0.02` |
| Self-collision terminations early on stop learning | `XT12_SELF_TERM_ITER=1000` |
| Too slow to start | `XT12_CAT_RAMP=2000` |
| Legs saturate | `XT12_RESERVE_W=-2` |
| No leg cycling above 5 m/s | `XT11_PROTRACT_W=1.0` |

**Checkpoints:** saved every 100 iterations with their `_jit.pt`. Judge them with:
- `scripts/eval_scenario_dhav1w.sh` (114 scenarios, stats only);
- `scripts/score_eval_dhav1w.py` (`--vmax` 7 and 9).

Keep the one with no falls and no self-collision and the highest average speed.

## Verified locally (CPU, mjlab 1.5.3 / rsl_rl 5.4.0)

`scripts/test_phase12.py`: PASS. It checks:
- the config;
- learning-progress shares and the unlock rule;
- spawn rows and types following the sampler;
- the schedules at iterations 0 / 400 / 5000;
- self-collision termination (9 N terminates, a 2 N graze does not, not before iteration 300);
- that all 57 rewards are finite;
- that a warm start is refused;
- that a fresh mirror actor's TorchScript (6 Hz clock + mirror) equals the model, max |Δa| 5e-8.

A 3-iteration training run on 64 environments saved `model_*.pt` and `model_*_jit.pt` with the
curriculum state. `--resume_from` continued it with the limits, open rows and iteration clock restored.

**Not verified:** anything that needs the GPU run. That includes how fast the policy gets, whether
rows open on time, and whether the strict exam lets the limits climb. Watch the TensorBoard tags above
during the first ~1500 iterations.
