# Phase 13: speed on the competition's terrain, from p8_4400_mirror

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase13` · launcher `scripts/train_phase13.sh` ·
checks `scripts/test_phase13.py` · logs `logs/him_rsl_rl/mjlab/dhav1w/phase13/`

Phase 13 is warm-started from `runs/p8_4400_mirror/model_4400_mirror.pt` and built on the Phase 11 env.
The deploy contract is unchanged:
- a blind 60 × 24 input and 16 actions;
- one TorchScript file that runs its own gait clock and the left/right mirror.

## Why

Phase 12 (from scratch, 13 terrains, strict exam) ended at ~3.5–4 m/s on the easy terrains, and 10 of 13
terrains never left 0.8 m/s. Two causes:
- Its action noise was stuck at the cap for all 8000 iterations, so the noise never shrank.
- It trained on terrain that isn't scored.

The team's `speed-run` branch reached ~7.7 m/s held speed with a clean sweep (Robust3 `model_1000`) using:
- mostly-flat training terrain;
- the evaluator's wheel contact;
- a loose speed exam, with safety enforced when checkpoints are chosen;
- a signed leg-stroke reward;
- small action noise;
- little or no CaT.

Phase 13 brings those into our stack.

## What changes (vs Phase 11 / 12)

| # | Change | Why |
|---|---|---|
| 1 | **Terrain = what is scored.** 8 types, max ~10 cm: flat 0.55, random rough (uneven, 0.5–8 cm) 0.12, obstacles (blocks 2–10 cm) 0.07, steps (curbs 3–10 cm) 0.07, ridges (bars 2–10 cm) 0.06, rubble (2–10 cm) 0.06, washboard (1–5 cm) 0.04, waves (2–8 cm) 0.03. No slopes, stairs or perlin hills. Difficulty 0 → 1 over 10 rows, all open; type and row redrawn every reset (learning-progress mix 0.25). | the scenario sweep: uneven 4 / 6 / 8 cm, bars / blocks / step 10 cm. Team decision 15 Nov: no slopes or stairs, nothing above ~13 cm. |
| 2 | **Evaluator wheels:** condim 6, friction 0.8 / 0.02 / 0.01, solimp width 0.001 (as in `xmls/dhav1w.xml`); rolling coefficient random 0.005–0.015 m per robot. Also in play. | Training without rolling resistance read ~1.1 m/s too fast. Speed has to come from the leg stroke. |
| 3 | **Loose speed exam:** raise below a 10 % failure chance per 15 s run at the limit; lower above 20 % (two strikes) or 35 % (at once). Seeds flat 4.25, rough 3.75, others 2.75–3.25. Ceilings flat 9.5, rough 9.0, others 8.0. | Phase 12's 1.5 % bar held 10 terrains at the floor. The team used 15–30 % and selected clean checkpoints with the sweep. |
| 4 | **Leg drive:** `stance_stroke` (+1.5) = signed v_base − v_axle of grounded wheels; back-sweep paid up to 5 m/s, forward drag charged down to −1 m/s (replaces `stance_retraction`). `easy_sprint` ×2.0 on flat / rough / washboard / waves. `swing_protraction` 0.75. | speed-run §2: the stroke reward made the first running gait. |
| 5 | **Thresholds:** `leg_torque_reserve` −1 (torque above 90 % of the motor's torque–speed bound); `leg_speed_reserve` −1 (joint speed above 85 % of no-load); `joint_pos_limits` ×3; `no_wheel_down` −0.5 (flight phase under a moving command); `self_collision` −5 and a hard termination (> 5 N) that counts as a failure in the exam; `termination_penalty` −200. | Push the legs, but inside the motors and joints. No flight phases (team hardware rule). |
| 6 | **CaT** (tilt, tumbling) capped at 0.05 (Phase 11: 0.5). | speed-run §9 and §10: larger CaT made the robot refuse to start at 2–3.5 m/s. |
| 7 | **Action noise fixed:** caps legs 0.5, wheels 0.4. At the start every raw std is moved inside its cap: legs 0.30–0.45; wheels ≤ 0.36 (p8_4400_mirror's 0.85–1.03 sat above Phase 11's 0.4 cap). Entropy 0.002, learning rate 1e-4. | A clamp passes no gradient above its bound. That is why Phase 12's noise never moved. |

Unchanged from Phase 11:
- running starts and commands near the current speed;
- full-stick lane to 9 m/s;
- clock to 5.2 Hz;
- trot imitation faded at 5.5–7 m/s;
- penalty stages (half strength to iteration 2000, final by 3500);
- payload, COM, friction, actuators, latency and push randomization;
- 20 s episodes.

## Run (DOD, 4096 envs)

```bash
bash scripts/train_phase13.sh
```

The launcher first runs `test_phase13.py` (~1 min). Then it trains 5000 iterations from `p8_4400_mirror`.

To resume:

```bash
RESUME=/abs/.../model_N.pt bash scripts/train_phase13.sh
```

A resume restores the limits, rows and learning progress.

## What to watch (TensorBoard)

| Tag | Healthy |
|---|---|
| `Curriculum/speed_levels/cap/flat`, `cap/random_rough` | climbing past 5 by ~1000 and still rising |
| `Curriculum/speed_levels/p_fall_run/<type>` | under 0.10 on most types |
| `Curriculum/speed_levels/measured/flat_dash` | follows `cap/flat` within ~0.7 m/s |
| `Policy/std/dim_*` | **moving** (falling below the start values); never flat at 0.5 / 0.4 |
| `Episode_Termination/self_collision` | small and falling |
| `Episode_Reward/stance_stroke` | rising once commands pass 3.5 m/s |
| `Episode_Reward/leg_torque_reserve`, `leg_speed_reserve` | small (near 0) |

## Choosing a checkpoint (the strict part)

Training is loose on falls on purpose. Before a checkpoint is submitted, it has to pass:
- the scenario sweep: `scripts/eval_scenario_dhav1w.sh <model_N.pt>`, 93 runs, at the deploy limit;
- `score_eval`.

Keep the fastest checkpoint with **0 falls and 0 self-collisions inside the spec**. If none passes at the
trained limit, lower `lin_vel_x[1]` in a copy of its `deploy.yaml` and sweep again.

## Knobs

All are `XT13_*` env vars; see `phase13_tasks.py`.

| Symptom | Change |
|---|---|
| Limits stuck | `XT13_FALL_UP=0.15` |
| Too many self-collisions | `XT13_SELF_W=-10` |
| Legs saturate | `XT13_RESERVE_W=-2` |
| No leg stroke above 5 m/s | `XT13_STROKE_W=2.5` |
| Robot hesitates to start | `XT13_CAT_MAX=0` |

## Verified locally (CPU, mjlab 1.5.3 / rsl_rl 5.4.0)

`scripts/test_phase13.py`: PASS (25 checks). It checks:
- the terrain and config;
- the compiled wheels (condim 6, 0.8 / 0.02 / 0.01, solimp 0.001, rolling 0.005–0.015 per robot);
- that the action noise sits inside its caps and the entropy gradient reaches it;
- the stroke sign and the flight rule;
- that all 59 rewards are finite;
- that p8_4400_mirror loads into the actor with no missing keys;
- that the TorchScript matches the model (max |Δa| 3e-6).

Smoke runs:
- a 3-iteration warm-started run (64 envs) saved checkpoints; its std moved off the start values, so the
  gradient flows;
- `--resume_from` restored the limits, rows and learning progress.

**Not verified:** anything that needs the GPU run, including speed, safety and how the exam moves.
