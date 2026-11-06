# From xTerra's baseline to the teacher–student policy

This is the overview of everything on branch `manit` that changed between
xTerra's baseline (commit `7f3f6fb`, "Add starting code provided by xTerra")
and the submitted policy, the Phase 5 fine-tuned student (`2dcdfce`).

It is a map, not a duplicate. Exact formulas and per-term values are in:

| Document | Covers |
|---|---|
| [`CHANGES.md`](../CHANGES.md) | Phase 2 and Phase 3, every change with its formula |
| [`docs/phase4_teacher_student.md`](phase4_teacher_student.md) | Phase 4: teacher, student, distillation, symmetry |
| [`docs/phase5_high_speed.md`](phase5_high_speed.md) | Phase 5: speed above the wheels' rolling limit |
| [`submission/MODEL_CARD.md`](../submission/MODEL_CARD.md) | The submitted policy, its `deploy.yaml` and its evaluation |

---

## 1. The path at a glance

```
xTerra baseline (Phase1 task, plain MLP, PPO)
  │
  ├─ Phase 2  velocity estimator, tracking-gated curricula, reward fixes ──► runs/p2_run5/model_3500
  │
  ├─ Phase 3  energy, stairs, stepping, yaw robustness, wheel feed-forward ─► runs/p3_s3/model_7299
  │                                                                              (submitted 4 Nov)
  ├─ Phase 4  privileged TEACHER  ──distil (DAgger)──►  blind STUDENT  ──►  PPO fine-tune
  │           + left-right symmetry augmentation                              (p4_student_ft)
  │
  └─ Phase 5  same pipeline, speed curriculum 4.0 → 6.0 m/s, leg-push rewards
              teacher (resume P4) ─► student ─► fine-tune ─► model_3999   (submitted 6 Nov)
```

Each phase is a **new task** built on the previous one (`phaseN_env_cfg.py`),
so every earlier task, and every earlier checkpoint, still reproduces. Actor
observation layout, action space (16), action scales, actuators and
`clip_actions = 100` were never changed.

| Commit | Author | What |
|---|---|---|
| `091b9df` | Shravan Deva | Sync of xTerra's updates |
| `9e8d313` | Soumil | Fixes to xTerra's eval/sim2sim tooling, Windows encoding, curriculum resume |
| `acb50e1`, `a2559bc`, `fbf830f` | Soumil | Phase 2 task, `runs/p2_run5`, `CHANGES.md` |
| `74b304e`, `9e5ce5d`, `4f67679`, `2918df8` | Soumil | Phase 3 stages 1–4, TorchScript submission, `model_7299` submitted |
| `0cf2df6` | toddler29 | Phase 4: teacher–student training with symmetry augmentation |
| `5e2fa7a` | toddler29 | Phase 5: speed above the rolling limit |
| `2dcdfce` | toddler29 | Phase 5 fine-tuned student submitted; course eval and fetch scripts |

---

## 2. Baseline (what xTerra gave us)

- Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` (mjlab 1.5.3, rsl_rl 5.4.0).
- Actor: MLP 360 → 512 → 256 → 128 → 16 (ELU) on 6 frames × 60-d proprioception.
  No velocity input. Critic sees privileged state. Plain PPO.
- Speed curriculum tied to the mean terrain level, forward cap 0.5 → 1.0 m/s, and in
  practice never reached its top.
- Terrain promotion by distance travelled (12 m), which mostly measured how lucky the
  random commands were.
- 14 s episodes, cliff terrain (0.2–2 m drops), velocity-kick pushes, no `fell_over`
  termination.

---

## 3. Phase 2: learn to track and to go fast  (`CHANGES.md` §1–9)

| Area | Change |
|---|---|
| **Architecture** | Concurrent **velocity estimator** (Zhou et al., IROS 2025): MLP 324 → 256 → 128 → 3 predicts body velocity from the proprioceptive history; the actor sees `[obs, v̂]` (363 inputs). Trained with its own MSE loss; PPO gradients never reach it. |
| **PPO** | entropy 0.01 → 0.005; action std capped at 0.6 (wheel noise had grown past ±5 rad/s) |
| **Speed curriculum** | New `speed_from_tracking`: the forward cap rises 0.1 m/s when the fleet tracks commands near the cap (relative error < 20 % and falls < 8 % on flat ground), falls when it doesn't. Range 0.5 → 4.0 m/s. State is checkpointed. |
| **Terrain curriculum** | New `terrain_levels_tracking`: promote when ≥ 90 % of the *commanded* displacement is achieved without falling, demote on falls or < 40 %. |
| **Termination** | `fell_over` (roll or pitch ≥ 70°) restored, matching the hardware cutoff |
| **Commands** | 30 s episodes, 4.5 s resampling, lateral ±0.5 m/s, probe and axis-only command lanes, pose command pinned to nominal |
| **Rewards** | Tracking kernels widened for 4 m/s; yaw and lateral tracking fixed (they were never learned); `base_height` measured above the terrain instead of absolute z |
| **Terrain / DR** | Cliffs replaced by discrete obstacles (2–10 cm); push every 5–10 s; wheel friction 0.25–1.5 |
| **Tooling** | `test_suite_dhav1w.py`, keyboard `drive.py`, TorchScript export of every checkpoint (`model_N_jit.pt`) so xTerra's evaluator can load the non-MLP actor |

Result: `runs/p2_run5/model_3500`, about 3.55 m/s top speed in sim2sim.

---

## 4. Phase 3: energy, stairs, robustness  (`CHANGES.md` "Phase3", stages 1–7, `XT_STAGE`)

| Stage | Change |
|---|---|
| 1 | Progress reward capped at 1.05 × command (no overshoot bonus); mechanical cost-of-transport term; lateral wheel-scrub penalty; torque-rate and joint-limit penalties; stricter speed gate (absolute error < 0.35 m/s to raise) |
| 2 | **Stairs terrain** (`terrains/stair_hills.py`, 1–4 steps of up to 11 cm); energy turned into a tracking-weighted bonus (`cot_efficiency`); stepping rewards; leg–terrain and self-collision penalties (self-collisions switched on in training); the problem statement's 250 N × 0.1 s push as a real force; payload drawn once per episode |
| 3 | **Stair stepping**: a hidden per-wheel "riser flag" drives `riser_lift`, `riser_push`, `pair_double_lift`, `terrain_rise` and `heading_hold`, so the robot lifts one wheel at a time instead of hopping; 5–12 cm risers; NaN observation guard |
| 4 | **Yaw robustness**: random constant yaw moment per episode (±4 N·m) and a `stance_symmetry` penalty, fixing a left drift at 3 m/s |
| 5 | Sideways stepping: diagonal-trot sync reward for lateral commands |
| 6 | **Wheel feed-forward** inside the model: nominal wheel speed from the commanded vx and ωz (Yang et al. 2026), ramped in over 500 updates |
| 7 | Hardware polish: entropy 0.001, std cap 0.4, energy bonus +0.75 |

Result: `runs/p3_s3/model_7299`, which climbs 20 steps of 8–10 cm. It was submitted on 4 Nov.

---

## 5. Phase 4: teacher–student  ([`docs/phase4_teacher_student.md`](phase4_teacher_student.md))

Code: `rl/teacher_student.py`, `rl/symmetry.py`, `config/dhav1w/phase4_env_cfg.py`,
`rl_cfg.py` (Phase 4 section). Tasks `...-Phase4-Teacher`, `-Student`, `-Student-Finetune`.

```
                    newest 6 frames (360) ─┬──────────────────────────► ┐
 actor vector ──────┤                      └► estimator ──► v̂ (3)       ├─► MLP[512,256,128] ─► 16 actions
 (60 × H, blind)    │                                                   │    (+ wheel feed-forward)
                    │  TEACHER: z = MLP(critic 414 + privileged 18) ──► z (32) ┘
                    └► STUDENT: ẑ = Conv1d over H = 24 frames ─────────► ẑ (32) ┘
```

| Piece | What it does |
|---|---|
| **Teacher** (`TeacherModel`) | Phase 3's head plus a 32-d latent `z` encoded from privileged state: true velocity, 187-ray height scan, wheel contacts and forces, terrain patches, plus a new `privileged` group (payload, COM, inertia, wheel friction, push and yaw-moment wrench). Warm-started from `model_7299` with the latent columns at zero, so at iteration 0 it *is* the Phase 3 policy. |
| **Symmetry augmentation** | Every PPO mini-batch is doubled with its left–right mirror (FL↔FR, RL↔RR, hips negated, vy, ωz and roll negated, scan grids flipped), giving a symmetric gait. `XT_SYMMETRY=0` disables it. |
| **Student** (`StudentModel`) | Same head, initialised from the teacher; `ẑ` comes from a temporal-conv encoder over 24 frames of deploy-time observations only. Stateless, so the evaluator contract holds: a flat `60 × 24` vector in, 16 actions out. Only `history` in `deploy.yaml` changes (6 → 24). |
| **Distillation** (`DistillPPO`, DAgger) | Loss `|a_s − a_t|² + |ẑ − z|²`; rollouts mix in teacher actions (β 0.5 → 0 over 500 updates); 2500 iterations. |
| **Fine-tune** | PPO + symmetry on the student, with a behaviour-cloning pull toward the teacher decaying 0.5 → 0 over 1500 updates; 4000 iterations. Recovers what the blind student can't copy. |
| **Export** | The runner writes `model_N_jit.pt` for every student checkpoint; that file is the submission. |
| **Checks** | `scripts/test_phase4_models.py`: warm starts reproduce Phase 3 exactly, the student's TorchScript matches eager mode, the action mirror is correct. |

**Phase 4 training on mars (4096 envs):**

| Run | Iterations | Main results |
|---|---|---|
| Teacher (warm start `model_7299`) | 3000 | terrain level mean ≈ 12.9, speed cap 4.0 (ceiling) |
| Student, distillation | 2500 (1 h 44 min) | behaviour loss 0.025 → 0.009; terrain 12.7; falls at the cap 3.5 % |
| Student, fine-tune | 4000 | terrain 13.2; at-cap error 0.34 m/s (9 %); stairs falls 0 % |

The Phase 4 policies were stable but capped by design at the 4.0 m/s
curriculum ceiling, and topped out near the wheels' rolling limit (≈ 3.4 m/s
in sim2sim).

---

## 6. Phase 5: past the rolling limit  ([`docs/phase5_high_speed.md`](phase5_high_speed.md))

The wheels stop driving at 40 rad/s × 0.086 m = **3.44 m/s**. Above that the
legs have to push, and Phase 3/4 penalised exactly the gait features that
leg-pushing needs. Phase 5 keeps the Phase 4 env and networks, so Phase 4
checkpoints load unchanged, and changes only:

| Change | Value |
|---|---|
| Speed curriculum ceiling | 4.0 → 6.0 m/s (`XT_X_MAX`) |
| Speed exam above a 3.4 m/s cap | relative error and falls only; the absolute-error limits (0.35 / 0.50 m/s) would freeze the cap while the leg-push gait is learned (`mdp/phase5_curriculums.py`) |
| `wheel_air_dwell`, `wheel_contact_cycles`, `stance_symmetry` | unchanged up to 3.0 m/s commanded, fade out 3.0 → 3.4, off above (`speed_gated` in `mdp/phase5_rewards.py`) |
| New `beyond_roll_speed` reward (+1.0) | share of the commanded speed above 3.2 m/s actually reached |
| `directional_progress` | pays up to the new ceiling |

All Phase 5 code is in new files (`phase5_env_cfg.py`, `phase5_rl_cfg.py`,
`phase5_tasks.py`, `mdp/phase5_rewards.py`, `mdp/phase5_curriculums.py`); the
only edit to an existing file is the import line that registers the tasks.

**Phase 5 training on mars (4096 envs):**

| Run | Iterations | Speed cap | Avg speed near the cap | Falls at the cap | Terrain mean |
|---|---|---|---|---|---|
| Teacher (`--resume_from` P4 teacher) | 3000→5998 (2 h 03 min) | 5.8 | ≈ 4.3 m/s | 12 % | 11.0 |
| Student, distillation (teacher `model_5998`) | 2500 (1 h 43 min) | 5.7 | ≈ 4.2 m/s | 12.5 % | ≈ 12–13 |
| **Student, fine-tune** (`--warm_start` student `model_2499`) | 4000 (3 h 57 min) | 5.7 | ≈ 3.9 m/s | 9.5 % | 11.4 |

Speed rose about 1 m/s over Phase 4. The cost was about 1.5 terrain levels and more falls at top speed.
The fine-tune traded about 0.3 m/s for stability: `fell_over` dropped from 0.43 to 0.15 and
trunk contacts to 0.

---

## 7. Evaluation (MuJoCo sim2sim through `deploy.yaml`, on the Mac)

**Flat ground, full-stick command** (`custom_eval_dhav1w.py`: 100 m dash and speed ladder):

| Policy | Steady speed at 4 / 5 / 6 m/s command | Best 100 m dash |
|---|---|---|
| `model_7299` (Phase 3) | 3.75 / 3.64 / 2.69 | 28.8 s |
| P4 fine-tune | 3.24 / 3.37 / 3.41 | 39.7 s |
| P5 student | 4.05 / 4.27 / 4.20 | **24.2 s** |
| **P5 fine-tune (submitted)** | 3.87 / 3.85 / 3.72 | 26.5 s |

**Continuous obstacle course** (`eval_course_dhav1w.py`; uneven ground, blocks, stairs,
drop, hurdles, a lateral push and a walled corridor; 1–5 m/s, 3 seeds, corridor held at
1 m/s because no policy can corner a 1.4 m corridor at ≥ 2 m/s with the operator's
1 rad/s yaw cap):

| Policy | Runs finished (of 15) | Finishes at 5 m/s |
|---|---|---|
| `model_7299` | 5 | 0 / 3 |
| P4 fine-tune | 10 | 0 / 3 |
| P5 student | 7 | 0 / 3 |
| **P5 fine-tune** | **10** | **2 / 3** |

**Full battery** (`custom_eval_dhav1w.py`, 46 scenarios: speed, tracking, control at
speed, pushes, payload, rough terrain and steps, friction, latency, noise, weak motors):

| | `model_7299` | **P5 fine-tune** |
|---|---|---|
| Total score | 81.9 | **85.8** |
| Safety gate (no falls) | pass | pass |
| Controllability at speed | 71 | **80** |
| Low-speed tracking | 83 | **91** |
| Payload + COM shift | 56 | **72** |
| Sim-to-real robustness | 74 | **81** |

The P5 fine-tune scores better than or equal to `model_7299` in 9 of 10 categories
(cost of transport 28 vs 29) and became the submission.

---

## 8. The submission

`submission/` (commit `2dcdfce`):

- `final.pt`: TorchScript export of `p5_student_ft/model_3999` (the trainer's own
  `model_3999_jit.pt`).
- `deploy.yaml` and `agent.yaml`: from the same run. The only edit is
  `twist_command.lin_vel_x = [-1.0, 4.0]` (the trainer records the starting box
  `[-0.5, 0.5]`). 4.0 is the command that gives this policy's best flat speed;
  asking for more makes it slower.
- `MODEL_CARD.md`: training history, evaluation and file hashes.

---

## 9. Reproducing

All commands run from the repo root in the `dhav` environment, inside `tmux` on the GPU machine.

```bash
# Phase 4 teacher (from the Phase 3 policy)
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Teacher \
  --num_envs 4096 --device cuda:0 --max_iterations 3000 --logger tensorboard \
  --run_name p4_teacher --warm_start runs/p3_s3/model_7299.pt --headless

# Phase 5 teacher (continues the Phase 4 teacher, curriculum included)
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase5-Teacher \
  --num_envs 4096 --device cuda:0 --max_iterations 3000 --logger tensorboard \
  --run_name p5_teacher --resume_from <p4_teacher run>/model_2999.pt --headless

# Phase 5 student, distillation
XTERRA_TEACHER=<p5_teacher run>/model_5998.pt PYTHONUTF8=1 python scripts/mjlab/train.py \
  --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase5-Student --num_envs 4096 --device cuda:0 \
  --logger tensorboard --run_name p5_student --headless

# Phase 5 student, fine-tune
XTERRA_TEACHER=<p5_teacher run>/model_5998.pt PYTHONUTF8=1 python scripts/mjlab/train.py \
  --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase5-Student-Finetune --num_envs 4096 --device cuda:0 \
  --logger tensorboard --run_name p5_student_ft --warm_start <p5_student run>/model_2499.pt --headless
```

- **Use absolute checkpoint paths** for `XTERRA_TEACHER`: the trainer checks the path as given.
- **Use the checkpoint number the run actually saved**: the Phase 5 teacher's last file is `model_5998.pt`, not `model_5999.pt`.

Evaluation on the Mac:

```bash
scripts/fetch_phase5_runs.sh                       # copy final checkpoints + params/ from mars
SPEEDS="1 2 3 4 5" scripts/eval_course_dhav1w.sh <run>/model_N_jit.pt --corridor-speed 1.0
python scripts/custom_eval_dhav1w.py -p submission/final.pt
```

---

## 10. Known limits and next steps

- **Top speed ≈ 3.9–4.3 m/s**, against 5.1 m/s for the leaderboard's top team and 5.5 m/s for
  xTerra's baseline. Every policy runs its wheel motors at the torque limit about 99 % of
  the time, so more speed needs a stronger leg-push gait.
- **Why training stops near 4 m/s:**
  - Tracking with a 1.6 m/s kernel std still pays 46 % of the reward at 1.4 m/s short.
  - `joint_pos_penalty`, `smoothness`, `soft_landing` and `lin_vel_z` still act at top speed.
  - The fine-tune drifts toward safety.
- **A possible Phase 5b** (new files only):
  - Fade those penalties above 3.4 m/s.
  - Raise `beyond_roll_speed` or make it linear.
  - Tighten the high-speed tracking std.
  - Score the speed exam only after a command has been held for 1.5 s.
  - Hold fast commands longer.
- **Blind obstacles at speed:** the student can't see blocks or risers, so most failures on
  the course are on the random blocks and stairs at ≥ 3 m/s.
