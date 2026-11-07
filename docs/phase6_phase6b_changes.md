# Phase 6 and Phase 6b: changes, training and results

This document covers everything Phase 6 and Phase 6b changed, why, how to train them,
and what came out. The two design docs go deeper into each part:

- [`phase6_robust_speed.md`](phase6_robust_speed.md): the Phase 6 curriculum, rewards and guidance
- [`phase6b_student.md`](phase6b_student.md): the Phase 6b student pipeline

**Contract unchanged.** Phase 6 and 6b keep Phase 5's observations, actions, actuators,
action scales, `clip_actions=100`, networks and deploy contract. Phase 5 checkpoints load
into Phase 6 unchanged, and the P6 teacher loads into the P6b students.

**New files only.** All code is in new `phase6_*` / `phase6b_*` files next to the
Phase 5 ones. The only edit to an existing file is one import line in
`config/dhav1w/__init__.py` that registers the Phase 6 tasks.

---

## 1. Why Phase 6

Phase 5 raised the speed cap to 5.7 m/s, but its runs showed:

| Phase 5 problem | Effect |
|---|---|
| One speed cap for the whole fleet, examined on flat ground only | Robots on 10 cm blocks were also commanded 5.7 m/s; terrain level fell 12.9 → 11.0 |
| Above 3.4 m/s the exam checked only relative error < 20 % | The cap ran about 1.4–1.8 m/s ahead of the speed actually reached |
| 1 s of settling for any speed jump | A 0 → 5 m/s step takes about 3 s, so acceleration was scored as error |
| Every stage restarted the curriculum at 0.5 m/s | Distillation and fine-tune spent about a third of their runs climbing back |
| Gait penalties charged a leg-push gait at top speed | The fine-tune drifted to slow and safe |

In evaluation the P5 fine-tuned student tops out at about **3.9 m/s** whatever it is
commanded (section 7).

---

## 2. Phase 6 changes

### A. Curriculum

| ID | Change | Where |
|---|---|---|
| A1+A2 | **Speed grid:** one forward cap per (terrain column × difficulty bin) = 6 × 4 = 24 cells. Each cell runs its own exam on the episodes played in it. Within a column, harder bins never get a higher cap (`cummin`). Stairs stay at 1.0 m/s. | `mdp/phase6_curriculums.py` |
| — | Commands, the at-cap and probe lanes and the high-band accumulators all read the env's **own cell cap**, not the fleet cap | `mdp/phase6_commands.py` |
| A4 | **Exam bars that scale with the cap.** Above 3.4 m/s a raise needs rel < 15 %, abs < `abs_up(cap) = 0.35 + 0.08 (cap − 3.4)` and falls < 6 %. Two failed exams in a row to lower; falls > 25 % lower at once. ±0.1 m/s per change, 720-step cooldown, 20 000 band steps + 60 episodes per window. | `mdp/phase6_curriculums.py` |
| A4 | **Falls while accelerating count:** the fall fraction covers every episode *commanded* into the cell's high band (`episode_fast`), not only the ones that got scored | `mdp/phase6_commands.py`, `mdp/phase6_curriculums.py` |
| A5 | **Dash lane:** 15 % of episodes start standing with full stick for 12 s, like the 100 m dash | `mdp/phase6_commands.py` |
| — | **Settling grows with the jump:** 1 s + 0.6 s per m/s before scoring, then at least 3 s of scored time | `mdp/phase6_commands.py` |
| A6 | **Carry-over:** `Phase6Runner` copies the speed grid and terrain levels into the next stage (teacher → student → fine-tune). `XT_CURRICULUM_FROM` overrides the source or turns it off. | `config/dhav1w/phase6_rl_cfg.py` |
| — | Seed: Phase 5 teacher cap × 0.75 × a per-column fraction; ceiling 9.0 m/s (`XT6_X_MAX`) | `config/dhav1w/phase6_env_cfg.py` |

**How the cap changes, per cell, each exam:**

```
band   = steps with cmd_x > min(max(0.75·cap, 0.5), 0.9·cap), after settling
rel    = Σ|cmd_x − v_x| / Σ|cmd_x|         abs = Σ|cmd_x − v_x| / N         falls = F / P
raise  : rel < 15 %  and  abs < abs_up(cap)  and  falls < 6 %
lower  : rel > 30 %  or   abs > abs_up + 0.35  or  falls > 15 %   (2 strikes)
         falls > 25 %  → lower at once
cap   ← clip(cap ± 0.1, 0.5, top)   then  cummin over difficulty bins
```

### B. Rewards (`mdp/phase6_rewards.py`, weights in `config/dhav1w/phase6_env_cfg.py`)

| ID | Term | Change |
|---|---|---|
| — | `joint_pos_penalty`, `soft_landing`, `lin_vel_z`, `smoothness`, `action_rate`, `ground_reaction_force_moving` | `speed_relaxed`: unchanged up to 3.0 m/s commanded, × 0.4 from 3.6 m/s |
| B4 | `flat_orientation`, `ang_vel_xy` | `speed_scaled`: × (1 + 1.0·g) and × (1 + 2.0·g), g = 0 at 3 m/s → 1 at 6 m/s |
| B2 | `beyond_roll_speed_linear` (+1.5) | `clamp(v_x − 3.2, 0, cmd_x − 3.2)`: every m/s above the rolling limit pays the same, overshoot doesn't pay. Replaces P5's `beyond_roll_speed`. |
| — | `track_lin_vel_x`, `track_avg_lin_vel_xy` | Sharper at speed: std ceiling 1.6 → 1.0 and 1.08 → 0.8 m/s |
| — | `adaptive_gait` (+0.75) | max(bound kernel, trot kernel) × gate(cmd_x 3.4 → 4.4). Timing-free, so the policy picks the pattern. |
| — | `directional_progress` | pays up to the 9 m/s ceiling |

### C4. Fall-adaptive teacher guidance (`rl/phase6_guidance.py`, fine-tune only)

`AdaptiveDistillPPO` replaces the fixed behaviour-cloning decay:

```
base(t) = 0.5 → 0.05 over 2000 updates
ref     = mean fall rate over the first 50 updates
gap     = clamp((EMA fall rate − ref) / ref, 0, 2)
bc_coef = clamp(base(t) + 0.5·gap, base(t), 1.0)
```

TensorBoard: `distill/bc_coef`, `distill/fall_rate`, `distill/fall_ref`, `distill/guidance_gap`.

### Phase 6 tasks

| Task | Runner config | Experiment |
|---|---|---|
| `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6-Teacher` | `dhav1w_phase6_teacher_runner_cfg` (6000 it) | `mjlab/dhav1w_phase6_teacher` |
| `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6-Student` | `dhav1w_phase6_student_runner_cfg` (3000 it) | `mjlab/dhav1w_phase6_student` |
| `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6-Student-Finetune` | `dhav1w_phase6_student_runner_cfg(finetune=True)` (6000 it) | `mjlab/dhav1w_phase6_student_ft` |

---

## 3. Phase 6 teacher result and what it led to

The P6 teacher resumed from the P5 teacher (`model_5998`) and trained to `model_11997`.

| | P5 teacher | P6 teacher |
|---|---|---|
| Speed cap | 5.8 (fleet) | 4.65 flat-easy, 4.86 highest cell |
| Relative error at the cap | 20.1 % | **7.9 %** |
| Absolute error at the cap | 1.08 m/s | **0.35 m/s** |
| Speed actually held | ≈ 4.7 | ≈ 4.3 |
| Falls at the cap | 12 % | 14 % (now including falls while accelerating) |
| Terrain level (mean) | 11.0 | **12.7** |

The cap stopped climbing because of **falls**, not accuracy: the exam passed on error but
falls stayed above the 6 % bar. The 9 m/s ceiling never mattered, because the cap only
rises 0.1 m/s per passed exam. Two causes looked likely:

- **Speeding up:** a 0 → 4.6 m/s step earns no tracking reward until the robot gets there,
  so the policy accelerates as hard as it can and pitches over.
- **Pushes at speed:** the PS push (150–250 N for 0.1 s every 5–10 s, about a 1.1 m/s kick)
  lands just as often at 4.6 m/s.

---

## 4. Phase 6b changes (student pipeline after the P6 teacher)

| # | Change | File | Stage |
|---|---|---|---|
| 1 | **Ramped tracking reference** `twist_ref`: the forward command rate-limited to 3 m/s² up, 4 m/s² down. `track_lin_vel_x`, `track_lin_vel_x_lin`, `track_avg_lin_vel_xy` and `beyond_roll_speed_linear` read it. The policy still observes the raw command, so deployment is unchanged. | `mdp/phase6b_commands.py` | both |
| 2 | **Speed-aware PS push:** above 3.5 m/s commanded (fully at 5 m/s) pushes are up to 2× rarer and range 75–250 N instead of 150–250 N. Unchanged below 3.5 m/s. | `mdp/phase6b_events.py` | both |
| 3 | **Exam fall bar above 3.4 m/s:** raise below 10 % (was 6 %), lower above 20 % (was 15 %), hard drop above 30 % (was 25 %). Accuracy bars unchanged. | `config/dhav1w/phase6b_env_cfg.py` | both |
| 4 | **Distillation ceiling:** every cell stays at or below the teacher's grid; early DAgger falls can lower a cell and it can climb back, but never past the teacher | `mdp/phase6b_curriculums.py`, `config/dhav1w/phase6b_rl_cfg.py` | distillation |
| 5 | **Longer stages:** distillation 4000 iterations (was 3000), fine-tune 8000 (was 6000) | `config/dhav1w/phase6b_rl_cfg.py` | both |
| 6 | `XT6B_GAIT_W` env var sets the `adaptive_gait` weight (default 0.75) | `config/dhav1w/phase6b_env_cfg.py` | fine-tune |

`Phase6bRunner` (subclass of `Phase6Runner`) captures the ceiling once at the start of
distillation, after re-running the grid update so a stale grid is never captured. The
fine-tune gets no ceiling. `--resume_from` restores everything from the checkpoint.

### Phase 6b tasks

| Task | Runner config | Experiment |
|---|---|---|
| `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6b-Teacher` (optional) | `dhav1w_phase6b_teacher_runner_cfg` (3000 it) | `mjlab/dhav1w_phase6b_teacher` |
| `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6b-Student` | `dhav1w_phase6b_student_runner_cfg` (4000 it) | `mjlab/dhav1w_phase6b_student` |
| `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6b-Student-Finetune` | `dhav1w_phase6b_student_runner_cfg(finetune=True)` (8000 it) | `mjlab/dhav1w_phase6b_student_ft` |

They're registered from `phase6_tasks.py`.

---

## 5. Files

| File | Contents |
|---|---|
| `xterra_loco/mjlab/tasks/velocity/mdp/phase6_curriculums.py` | `speed_grid_from_tracking`, `exam_decision`, grid seeding |
| `xterra_loco/mjlab/tasks/velocity/mdp/phase6_commands.py` | `Phase6VelocityCommand`: per-env caps, dash lane, settling, `episode_fast` |
| `xterra_loco/mjlab/tasks/velocity/mdp/phase6_rewards.py` | `speed_relaxed`, `speed_scaled`, `beyond_roll_speed_linear`, `adaptive_gait` |
| `xterra_loco/mjlab/rl/phase6_guidance.py` | `AdaptiveDistillPPO` |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase6_env_cfg.py` | Phase 6 env, built on Phase 5 |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase6_rl_cfg.py` | runner configs, `Phase6Runner` |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase6_tasks.py` | Phase 6 task registration (+ imports `phase6b_tasks`) |
| `xterra_loco/mjlab/tasks/velocity/mdp/phase6b_commands.py` | `RampedReferenceCommand` |
| `xterra_loco/mjlab/tasks/velocity/mdp/phase6b_events.py` | `speed_aware_push_impulse` |
| `xterra_loco/mjlab/tasks/velocity/mdp/phase6b_curriculums.py` | `speed_grid_with_ceiling` |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase6b_env_cfg.py` | Phase 6b env, built on Phase 6 |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase6b_rl_cfg.py` | runner configs, `Phase6bRunner` |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase6b_tasks.py` | Phase 6b task registration |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py` | **one added line:** `from . import phase6_tasks` |
| `scripts/test_phase6.py`, `scripts/test_phase6b.py` | unit checks, no GPU (must print `PASS`) |
| `scripts/train_phase6b_student.sh` | distillation + fine-tune pipeline |
| `docs/phase6_robust_speed.md`, `docs/phase6b_student.md`, this file | documentation |

---

## 6. Training (mars, inside tmux, 4096 envs)

```bash
cd ~/manit_interiit/high-speed-locomotion-for-wheeled-quadrupeds && source /home/mars/venvs/dhav/bin/activate
python scripts/test_phase6.py && python scripts/test_phase6b.py      # both print PASS
```

**P6 teacher** (resumes the P5 teacher):

```bash
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6-Teacher \
  --num_envs 4096 --device cuda:0 --max_iterations 6000 --logger tensorboard --run_name p6_teacher \
  --resume_from <p5_teacher run>/model_5998.pt --headless
```

**P6b student, both stages** (picks the newest P6 teacher checkpoint itself):

```bash
bash scripts/train_phase6b_student.sh 2>&1 | tee ~/p6b_student.log
```

The stages one at a time (always pick `model_N.pt`, never `model_N_jit.pt`):

```bash
L=logs/him_rsl_rl/mjlab/dhav1w/highspeed
TEACHER=$(ls $L/*_p6_teacher/model_*.pt | grep -v _jit | sort -V | tail -1)
XTERRA_TEACHER=$TEACHER PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6b-Student \
  --num_envs 4096 --device cuda:0 --logger tensorboard --run_name p6b_student --headless
STUDENT=$(ls $L/*_p6b_student/model_*.pt | grep -v _jit | sort -V | tail -1)
XTERRA_TEACHER=$TEACHER PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6b-Student-Finetune \
  --num_envs 4096 --device cuda:0 --logger tensorboard --run_name p6b_student_ft --warm_start $STUDENT --headless
```

**Resuming an interrupted fine-tune** (restores weights, optimizer, iteration, grid,
terrain levels and guidance; `--max_iterations` is the number of *additional* iterations):

```bash
XTERRA_TEACHER=$TEACHER PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6b-Student-Finetune \
  --num_envs 4096 --device cuda:0 --logger tensorboard --run_name p6b_student_ft_resume \
  --resume_from <p6b_student_ft run>/model_3600.pt --max_iterations 4400 --headless
```

Checkpoints are saved every 100 iterations; Ctrl-C doesn't save, so stop just after one.

### Runs

| Run | Iterations | Last checkpoint |
|---|---|---|
| `2026-11-06_14-22-13_p6_teacher` | 5998 → 11997 | `model_11997` |
| `2026-11-06_20-53-27_p6b_student` | 0 → 3999 | `model_3999` |
| `2026-11-07_00-52-37_p6b_student_ft` | 0 → 3600 | `model_3600` |
| `2026-11-07_05-39-48_p6b_student_ft_resume` | 3600 → 7999 | `model_7999` |

---

## 7. Results

### 7.1 Training (mean of the last 50 iterations)

| | P5 student ft | P6b distillation | P6b ft @ 3600 | **P6b ft final** |
|---|---|---|---|---|
| Speed cap | 5.70 (fleet) | 4.86 (ceiling) | 4.78 | **4.78** (flat-easy 4.52) |
| Absolute error at the cap | 1.39 m/s | 0.39 | 0.46 | **0.36** |
| Relative error at the cap | 26 % | 8.9 % | 10.7 % | **8.5 %** |
| Falls at the cap | 7.5 % | 16.2 % | 19.8 % | 24.8 % |
| High-band error (all terrain) | 1.58 m/s (30 %) | 0.34 (10.9 %) | 0.38 (12.4 %) | **0.33 (10.8 %)** |
| Terrain level (mean) | 11.44 | 12.61 | 12.51 | **12.63** |
| Terminations: fell over | 0.294 | 0.348 | 0.364 | 0.388 |
| Mean reward | 131.8 | 144.2 | 127.4 | 130.9 |
| Action noise (std) | 0.30 | 0.31 | 0.40 | **0.40 (at its limit)** |

In training, P6b tracks about 4× more accurately than P5 and plays 1.2 terrain levels
higher, but its cap stalled at 4.5–4.8 m/s, and it falls more. Its action noise is pinned
at the 0.40 limit (entropy at its maximum), which inflates training falls and jerkiness
(action_rate −45 %, smoothness −90 % vs P5).

### 7.2 Evaluation (`scripts/custom_eval_dhav1w.py`, `_jit.pt` exports)

| Top command (`--vmax`) | P5 `model_3999` | P6b `model_7999` |
|---|---|---|
| 4.0 | — | 80.3, gate ✅ |
| **4.3** | — | **81.1, gate ✅** |
| 4.85 | 75.6, gate ✅ | 77.0, gate ❌ (`turn_at_speed`, `payload_dash`) |
| 5.7 | 72.5, gate ✅ | 43.0, gate ❌ (9 scenarios) |

| 100 m dash | P5 @ 4.85 | P5 @ 5.7 | P6b @ 4.3 | P6b @ 4.85 |
|---|---|---|---|---|
| Time | 26.6 s | 28.2 s | **24.0 s** | **22.9 s** |
| Top speed | 3.88 m/s | 3.76 m/s | **4.34 m/s** | **4.65 m/s** |

- **P5 levels off at about 3.9 m/s** whatever it's commanded. Its 5.7 m/s training cap was
  never real.
- **P6b is faster** but fragile above about 4.8 m/s commanded (beyond its trained cap):
  it falls within seconds.
- At 4.85, P6b is better on speed (94 vs 78), terrain (71 vs 64) and push (95 vs 94);
  P5 is better on low-speed tracking (91 vs 80), payload (53 vs 45), sim2real (69 vs 63)
  and standing still (P6b drifts 7° in yaw).

**Obstacle course** (`scripts/eval_course_dhav1w.sh`, 2 m/s in the corridor):

| Speed | P5 | P6b |
|---|---|---|
| 1.0 / 2.0 / 3.0 m/s | stuck at the corridor turn | ✅ **finished** (56.8 / 34.2 / 26.2 s) |
| 4.0 m/s | stuck on the stairs | fell in the corridor |
| 4.85 m/s | fell at the push | fell on the blocks |

The course runs used a local `_course_builder.py` with every block exactly 10 cm high.

### 7.3 Recommendation

**P6b `model_7999_jit.pt` with the forward command limited to 4.3 m/s** beats the current
P5 submission: score 81.1 vs 75.6, the safety gate passes, the dash is about 10 % faster
(4.34 vs 3.88 m/s), and it finishes the full obstacle course. The command limit must be
enforced in deployment; commands of 4.85 m/s and above are unsafe for P6b.

The submission has **not** been switched yet. Note: the run's `params/deploy.yaml` lists
`lin_vel_x: [-0.5, 0.5]` (the training start range); set it to the deploy limit when
submitting, and always pass `--vmax` to `custom_eval_dhav1w.py`.

---

## 8. Known limits and next steps

- **Evaluate students via `_jit.pt`.** The student actor has a CNN history encoder that
  the eval loaders can't rebuild from `model_N.pt` ("actor width 392 is not a multiple of
  the 60-d frame"). The JIT export contains the whole network.
- **Action noise at its limit.** In the P6b fine-tune every action dimension sits at
  std 0.40 and entropy at its maximum. A short Phase 6c fine-tune should cap std at about
  0.25 (or lower the entropy coefficient), fade teacher guidance faster, and add
  over-commanded episodes so the policy levels off instead of falling above its cap.
- **Falls limit the cap, not accuracy.** If falls drop but the cap still stalls with
  growing absolute error, the limit is propulsion (wheels top out at 45 rad/s ≈ 3.87 m/s);
  the next lever is `XT6B_GAIT_W=1.5`.
- **Stairs** are trained at 1.0 m/s only; neither policy climbs them above about 3 m/s.
