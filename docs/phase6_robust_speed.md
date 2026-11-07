# Phase 6: robust speed curriculum (terrain × difficulty grid)

Phase 5 got the speed cap to 5.7 m/s, but the robot actually reached about
3.9 m/s (fine-tune) to 4.3 m/s (student) in sim2sim. It also lost about 1.5
terrain levels and fell on blocks at speed. The runs showed why:

| Phase 5 problem | Evidence |
|---|---|
| One fleet-wide speed cap, set by an exam on flat ground only | Robots on 10 cm blocks were also commanded 5.7 m/s; obstacle falls went up and terrain level dropped 12.9 → 11.0 |
| Above 3.4 m/s the exam checked only relative error < 20 % | The cap ran about 1.8 m/s ahead of the speed actually reached |
| 1 s of settling for any speed jump | Going from 0 to 5 m/s takes about 3 s, so the exam scored the acceleration as error |
| Each stage restarted the curriculum at 0.5 m/s | Distillation and fine-tune spent about a third of their runs climbing back |
| Penalties still charged a leg-push gait at top speed; running slow paid 46 % of the tracking reward | The fine-tune drifted to safe and slow |

Phase 6 keeps Phase 5's observations, actions, actuators and networks. So
Phase 5 checkpoints load unchanged, and the deploy contract is the same. All
code is in new files; the only edit to an existing file is the import line in
`config/dhav1w/__init__.py` that registers the tasks.

| File | Contents |
|---|---|
| `mdp/phase6_curriculums.py` | `speed_grid_from_tracking`: per-cell speed caps and exams |
| `mdp/phase6_commands.py` | `Phase6VelocityCommand`: per-env caps, dash lane, settling that grows with the speed jump |
| `mdp/phase6_rewards.py` | `speed_relaxed`, `speed_scaled`, `beyond_roll_speed_linear`, `adaptive_gait` |
| `rl/phase6_guidance.py` | `AdaptiveDistillPPO`: teacher pull that follows the student's fall rate |
| `config/dhav1w/phase6_env_cfg.py` | the Phase 6 env, built on Phase 5 |
| `config/dhav1w/phase6_rl_cfg.py` | runner configs and `Phase6Runner` (curriculum carry-over) |
| `config/dhav1w/phase6_tasks.py` | registers `...-Phase6-Teacher`, `-Phase6-Student`, `-Phase6-Student-Finetune` |
| `scripts/test_phase6.py` | unit checks (no GPU) |

---

## A. Curriculum

### A1 + A2: speed cap per (terrain, difficulty) cell

```
cap(env) = grid[terrain column, difficulty bin]      bins: levels 0-4, 5-9, 10-14, 15-19
grid[c, b] <= grid[c, b-1]                           harder terrain never gets a higher cap
```

- 6 terrain columns × 4 bins gives 24 cells, each with its **own exam** on the episodes
  played in it.
- Flat ground can go fast while blocks stay at the speed the robot actually handles.
- A robot promoted to harder terrain is asked to go slower until that cell earns more, so
  speed and difficulty trade off instead of compounding.
- The stairs column stays at Phase 3's 1.0 m/s.

Everything that read the fleet cap now reads the env's own cap: uniform sampling, the
at-cap and probe lanes, and the high-band accumulators the exam is scored on.

**Starting grid** (from the Phase 5 teacher's cap 5.8 × 0.75, because Phase 5 reached about 75 % of its cap):

```
                       easy  ->  hard
flat                   4.3  4.0  3.7  3.3
random_rough           3.9  3.6  3.3  3.0
hf_pyramid_slope       3.5  3.2  2.9  2.6
hf_pyramid_slope_inv   3.5  3.2  2.9  2.6
obstacles              3.3  3.0  2.7  2.5
stairs                 1.0  1.0  1.0  1.0
```

Ceiling: **9.0 m/s** for every column except stairs (`XT6_X_MAX` changes it).

### A4: exam thresholds that scale with the cap (per cell, ±0.1 m/s per change)

| | Cap ≤ 3.4 m/s (Phase 3 rules) | Cap > 3.4 m/s |
|---|---|---|
| **Raise** | (rel < 20 % or abs < 0.15) and abs < 0.35 and falls < 8 % | rel < **15 %** and abs < **abs_up(cap)** and falls < **6 %** |
| **Lower** | (rel > 40 % and abs > 0.30) or abs > 0.50 or falls > 20 % | rel > 30 % or abs > abs_up + 0.35 or falls > 15 % |

```
abs_up(cap) = 0.35 + 0.08 (cap - 3.4)       4 m/s: 0.40   5: 0.48   6: 0.56   8: 0.72   9: 0.80  [m/s]
```

- The cap can lead the robot's real speed by at most about `abs_up`, unlike Phase 5's 1.8 m/s.
- An exam window needs 20,000 at-cap steps and 60 episodes in that cell.
- After a change, a cell waits 720 env steps (30 iterations).
- **Two strikes:** a cell drops only after 2 failed exams in a row.
- **Hard drop:** if more than 25 % of episodes fall, the cell drops at once.
- **Falls while accelerating count.** The fall fraction is taken over every episode that
  was *commanded* into the cell's high band (above 0.75 × cap), not only the ones that
  were scored. A robot that falls in the first seconds of a dash, before settling ends,
  counts against the cap.

### A5: dash lane

15 % of new episodes start with the robot standing and full stick held for 12 s
(`(cap, 0, 0)`), like the 100 m dash. These envs are scored by the exam.

### Settling grows with the speed jump

- After a new command, the exam waits **1 s + 0.6 s per m/s** of speed jump before scoring
  (0 → 6 m/s waits 4.6 s).
- A segment always lasts long enough to leave at least 3 s of scored time after settling, so
  fast commands are held longer than the usual 4.5 s.

### A6: carry-over between stages

`Phase6Runner` copies the grid and terrain levels into the next stage. Exam windows and
cooldowns start fresh.

| Stage | Source |
|---|---|
| Teacher | `--resume_from` restores Phase 5's cap, which seeds the grid |
| Student (distillation) | the `XTERRA_TEACHER` checkpoint |
| Fine-tune | the `--warm_start` student checkpoint |

`XT_CURRICULUM_FROM=<ckpt>` overrides the source; `XT_CURRICULUM_FROM=none` turns carry-over off.
Terrain levels carry over only when `--num_envs` is the same in both stages; keep 4096.

---

## B. Rewards

| Change | Detail |
|---|---|
| **Relax the gait penalties at speed** | `joint_pos_penalty`, `soft_landing`, `lin_vel_z`, `smoothness`, `action_rate`, `ground_reaction_force_moving`: unchanged up to 3.0 m/s commanded, ×0.4 from 3.6 m/s. Phase 5 already switched off `wheel_air_dwell`, `wheel_contact_cycles` and `stance_symmetry` above 3.4. |
| **Stability guards grow with speed (B4)** | `flat_orientation` ×(1 + 1.0·g), `ang_vel_xy` ×(1 + 2.0·g), where g goes from 0 at 3 m/s to 1 at 6 m/s |
| **Linear speed reward (B2)** | `beyond_roll_speed_linear` (+1.5) = `clamp(v_x − 3.2, 0, cmd_x − 3.2)` m/s. Every m/s above the rolling limit pays the same; overshoot doesn't pay. Replaces Phase 5's share-of-excess term. |
| **Sharper high-speed tracking** | `track_lin_vel_x` std ceiling 1.6 → 1.0 m/s; `track_avg_lin_vel_xy` 1.08 → 0.8. Being 1 m/s short now costs 63 % of the term, up from 32 %. |
| **Adaptive gait** | `adaptive_gait` (+0.75) = max(bound kernel, trot kernel) × gate(cmd_x 3.4 → 4.4). Bound means front pair together, rear pair together, front and rear alternating; trot means diagonals together. The kernels are timing-free (air and contact time, no clock), so the policy picks the pattern, stride and timing. Pure rolling earns about 0.2 of a clean bound. |
| `directional_progress` | pays up to the 9 m/s ceiling |

## C4: fall-adaptive teacher guidance (fine-tune)

Phase 4/5 decayed the behaviour-cloning weight on a fixed schedule from 0.5 to 0; after
that, nothing stopped the student drifting. Here the weight follows the student's fall
rate, in the spirit of TGRL (Shenfeld et al., ICML 2023):

```
base(t) = 0.5 -> 0.05 over 2000 updates          (floor 0.05: the teacher never fully lets go)
ref     = mean fall rate over the first 50 updates (the distilled student)
gap     = clamp((EMA fall rate - ref) / ref, 0, 2)
bc_coef = clamp(base(t) + 0.5 * gap, base(t), 1.0)
```

The teacher pulls harder exactly while the student falls more than when it started.
TensorBoard logs `distill/bc_coef`, `distill/fall_rate`, `distill/fall_ref` and
`distill/guidance_gap`.

---

## Training on mars (inside tmux, 4096 envs throughout)

```bash
cd ~/manit_interiit/high-speed-locomotion-for-wheeled-quadrupeds && git pull origin manit
source /home/mars/venvs/dhav/bin/activate
python scripts/test_phase6.py          # must print PASS
```

**1. Teacher.** Continues the Phase 5 teacher; the grid is seeded from its cap.

```bash
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6-Teacher \
  --num_envs 4096 --device cuda:0 --max_iterations 6000 --logger tensorboard --run_name p6_teacher \
  --resume_from /home/mars/manit_interiit/high-speed-locomotion-for-wheeled-quadrupeds/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-05_19-19-43_p5_teacher/model_5998.pt --headless
```

The log should show `Phase6 speed grid seeded from base 4.35 m/s`.

**2. Student, distillation** (3000 iterations; grid and terrain levels carried from the teacher):

```bash
TEACHER=$(ls -t $PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_p6_teacher/model_*.pt | grep -v _jit | head -1) && echo "$TEACHER" && \
XTERRA_TEACHER=$TEACHER PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6-Student \
  --num_envs 4096 --device cuda:0 --logger tensorboard --run_name p6_student --headless
```

The log should show `Phase6: curriculum carried over from ... (grid, terrain levels)`.

**3. Student, fine-tune** (6000 iterations, fall-adaptive guidance):

```bash
STUDENT=$(ls -t $PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_p6_student/model_*.pt | grep -v _jit | head -1) && echo "$STUDENT" && \
XTERRA_TEACHER=$TEACHER PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6-Student-Finetune \
  --num_envs 4096 --device cuda:0 --logger tensorboard --run_name p6_student_ft --warm_start $STUDENT --headless
```

Rough durations: teacher about 4 h, student about 2 h, fine-tune about 6 h.

## What to watch

| TensorBoard tag | Healthy |
|---|---|
| `Curriculum/speed_levels/cap/flat/easy` | climbs past 5, then 6 |
| `Curriculum/speed_levels/cap/<terrain>/easy` and `/hard` | rise more slowly than flat; hard ≤ easy |
| `Curriculum/speed_levels/flat_easy/atcap_abs_err` | stays below `abs_up(cap)` (≈ 0.5 m/s at 5–6 m/s) |
| `Curriculum/speed_levels/atcap_fall_frac/worst_cell` | under about 0.10 |
| `Curriculum/terrain_levels/mean` | back toward Phase 4's ≈ 13 |
| `Episode_Reward/beyond_roll_speed_linear`, `adaptive_gait` | rising |
| `distill/bc_coef` (fine-tune) | near 0.05 unless falls rise |

**Go / no-go for the teacher:**
- By about 3000 iterations, the flat easy cap should be above 5.0 m/s with the worst cell's
  falls under 10 %.
- If the flat cap stays at or below 4.6 m/s, the leg-push gait isn't emerging. The next
  levers, in a Phase 6b file:
  - `beyond_roll_speed_linear` 1.5 → 2.5
  - `adaptive_gait` 0.75 → 1.5
  - relax 0.6 → 0.8

## Submitting

As before, `submission/final.pt` is the fine-tune's `model_N_jit.pt`, with that run's
`params/agent.yaml` and `params/deploy.yaml`. Set `twist_command.lin_vel_x` to the
forward command that gives the best flat-dash speed in `scripts/custom_eval_dhav1w.py`
(sweep `--vmax`), not simply the grid's top cap.

## Honest limits

- The wheels can't drive above 45 rad/s (3.87 m/s with no load), so anything past about
  4.5 m/s has to come from the legs.
- Nothing trained so far has gone past 4.3 m/s. The curriculum only raises a cap the robot
  earns, so it won't fake 6 m/s, but whether 6 m/s is reachable without losing stability
  is what this run will show.
