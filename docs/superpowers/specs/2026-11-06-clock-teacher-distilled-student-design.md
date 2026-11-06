# Stage 5c — clock-conditioned teacher with a gait library, distilled into the blind student

Date: 2026-11-06. Branch: `soumil_old`. Status: approved design, not implemented.

## 1. Goal and targets

A blind 360 → 16 policy (unchanged deploy contract: same observation layout,
6-frame history, stateless TorchScript) that runs faster than the wheels can
roll. Leaderboard: we are 2nd at 3.7 m/s, 1st is 5.15, the xTerra baseline is
5.54. Target: ≥ 5.2 m/s steady on flat in sim2sim; ≥ 5.6 beats the baseline.
Must keep everything model_9799 passes (PS push, 10 kg payload, 10 cm steps,
8 cm stairs, obstacle course without payload).

Why model_9799 (4.6 m/s) is stuck: it skates — wheels pinned at ~37 rad/s,
body faster only by brief axle lifts. PPO never found a periodic leg gait
because nothing says *when* to lift; the clock-free `bound_gait` reward only
pays once the gait exists.

## 2. Idea

1. **Teacher** (simulation only) observes a gait clock — per-leg phases, duty
   factor, frequency — and is rewarded for touching down / lifting in time
   with it. Initialised by widening model_9799, so it already rolls at 4.6 m/s
   and spends its gradient on the gait.
2. **Probe** each gait × frequency for speed and mechanical cost of transport;
   pick the winner offline. (This stands in for the paper's online power
   predictor, which a stateless student cannot carry; below the rolling limit
   rolling is always cheapest, so the only real choice is among stepping gaits
   above it.)
3. **Student** = the current actor architecture (`EstimatorMLPModel`, mirror
   on), distilled from the teacher by DAgger on the one winning gait, inferring
   phase from its joint history. The clock lives in the env like a privileged
   critic term, so the submission stays legal.

**Gate after step 2:** no gait beats 4.65 m/s phase-locked → stop, keep 9799.

## 3. Gait library (leg order FL, FR, RL, RR; swing when frac(φ_i) ≥ 1 − duty_stance)

| Gait | Phase offsets | Swing duty | f (Hz) | Used |
|---|---|---|---|---|
| driving | clock off (all zeros) | — | — | command |vx| < 3.2 m/s (speed gate off) |
| trot | [0, 0.5, 0.5, 0] | 0.40–0.50 | 2.5–4.0 | sprint lane, teacher: sampled per episode |
| bound | [0, 0, 0.5, 0.5] | 0.35–0.45 | 2.5–4.0 | same |
| gallop (rotary) | [0, 0.1, 0.6, 0.5] | 0.30–0.40 | 2.5–4.0 | same |

Left out: pace, pronk, the power-prediction selector. Stepping gaits are
"augmented" (wheels free to roll in stance) by construction: the policy drives
the wheels directly; `wheel_overspeed` and `stance_retraction` handle the
> 45 rad/s braking regime.

## 4. Components

### A. `GaitClockCommand` / `GaitClockCommandCfg` — `xterra_loco/mjlab/tasks/velocity/mdp/commands.py`
A `CommandTerm`. Per env: gait index, f, swing duty, phase φ ∈ [0, 1).
- `_update_command` (every control step, dt = `env.step_dt` = 0.02): φ ← frac(φ + f·dt).
- `_resample_command` (episode reset): teacher mode draws gait uniformly from
  the cfg table and f, duty from the row's ranges; student mode uses the cfg's
  fixed `(gait, f, duty)`. φ starts at U(0, 1).
- `command` → 10 dims: `(sin 2πφ_i, cos 2πφ_i)` for i in FL, FR, RL, RR, then
  `duty`, `f / 4`. All zero when the clock is off.
- Clock on/off: on iff the twist command's |vx| ≥ `v_on` (3.2, the speed-gate
  floor) — re-evaluated whenever the twist command resamples, not per step, so
  the clock never flickers inside an episode.
- Metrics: `Metrics/gait_clock/{gait}_frac`.
- cfg fields: `gaits: dict[str, GaitRow]` (offsets, duty range, f range),
  `mode: "sample" | "fixed"`, `fixed: (gait, f, duty)`, `v_on`, `twist_name`.

### B. Teacher env — `config/dhav1w/phase3_env_cfg.py`: `dhav1w_phase3_teacher_env_cfg(play, clock_mode, fixed)`
Builds on `dhav1w_phase3_env_cfg(stage=5)` (sprint version). Adds:
- command `gait_clock` (A).
- obs group `"teacher"`: the seven actor terms, same order, same noise, each
  with per-term `history_length=6` (group `history_length=None`, which mjlab
  reads as "each term uses its own"), so the first 360 columns are laid out
  exactly like the actor group and 9799's weights fit; then `base_lin_vel`
  (3, the critic's `robot/imu_lin_vel` term, also the `estimator_target`),
  `foot_contact` (4, `wheels_ground_contact`), `gait_clock` (10 via
  `generated_commands`), each with `history_length=0`. Width 360 + 17 = 377.
  `clip (-100, 100)` re-applied. The layout is pinned in `rl/teacher.py` as
  `TEACHER_TERMS` and asserted against the env at runner start, like
  `_check_estimator_layout` does for the actor.
- `"actor"`, `"critic"`, `"estimator_target"` groups unchanged.
- reward `bound_gait` removed; `clock_gait` (C) added at weight 1.0.
- Everything else from stage 5 stays (sprint lane 0.7 / (3.5, 6.0), exam cap
  4.0, terrain mix, PS push, payload, yaw moment, stairs).

### C. `clock_gait` reward + `phase_lock` metric — `mdp/rewards.py`
Per leg i with planned phase φ_i = frac(φ + offset_i): planned stance iff
φ_i < 1 − duty. Contact force magnitude F_i from `wheels_ground_contact`.
`r = speed_gate(cmd) · mean_i [ stance*: 1 − exp(−F_i²/σ²) ; swing*: exp(−F_i²/σ²) ]`, σ = 25 N.
Zero when the clock is off. `phase_lock` = fraction of legs whose
`(F_i > 10 N)` equals the plan, logged per step as a metric on the clock term.

### D. Teacher model + init — `xterra_loco/mjlab/rl/teacher.py`, `scripts/make_teacher_init.py`
- `TeacherMLPModel(MLPModel)`: plain MLP on the `"teacher"` group, Gaussian
  head, mirror equivariance as in `EstimatorMLPModel.forward` but with the
  mirror table extended by a `TEACHER_TERMS` layout:
  `base_lin_vel (1, −1, 1)`, `foot_contact` perm (FR, FL, RR, RL), `gait_clock`
  per-leg (sin, cos) pairs permuted FL↔FR, RL↔RR with sign +1, `duty`, `f` +1.
  A mirrored gallop is the other-lead gallop, so the gallop is representable.
- `make_teacher_init.py <9799.pt> <out.pt>`: 9799's actor MLP input is
  `[actor_obs 360 | v_hat 3]` (`EstimatorMLPModel._mean`), so first-layer
  columns 0..362 copy straight onto `[actor 360 | base_lin_vel 3]`; the 14
  new columns (contacts, clock) are zero; all other layers and the
  distribution params copy; the critic copies unchanged (same `"critic"`
  group). Writes `{actor_state_dict, critic_state_dict, iter: 0, infos}` plus
  9799's `xt_curriculum` / `xt_terrain`. Loaded through the existing strict
  `XTERRA_WARM_START` path. `warm_start` today deliberately does NOT restore
  the curriculum (`load_cfg["iteration"]=False` short-circuits
  `XTerraOnPolicyRunner.load`); add an opt-in env flag
  `XTERRA_WARM_START_CURRICULUM=1` that, after the weights load, calls
  `_restore_curriculum` / `_restore_terrain` from the donor file. Without it
  the teacher would restart at a 0.5 m/s cap and the sprint lane would still
  fire, but the exam curriculum would spend 1000+ iterations re-certifying.

### E. Teacher training — `rl_cfg.py`: `dhav1w_phase3_teacher_ppo_runner_cfg()`; task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Teacher`
Stock PPO (`_PPO_CFG` with stage-5 entropy 0.003, std cap 0.5), actor
`TeacherMLPModel` mirror on, `obs_groups = {"actor": ("teacher",), "critic": ("critic",)}`.
Runner: `Dhav1wVelocityRunner` (its contract assert and deploy.yaml are
keyed on `"actor"`, which is still the student layout — harmless; the teacher
is never exported). 2048 envs, 3000–4000 iterations. `energy_eff` stays faded
at speed. Fallback: three single-gait teachers in parallel jobs.

### F. Probe — `scripts/probe_teacher.py`
mjlab play env (`dhav1w_phase3_teacher_env_cfg(play=True, clock_mode="fixed")`,
flat terrain only, 32 envs, no noise/push), teacher checkpoint, commands 5 and
6 m/s, every gait × f ∈ {2.5, 2.75, 3.0, 3.25, 3.5, 4.0} × mid-range duty.
Reports per setting: mean/peak forward speed (5–10 s), strides/s, flight
fraction, `phase_lock`, falls, mechanical CoT `Σ_16 |τ·q̇| / (m·g·v)`.
Selection: fastest gait; among frequencies within 0.15 m/s of its best, the
lowest CoT. Writes `analysis/probe_teacher/<run>/summary.csv`.
**Gate:** best mean > 4.65 m/s with `phase_lock` > 0.8.

### G. Energy pass (teacher run 2)
Resume the step-E checkpoint with `energy_eff`'s `speed_relax` 1.0 → 0.5
(so half the bonus survives at speed), ~1000 iterations, re-probe. Accept if
CoT drops and speed stays within 0.2 m/s.

### H. Distillation — `rl/distill.py`, `rl/runner.py`, `rl_cfg.py`; task `…-Phase3-Student`
rsl_rl 5.x `Distillation` (student acts stochastically, teacher labels with
its deterministic action, MSE on the student's mean; `storage.generator()`
yields one batch per timestep, `gradient_length` batches per optimizer step)
and `DistillationRunner` (teacher-loaded check). We add:
- `MixedDistillation(Distillation)`: `act()` steps the env with the teacher's
  action with probability β per env (β linear 1 → 0 over `beta_iters` = 300
  updates, then 0), the stored label is always the teacher's action; `update()`
  adds `student.estimator_loss(batch.observations)` (weight 1.0) so the
  velocity estimator keeps training. `gradient_length` = 8 so the 24 batches
  per rollout give three steps each.
- `XTerraDistillationRunner(XTerraOnPolicyRunner)`: on construction loads the
  teacher from env `XTERRA_TEACHER_CKPT` (`actor_state_dict` → teacher, strict)
  and the student from `XTERRA_STUDENT_INIT` (9799's `actor_state_dict`,
  strict, same architecture), restores `xt_curriculum` / `xt_terrain` from the
  teacher file; `learn()` refuses to start without the teacher. `save`,
  deploy.yaml, `_export_jit` (`alg.get_policy()` = student) inherited.
- `RslRlDistillationRunnerCfg` dataclass in `rl_cfg.py` (mjlab only ships the
  PPO one): `class_name="OnPolicyRunner"` fields + `student: EstimatorModelCfg`
  (mirror on, same dims as 9799), `teacher: RslRlModelCfg` (TeacherMLPModel),
  `algorithm: DistillationAlgorithmCfg(class_name="xterra_loco.mjlab.rl.distill:MixedDistillation",
  num_learning_epochs=1, gradient_length=8, learning_rate=1e-3, loss_type="mse",
  max_grad_norm=1.0, beta_iters=300, estimator_coef=1.0)`,
  `obs_groups = {"student": ("actor",), "teacher": ("teacher",)}`.
  `MjlabOnPolicyRunner.__init__` strips None options only for `actor`/`critic`;
  do the same for `student`/`teacher` in our runner.
- Student env = teacher env with `clock_mode="fixed"` and the probe's winner.
  1000–1500 iterations, 2048–4096 envs. Student action std is not trained by
  the MSE loss; it stays at 9799's values (the DAgger exploration noise).
- Optional polish: PPO on the plain stage-5 task via `--warm_start` from the
  distilled checkpoint (same architecture).

### I. Export and evaluation
- `scripts/export_policy_jit.py`: accept `student_state_dict` when
  `actor_state_dict` is absent.
- xTerra `export_final.py --check`: give it 9799's `agent.yaml` (the student is
  that architecture).
- Unchanged battery: `scripts/top_speed.py`, the 100 m dash, `robust_probe`,
  `scripts/test_suite_dhav1w.py`, `scripts/eval_obstacle_course.py`,
  `scripts/eval_course_dhav1w.py`.
- Replace criterion: < 22.4 s over 100 m and every PS test 9799 passes.
- `deploy.yaml lin_vel_x` max = measured steady top speed + 0.3.

### J. Housekeeping
`CHANGES.md` "Stage 5c" section; cluster job files `train_teacher.sh`,
`train_student.sh` (run names in the file); `train_phase3.ps1` examples. All on
`soumil_old`; ported to the clean branches once something works.

## 5. Order and gates

| Step | Work | Done when |
|---|---|---|
| 1 | A–E | teacher task registers; 10-iteration laptop smoke run (64 envs) trains; init checkpoint loads strict; `phase_lock` metric appears |
| 2 | teacher on the cluster | `phase_lock` > 0.8 at speed, sprint_v past 4.0 |
| 3 | F | **GATE** > 4.65 m/s, locked; winner (gait, f, duty, CoT) recorded |
| 4 | G | CoT down, speed within 0.2 |
| 5 | H | 10-iteration smoke run; behaviour loss falling |
| 6 | student on the cluster | behaviour loss plateau; student sprint_v ≈ teacher's |
| 7 | I | student ≥ teacher − 0.2 m/s; all PS tests pass |
| 8 | submission + model card | only if 7 passes |

## 6. Decisions taken

1. Teacher widened from model_9799, not from scratch.
2. One gait-conditioned teacher; split per gait only if mediocre at all three.
3. Gaits: trot, bound, gallop. No pace/pronk, no power predictor.
4. Student keeps 6 frames; 10 only if the behaviour loss plateaus high
   (allowed by the README; `actor_layout` derives everything from `obs_dim // 60`).
5. Caps: sprint lane 6.0, exam 4.0, deploy from the probe.
6. Energy as a second teacher pass, not in the first.

## 7. Testing

- Unit (pytest, CPU, tiny env or tensors): clock advances and wraps, offsets per
  gait, off below `v_on`; `clock_gait` = 1 on a perfectly planned contact
  pattern and 0 on the inverted one; teacher mirror maps are an involution and
  map a gallop's clock to the other-lead gallop; `make_teacher_init` output
  loads strict and reproduces 9799's action on a zero-padded teacher obs.
- Smoke: 10 iterations of each task at 64 envs on the laptop.
- Training metrics on TensorBoard (`tb_live.py` gains `phase_lock`, per-gait
  fractions, `behavior` loss).
- Sim2sim battery as in I.

## 8. Known risks

- No published wheeled quadruped runs past its rolling limit; the gate at step 3
  is the cheap answer (≈ 2 days).
- Distilling a clock policy into a clock-free one: handled by fixed f and
  β-mixing; if the behaviour loss plateaus high, raise history to 10.
- Stepping at 5 m/s costs more per metre than rolling at 3.7. The scoring
  weight of CoT vs speed is unknown; the probe's CoT column lets us decide
  before committing the student.
