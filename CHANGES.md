# Changes from xTerra's baseline

Everything below is a change relative to xTerra's baseline task
`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` (`phase1_env_cfg.py` +
`phase1_highspeed_env_cfg.py`). Our changes live in a **new task**,
`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase2` (`phase2_env_cfg.py`), so the
baseline task and the shipped `submission/final.pt` are untouched.
"Phase2" is only the name of our task, not a training stage.

This code produced `runs/p2_run5/model_3500` (about 3.55 m/s top speed in
sim2sim; see `runs/p2_run5/README.md`).

Commits on `soumil`: `9e8d313` (fixes to xTerra's tooling, section 9),
`acb50e1` (sections 1-8), `a2559bc` (the run in `runs/p2_run5`).

---

## 1. Policy architecture: concurrent velocity estimator

Velocity-estimation part of Zhou, Liu & Wang, *Learning Robust and Flexible
Locomotion of Wheel-Legged Quadruped Robots in Complex Terrains*, IROS 2025.
Code: `xterra_loco/mjlab/rl/estimator.py`.

**Baseline:** actor = MLP(360 → 512 → 256 → 128 → 16, ELU) on the 360-d
term-major observation (6 frames × 60). No velocity input.

**Ours:**

```
v_hat = Estimator(o[18:342])          Estimator = MLP(324 -> 256 -> 128 -> 3, ELU)
a     = Actor([o, stopgrad(v_hat)])   Actor     = MLP(363 -> 512 -> 256 -> 128 -> 16, ELU)
L_v   = MSE(v_hat, v_true)
```

- `o[18:342]` is the actor's own 6-frame history of gyro (3), gravity (3),
  joint positions (16), joint velocities (16, wheels included) and last
  action (16). The velocity and pose **command** terms are sliced out, so the
  estimator cannot learn "velocity = command". The runner derives the slices
  from the env's observation layout and records them in `deploy.yaml`.
- Target: true body-frame linear velocity (vx, vy, vz) from the `imu_lin_vel`
  sensor, in a new training-only observation group `estimator_target` (seen
  by neither actor nor critic).
- Trained concurrently with PPO with its own Adam (lr 1e-3), same epochs (5)
  × minibatches (8) over the same rollout, run before the PPO update.
  `v_hat` is detached before the actor, so PPO gradients never reach the
  estimator.
- Deviations from the paper: history of 6 frames (paper: 10); the actor keeps
  its own history (the paper's actor sees one frame).
- The deploy input is unchanged (one 360-d actor vector); the estimator is
  internal to the model. JIT/ONNX exports include it.

**PPO** (`rl_cfg.dhav1w_phase2_ppo_runner_cfg`):

| Setting | Baseline | Ours |
|---|---|---|
| `entropy_coef` | 0.01 | 0.005 |
| action std cap `std_range` | (1e-6, 4.0) | (1e-6, 0.6) — wheel std had grown past 1.0 = ±5 rad/s target noise |
| actor class | `MLPModel` | `EstimatorMLPModel` |
| algorithm class | `PPO` | `EstimatorPPO` |

Unchanged: widths, ELU, lr 1e-3 adaptive (KL 0.01), γ 0.99, λ 0.95, clip 0.2,
24 steps/env, 5 epochs, 8 minibatches.

## 2. Speed curriculum (forward command cap)

**Baseline** (`speed_from_terrain_level`), fleet-wide:

```
cap = x_min + (x_max - x_min) * mean_terrain_level / (max_level - 1)
x in [-cap, +cap],   x_min = 0.5,  x_max = 1.0
```

Problem: mjlab sends envs that pass the top level back to a random level, so
the mean level never nears the top and `x_max` is never reached. It also
trained fast reversing.

**Ours** (`speed_from_tracking`, `mdp/curriculums.py`), fleet-wide, using the
simulator's true velocity:

- **At-cap steps:** `|cmd_x| > min(max(0.75*cap, 0.5), 0.9*cap)`, probe envs
  excluded, and only after **1.0 s of settling** after each command resample
  (`band_settle_s`), so the catch-up transient is not scored.
- Exam only on envs spawned in the **flat** terrain column.
- Finished episodes are pooled into a window, judged once it holds
  **≥ 200 episodes and ≥ 50,000 at-cap steps**:

```
rel_err   = sum|cmd_x - v_x| / sum|cmd_x|
abs_err   = sum|cmd_x - v_x| / N_at_cap_steps            [m/s]
fall_frac = falls / episodes that had at-cap steps
```

- Update, at most once per 480 env steps:

```
raise  cap += 0.1   if (rel_err < 0.20 or abs_err < 0.15) and fall_frac < 0.08
lower  cap -= 0.1   if (rel_err > 0.40 and abs_err > 0.30) or fall_frac > 0.20
cap in [0.5, 4.0];   x range = (-min(1.0, cap), +cap)
```

- State (`_xt_speed_*`) is checkpointed and restored on `--resume`.

## 3. Terrain curriculum (difficulty promotion rule)

**Baseline** (mjlab `terrain_levels_vel`), per env at episode end:

```
d = |root_xy - env_origin_xy|
promote if  d > tile_size / 2 = 12 m
demote  if  d < |cmd_xy(final)| * episode_length * 0.5    (and not promoted)
```

Problem: with short random-direction command segments, net displacement is a
random walk, so promotion measured command luck, not skill. 12 m was also
unreachable early (0.5 m/s × 14 s = 7 m).

**Ours** (`terrain_levels_tracking`), per env at episode end:

```
E = sum_t R(yaw_t) * cmd_xy,t * dt     # commanded net displacement
d = root_xy - env_origin_xy            # actual net displacement
r = (d . E/|E|) / |E|                  # fraction of the commanded run achieved

promote if  not fallen  and  |E| >= 4 m  and  r >= 0.9
demote  if  fallen  or  (|E| >= 4 m  and  r < 0.4)
otherwise unchanged  (episodes asking for < 4 m test nothing)
```

"Fallen" = terminated (not a time-out). `E` uses the command term's existing
`expected_net_dx/dy` accumulators, read before the command reset.

## 4. Termination

- **Added `fell_over`:** |roll| or |pitch| ≥ 70° (mjlab `bad_orientation`),
  matching the hardware safety cutoff. The baseline had removed it.
- Unchanged: `base_contact` (trunk), `bad_root_state` (`max_lin_vel` 12).

## 5. Episode and commands

| Setting | Baseline | Ours |
|---|---|---|
| Episode length (training) | 14 s | 30 s (play stays open-ended) |
| Twist resampling | 7 s | 4.5 s |
| Lateral range | ±1.0 m/s | ±0.5 m/s (PS asks for low-speed lateral) |
| Yaw range | ±1.0 rad/s | unchanged |
| Heading-controlled envs | 50% | 30% (more direct yaw-rate commands, as the RC sends) |
| Probe lane | off | 10%: one axis above the cap, `|cmd| in [cap, min(1.2*cap, cap + 0.5)]`, never scored |
| Axis-only lane | off | 15% of non-heading envs: pure yaw **or** pure lateral, `|cmd| ~ U[0.4*axis_cap, axis_cap]`, random sign |
| At-cap lane | 25% | unchanged |
| Base-pose command | height (−0.30, 0.05) m, pitch ±0.3, roll ±0.2 rad, 30% nominal | all 0, 100% nominal |

The RC only sends velocity, so the pose command is always nominal at deploy;
its observation term stays, so the actor input is unchanged.

## 6. Rewards

Tracking kernels use `std = clip(0.4*|cmd|, std_min, std_max)`.

**Forward, sized for the 4.0 m/s ceiling:**

| Term | Baseline | Ours |
|---|---|---|
| `track_lin_vel_x.std_max` | 0.40 | 1.60 (= 0.4 × x_max) |
| `track_avg_lin_vel_xy.std_max` | 0.27 | 1.08 |
| `directional_progress.max_progress_rate` | 3.0 | 4.0 |

**Yaw** (was never learned: a non-turning robot at 1 rad/s scored ≈ exp(−16)):

- `track_ang_vel_z` std (min 0.10, max 0.25) → fixed 0.5
- **New** `track_ang_vel_z_lin`, weight 1.0:
  `r = clamp(1 - |wz_cmd - wz| / 1.5, 0, 1)`

**Lateral:**

- `track_lin_vel_y` std (min 0.10, max 0.25) → fixed 0.5
- `track_lin_vel_y_lin`: weight 0.3 → 1.0, scale 2.5 → 1.0:
  `r = clamp(1 - |vy_cmd - vy| / 1.0, 0, 1)`
- `wheel_air_dwell` relaxation (wheels must lift to step sideways):
  `penalty *= 1 - relax_max * min(1, |vy|/vy_ref + |wz|/wz_ref)`,
  `relax_max` 0.5 → 0.9, `vy_ref` 0.7 → 0.4

**Stance height** (bug fix: it was charging the robot for terrain elevation):

- `base_height`: h = absolute base z → h = base clearance above the terrain,
  from a new `TerrainHeightSensor` `base_clearance` (0.4 × 0.2 m yaw-aligned
  grid under the base, mean of rays). Error clamped at `max_error` = 0.3 m.
  The pose-command height metric uses the same sensor.

## 7. Terrain and domain randomization

| Setting | Baseline | Ours |
|---|---|---|
| 5th terrain column (20%) | `HfDropPlatform` cliffs 0.2 → 2.0 m (92% of its envs stuck at level 0; no cliffs in the PS) | `HfDiscreteObstacles`: heights 0.02 → 0.10 m by difficulty, width 0.3–1.0 m, 150 per tile, 3 m clear spawn platform |
| Other columns | flat 20%, random_rough 30% (0.005–0.10 m), 25° slope 15%, inverted 15% | unchanged |
| Push interval | 1–3 s | 5–10 s (PS: one 250 N × 0.1 s push) |
| Wheel friction | (0.04, 1.5) | (0.25, 1.5) (0.04 is ice) |

## 8. Runner, deploy contract, evaluation tools

- The runner injects `estimator_input_slices` from the env observation layout
  and passes the estimator spec to `deploy.yaml`.
- The runner persists per-env terrain levels and columns in checkpoints and
  restores them on `--resume` (the speed cap no longer resets to `x_min`).
  Tracking-gated curricula get an empty id set on restore.
- `deploy.yaml`: new `estimator` block (input slices, dims, activation);
  `twist_command.lin_vel_x = (-min(x_reverse, x_max), x_max)` instead of the
  curriculum's starting box.
- `sim2sim` / eval rebuild estimator checkpoints:
  `actor(cat(o, estimator(o[slices])))`.
- Play mode shows the trained command range (the viser joystick crashed on
  the baseline's zero y/yaw ranges). `XT_PLAY_CMD="vx,vy,wz"` pins the
  command and `XT_PLAY_FLAT=1` uses a flat plane (for the native viewer).
- **New** `scripts/test_suite_dhav1w.py`: sim2sim scenario suite (flat, turn
  at speed, 250 N push, 6/10 cm bumps, 8/10 cm stairs, 10/30/200 cm drops) ×
  (no payload, 10 kg at +14 cm), with videos, metrics and summaries. `--vx`
  sweeps speeds and resizes the scenes to them.
- **New** `scripts/mjlab/drive.py`: keyboard driving in mjlab's native viewer
  (untested).
- `train_hs_dhav1w.sh` defaults to the Phase2 task.

Training used 3072 envs (baseline script default 1536), warm-started and
resumed in stages: `p2_run1` → `p2_run2/3/4` → `p2_run5` (`model_3500`).

## 9. Fixes to xTerra's tooling (commit `9e8d313`)

- `sim2sim` crashed on every run without `--analyze`; `--actuator-report`
  crashed; the trace's `min_wheel_z` looked up nonexistent body names;
  the offscreen framebuffer was fixed at 960×540.
- Windows: `MUJOCO_GL=egl` forced on Windows (MuJoCo rejects it); cp1252
  encoding crashes on piped output (non-ASCII prints, and mjlab's own tables);
  all script file I/O now explicit UTF-8.
- `train_hs_dhav1w.sh`: `setsid` fallback for Git Bash; stdout-log and
  TensorBoard paths matched to where `train.py` writes.
- Play/eval episodes were cut to 14 s (training length applied in play mode).
- `deploy.yaml` recorded the curriculum's starting command box instead of the
  trained velocity range.
- `--resume` reset the speed curriculum (terrain levels now persisted).

---

# Phase3 (on top of Phase2)

New task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3` (`phase3_env_cfg.py`),
built on Phase2 so `runs/p2_run5/model_3500` stays reproducible. Stages are
**cumulative**, chosen with the env var `XT_STAGE` (1–5, default 5). Observation
and action widths are unchanged, so each stage resumes from the previous one.

## Stage 1 — cheap fixes, PS envelope, energy

**Overshoot fix** (`go2_parity_rewards.directional_progress`, new `cmd_cap_factor`):

```
baseline: rate = clamp(new_ground / dt, 0, max_progress_rate)                 (4.0 m/s for any command)
ours:     rate = clamp(new_ground / dt, 0, min(max_progress_rate, 1.05 * |cmd_xy|))
```

Driving faster than commanded no longer earns more (model_3500: 2.0 → 2.32 m/s).

**Energy** — new `rewards.mechanical_cot`, weight −0.05 (−0.1 at stage 5; −0.1/−0.2 in the
first stage-1 run, halved with the slip change below), logged as
`Episode_Reward/energy_cot` (= weight × CoT, so CoT is now tracked in training):

```
r = sum_{16 joints} max(0, tau_i * qdot_i) / (m * g * max(|v_cmd_xy|, 0.5)),   m = 22.9 kg
```

Same form as the PS's CoT = P / (m g v), with the **commanded** speed in the
denominator: wasted power is charged, a fast command is not, and under-tracking
cannot lower the cost. Covers the wheels (the baseline only charged leg torque²).

**Wheel scrub** — new `rewards.wheel_slip`, weight −0.05, summed over wheels in contact,
used with `lateral_only=True`:

```
scrub = |v_lat|                            axle velocity along the wheel axis (base y)
(full form, unused: sqrt((v_fwd − ω·R)² + v_lat²),  ω = wheel speed, R = 0.086 m)
```

History, measured:
1. The parity `feet_slide` sums the contact **site** speed — for a wheel axle that is
   the vehicle speed, so it penalised driving fast (falls doubled); replaced after
   200 iterations.
2. The full-slip form also charges `v_fwd − ω·R`, which is how leg-assisted
   propulsion shows up. model_3500 ran its body ~0.4 m/s faster than its wheels roll
   (3.69 m/s at 38.3 rad/s, legs pushing, 409 W); after 800 iterations with full slip
   + energy −0.1 that gait was gone (3.08 m/s, 309 W). Now sideways-only, energy halved.

**Parity rewards added:** `joint_torque_rate_l2` (Σ (Δτ/dt)², −5e-8),
`joint_pos_limits` (legs, −1.0).

**Yaw precision:** `track_ang_vel_z` std fixed 0.5 → `clip(0.4*|cmd|, 0.1, 0.5)`
(tight near zero; the linear yaw term keeps the gradient for large errors).
Axis-only lane magnitude `U[0.4, 1.0]*cap` → `U[0.1, 1.0]*cap` (slow turns/sidesteps).

**PS envelope:**

| Setting | Phase2 | Phase3 |
|---|---|---|
| Push kick x/y | ±0.6 m/s | ±0.8 m/s at stage 1 (adaptation step; at ±1.1 falls doubled to ~31 %), ±1.1 m/s from stage 2 (250 N × 0.1 s / 22.9 kg ≈ 1.1 m/s) |
| Payload COM x/y | ±0.025 m | ±0.07 m |
| Payload COM z | −0.03 … +0.10 m | −0.03 … +0.14 m |

**Wheel friction by terrain type** — new event `domain_randomization.wheel_friction_by_terrain`
(mode `reset`, replaces `foot_friction`). Phase2: one draw 0.25–1.5 at startup, shared
by all four wheels. Phase3: per wheel, re-drawn at every reset, from the range of the
env's terrain column (in curriculum mode an env keeps its column; only the level changes):

| Terrain | Wheel friction (absolute, tangential) |
|---|---|
| flat | 0.3 – 1.2 (keeps the slippery end: smooth/wet floors) |
| random_rough | 0.5 – 1.5 |
| slopes up / down | 0.6 – 1.5 (holding 25° needs μ > tan 25° = 0.47) |
| obstacles, steps | 0.6 – 1.5 |
| other / no terrain | 0.25 – 1.5 |

**Wheel command delay** — wheel actuators get the legs' delay, 1–4 physics steps
(5–20 ms), training only (play/eval have no delay). Phase3 builds its own entity and
articulation cfgs: the articulation is a module-level object shared by all tasks, and
editing it in place had leaked the delay into Phase1/Phase2 (caught in testing).

**Speed gate** (`speed_from_tracking`, new `max_abs_err_up`, `max_abs_err_down`):

```
raise cap += 0.1  if (rel_err < 0.20 or abs_err < 0.15) and fall_frac < 0.08 and abs_err < 0.35
lower cap -= 0.1  if (rel_err > 0.40 and abs_err > 0.30) or abs_err > 0.50 or fall_frac > 0.20
```

At 4 m/s a 15 % relative error still passed while 0.6 m/s short (cap 4.0 vs ~3.55
reached); the cap now settles where the robot actually is.

**Logging:** `terrain_levels/fall_frac/<column>` — fall fraction per terrain type.

## Stage 2 — individual steps (1 → 11 cm)

- New 6th terrain column `steps` (appended last, so existing column ids keep their
  meaning): `BoxInvertedPyramidStairsTerrainCfg(step_height_range=(0.01, 0.11),
  step_width=2.0, platform_width=3.0)` — spawn in the low centre, drive outward up
  separate curbs 2 m apart; rise = 0.01 + 0.10 × difficulty. Proportions:
  random_rough 0.30 → 0.20, obstacles 0.20 → 0.15, steps 0.15. Real stairs stay
  evaluation-only (generalisation test).
- `lift_limb_on_face_contact` (parity), weight +0.5: rewards upward wheel velocity
  (relative to the base) on wheels whose contact force is horizontal-dominant
  (pushing a step face) while stalled; stall = commanded but projected velocity
  < clip(0.3·|cmd|, 0.10, 0.50).
- `wheel_air_dwell`: `stall_relax` 0 → 0.8, `stall_relax_hold` 0 → 0.5 s (lifting a
  wheel at a step is no longer taxed while stalled).
- Runner: if the checkpoint's terrain column count differs, levels restart at 0
  and the freshly sampled columns are kept (the speed cap still restores).

## Stage 3 — sideways (stepping gait)

- New `rewards.lateral_trot_sync`, weight +0.5, active when |vy_cmd| > 0.15:
  `sync(FL,RR)·sync(FR,RL)·async(FL,FR)·async(RR,RL)·async(FL,RL)·async(FR,RR)`,
  `sync = exp(-(Δair² + Δcontact²)/0.1)` (clipped at 0.2²) — the clock-free diagonal
  trot kernel of `go2_parity_rewards.GaitReward`.
- `wheel_contact_cycles` and `soft_landing` relaxed under lateral commands:
  `penalty *= 1 − 0.9 · min(1, |vy_cmd| / 0.3)`.

## Stage 4 — nominal wheel speeds (Yang et al., arXiv 2601.10723, Eq. 3)

Inside `EstimatorMLPModel` (deploy input and 16-d output unchanged):

```
v_nom(left)  = (vx_cmd − d·wz_cmd) / R        d = 0.1976 m (MJCF), R = 0.086 m
v_nom(right) = (vx_cmd + d·wz_cmd) / R
wheel_action = mlp_wheel + alpha · v_nom / 5.0
```

Commands are read from the newest command frame of the actor vector (columns
15, 17). `alpha` ramps 0 → 1 over 500 PPO updates (checkpointed as
`wheel_ff_alpha`), so a warm start that already outputs full wheel speeds is not
doubled. `deploy.yaml` records it under `estimator.wheel_feedforward`;
sim2sim/eval and the JIT/ONNX export replicate it (verified: max |Δaction| = 0).

## Stage 5 — hardware polish

`entropy_coef` 0.005 → 0.001, action std cap 0.6 → 0.4, energy weight −0.1 → −0.2.

## Tooling

- `train.py --resume_from <checkpoint.pt>`: full resume (weights, optimizer,
  iteration, curricula) from any path, e.g. `runs/p2_run5/model_3500.pt`.
- Test suite: `step_10cm` (single 10 cm curb) scenario; `t_to_90pct_s` = seconds from
  standing until forward speed holds ≥ 90 % of the command for 0.5 s
  (model_3500: 1.16 s to 2.7 m/s on flat; stalls at the 10 cm curb).

## Not done: full gait-selection paper

Gait library + IK + 1 s power-prediction network + residual RL needs a stateful
gait clock and a different action space. Held as a separate track pending
xTerra's answer on whether their evaluator accepts such a model.
