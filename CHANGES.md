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
  estimator cannot learn "velocity = command". The model derives the slices
  itself from the fixed actor layout (`estimator.ACTOR_TERMS`); the runner
  only checks at startup that the env's actor terms match it. Nothing about
  the estimator is written to `deploy.yaml` (see section 8).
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

- **`deploy.yaml` is identical in schema to xTerra's.** It is the evaluator's
  contract, so `deploy/mjlab_writer.py` is main's file unchanged (only the file
  is opened as UTF-8). Every key matches main's `submission/deploy.yaml`: no
  extra blocks, none missing. The architecture changes stay inside the model:
  - `EstimatorMLPModel` is self-contained: estimator slices and wheel
    feed-forward columns come from `estimator.ACTOR_TERMS` (the dhav1w actor
    layout), not from the env or `deploy.yaml`. The runner raises at startup
    if the env's actor terms differ from `ACTOR_TERMS`.
  - The feed-forward `alpha` is a buffer in `actor_state_dict`
    (`wheel_ff_alpha`); its constants are in `params/agent.yaml`
    (`actor.wheel_ff`), next to the model's `class_name`.
  - The value differences from main's example file come from our env config,
    not from new fields: `pose_command` ranges are `[0, 0]` (pose pinned to
    nominal) and `ang_vel_z` is ±1.0.
- **Submission format: TorchScript.** xTerra's loader (`_build_torch_policy`
  in their `sim2sim_mujoco_dhav1w.py`, also used by `eval_policy_dhav1w.py`)
  rebuilds only a *plain* MLP from `actor_state_dict`; our actor's first layer
  is 363 wide, so their stock code fails with "policy input width 363 is not
  a multiple of the deploy.yaml one-step width 60". The same loader accepts a
  TorchScript file as-is (`torch.jit.load`). So:
  - `XTerraOnPolicyRunner.save` writes `model_<N>_jit.pt` next to every
    `model_<N>.pt` (rsl_rl's `export_policy_to_jit` of our model's `as_jit()`);
    `_ExportEstimatorModel` holds the estimator, its input slices and the
    wheel feed-forward (folded into a `(16, 2)` buffer) so it scripts cleanly.
    Verified bit-identical to the training-time forward with and without
    the feed-forward.
  - `scripts/export_policy_jit.py <model_N.pt> [--submission]` does the same
    for an older checkpoint and fills `submission/`.
  - `load_checkpoint` is `model_\d+\.pt` (mjlab's `model_.*.pt` sorted the
    jit file above the checkpoint, so `--resume` would have loaded it);
    `train_phase3.ps1` skips `_jit` files too.
  - `submission/final.pt` is the TorchScript export of `runs/p3_s1d/model_4299`
    (verified: xTerra's untouched main-branch evaluator loads and runs it).
- The runner persists per-env terrain levels and columns in checkpoints and
  restores them on `--resume` (the speed cap no longer resets to `x_min`).
  Tracking-gated curricula get an empty id set on restore.
- `sim2sim` / eval rebuild estimator checkpoints from the checkpoint plus
  `params/agent.yaml` (class, activations, `wheel_ff`) and run the model's own
  JIT export: `actor(cat(o, estimator(o[slices]))) + feed-forward`. Verified
  against a hand-written forward from the raw weights: max |Δaction| ≤ 2.4e-6
  (model_3500, model_5000, and a stage-4 model with `alpha` = 0.8).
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
| Push kick x/y | ±0.6 m/s | ±0.8 m/s (a velocity kick; replaced by the PS force push in Stage 2) |
| Payload COM x/y | ±0.025 m | ±0.07 m |
| Payload COM z | −0.03 … +0.10 m | −0.03 … +0.14 m |

**Tried and reverted: wheel friction by terrain type + wheel command delay.**
Per-wheel friction re-drawn every reset from a per-terrain range (flat 0.3–1.2, rough
0.5–1.5, slopes/obstacles/steps 0.6–1.5) and a 1–4-step (5–20 ms) wheel command delay
were trained in Stage 2 (p3_s2b/c, model_5000). Against model_4299 that run lost the
10 cm curb climb, flipped again on 8 cm stairs with 10 kg, was slower on bumps at speed,
and top speed stayed ~3.0 m/s with the wheels spinning faster than the body moved. Both
were removed: friction is back to Phase2's single startup draw 0.25–1.5 shared by the
four wheels, and the wheels have no delay (legs keep 1–4 steps).

**Speed gate** (`speed_from_tracking`, new `max_abs_err_up`, `max_abs_err_down`):

```
raise cap += 0.1  if (rel_err < 0.20 or abs_err < 0.15) and fall_frac < 0.08 and abs_err < 0.35
lower cap -= 0.1  if (rel_err > 0.40 and abs_err > 0.30) or abs_err > 0.50 or fall_frac > 0.20
```

At 4 m/s a 15 % relative error still passed while 0.6 m/s short (cap 4.0 vs ~3.55
reached); the cap now settles where the robot actually is.

**Logging:** `terrain_levels/fall_frac/<column>` — fall fraction per terrain type.

## Stage 2 — stairs, PS push, energy bonus, contacts

Resumes from `runs/p3_s1d/model_4299` (`train_phase3.ps1 -Stage 2 -From runs\p3_s1d\model_4299.pt`).
The first Stage 2 (curbs 2 m apart, with per-terrain friction and wheel delay) was
discarded; this replaces it. Actor, critic and `deploy.yaml` are unchanged.

**Stairs terrain** — new `terrains/stair_hills.py`, `BoxStairHillsTerrainCfg`, a 6th
column `stairs` (appended last), 20 % of envs. The whole 24 × 24 m tile is concentric
square rings around a 3 m spawn platform: each "hill" is N risers up, a 1.2 m landing,
N risers down, a 1.5 m gap, repeated to the tile edge, so a robot keeps meeting
staircases whichever way it drives. Box risers (exact vertical faces; a heightfield
would turn a riser into a one-cell ramp).

```
N = 1 + round(3 d)                 1 -> 4 steps per staircase     d = row / 19
h = 0.01 + 0.10 d                  1 -> 11 cm per riser (landing up to 44 cm)
tread ~ U(0.30, 0.40) m per tile
```

Proportions: flat 0.20, random_rough 0.30 → 0.20, slopes 0.15 → 0.10 each, obstacles
0.20, stairs 0.20. Commands on the stairs column are capped at ‖cmd_xy‖ ≤ 1.5 m/s
(`XTerraVelocityCommandCfg.terrain_speed_caps`): a 4 m/s command into 11 cm stairs can
never meet the terrain promotion's 90 %-of-commanded-displacement bar. The column count
changes 5 → 6, so terrain levels restart at 0 on resume (speed cap kept).

**Energy** — `mechanical_cot` (linear penalty) replaced by `rewards.cot_efficiency`,
weight **+0.5** (+0.75 at stage 5), logged as `Episode_Reward/energy_eff`:

```
P        = sum_16 |tau_i * qdot_i|                         (xTerra's eval: sum |tau * jvel|)
CoT      = P / (m g max(|v_cmd_xy|, 0.5)),  m = 22.9 kg
r        = K_track * exp(-CoT / 0.4)
K_track  = exp(-|v_xy - v_cmd_xy|^2 / std^2),  std = clip(0.4 |v_cmd_xy|, 0.25, 1.6)
```

Bounded exp form after AER (Liang et al., ICRA 2025, arXiv 2403.20001). The linear
penalty could always be lowered by going slower, which is how top speed fell 3.55 →
3.08 m/s; this bonus is multiplied by tracking quality, so slowing down lowers it. Power
is now absolute (braking counts), matching how xTerra's evaluator computes CoT.

**Stepping rewards:**

| Term | Weight | Rule |
|---|---|---|
| `lift_limb_on_face` (parity) | +0.5 | upward wheel velocity rel. to the base on wheels with horizontal-dominant contact; stall bar `clip(0.7·‖cmd‖, 0.1, 1.5)` (was 0.3·‖cmd‖, max 0.5) — closer to CTBC's contact trigger (arXiv 2509.02986) |
| `body_lift_when_stalled` (parity, unused before) | +0.25 | `clip(v_z, 0, 0.5)` while commanded but projected speed < 0.3 m/s |
| `wheel_stumble` (new) | −0.5 | wheels with ‖F_xy‖ > 4 ‖F_z‖ and ‖F‖ > 10 N (MARG/ULC stumble indicator) |
| `leg_terrain_contact` (parity `undesired_load_bearing_contacts`) | −1.0 | hip/thigh/calf geoms bearing load on the terrain (vertical-dominant > 5 N, or any > 100 N) |
| `self_collision` (new `contact_count`) | −1.0 | legs touching any other robot part |
| `wheel_air_dwell` | — | `stall_relax` 0.8, `stall_relax_hold` 0.5 s (unchanged from the old Stage 2) |

**Self-collisions on in training.** The robot's `CollisionCfg` (`dhav1w_constants.py`)
has `conaffinity=0`: robot geoms collide with the terrain but never with each other, so
in training legs passed through one another freely, while the MJCF that sim2sim and
xTerra's evaluator load collides them. Stage 2 sets `conaffinity=1` on a copy of the
robot entity; the `self_contact` sensor (each leg subtree vs the robot) was checked
against CPU MuJoCo on a posed leg crossing.

**PS push as a force.** `push_by_setting_velocity` (adds a fixed velocity whatever the
robot weighs) is replaced by `domain_randomization.horizontal_push_impulse`: 150–250 N in
a random horizontal direction on the base COM for 0.1 s, every 5–10 s. The PS push
(250 N × 0.1 s = 25 N·s) changes the bare robot's speed by 1.09 m/s and the robot with
11 kg by 0.74 m/s; with a force the physics sets that.

**Exploration (after the first Stage 2 run, iterations 4300–4694).** The entropy rose
8.1 → 8.9 and the leg action std 0.416 → 0.432 without levelling off, the wheel std sat at
its 0.6 cap, falls at the speed cap stayed at 11–14 % (the gate needs < 8 %) and the cap
sat at 3.3 m/s, while the deterministic `model_4600` in sim2sim did not fall at 3.3 m/s with
the 250 N push, with or without 10 kg. The at-cap falls were exploration noise plus pushes
above the PS value, so from Stage 2: `entropy_coef` 0.005 → 0.003, std cap 0.6 → 0.5, push
300 → 250 N max.

**Payload per episode.** `base_inertia` moves from `interval` (re-drawn every 4–6 s
mid-run) to `reset` (one draw per episode, as on the robot). Measured range: trunk
−1.1 … +11.05 kg; COM shift ±7 cm x/y, −3 … +14 cm z on the trunk (±3.9 / +7.9 cm of the
whole robot at full payload).

## Stage 3 — stair stepping (resume from model_5800)

Why: `model_5800` climbs 12 steps of 8 cm with 35 cm treads but lifts both front
wheels within ~0.1 s of each other in 0.12 s swings (a nose-up hop), stalls at 10 cm
after 3–4 steps on any tread, and when stuck pushes on the riser, turns away and drives
off. Under the Stage 2 rewards that is the optimum: pushing nets ≈ 0
(`lift_limb_on_face` +0.5 vs `wheel_stumble` −0.5 on the same state), a swing pays
`wheel_air_dwell` after 0.05 s and `joint_pos_penalty` (the largest penalty) all the
while, `body_lift_when_stalled` pays for the hop, nothing pays for going up, and once
the robot has yawed, body-frame tracking is satisfied again. See
`reports/Stair gait analysis.md` and `research_notes/Alternating stair gait/`.

**Riser flag** (`rewards.riser_state`, training-only, once per step): wheel w is flagged
when its contact force is horizontal-dominant (‖F_xy‖ > 1.5 |F_z|, ‖F‖ > 15 N, for 3 consecutive steps, while the robot is stalled below 70 % of its command; on flat ground a 1:1 ratio with a 0.5 s hold flagged 29 % of driving from braking and cornering); the flag
holds 0.5 s after the last such contact, or clears when the wheel lands ≥ 3 cm higher
than where it was flagged. Per pair (FL/FR, RL/RR) the flagged wheel with the larger
face force is *eligible*; its partner becomes eligible only once the leader's flag
clears (CTBC, arXiv 2509.02986). The policy never sees the flag.

| term | weight | rule |
|---|---|---|
| `riser_lift` (replaces `lift_limb_on_face`) | +1.0 | eligible wheel airborne, ≤ 0.4 s: 1/step, + 0.5 × clip(axle v_z rel. base, 0, 0.5)/0.5 |
| `riser_push` (replaces `wheel_stumble`) | −1.0 | wheels in face contact > 0.3 s continuously with axle v_z < 0.05 m/s |
| `pair_double_lift` | −1.0 | (FL & FR airborne > 0.03 s) + (RL & RR), while any wheel is flagged |
| `terrain_rise` | +3.0 | clip(Δground, 0, 0.05)/dt/0.10 while any wheel is flagged, ground = base z − `base_clearance` (hop-proof; one 10 cm riser = +3 whatever the speed) |
| `heading_hold` | −0.5 | clip(\|yaw − yaw_ref\|, 0, 0.5) for \|wz_cmd\| ≤ 0.35 rad/s, yaw_ref = yaw at the last resample + ∫ wz_cmd dt (first run: −1.0, all commands — yaw-tracking lag piled up ~1 rad per segment and flat falls went 0.05 → 0.34 in 20 iterations) |
| `body_lift_when_stalled` | removed | paid for the hop |

While any wheel is flagged: `wheel_air_dwell` ramp 0.04 → 0.30 s and ×0.2,
`joint_pos_penalty` ×0.4, `wheel_contact_cycles` ×0.2 (`riser_relax` params; default 0
leaves every other task bit-identical).

Stairs: risers 0.05 → 0.12 m by level (the ≤ 6 cm levels were rollable with the 8.6 cm
wheel and taught pushing), treads 0.40 m at level 0 → 0.20 m at the top (±10 % per
tile; short treads put a hind wheel on a riser mid-swing, so they come last). Stairs
column: promoted at 50 % of
the commanded displacement (`promote_ratio_by_terrain`), commands capped at 1.0 m/s and
0.3 rad/s there (`terrain_yaw_caps`, applied to heading envs too).

Runner: rsl-rl's `check_nan` ended the first Stage 3 run at iteration 5853 on a NaN in
the critic group (a physics blow-up in one env). The runner now wraps `env.step` with
`obs_guard.guard_step` (from the umang branch): non-finite obs are replaced (NaN → 0,
inf → ±100), the count is logged as `Metrics/nonfinite_obs_envs`, the term is named,
and the env's `bad_root_state` termination resets that robot.

Stage numbering: the former stages 3/4/5 are now 4/5/6.

**Result** (`runs/p3_s3/model_7299`, 1500 iterations from model_5800, 2048 envs):

- Training: stairs column level 10.0 → 12.6 mean (34 % of its envs at the top level:
  12 cm risers, 4 steps, 20 cm treads), stairs falls 0.17 → 0.085; flat falls 0.08;
  speed cap 3.5 → 4.0 m/s. `riser_lift` +0.013/s vs `riser_push` −0.00002/s: once a
  wheel is flagged it lifts instead of pushing. The obs guard replaced ~1 env every
  2 iterations; no crash.
- sim2sim, 20-step stairs at 1.5 m/s: all 20 steps on 8 and 10 cm risers with 35 and
  20 cm treads, with and without 10 kg, at ~0.8 m/s (model_5800: 0–12 steps, then
  stuck). Front wheels leave a riser ~0.18 s apart (model_5800: ~0.1 s, a hop).
- Obstacle course: through the 3 × 10 cm steps, hurdle and ramp with and without
  10 kg; fails at the 60 cm drop (69.6° landing; flips with 10 kg).
- Regression: left yaw drift on a straight 3 m/s command, +0.086 rad/s (model_5800
  +0.036, model_4299 ±0.03). The submission stays on model_4299 until it is fixed.

## Stage 4 — yaw robustness (resume from model_7299)

Why: on a straight 3 m/s command in MuJoCo, model_7299 turns left at +0.086 rad/s
(14.6 m sideways over 31 m; model_5800 +0.036, model_4299 ±0.03) and answers a
−0.09 rad/s command with +0.03. In MuJoCo-Warp the same policy holds +0.01. Its
rear stance is lopsided in both sims (raw targets thigh RL −1.0 vs RR −0.53, hip RL
−0.13 vs RR +0.02, wheel RR 0.8 faster): yaw-neutral in Warp, a steady left moment in
MuJoCo. Training had no steady yaw disturbance (per-wheel friction DR hardly yaws a
rolling wheel), so the policy never learned to null one — a proportional loop with a
steady-state error. Motor saturation is not the cause (ideal motors: still +0.062).

**First attempt** (run `2026-11-05_00-22-07_p3_s4`, 7299 → 7898, 2048 envs, RTX 4070 SUPER):
τ_z ~ U(−4, 4) N m yaw-moment DR plus a `stance_symmetry` penalty (−0.05). The penalty
never fell (−0.12/s throughout) and the drift did not go away; it changed sign from
checkpoint to checkpoint (sideways after 12 s at 3 m/s: 7500 +14.3 m, 7600 +1.3, 7700
−19.8, 7800 +0.9, 7898 −4.3), and 10 kg stair climbing on 10 cm risers was lost from
7600 on. None of it was kept.

**Second attempt: a mirror-symmetric actor.** The mean action is made exactly
equivariant under the robot's left/right mirror (`EstimatorMLPModel(mirror=True)`,
`rl_cfg` `actor.mirror` for stage ≥ 4):

    μ(s) = ½ · [ f(s) + M_a · f(M_s · s) ]

f = estimator + MLP. M_s swaps FL↔FR and RL↔RR in joint pos / vel / last action, flips
the hip sign (x-axis joint; thigh, calf and wheel are y-axis joints on both sides),
flips vy, ωz, gyro roll and yaw (angular velocity is a pseudovector), gravity y and
pose roll; M_a is the same leg map on the 16 actions. Both are linear and their own
inverse, so μ(M_s s) = M_a μ(s) for any weights: on a straight command from a
symmetric state the action is symmetric and the policy cannot carry a built-in turn.
The maps are built from `ACTOR_TERMS` (which the runner checks against the env) and
are not saved, so checkpoints load with or without the mirror. The estimator is also
trained on the mirrored history with the mirrored target (vy flipped). Same idea as the
odd/even parity split of RMSSummerProject exp 14. The TorchScript export carries it
(two forward passes per step); `scripts/mirror_policy.py` wraps an existing export
after the fact.

Post-hoc test on model_7299 (no training), noise-free MuJoCo: sideways drift after
12 s at 3 m/s 14.6 m → 0.4 m (+0.089 → +0.001 rad/s), 10 kg 8.1 → 0.7 m, 2 m/s 5.3 →
0.04 m; ±0.6 rad/s turns exact mirror images; top speed 3.10 m/s; obstacle course
without payload FINISHED for the first time (heading drift 47° → 4°); 20-step stairs
7/8 runs climbed (model_7299 8/8: one run was knocked ~20° off course at a riser and
climbed diagonally off the side of the 8 m stairs). Fine-tuning with the mirror in
the actor lets the policy relearn stepping inside the symmetric structure.

| change | rule |
|---|---|
| mirror-symmetric actor | as above, `actor.mirror: true` |
| `constant_yaw_moment` event (step mode, after `push_force`) | per episode τ_z ~ U(−1.5, 1.5) N m on `base`, 0 in 30 % of envs; rewrites only the torque part of the wrench each step. Teaches nulling REAL asymmetry (payload COM up to ±7 cm in y, motor spread), which a symmetric policy cannot remove by itself |
| `stance_symmetry` reward | removed (redundant with the mirror; kept in `rewards.py`) |

Stage numbering: the former stages 4/5/6 are now 5/6/7 (and 6/7/8 after the
speed stage below was inserted as stage 5).

### Result (run `2026-11-05_11-05-00_p3_s4m`, model_7300–7898)

Mirrored actor, ±1.5 N m yaw moment. Drift at 3 m/s over 12 s (0 / 10 kg):
7800 −0.1 / +0.4 m, 7898 0.0 / −0.2 m (model_7299: 14.6 m). model_7800 climbs
8/8 stairs, finishes the obstacle course without payload, 3.06 m/s flat.
Top speed at a 4.0 command: 7800 3.68 m/s against 3.77 for model_7299, so
model_7299 stayed on the leaderboard (2nd, 3.7 m/s; 1st 5.15 m/s; xTerra's
baseline 5.54 m/s).

## Stage 5 — speed: leg propulsion past the rolling limit (resume from model_7800)

Why the cap at 4.0 could never give 5 m/s, from the simulator itself:

- `WHEEL_MAX_SPEED` 40 rad/s × 0.086 m = 3.44 m/s is where the wheel's surplus
  torque reaches its own losses.
- mjlab's `dc_motor_clip` draws the torque ceiling `sat·(1 − ω/45)` and does
  **not** clamp it at zero: above 45 rad/s a grounded wheel is *forced* to brake
  (≥ 4 N m at 58 rad/s = 5 m/s), and the velocity target is clipped at ±45, so
  the policy cannot cancel it. Skating on the wheels past 3.9 m/s is impossible.
- A non-slipping wheel transmits only `τ_wheel / R` of horizontal force (wheel
  moment balance), so the leg cannot "push" through a free wheel either.

Hence past ~3.9 m/s the robot has to **run**: wheel held in stance (the joint
counter-rotates against the calf, ≈ −11 rad/s, where the full 14 N m is
available → up to 163 N per wheel), leg pushing through it, flight phases to
reposition the swing pair. The mirror actor makes the bound the natural gait.
Literature (Hound 6.5 m/s, BlackPanther2 13 m/s, Margolis 3.9 m/s) reaches
running with a speed curriculum plus an optional clock-free gait reward and no
clock input; no wheeled quadruped has published leg propulsion past its rolling
limit, so this regime is unexplored.

| change | value |
|---|---|
| speed curriculum ceiling `x_max` | 4.0 → 6.0 m/s; `track_lin_vel_x` std_max 2.4, `track_avg_lin_vel_xy` std_max 1.62, `directional_progress` cap 6.0 |
| speed gate `g` | `clip((|vx_cmd| − 3.2) / 1.0, 0, 1)` on the COMMAND (`rewards.speed_gate`) |
| `joint_pos_penalty` | × (1 − 0.9 g) (`speed_relax`) |
| `wheel_air_dwell`, `wheel_contact_cycles` | × (1 − g): off at speed |
| `lin_vel_z` / `ang_vel_xy` | × (1 − 0.9 g) / × (1 − 0.8 g) via `rewards.speed_relaxed` (a wrapper that keeps the original params at the top level) |
| `flat_orientation`, `base_height`, `action_rate`, `smoothness` | × (1 − 0.5 g) |
| `energy_eff` | × (1 − g): the efficiency bonus is off at speed (AER: a strong energy term collapses top speed) |
| `bound_gait` (+0.5 · g) | FL–FR and RL–RR share air/contact times (the `lateral_trot_sync` kernel on the lateral pairing); `× (1 − min(contact times of all four) / 0.05 s)`, so rolling (all four down for seconds) pays 0 and flight is free. Clock-free. |
| `wheel_overspeed` (−0.005) | Σ max(0, \|ω_wheel\| − 44) rad/s: a wheel that fast can only brake, so hold it or lift it |
| unchanged | stairs (column still capped at 1.0 m/s), PS push, payload, yaw moment, mirror actor, 70° fall, self-collisions |

Probe: `scripts/top_speed.py <ckpts> --cmds 4 5 6 [--payloads 0 10]` prints
mean / peak speed, flight fraction, strides per second, mean wheel speed and
falls per checkpoint and command, from a sim2sim trace on flat ground.

Not done here: sampling the next command near the current body speed
(BlackPanther2) and resuming episodes from their end state (Hound); the
existing `speed_from_tracking` box plus the flat-column exam is the curriculum.

## Stage 5c — clock teacher / distilled student (from model_9799)

Spec: `docs/superpowers/specs/2026-11-06-clock-teacher-distilled-student-design.md`.
Stage 5b's clock-free sprint lane topped out at 4.55–4.65 m/s (model_9799, 100 m
in 22.4 s). The clock-free reward lets the policy settle on a skating stride; a
gait clock says *which* stride and *when*, but the deploy contract (stateless
360 → 16, 6 frames) has no room for one. So: a privileged, clock-conditioned
**teacher** is trained with PPO, the best gait is chosen offline, and the
teacher is distilled into the unchanged student.

| piece | what |
|---|---|
| `GaitClockCommand` (`mdp/commands.py`) | per-env phase, `[sin, cos] × (FL, FR, RL, RR), swing duty, f/4`; zero below \|vx_cmd\| 3.2 m/s. Library (run 2): `trot` (0, .5, .5, 0) swing duty .50–.65, `bound` (0, 0, .5, .5) .50–.70, `gallop` (0, .1, .6, .5) .60–.75; f 3.0–4.5 Hz. A gait only plans a flight phase when the swing duty exceeds the largest gap between its legs' stance starts (0.5 bound/trot, 0.6 gallop); run 1's table (.30–.50, 2.5–4.0 Hz) planned none. The teacher samples `bound` and `gallop` (`dhav1w_phase3_teacher_env_cfg(gaits=…)`). Sampled per env at reset (`mode="sample"`) or pinned (`set_fixed`). Metrics `phase_lock_sum` / `phase_lock_cnt` (TensorBoard ratio): fraction of legs whose contact (> 10 N) matches the planned stance (`frac(phase + offset) < 1 − duty`), over clock-on steps. |
| clock rewards (run 2, each × speed gate, 0 with the clock off; replace `bound_gait` and run 1's `clock_gait`) | `clock_swing_clear` (+1.5): planned-swing wheels track the clearance profile `0.06 · sin(π · swing_progress)` m above the terrain under the axle (`foot_terrain_patch` centre ray − wheel radius), score `1 − min(|err| / 0.10, 1)` (run 3; run 2's 0.03 had a dead zone), mean over planned-swing legs. `clock_swing_unload` (+1.0): mean `1 − min(F / 100 N, 1)` over planned-swing wheels (run 3; run 2's `exp(−F²/25²)` was flat at normal load). `clock_stance_load` (+0.5): mean `1 − exp(−F²/25²)` over planned-stance wheels. Together up to 3.0/step on a sprint env, about what `sprint_speed` pays at 5.3 m/s. |
| `"teacher"` obs group (377) | the actor's seven terms × 6 frames (= the 360-d actor vector, same noise) + `base_lin_vel` (raw, scale 1: the estimator's target) + `foot_contact` + `gait_clock`, one frame each. Pinned by `rl/teacher.py::TEACHER_TERMS`; `check_teacher_layout` fails the runner on drift. |
| `TeacherMLPModel` | plain MLP on the teacher group, mirror-equivariant (contacts swap FL↔FR / RL↔RR, vy flips, clock pairs swap). |
| init | `scripts/make_teacher_init.py`: model_9799's actor with the first layer zero-padded 363 → 377 (estimator dropped), critic zero-padded 414 → 424 (run 2: the `teacher_critic` group = the critic terms + the clock, so the value function can see the phase the clock rewards key on), curriculum copied. With zero clock/contact columns the teacher *is* 9799 fed the true velocity. |
| warm start | `XTERRA_WARM_START_CURRICULUM=1` makes `--warm_start` also restore the donor's speed cap / terrain levels (per-env buffers only at the donor's env count, 4096). The cooldown clock `_xt_speed_last_change` is rebased to the new run's step 0 (also when a student run loads its teacher); without that the cap is frozen for the donor's whole step count. |
| jobs | `scripts/train_teacher.sh` (3500 it, `p3_s5c_teacher`), `scripts/train_teacher_energy.sh` (resume with `XT_TEACHER_ENERGY_RELAX=0.5`: half of `energy_eff` survives at speed). |
| probe | `scripts/probe_teacher.py --ckpt <teacher>` (defaults: `--gaits bound gallop --freqs 3.0 3.5 4.0 4.5 --cmds 5 6`, duty = each gait's mid-range): flat ground, pinned command, each gait × f; mean / peak speed, flight fraction, strides/s, mechanical CoT (`Σ max(0, τ q̇) / (m g v)`), falls. Gate: some fall-free row > 4.65 m/s with lock > 0.8, else stop. Selection: fastest gait, then lowest CoT within 0.15 m/s of it. |
| student | task `…-Phase3-Student`: same env with the clock pinned to the probe's pick (`XT_STUDENT_GAIT=gait,f,duty`), `MixedDistillation` (rsl_rl `Distillation` + β-mixed rollouts, β 1 → 0 over 300 updates, logged as `Loss/beta` and saved with the checkpoint, + the velocity-estimator loss), student = 9799's actor, teacher from `XTERRA_TEACHER_CKPT`. A `--resume_from` of a student checkpoint ignores the teacher / student env vars. `scripts/train_student.sh` (1500 it). Export reads `student_state_dict`. |
| deploy | the student's `lin_vel_x` max = measured top speed + 0.3 (sprint lane and exam caps unchanged: 6.0 / 4.0). |

Not in the contract: the paper's power-prediction selector (it would always
pick rolling below 3.44 m/s; above it the probe does the selection offline).

Laptop smoke findings (64 envs, 10 iterations each):

- The teacher's `base_lin_vel` must be the RAW velocity (scale 1, the
  estimator's target); with the critic's ×2 term copied in, the widened 9799
  drove backwards at −2.2 m/s.
- A warm start with a FRESH Adam state moves every weight by ~lr per step
  whatever the gradient. With the scale fixed, three updates at the stock lr
  1e-3 took the widened 9799 from 5.3 to 2.7 m/s (the adaptive KL schedule
  floored the lr at 1e-5 within the first iteration); at 1e-4 it stayed at
  5.3 m/s. `LR` in `train_teacher.sh` defaults to 1e-4. Earlier stages never
  hit this because `--resume_from` carries the optimizer state.
- Distillation from 9799 at lr 1e-3 (10 updates, teacher = the lr-1e-4 smoke
  teacher) kept the student at 5.6 m/s; `Loss/behavior` 0.03, `Loss/estimator`
  0.007.

### Teacher run 1 (2026-11-06, cluster, 4096 envs, 3500 it, lr 1e-4): failed

What the run logged (slurm log; TensorBoard ratios): `phase_lock_sum / cnt`
0.50 from iteration 0 to 3500 with no drift; sprint speed
(`sprint_v_sum / sprint_cnt`) 3.7–4.3 m/s, the same band model_9799 ended on
(3.7–4.0); exam cap 3.7 → 3.8; `Episode_Reward/clock_gait` 0.12/s; learning
rate 3e-5–1e-4 under the KL schedule, i.e. the policy moved at its normal pace
every update and never toward the clock. Probe rows on the laptop, cmd 5 m/s:
model_9799 itself under a 3 Hz bound clock 5.3 m/s, ~7 touchdowns/s per wheel,
5 % full flight, lock 0.49 (a skating hop, each wheel down about half the
time); the run-1 teacher under a 2.5 Hz trot clock 4.88 m/s, 5 of 32 falls,
lock 0.49. The teacher stayed 9799 and got a little worse above the cap.

Why, in order of weight:

1. The reward could not be climbed. `clock_gait` paid a planned-stance wheel
   for being loaded and a planned-swing wheel for being unloaded, mean of
   four: a wheel that is down half the time scores 0.5 whatever the clock
   says, and contact is a step function of the action, so the local gradient
   toward lifting *in time* is zero. The gait-conditioned literature never
   relies on a match term: Walk These Ways (Margolis & Agrawal 2022) penalises
   force during planned swing only (weight 4) and gets the timing from dense
   kinematic targets, a phase-indexed foot-clearance profile (weight 30) and
   a Raibert foot-placement target (weight 10), trained from scratch;
   Siekmann et al. 2021 compose swing-force and stance-velocity penalties with
   a clock, also from scratch. Neither starts from a policy that already runs
   another gait.
2. The library asked for the wrong gait. 2.5–4.0 Hz with swing duty ≤ 0.5
   plans NO flight phase for a bound (needs > 0.5) or gallop (needs > 0.6)
   and halves a 7 Hz hop: a full gait change for +0.5/step at most.
3. The critic could not see the clock (`obs_groups["critic"] = "critic"`), so
   the clock reward was unpredictable noise to the value function.
4. The probe crashed twice before it could judge: the clock re-created its
   phase tensor under `torch.inference_mode()` (the second `set_fixed` raised
   "Inplace update to inference tensor"), and mjlab's box-drawn obs table
   raised `UnicodeEncodeError` on a cp1252 console / redirected stdout.
   The laptop smoke probes had only ever run one setting.

Run 2 (this commit): the library and the three rewards above, the
`teacher_critic` group + widened critic, in-place phase update, UTF-8 stdout,
probe defaults = the library. Go/no-go while it trains: on TensorBoard
`Episode_Reward/clock_swing_clear` must leave its floor (≈ 0.05–0.1/s, wheels
down) within ~500 iterations and `phase_lock_sum / cnt` must move off 0.50;
if neither has by iteration 800, kill the job: the gait is not being learned
and more iterations will not change that.

### Teacher run 2 (2026-11-06, job 2922 killed by an outside SIGTERM at it ~250, resubmitted; stopped at it 546): failed

Iterations 446-546 against run 1's same window: phase lock 0.504 / 0.500,
`wheel_air_time` 0.0032 / 0.0030, sprint 3.77 / 3.89 m/s, tracking, energy,
falls and action rate equal. The robot lifted its wheels no more than 9799.
The three clock rewards rose ~15 % in 500 iterations, mostly longer episodes.

Cause, measured by evaluating the reward functions directly: both swing terms
had a dead zone exactly where the skating policy lives.

- `clock_swing_clear` with `tol` 0.03 m < `h_swing` 0.06 m: at mid-swing a
  wheel 0, 1, 2 or 3 cm off the ground scored exactly 0 (1 - min(err/tol, 1)
  clips), so no small lift paid anything over the middle two thirds of the
  swing. The docstring's "constant gradient from a grounded wheel" was wrong.
- `clock_swing_unload` = `exp(-F^2/25^2)`: 0.007 at the ~56 N a wheel carries,
  0.077 at 40 N. A partial unload paid nothing.

Run 3 (this commit): `tol` 0.10 m (grounded wheel at mid-swing 0.4, +0.1 per
cm up to the target) and `clock_swing_unload` = `1 - min(F / 100 N, 1)`
(56 N -> 0.44, 46 N -> 0.54: every newton pays). `clock_stance_load` keeps its
kernel (already steep from 0 to 40 N, where it matters). New tests pin "every
cm of lift from the ground pays" at s = 0.25 / 0.5 / 0.75 and "every 10 N off
a loaded swing wheel pays". The floors of the two swing terms are now well
above zero by design, so judge run 3 by the CLIMB from the iteration 100-200
level, together with `wheel_air_time` and the lock ratio, not by an absolute
value. If none of the three has moved by iteration 800, the warm-started
skater is not leaving its basin; the fallback is a from-scratch clock teacher
(Walk These Ways' setting), roughly 3-4x the compute.

## Stage 6 — sideways (stepping gait)

- New `rewards.lateral_trot_sync`, weight +0.5, active when |vy_cmd| > 0.15:
  `sync(FL,RR)·sync(FR,RL)·async(FL,FR)·async(RR,RL)·async(FL,RL)·async(FR,RR)`,
  `sync = exp(-(Δair² + Δcontact²)/0.1)` (clipped at 0.2²) — the clock-free diagonal
  trot kernel of `go2_parity_rewards.GaitReward`.
- `wheel_contact_cycles` and `soft_landing` relaxed under lateral commands:
  `penalty *= 1 − 0.9 · min(1, |vy_cmd| / 0.3)`.

## Stage 7 — nominal wheel speeds (Yang et al., arXiv 2601.10723, Eq. 3)

Not meant to be combined with the speed stage: a running stance holds the
wheel, while this feed-forward drives its target to the clip.

Inside `EstimatorMLPModel` (deploy input and 16-d output unchanged):

```
v_nom(left)  = (vx_cmd − d·wz_cmd) / R        d = 0.1976 m (MJCF), R = 0.086 m
v_nom(right) = (vx_cmd + d·wz_cmd) / R
wheel_action = mlp_wheel + alpha · v_nom / 5.0
```

Commands are read from the newest command frame of the actor vector (columns
15, 17). `alpha` ramps 0 → 1 over 500 PPO updates (checkpointed as
`wheel_ff_alpha`), so a warm start that already outputs full wheel speeds is not
doubled. Nothing is added to `deploy.yaml`: `alpha` is the `wheel_ff_alpha`
buffer in `actor_state_dict`, the constants are in `agent.yaml` (`actor.wheel_ff`).
sim2sim/eval and the JIT/ONNX export run the same function (verified at
`alpha` = 0.8: max |Δaction| = 2.4e-6 against a hand-written forward).

## Stage 8 — hardware polish

`entropy_coef` 0.003 → 0.001, action std cap 0.5 → 0.4, energy bonus +0.5 → +0.75.
Last, after the running gait exists: the energy bonus is speed-gated from
stage 5 on, so the +0.75 only applies below 3.2 m/s.

## Tooling

- `train.py --resume_from <checkpoint.pt>`: full resume (weights, optimizer,
  iteration, curricula) from any path, e.g. `runs/p2_run5/model_3500.pt`.
- Test suite: `step_10cm` (single 10 cm curb) scenario; `t_to_90pct_s` = seconds from
  standing until forward speed holds ≥ 90 % of the command for 0.5 s
  (model_3500: 1.16 s to 2.7 m/s on flat; stalls at the 10 cm curb).

## Not done: full gait-selection paper

Gait library + IK + 1 s power-prediction network + residual RL needs a stateful
gait clock and a different action space, which the stateless 360 → 16
TorchScript contract rules out. Its minimum-power selector would also always
pick rolling, which caps at 3.44 m/s. What survives of it is in stage 5: one
gait (the bound) selected by the command through a clock-free reward, with the
whole policy as the "correction". Plan B, now Stage 5c: a clock-conditioned teacher (trot / bound / gallop), distilled into
the stateless student (no published quadruped precedent).
