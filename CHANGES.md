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

## Stage 5d — trajectory-generator teacher

Spec `docs/superpowers/specs/2026-11-07-tg-teacher-design.md`; plan steps in
`.superpowers/sdd/2026-11-07-tg-teacher/`. Pieces so far: closed-form leg FK/IK
(`xterra_loco/mjlab/tg/kinematics.py`), swing table + Hermite lift + stance sweep
(`xterra_loco/mjlab/tg/profiles.py`, `scripts/tg_build_swing_table.py`).

### Pre-flight (spec §9 step 0) — `scripts/tg_preflight.py`

**(a) MJCF motors.** `tg_preflight.py ctrl`: stage-5 Phase3 env (XT_STAGE=5, 4 envs, cuda:0),
10 zero-action steps. The compiled model has 32 actuators: the MJCF's 16 motors
(`robot/FL_hip` … `robot/RR_wheel`) first, then mjlab's 16 (`robot/FL_hip_joint` …).
**max |data.ctrl[:, :16]| = 0** (mjlab's own block reads 22.8 N m, i.e. it is the one driving).
No bug.

**(b) Single-leg swing gate.** First run: `tg_preflight.py swing --corner v2 --leads diag,none`. CPU MuJoCo on
`dhav1w.xml` with the free joint deleted (base welded upright at 0.44049 m), keyframes
dropped, contacts disabled: the four legs are decoupled single legs swinging in the
air, wheel free. Physics as the env: dt 0.005, implicitfast, 4 substeps per 20 ms
control step; MJCF armature 0.013841, damping 0.1, frictionloss 0.2. Every leg joint
runs mjlab's DcMotor law, re-implemented (numpy copy of `dc_motor_clip`):
τ = clip_dc(40 (q* − q) + 1 (0 − q̇)), hip/thigh 40 N m @ 19.0315 rad/s, calf 80 N m
@ 9.51575 rad/s, recomputed every substep and written to the MJCF motor (gear 1,
ctrl range opened). Targets: TG nominal (x_c 0, z_c −0.3545, y = ±0.14412, hub 3.44)
→ IK → spec v2 §3B.7 lead (diagonal M 0.168/0.175/0.058, Kd 1, b 0.1, Kp 40, hip 0, central
differences δφ 1e-3) → soft-limit clamp (never active, 0 % of steps), evaluated at the
clock phase of the step start and held for 20 ms. 6.5 cycles per corner, evaluated the
4 swings per leg whose planned lift-off lies in cycles 2–5; worst over the 4 legs.
`dtd` compares the measured "back within 2 mm of z_c after the apex" instant with the
same detector on the nominal path: against ψ = 1 itself a perfect tracker would read
−0.03…−0.045 cycle (the Hermite lift lands with zero slope; the literal number is
printed as `dtdLit`). Without the lead the thigh fundamental lags 0.24–0.27 cycle at
2.5 Hz, 0.34–0.35 at 3.0 Hz and 0.38 at 3.5 Hz (Table G predicted 0.26 / 0.37 / 0.42).

GATE (|dx| < 2 cm, |dvx| < 0.2 m/s, thigh/calf RMS < 0.1 rad, |dtd| < 0.03 cycle):
**First run (spec v2 lead): FAIL — 0/40 corners with the lead, 0/40 without.** 26 corners at 5.0 m/s
(spec §3A) + 14 of the 5.5 m/s subset; trot and bound cells with the same (f, s)
read alike (only the leg phases differ). The last column re-runs the corner with a
diagnostic lead that is NOT the spec's (exact MuJoCo inverse dynamics: full M(q),
Coriolis, gravity; targets half a control step ahead).

| corner | L cm | lead: dx cm | dvx m/s | rms thigh / calf rad | dtd cyc | gate | no lead: dx cm | dvx | dtd | thigh lag cyc / gain | gate | rne+½step (diag.) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trot_v5.0_f2.5_s0.60_h0.04 | 25.0 | +1.43 | -0.210 | 0.065 / 0.183 | +0.146 | FAIL | -4.79 | +5.691 | +0.459 | +0.264 / 1.67 | FAIL | FAIL |
| trot_v5.0_f2.5_s0.60_h0.06 | 25.0 | +1.94 | -0.439 | 0.051 / 0.195 | +0.142 | FAIL | -2.79 | +5.430 | +0.438 | +0.253 / 1.71 | FAIL | FAIL |
| trot_v5.0_f2.5_s0.70_h0.04 | 18.7 | +1.80 | -0.379 | 0.038 / 0.145 | +0.104 | FAIL | +10.97 | +4.364 | +0.403 | +0.251 / 1.77 | FAIL | PASS |
| trot_v5.0_f2.5_s0.70_h0.06 | 18.7 | +1.87 | -0.593 | 0.052 / 0.156 | +0.100 | FAIL | +12.14 | +4.032 | +0.380 | +0.237 / 1.82 | FAIL | PASS |
| trot_v5.0_f3.0_s0.60_h0.04 | 20.8 | +2.40 | -0.484 | 0.060 / 0.179 | +0.207 | FAIL | -16.29 | +4.716 | +0.572 | +0.354 / 1.24 | FAIL | FAIL |
| trot_v5.0_f3.0_s0.60_h0.06 | 20.8 | +3.27 | -0.571 | 0.065 / 0.203 | +0.215 | FAIL | -14.94 | +4.726 | +0.556 | +0.342 / 1.34 | FAIL | FAIL |
| trot_v5.0_f3.0_s0.70_h0.04 | 15.6 | +2.83 | -0.427 | 0.052 / 0.164 | +0.173 | FAIL | -6.96 | +4.562 | +0.518 | +0.348 / 1.32 | FAIL | FAIL |
| trot_v5.0_f3.0_s0.70_h0.06 | 15.6 | +3.77 | -0.576 | 0.064 / 0.180 | +0.175 | FAIL | -5.68 | +4.517 | -0.528 | +0.335 / 1.44 | FAIL | FAIL |
| bound_v5.0_f2.5_s0.60_h0.04 | 25.0 | +1.21 | -0.210 | 0.065 / 0.183 | +0.146 | FAIL | -4.79 | +5.691 | +0.459 | +0.264 / 1.67 | FAIL | FAIL |
| bound_v5.0_f2.5_s0.60_h0.06 | 25.0 | +1.79 | -0.439 | 0.051 / 0.195 | +0.142 | FAIL | -2.79 | +5.430 | +0.438 | +0.253 / 1.71 | FAIL | FAIL |
| bound_v5.0_f2.5_s0.65_h0.04 | 21.8 | +1.86 | -0.311 | 0.047 / 0.162 | +0.127 | FAIL | +6.36 | +5.152 | +0.431 | +0.257 / 1.73 | FAIL | PASS |
| bound_v5.0_f2.5_s0.65_h0.06 | 21.8 | +2.19 | -0.547 | 0.050 / 0.173 | +0.123 | FAIL | +7.74 | +4.837 | +0.408 | +0.244 / 1.77 | FAIL | PASS |
| bound_v5.0_f3.0_s0.60_h0.04 | 20.8 | +2.40 | -0.484 | 0.060 / 0.174 | +0.207 | FAIL | -16.29 | +4.716 | +0.572 | +0.354 / 1.24 | FAIL | FAIL |
| bound_v5.0_f3.0_s0.60_h0.06 | 20.8 | +3.27 | -0.571 | 0.065 / 0.197 | +0.215 | FAIL | -14.94 | +4.726 | +0.556 | +0.342 / 1.34 | FAIL | FAIL |
| bound_v5.0_f3.0_s0.65_h0.04 | 18.2 | +2.92 | -0.424 | 0.048 / 0.166 | +0.188 | FAIL | -11.43 | +4.715 | +0.547 | +0.351 / 1.28 | FAIL | FAIL |
| bound_v5.0_f3.0_s0.65_h0.06 | 18.2 | +3.82 | -0.565 | 0.063 / 0.182 | +0.192 | FAIL | -10.20 | +4.694 | +0.531 | +0.338 / 1.39 | FAIL | FAIL |
| bound_v5.0_f3.5_s0.65_h0.04 | 15.6 | +3.35 | -0.516 | 0.066 / 0.181 | +0.260 | FAIL | -12.79 | +3.286 | +0.580 | +0.392 / 0.90 | FAIL | FAIL |
| bound_v5.0_f3.5_s0.65_h0.06 | 15.6 | +4.04 | -0.557 | 0.070 / 0.196 | +0.270 | FAIL | -12.21 | +3.360 | -0.435 | +0.383 / 1.02 | FAIL | FAIL |
| gallop_v5.0_f2.5_s0.70_h0.04 | 18.7 | +1.80 | -0.337 | 0.038 / 0.145 | +0.103 | FAIL | +11.18 | +4.364 | +0.403 | +0.251 / 1.78 | FAIL | PASS |
| gallop_v5.0_f2.5_s0.70_h0.06 | 18.7 | +1.87 | -0.560 | 0.050 / 0.156 | +0.099 | FAIL | +12.33 | +4.032 | +0.380 | +0.237 / 1.83 | FAIL | PASS |
| gallop_v5.0_f2.5_s0.75_h0.04 | 15.6 | +1.73 | -0.390 | 0.036 / 0.133 | +0.083 | FAIL | +14.37 | +3.521 | +0.376 | +0.246 / 1.83 | FAIL | PASS |
| gallop_v5.0_f2.5_s0.75_h0.06 | 15.6 | +1.54 | -0.589 | 0.052 / 0.144 | +0.076 | FAIL | +15.22 | +3.181 | +0.350 | +0.231 / 1.89 | FAIL | PASS |
| gallop_v5.0_f3.0_s0.70_h0.04 | 15.6 | +3.19 | -0.427 | 0.052 / 0.162 | +0.173 | FAIL | -7.02 | +4.600 | +0.518 | +0.351 / 1.33 | FAIL | FAIL |
| gallop_v5.0_f3.0_s0.70_h0.06 | 15.6 | +3.96 | -0.576 | 0.064 / 0.177 | +0.175 | FAIL | -5.81 | +4.580 | -0.528 | +0.338 / 1.44 | FAIL | FAIL |
| gallop_v5.0_f3.0_s0.75_h0.04 | 13.0 | +3.18 | -0.405 | 0.041 / 0.154 | +0.154 | FAIL | -2.81 | +4.370 | -0.536 | +0.348 / 1.37 | FAIL | FAIL |
| gallop_v5.0_f3.0_s0.75_h0.06 | 13.0 | +3.89 | -0.550 | 0.057 / 0.169 | +0.161 | FAIL | +1.82 | +4.323 | -0.557 | +0.333 / 1.49 | FAIL | FAIL |
| trot_v5.5_f2.5_s0.65_h0.04 | 28.8 | +1.40 | +0.334 | 0.101 / 0.229 | +0.135 | FAIL | -4.70 | +6.462 | +0.453 | +0.281 / 1.45 | FAIL | PASS |
| trot_v5.5_f2.5_s0.65_h0.06 | 28.8 | +1.86 | -0.239 | 0.084 / 0.248 | +0.132 | FAIL | +3.82 | +6.183 | +0.432 | +0.271 / 1.49 | FAIL | PASS |
| trot_v5.5_f2.5_s0.70_h0.04 | 24.7 | +1.32 | -0.287 | 0.068 / 0.188 | +0.108 | FAIL | +9.65 | +5.811 | +0.426 | +0.273 / 1.52 | FAIL | PASS |
| trot_v5.5_f2.5_s0.70_h0.06 | 24.7 | +1.58 | -0.473 | 0.057 / 0.205 | +0.104 | FAIL | +10.82 | +5.486 | +0.404 | +0.262 / 1.57 | FAIL | PASS |
| trot_v5.5_f3.0_s0.70_h0.04 | 20.6 | +2.37 | -0.499 | 0.071 / 0.207 | +0.173 | FAIL | -9.71 | +5.867 | +0.526 | +0.356 / 1.19 | FAIL | FAIL |
| trot_v5.5_f3.0_s0.70_h0.06 | 20.6 | +2.93 | -0.575 | 0.068 / 0.232 | +0.175 | FAIL | -8.24 | +5.770 | -0.518 | +0.346 / 1.28 | FAIL | FAIL |
| bound_v5.5_f2.5_s0.65_h0.04 | 28.8 | +1.23 | +0.334 | 0.101 / 0.229 | +0.135 | FAIL | -4.70 | +6.462 | +0.453 | +0.281 / 1.45 | FAIL | PASS |
| bound_v5.5_f2.5_s0.65_h0.06 | 28.8 | +1.71 | -0.239 | 0.084 / 0.248 | +0.132 | FAIL | +3.82 | +6.183 | +0.432 | +0.271 / 1.49 | FAIL | PASS |
| gallop_v5.5_f2.5_s0.75_h0.04 | 20.6 | +1.22 | -0.334 | 0.053 / 0.167 | +0.086 | FAIL | +15.35 | +4.904 | +0.398 | +0.264 / 1.61 | FAIL | FAIL |
| gallop_v5.5_f2.5_s0.75_h0.06 | 20.6 | +0.99 | -0.546 | 0.059 / 0.177 | +0.077 | FAIL | +16.16 | +4.553 | +0.374 | +0.252 / 1.65 | FAIL | FAIL |
| gallop_v5.5_f3.0_s0.70_h0.04 | 20.6 | +2.81 | -0.499 | 0.071 / 0.205 | +0.173 | FAIL | -9.84 | +5.909 | +0.526 | +0.359 / 1.19 | FAIL | FAIL |
| gallop_v5.5_f3.0_s0.70_h0.06 | 20.6 | +3.46 | -0.575 | 0.068 / 0.230 | +0.175 | FAIL | -8.40 | +5.803 | -0.521 | +0.349 / 1.28 | FAIL | FAIL |
| gallop_v5.5_f3.0_s0.75_h0.04 | 17.2 | +2.74 | -0.426 | 0.051 / 0.192 | +0.154 | FAIL | -4.86 | +5.646 | -0.526 | +0.356 / 1.24 | FAIL | FAIL |
| gallop_v5.5_f3.0_s0.75_h0.06 | 17.2 | +3.28 | -0.536 | 0.056 / 0.209 | +0.157 | FAIL | -3.27 | +5.584 | -0.545 | +0.344 / 1.34 | FAIL | FAIL |

What fails with the v2 lead, and why (diagnostic leads m0, m0g, rne and `--phase-adv`, in commit d0b1b47):

- calf RMS 0.13–0.25 rad at every corner: the lead uses the diagonal only, but the
  thigh–calf coupling is M_tc = 0.050 (front) / 0.053 (rear) against M_cc = 0.058, and
  the thigh accelerations are the largest in the swing. A constant full 3×3 M brings the
  calf to 0.06–0.11. (Thigh RMS is 0.04–0.10, inside the gate except trot/bound
  2.5 Hz / 0.65 at 5.5 m/s, 0.101; the thigh fundamental is in phase, lag −0.02…+0.03.)
- late landing (dtd +0.08…+0.27 cycle at every corner, dx +1.0…+4.0 cm, dvx −0.59…+0.33
  m/s): the calf carries the lift and lags without the coupling term. No single missing
  term explains it: with the constant full M the landing turns early (dtd −0.05…−0.33),
  adding gravity (the hip alone carries 2.8 N m of leg weight, 0.07 rad of PD sag in the
  air) or Coriolis moves it again, and the 20 ms zero-order hold plus the explicit 5 ms
  PD leave ≈ 0.02–0.07 cycle of thigh lag even with exact inverse dynamics.
- with exact inverse dynamics and the half-step advance 14/40 pass: every 2.5 Hz cell
  with s ≥ 0.65 except gallop 2.5 Hz / 0.75 at 5.5 m/s (dtd −0.031/−0.036). 2.5 Hz /
  s 0.60 fails on dvx (−0.23…−0.27); every 3.0–3.5 Hz cell fails on dtd (|dtd| 0.045–0.215,
  bound 3.5 / 0.65 / 0.06 never back within 2 mm), most also on dvx (up to +0.56), with
  the thigh on the 40 N m clip. With a 1 ms physics step and no ZOH the same lead tracks to 0.008 rad
  (trot 3.0 / 0.60 / 0.06, clip off), so what is left there is the 50 Hz / 5 ms
  discretisation plus saturation.
- `dtd` is fragile by construction: the axle approaches z_c with zero slope, so a 1 mm
  height error moves the 2 mm detector by several hundredths of a cycle (its sign flips
  between the lead variants above).

Controller rulings after this gate (2026-11-07, final), one line each:

1. Lead: full 3-D inverse dynamics on hip, thigh and calf, no friction feed-forward, with a
   half-step advance (nominal evaluated at phase + f·step_dt/2).
2. `tg_preflight.py swing` uses `tg.dynamics.leg_lead` for the "with lead" run (`--leads tg`).
3. Touchdown timing is gated as measured vs nominal with the same 2 mm detector; the literal
   ψ = 1 value is printed as `dtdLit`.
4. Library: trot f 2.5 s 0.65–0.70, bound f 2.5 s 0.65; gallop f 2.5 s 0.70–0.75 only for
   |vx_cmd| ≤ 5.0 m/s (above 5.0 only trot and bound are drawn). No threshold was loosened.
5. Spec §3A and §3B.7 are updated to match ("v2.1, changed by the pre-flight gate"); §12 gains the
   margin and air-test risk.
6. Command delay: the gate must pass at lags 0, 1 and 2 physics substeps on all 16 corners; lags 3–4
   are recorded, not gated (the residual absorbs the tail; training randomises the lag per env).

Final lead (`xterra_loco/mjlab/tg/dynamics.py`):
`leg_lead(q, q̇, q̈) = (τ_ID + Kd q̇)/Kp` on all three joints, with
`τ_ID = M(q) q̈ + C(q, q̇) q̇ + g(q) + b q̇`.

- τ_ID is a batched torch recursive Newton–Euler over hip → thigh → calf → wheel, with the wheel
  locked to the calf. Masses, COMs, full inertia tensors, axes, armature and damping 0.1 are read
  from the compiled MJCF. Kp 40 and Kd 1 come from `dhav1w_constants`.
- `q_des = q_IK + leg_lead(...)`, with q_IK and its derivatives taken at phase + f·0.01 s.
- `tests/test_tg_dynamics.py` (8 tests) covers: the match with `mujoco.mj_inverse` on the welded
  single leg (200 random states per leg, front and rear, max error 2e-13 N m, limit 1e-6); tilted
  gravity; the lead formula, including a nonzero hip lead; the absence of a friction term
  (continuous across q̇ = 0); static gravity compensation on all three joints; dtype.

How the lead was reached, on the expected library corners:

| lead | library corners passing |
|---|---|
| v2 diagonal M, hip 0 | 0 of the 40 v2 corners |
| ID thigh + calf, friction ff, hip 0 (fix round 1) | 4/18 (hip gravity sag → early touchdown) |
| + hip gravity term | 15/18 |
| + full ID on the hip | 15/18 |
| full ID on all three, no friction ff (adopted) | 16/18 (fails only gallop 2.5 / 0.75 at 5.5 m/s, dtd −0.036 / −0.031) → that gallop corner is dropped above 5.0 |

**Gate with the final lead, final library: `tg_preflight.py swing` → PASS, 16/16.** Without
the lead: 0/16. Margins are thin. Gallop 2.5 / 0.75 / 0.04 at 5.0 m/s has dtd −0.02995 against
the 0.03 limit, and trot 2.5 / 0.70 / 0.04 at 5.5 m/s has dtd −0.028 and dvx −0.164. At 5.5 m/s
the thigh touches the 40 N m clip. On the 40 v2 corners the same lead passes 14/40
(`--corner v2 --leads tg`); all 3.0–3.5 Hz cells fail.

| corner | L cm | dx cm | dvx m/s | rms thigh / calf rad | dtd cyc | dtdLit | peak τ h/t/c N m | gate | no lead: dx cm / dvx / dtd | no lead |
|---|---|---|---|---|---|---|---|---|---|---|
| trot_v5.0_f2.5_s0.65_h0.04 | 21.8 | -0.87 | -0.141 | 0.050 / 0.022 | -0.016 | -0.059 | 5/32/24 | PASS | +6.36 / +5.152 / +0.431 | FAIL |
| trot_v5.0_f2.5_s0.65_h0.06 | 21.8 | -0.90 | -0.112 | 0.050 / 0.024 | -0.016 | -0.051 | 6/30/26 | PASS | +7.74 / +4.837 / +0.408 | FAIL |
| trot_v5.0_f2.5_s0.70_h0.04 | 18.7 | -0.73 | -0.063 | 0.041 / 0.017 | -0.020 | -0.067 | 5/26/19 | PASS | +10.97 / +4.364 / +0.403 | FAIL |
| trot_v5.0_f2.5_s0.70_h0.06 | 18.7 | -0.75 | -0.039 | 0.041 / 0.019 | -0.017 | -0.056 | 5/24/20 | PASS | +12.14 / +4.032 / +0.380 | FAIL |
| bound_v5.0_f2.5_s0.65_h0.04 | 21.8 | -0.87 | -0.141 | 0.050 / 0.022 | -0.016 | -0.059 | 5/32/24 | PASS | +6.36 / +5.152 / +0.431 | FAIL |
| bound_v5.0_f2.5_s0.65_h0.06 | 21.8 | -0.90 | -0.112 | 0.050 / 0.024 | -0.016 | -0.051 | 6/30/26 | PASS | +7.74 / +4.837 / +0.408 | FAIL |
| gallop_v5.0_f2.5_s0.70_h0.04 | 18.7 | -0.73 | -0.063 | 0.041 / 0.017 | -0.020 | -0.067 | 5/26/19 | PASS | +11.18 / +4.364 / +0.403 | FAIL |
| gallop_v5.0_f2.5_s0.70_h0.06 | 18.7 | -0.75 | -0.039 | 0.041 / 0.019 | -0.017 | -0.056 | 6/24/20 | PASS | +12.33 / +4.032 / +0.380 | FAIL |
| gallop_v5.0_f2.5_s0.75_h0.04 | 15.6 | -0.71 | +0.015 | 0.038 / 0.015 | -0.030 | -0.081 | 5/22/16 | PASS | +14.37 / +3.521 / +0.376 | FAIL |
| gallop_v5.0_f2.5_s0.75_h0.06 | 15.6 | -0.67 | +0.034 | 0.038 / 0.017 | -0.022 | -0.063 | 5/20/17 | PASS | +15.22 / +3.181 / +0.350 | FAIL |
| trot_v5.5_f2.5_s0.65_h0.04 | 28.8 | -0.22 | -0.008 | 0.026 / 0.042 | -0.019 | -0.062 | 5/40/43 | PASS | -4.70 / +6.462 / +0.453 | FAIL |
| trot_v5.5_f2.5_s0.65_h0.06 | 28.8 | -0.16 | +0.011 | 0.027 / 0.037 | -0.010 | -0.045 | 6/40/45 | PASS | +3.82 / +6.183 / +0.432 | FAIL |
| trot_v5.5_f2.5_s0.70_h0.04 | 24.7 | -0.96 | -0.164 | 0.058 / 0.025 | -0.028 | -0.075 | 5/40/29 | PASS | +9.65 / +5.811 / +0.426 | FAIL |
| trot_v5.5_f2.5_s0.70_h0.06 | 24.7 | -0.96 | -0.127 | 0.057 / 0.026 | -0.025 | -0.063 | 6/38/31 | PASS | +10.82 / +5.486 / +0.404 | FAIL |
| bound_v5.5_f2.5_s0.65_h0.04 | 28.8 | -0.22 | -0.008 | 0.026 / 0.042 | -0.019 | -0.062 | 5/40/43 | PASS | -4.70 / +6.462 / +0.453 | FAIL |
| bound_v5.5_f2.5_s0.65_h0.06 | 28.8 | -0.16 | +0.011 | 0.027 / 0.037 | -0.010 | -0.045 | 6/40/45 | PASS | +3.82 / +6.183 / +0.432 | FAIL |

**Command delay (fix round 3).** Training uses the delayed actuators
(`get_dhav1w_robot_cfg(delayed=not play)`: `delay_min_lag` 1, `delay_max_lag` 4 physics
substeps, resampled every substep). `tg_preflight.py swing --lags 0 1 2 3 4` mirrors mjlab's
`DelayBuffer` on the command: every substep the held target is appended, and the one `lag`
substeps old is applied; before that much history exists, the first target is used. Ruling: the
gate must pass at lags 0, 1 and 2 on all 16 corners. Lags 3 and 4 are recorded but not gated.
**Result: PASS. 16/16 at each of lags 0, 1 and 2; 10/16 at lag 3; 0/16 at lag 4.**

The cells below are dx cm / dvx m/s / dtd cycle; `*` marks a failing criterion, and RMS never
fails. The last column is extra, not gated: the training cfg's lag drawn U[1, 4] afresh every
substep (`--lags u1-4`, seed 0). It passes 3/16. The jitter is harsher than a constant lag 4 on
the 5.5 m/s s 0.65 corners.

| corner | lag 0 (gated) | lag 1 (gated) | lag 2 (gated) | lag 3 | lag 4 | U[1,4]/substep (training cfg) |
|---|---|---|---|---|---|---|
| trot_v5.0_f2.5_s0.65_h0.04 | -0.87 / -0.141 / -0.016 | -0.03 / -0.108 / -0.003 | +0.78 / -0.061 / +0.010 | +1.56 / +0.004 / +0.022 | +2.30* / +0.077 / +0.035* | +1.90 / +0.192 / +0.045* |
| trot_v5.0_f2.5_s0.65_h0.06 | -0.90 / -0.112 / -0.016 | -0.08 / -0.081 / -0.003 | +0.72 / -0.036 / +0.009 | +1.48 / +0.028 / +0.022 | +2.21* / +0.101 / +0.034* | +1.89 / +0.186 / +0.044* |
| trot_v5.0_f2.5_s0.70_h0.04 | -0.73 / -0.063 / -0.020 | +0.10 / -0.036 / -0.008 | +0.85 / +0.006 / +0.005 | +1.59 / +0.057 / +0.018 | +2.31* / +0.124 / +0.030* | +1.25 / -0.109 / +0.018 |
| trot_v5.0_f2.5_s0.70_h0.06 | -0.75 / -0.039 / -0.017 | +0.07 / -0.014 / -0.005 | +0.81 / +0.026 / +0.008 | +1.54 / +0.077 / +0.020 | +2.25* / +0.144 / +0.033* | +1.26 / +0.071 / +0.018 |
| bound_v5.0_f2.5_s0.65_h0.04 | -0.87 / -0.141 / -0.016 | -0.03 / -0.108 / -0.003 | +0.78 / -0.061 / +0.010 | +1.56 / +0.004 / +0.022 | +2.30* / +0.077 / +0.035* | +1.90 / +0.192 / +0.045* |
| bound_v5.0_f2.5_s0.65_h0.06 | -0.90 / -0.112 / -0.016 | -0.08 / -0.081 / -0.003 | +0.72 / -0.036 / +0.009 | +1.48 / +0.028 / +0.022 | +2.21* / +0.101 / +0.034* | +1.89 / +0.186 / +0.044* |
| gallop_v5.0_f2.5_s0.70_h0.04 | -0.73 / -0.063 / -0.020 | +0.12 / -0.036 / -0.008 | +0.87 / +0.006 / +0.006 | +1.62 / +0.057 / +0.019 | +2.33* / +0.124 / +0.031* | +2.03* / +0.148 / +0.041* |
| gallop_v5.0_f2.5_s0.70_h0.06 | -0.75 / -0.039 / -0.017 | +0.09 / -0.014 / -0.005 | +0.83 / +0.026 / +0.009 | +1.55 / +0.077 / +0.021 | +2.25* / +0.144 / +0.033* | +1.95 / +0.153 / +0.046* |
| gallop_v5.0_f2.5_s0.75_h0.04 | -0.71 / +0.015 / -0.030 | +0.12 / +0.034 / -0.017 | +0.84 / +0.068 / -0.005 | +1.54 / +0.115 / +0.010 | +2.22* / +0.174 / +0.022 | +2.55* / +0.158 / +0.132* |
| gallop_v5.0_f2.5_s0.75_h0.06 | -0.67 / +0.034 / -0.022 | +0.14 / +0.055 / -0.010 | +0.84 / +0.090 / +0.004 | +1.53 / +0.137 / +0.016 | +2.21* / +0.198 / +0.028 | +2.47* / +0.165 / +0.126* |
| trot_v5.5_f2.5_s0.65_h0.04 | -0.22 / -0.008 / -0.019 | +0.82 / +0.065 / -0.006 | +1.76 / +0.154 / +0.009 | +2.65* / +0.264* / +0.021 | +3.49* / +0.395* / +0.034* | +3.27* / +0.523* / +0.247* |
| trot_v5.5_f2.5_s0.65_h0.06 | -0.16 / +0.011 / -0.010 | +0.87 / +0.071 / +0.004 | +1.81 / +0.160 / +0.016 | +2.70* / +0.271* / +0.029 | +3.53* / +0.404* / +0.041* | +3.43* / +0.506* / +0.242* |
| trot_v5.5_f2.5_s0.70_h0.04 | -0.96 / -0.164 / -0.028 | +0.15 / -0.110 / -0.016 | +1.17 / -0.038 / -0.004 | +2.17* / +0.052 / +0.011 | +3.12* / +0.163 / +0.023 | +1.44 / -0.261* / -0.020 |
| trot_v5.5_f2.5_s0.70_h0.06 | -0.96 / -0.127 / -0.025 | +0.15 / -0.076 / -0.013 | +1.15 / -0.006 / -0.001 | +2.13* / +0.084 / +0.013 | +3.06* / +0.195 / +0.025 | +1.43 / -0.191 / -0.020 |
| bound_v5.5_f2.5_s0.65_h0.04 | -0.22 / -0.008 / -0.019 | +0.82 / +0.065 / -0.006 | +1.76 / +0.154 / +0.009 | +2.65* / +0.264* / +0.021 | +3.49* / +0.395* / +0.034* | +3.27* / +0.523* / +0.247* |
| bound_v5.5_f2.5_s0.65_h0.06 | -0.16 / +0.011 / -0.010 | +0.87 / +0.071 / +0.004 | +1.81 / +0.160 / +0.016 | +2.70* / +0.271* / +0.029 | +3.53* / +0.404* / +0.041* | +3.43* / +0.506* / +0.242* |

The landing runs long by ≈ 0.8 cm per substep of lag (dx +0.7…+1.8 cm at lag 2, +2.2…+3.5 cm at
lag 4). The tightest gated corner is trot/bound 2.5 / 0.65 / 0.06 at 5.5 m/s, lag 2: dx +1.81 cm,
dvx +0.160 m/s. The residual policy has to absorb the 3–4-substep tail (spec §12).

### Decoder v2.2 (after Task 6 review)

Controller rulings that changed the design, one line each:

- Library v2.1: the pre-flight gate drops the 3.0-3.5 Hz cells; trot, bound and gallop at 2.5 Hz only, gallop only up to 5.0 m/s.
- Lead: full 3-D inverse dynamics on hip, thigh and calf with a half-step advance (replaces the diagonal lead).
- Delay gating: the nominal must pass at command lags 0-2 substeps; lags 3-4 are recorded, not gated.
- Decoder v2.2: the five changes below.
- Stability gate replaces the zero-residual lock gate: lock is judged in training (spec section 7), not open loop.

Five decoder changes (`xterra_loco/mjlab/tg/decoder.py`, commit 0966d72):

1. No retargeting: targets are generated in the body-fixed hip frame (`p_b = p_n + dp`); gravity-aligned retargeting was a positive feedback with wheel-torque pitch-up.
2. Achieved-speed reference: `v_ref = clamp(vx_cmd, vx_body - 1, vx_body + 1)` drives v_hub, v_ret, the sweep and the wheel nominal (`vx_body` is the privileged true base velocity).
3. Kink: lead derivatives come from the unclamped IK path `q_free`; the clamped `q` is kept for the target. Max |lead| over a 6 m/s cycle drops from 12.78 to 1.70 rad.
4. Stance lead: planned-stance legs get only `Kd * qd_nom / Kp`; planned-swing legs get the full ID lead.
5. Switch-on ramp: sweep, lift and lead ramp in over 0.2 s (`time_on`), so the first on-step equals the driving row.

Zero-residual rollout (play mode, flat, 16 envs, 8 s, 5 m/s, training actuator delay, metrics over the last 6 s):

| Decoder | Row | lock | duty (plan) | mean v m/s | gx | terminations |
|---|---|---|---|---|---|---|
| v2.2 | bound s 0.65 | 0.516 | 0.582 (0.35) | 2.31 | -0.368 | 0 |
| v2.2 | trot s 0.65 | 0.526 | 0.601 (0.35) | 2.28 | -0.368 | 0 |
| v2.2 | trot s 0.70 | 0.507 | 0.601 (0.30) | 2.34 | -0.361 | 0 |
| v2.2 | driving row 3.0 m/s (clock off) | - | 0.600 | 2.18 | -0.371 | 0 |
| v2.1 | driving row 3.0 m/s (clock off) | - | 0.423 | 0.68 | -0.329 | 208 |

The body settles about 22 degrees nose-up open loop on every row (the stock env under a constant wheel action does the same), so lock stays near 0.5 and the policy has to stabilise pitch.

### Teacher task and smoke

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-TG-Teacher` (commit b44efcb): `TeacherMLPModel` (385 in, 20 out, mirror average), `Dhav1wTGTeacherRunner` (layout checks, entropy switch 0.01 to 0.003 at lock ratio 0.75), curriculum terms `sprint_lane` (switch-on at exam cap 3.0 m/s, widens sprint_hi by 0.25 up to 6.0 per 50-iteration window in which the flat-terrain sprint envs track within 0.3 m/s; v2.4, final review) and `sprint_weight` (sprint_speed 0.5 to 1.0 over 1000 iterations).

Laptop smoke (RTX 4050, 64 envs, 10 iterations): exit 0, checkpoints and `deploy.yaml` written. 1.94-2.62 s/it (2.24 s at iteration 9; collection 2.09 s, learning 0.15 s). The float64 decoder costs about 10-11 ms per step at any fleet size:

| envs | teacher env.step | decoder alone | share |
|---|---|---|---|
| 64 | 71.8 ms | 10.5 ms | 15 % |
| 1024 | 100.4 ms | 10.2 ms | 10 % |
| 2048 | 132.9 ms | 10.2 ms | 8 % |
| 4096 | 177.9 ms | 11.4 ms | 6 % |

Stability gate (`scripts/tg_zero_residual_rollout.py`; PASS = at least 90 % of envs survive 8 s at 5 m/s on every row): PASS, 100 % survival on all three rows.

| row | f | s | h_s | lock | duty | 1 - s | vx m/s | gx |
|---|---|---|---|---|---|---|---|---|
| trot | 2.50 | 0.675 | 0.050 | 0.52 | 0.61 | 0.325 | 1.99 | -0.34 |
| bound | 2.50 | 0.650 | 0.050 | 0.50 | 0.60 | 0.350 | 1.98 | -0.34 |
| gallop | 2.50 | 0.725 | 0.050 | 0.50 | 0.59 | 0.275 | 1.87 | -0.34 |

Exact TensorBoard tags: `Episode_Reward/{swing_force,swing_clear,stance_load,stance_slip,sprint_speed}`, `Metrics/gait_clock/{phase_lock,tg_clamp_frac}_{sum,cnt}`, `Metrics/gait_clock/{sprint_flat_cmd_sum,sprint_flat_v_sum,sprint_flat_cnt}`, `Curriculum/sprint_lane/{sprint_on_iter,sprint_hi,sprint_win_mean_v,sprint_win_mean_cmd}`, `Curriculum/sprint_weight/sprint_speed_weight`, `Train/phase_lock_ratio`, `Loss/entropy_coef`. Real runs log under `logs/him_rsl_rl/mjlab/highspeed/highspeed/<date>_p3_s5d_tg_teacher/` (train.py splits experiment_name `mjlab/dhav1w/highspeed` into backend `mjlab`, robot segment `highspeed` = last part before `_`, env segment `highspeed`; `XTERRA_LOG_BUCKET` overrides the env segment).

### Running it

The branch is `tg-teacher-wip` until Soumil merges it. On the laptop: `git push origin tg-teacher-wip`. On the cluster:

```
cd ~/hsl && git pull origin tg-teacher-wip && sbatch scripts/train_tg_teacher.sh && squeue -u $USER
tail -f ~/hsl/slurm_*.out
```

Defaults: 4096 envs, 5000 iterations, run name `p3_s5d_tg_teacher` (override with `NUM_ENVS`, `MAX_ITER`, `RUN_NAME`). The watch list and the four go/no-go rules (relative to `Curriculum/sprint_lane/sprint_on_iter`) are in the header of `scripts/train_tg_teacher.sh` and in spec section 7. Checkpoints land in `logs/him_rsl_rl/mjlab/highspeed/highspeed/<date>_p3_s5d_tg_teacher/model_<N>.pt`.

Before the student run, probe the cluster teacher checkpoint (spec section 8 gate; its pick is the student's `XT_STUDENT_GAIT`, a trot or bound cell):

```
cd ~/hsl && conda activate dhav && PYTHONUTF8=1 MUJOCO_GL=egl \
  srun --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=02:00:00 \
  python scripts/probe_tg_teacher.py \
    --ckpt logs/him_rsl_rl/mjlab/highspeed/highspeed/<date>_p3_s5d_tg_teacher/model_<N>.pt \
    --device cuda:0
```

Defaults: every library cell x h_s 0.04 / 0.06, commands 5.0 / 5.5 / 6.0 m/s, payloads 0 and 10 kg, 32 envs, 10 s with a 5 s warm-up, and model_9799 control rows (`--control-ckpt`, default `runs/p3_s5b/model_9799.pt`). It prints the table, the pick (`*`) per command and payload and the gate line, and writes `analysis/probe_tg_teacher/<date>_p3_s5d_tg_teacher/summary.csv`.

### Probe calibration (Task 9 fix round 1)

`scripts/probe_tg_teacher.py` measures speed correctly. model_9799 on the stage-5 task, command 5.0 m/s, flat,
no resets in the window (reviewer scripts, 32 envs):

| variant | mean vx_b |
|---|---|
| probe harness, training actuator delay (cmd 5.0) | **6.10** (6.07 at cmd 5.5, 5.97 at cmd 6.0) |
| same, no actuator delay | 5.75 |
| old stage-5c harness (finite play terrain, 7/32 envs reset with `bad_root_state`) | 5.54 |

The old 5.31 came from the widened 9799 on the stage-5c teacher task, in that old harness, where 7-12 of 32 robots
ran off the play terrain and reset. The mjlab-vs-sim2sim offset for 9799 is therefore ≈ 1.5 m/s (6.10 vs ≈ 4.6),
not 0.7. Ruling: the speed gate is relative. The probe runs 9799 (`--control-ckpt`, default
`runs/p3_s5b/model_9799.pt`, stage-5 task) through the same harness for every (command, payload) and a teacher row
passes speed iff `mean_v > v_9799 + 0.2`; the CSV has `v_9799` and `margin`. Lock and `tg_clamp_frac` are measured
after the warm-up only; a touchdown counts only after >= 2 consecutive unloaded control steps.

### Student (Task 10, `23bc25e`)

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-TG-Student`: the stage-5 env (stock 8 `Pos_*`/`Vel_*` terms,
360-d actor, 16-d actions) plus a `gait_clock` in fixed mode (`XT_STUDENT_GAIT`, default `bound,2.5,0.65,0.05`) and
a privileged `teacher` obs group. Training only: obstacle and slope columns capped at 3.1 m/s, so every command
>= 3.5 m/s lands on flat or random_rough, the terrain the TG teacher saw.

- Labellers: `TeacherLabeller` (385 -> 20 teacher MLP -> `GaitTGDecoder` -> raw-16, deterministic, bound to the env)
  and the frozen model_9799 actor. Routing per env by |vx_cmd| >= 3.5 m/s: TG labeller above, 9799 below.
- `MixedDistillation` (`rl/distill.py`): the env action is the label with probability beta (1 -> 0 over 300
  updates), otherwise the student's own; regression target always the label. MSE + estimator loss x 1.0, lr 5e-4,
  5 epochs, gradient_length 8, 64 steps x 4096 envs, 1500 iterations. Student init = model_9799 (strict), std reset
  to 0.1.
- 10-iteration smoke (64 envs, laptop, 9799 defaults): Loss/behavior 0.092 -> 0.011, Loss/estimator 0.007 -> 0.005,
  Loss/beta 0.997 -> 0.967, Loss/tg_label_frac 0.20-0.30, ~6.3 s per iteration.
- Export: `export_policy_jit.py --submission logs/him_rsl_rl/mjlab/highspeed/highspeed/<date>_p3_s5d_tg_student/model_<N>.pt` accepts a student checkpoint (`student_state_dict`).

### Acceptance (spec section 8) — `scripts/student_gait_acceptance.py`

The student does not observe the clock, so the raw lock reads ~0.55 for a perfect runner. The script scores an
offset-aligned lock: per env, with the measured stride frequency f_hat, phi_ref(t) = frac(f_hat t + delta), planned
stance iff frac(phi_ref + offset_i) < 1 - s, `lock_aligned` = max over delta in {0, 0.01, ..} of the mean agreement
with the contacts (> 10 N). It runs the student and the teacher on the same pinned cell, flat, training actuator delay.

| criterion | pass |
|---|---|
| speed | student >= teacher - 0.2 m/s |
| stride frequency | within 0.3 Hz of the teacher's |
| duty / flight fraction | each within 0.10 of the teacher's |
| lock_aligned | >= 0.75 |
| pair offset (RL - FL touchdown gap, cycles) | within 0.10 of the row's |
| transitions 0->5, 5->0, 5->3 m/s | 0 falls (settle time to within 10 % of the command is reported) |
| 10 s zero-command hold | no wheel rises > 2 cm ("stepping") |

```
python scripts/student_gait_acceptance.py \
    --student logs/him_rsl_rl/mjlab/highspeed/highspeed/<date>_p3_s5d_tg_student/model_<N>.pt \
    --teacher logs/him_rsl_rl/mjlab/highspeed/highspeed/<date>_p3_s5d_tg_teacher/model_<M>.pt --gait bound,2.5,0.65,0.05 \
    --cmds 5.0 5.5 --payloads 0 10 --num-envs 32 --duration 10 --warmup 5
```

It prints the table and `ACCEPTANCE: PASS` / `FAIL`. Smoke (untrained smoke checkpoints, 8 envs, 4 s): runs to
completion, FAIL as expected; the numbers mean nothing.

### Running the student

```
cd ~/hsl && git pull origin tg-teacher-wip \
  && TEACHER=logs/him_rsl_rl/mjlab/highspeed/highspeed/<date>_p3_s5d_tg_teacher/model_<N>.pt \
     XT_STUDENT_GAIT=bound,2.5,0.65,0.05 \
     sbatch scripts/train_tg_student.sh && squeue -u $USER
```

`TEACHER` is required; `XT_STUDENT_GAIT` is the probe's pick (default bound,2.5,0.65,0.05; gallop is refused, its v_max 5.0 m/s is below the student's 6.0 m/s top command; a malformed value warns at import and the student runner refuses to start); `XTERRA_LOW_TEACHER_CKPT`
and `STUDENT_INIT` default to `runs/p3_s5b/model_9799.pt`; `NUM_ENVS` 4096, `MAX_ITER` 1500, `RUN_NAME`
`p3_s5d_tg_student`. Then the acceptance, the unchanged battery, and, only if both pass and the sim2sim top speed
beats 4.6 m/s:

```
python scripts/export_policy_jit.py --submission logs/him_rsl_rl/mjlab/highspeed/highspeed/<date>_p3_s5d_tg_student/model_<N>.pt
```

### Final review fixes (spec v2.4)

- Sprint lane judged on flat ground. The gait clock accumulates commanded and achieved body vx for sprint envs on
  the flat column (`Metrics/gait_clock/sprint_flat_cmd_sum`, `sprint_flat_v_sum`, `sprint_flat_cnt`).
  `sprint_lane` widens hi by 0.25 (max 6.0) per 50-iteration window whose flat mean_v >= mean_cmd - 0.3 and logs
  `sprint_win_mean_v` / `sprint_win_mean_cmd` (flat window means). The old rule (flat + rough mean > hi - 1.0)
  capped a perfect tracker at 4.38 m/s, because random_rough is capped at 4.5, and stalled hi at 5.5. Go/no-go 4
  is now: at sprint_on_iter + 2000, `Curriculum/sprint_lane/sprint_hi` >= 5.5 and flat deficit
  (`sprint_flat_cmd_sum` - `sprint_flat_v_sum`) / `sprint_flat_cnt` <= 0.3 m/s, else no-go.
- Flat-tracking accumulators skip the first 1.5 s after each twist resample or reset
  (`GaitClockCommandCfg.sprint_settle_s`). Pooling the acceleration transient read a perfect
  steady-state tracker accelerating at <= 3 m/s^2 as 0.30-0.34 m/s behind at hi 5.5-6.0, enough to
  stall widening and fail go/no-go 4 (raised by the fix-wave re-review).
- Action-rate family on the 20-d residual. `action_rate` / `smoothness` (dphi + dp, stage-5 weights, relax 0.5)
  and `wheel_action_rate` / `wheel_action_smoothness` (dv, -0.01 / -0.005) read the policy output. The decoded
  rate charged the TG's own stride, -0.34 per step at 5.0 m/s and -1.04 at 5.5 for a zero residual.
- Sample-mode clock: an env that is on with |vx| above its row's v_max is redrawn in place. Before, gallop kept
  running when a command rose from 4.5 to 5.5 m/s without crossing v_on.
- Probe: lock = `phase_lock_sum / cnt` since the warm-up snapshot (the training convention). `lock_now()` after
  `env.step` scored the next phase. Checkpoints load with `{"actor": True, "iteration": False}`, so no curriculum,
  terrain or entropy state reaches the play env.
- Student: gallop is refused (v_max 5.0 < the 6.0 m/s top command). A malformed `XT_STUDENT_GAIT` warns at
  import (every task still registers) and `Dhav1wTGStudentRunner` refuses to start.
- Smoke after the fixes (64 envs, 10 iterations, laptop): exit 0, 6.7-7.4 s per iteration. The new tags
  `Metrics/gait_clock/sprint_flat_{cmd_sum,v_sum,cnt}` and `Curriculum/sprint_lane/sprint_win_mean_cmd` are
  logged (0 / nan while the lane is off). A real-env check with every command a sprint command counted exactly
  the 32 flat-column sprint envs, and none on rough.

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
whole policy as the "correction". Plan B if the bound does not emerge from
rewards: a clock-conditioned teacher with a nominal bound, distilled into the
stateless student (no published quadruped precedent).

## Stage 5e — the evaluator's wheels, and the Sprint re-weighting

**Finding (`scripts/sim_gap_sweep.py`, model_9799, evaluator driver unmodified, flat, 5 m/s,
30 s):** 4.65 m/s / 100 m in 22.46 s as scored; 5.79 m/s / 18.46 s with only the wheel contact
type set to 3. Every solver setting (timestep 5 ms, implicitfast, impratio 10, iterations 10/20)
changes nothing (4.64–4.66). Cause: training built the robot with `FULL_COLLISION` (condim-3
wheels, friction 0.6, solimp width 0.023, condim-1 body geoms); the evaluator loads
`xmls/dhav1w.xml` as written (condim-6 wheels, friction 0.8 / 0.02 / 0.01, i.e. torsional and
ROLLING friction, solimp 0.001, condim-3 body geoms). `EVAL_COLLISION` reproduces the MJCF
(`tests/test_eval_contact.py` compares every geom). `scripts/mjlab_speed_check.py`: 9799 reads
4.66 m/s on `Phase3-EvalContact` in mjlab (5.76 on stock Phase3).

**Physics of the wall (9799 dash trace, steady state):** body 4.65 m/s, wheels 38.2 rad/s =
3.29 m/s rim, so every grounded wheel skids forward 1.36 m/s and brakes (kinetic friction 0.8);
9799 keeps each wheel airborne 65 % of the time, 1.38 wheels on the ground on average.

**EvalContact fine-tune** (`p3_s5e_evalcontact`, `--resume_from runs/p3_s5b/model_9799.pt`,
9799 → 11798): plateaued at ~10200; dash 22.37–24.34 s across checkpoints (9799: 22.50 ± 0.05
over 5 headings), all-four-airborne 0 % from 9900 on. Speed cap 3.7 → 3.3: raise gates shut
(falls at cap 13–15 % vs 8 % allowed; abs err 0.24–0.30 vs 0.35). `wheel_air_time` earned
~0.003 (mean air time ~0.04 s); the four touch-priced penalties (soft_landing −0.37,
wheel_contact_cycles −0.18, GRF-moving −0.16, wheel_air_dwell −0.07) totalled −0.78 against
+0.27 for the four speed rewards (`analysis/reward_audit_stage5.md`).

**Task `…-Phase3-Sprint`** = EvalContact plus (`phase3_env_cfg._sprint_rewards`):

| change | stage 5 | Sprint |
|---|---|---|
| speed gate (command) | 3.2 → 4.2 | **3.0 → 3.5** (full from the lane floor; a 3.5 command was 30 % gated) |
| `soft_landing` | uncapped, no fade | `max_force` 300 N, fade 0.8 |
| `ground_reaction_force_moving` reference | 100 N | 250 N (100 N saturates once <2.25 wheels carry the 225 N) |
| `action_rate`, `smoothness` fade | 0.5 | 0.8 |
| `sprint_speed` | 1.0 | 2.0 |
| `wheel_air_time` | 0.3, any air time | 1.0, only past a 0.05 s floor (`min_air`) |
| `wheel_brake` (new, `rewards.wheel_brake`) | — | −1e-3 · Σ \|F_i\| · clamp(v_axle,x − ω_i R, 0, 2): friction power lost to skidding wheels, gated |
| speed exam raise gates | fall 0.08, abs err 0.35 | fall 0.15, abs err 0.50 |

Not done: HOUND's episode continuation (25 % of episodes resume from their end state) and
BlackPanther2's command sampling near the achieved speed.

`scripts/sim_gap_sweep.py --repeats N` runs each config at N start headings (0, ±0.05, ±0.10
rad …) and prints the 100 m mean ± spread; `scripts/probe_tg_teacher.py --eval-contact
--no-delay` probes on the evaluator's wheels (TG teacher model_3250: bound 4.16–4.36 m/s,
trot 3.92–3.99 vs 9799 4.65–4.66; lock 0.58–0.71).

**Obstacle course (`eval_course_dhav1w.py`, 0 kg):** 7299 finishes at 1.0 m/s, stuck at the
blocks at 2.0, falls in the corridor at 3.0, falls at the blocks at 5.0; 9799 finishes at 1.0,
stuck in the corridor at 2.0, falls in the corridor at 3.0, falls at the stairs at 5.0. The
stairs column was capped at 1.0 m/s from stage 3 on, so neither was ever trained on stairs
faster than that.

Run (Mars, venv `~/venvs/dhav`, `PYTHONPATH=~/hsl_soumil:$PYTHONPATH MUJOCO_GL=egl
PYOPENGL_PLATFORM=egl XT_STAGE=5 PYTHONUTF8=1`):

    python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Sprint \
        --num_envs 4096 --device cuda:0 --max_iterations 2000 --experiment_name mjlab/dhav1w/highspeed \
        --run_name p3_s5f_sprint --logger tensorboard --headless --resume_from runs/p3_s5b/model_9799.pt

Judge every checkpoint with `sim_gap_sweep.py --policy <ckpt> --configs eval --repeats 5`
against 9799's 22.50 ± 0.05 s.

### Sprint result (run `2026-11-07_18-24-38_p3_s5f_sprint`, 9799 → 11798) and round 2

5-heading evaluator dash (`sim_gap_sweep.py --repeats 5`, 5 m/s, flat), 100 m mean ± spread / steady
speed: 9799 22.50 ± 0.05 / 4.65; 10100 21.38 / 4.93; 10600 20.83 / 5.06; 10700 20.92 / 5.04;
**11000 20.60 ± 0.04 / 5.12**; 11100 21.17 / 4.99; 11200 21.17 / 5.00; 11700 21.03 / 5.03; 11798
21.56 / 4.93; worst 10900 22.88 and 11500 22.91 (neighbouring checkpoints swing ~1 s). Training:
`sprint_speed` 0.36 → 0.45 (peak 10500–10700) → 0.39; `stance_retraction` 0.14 → 0.15 → 0.14;
`wheel_brake` −0.011 and `wheel_air_time` 0.008 throughout (the gain is leg push, not flight); flat
falls 14 % → 29 % at the end; mean std 0.40 → 0.45 with all four hips and wheels at the 0.5 cap
(thigh/calf ~0.40); speed cap cycled 3.2 ↔ 4.0 (raise and lower both at 0.50 m/s abs err, measured
0.38–0.58).

Task `…-Phase3-Sprint2` (resume the best Sprint checkpoint): speed exam demotes only above 0.70 m/s
abs err (hysteresis band 0.50–0.70); entropy 0.003 → 0.001, std cap 0.5 → 0.4 (stage 8's values).
Rewards unchanged from Sprint.

### Stance width, frozen std and multi-metric checkpoint choice (A1–A4)

Report: `reports/Stance width and stability at speed.md` (literature + audit). Measurements on the
evaluator with `scripts/leg_width_probe.py` (wraps `mujoco.mj_step`; driver untouched), data in
`analysis/leg_width/` and `analysis/a4/`:

- The left-right wheel track narrows with speed in every model (hip adduction): 11000 front/rear
  0.19/0.16 m at 5.10 m/s vs 0.42/0.39 at 1 m/s. Yaw tracking of a 0.5 rad/s command collapses
  to 0.15–0.17 rad/s at 5 m/s in all four checkpoints (the sprint lane never commands yaw).
- 11000's 8 cm stairs fall: a −14.5° yaw kick at stair entry that is never corrected (60 % of the
  lateral drift; 40 % sideslip), front hips in 0.36 rad.
- rsl_rl builds the Normal from `std_param.clamp(*std_range)`: an entry above the cap gets zero
  gradient. 11000's wheel std_param is bit-identical to 9799's; Sprint2's 0.4 cap would have pinned
  12 of 16 dims at exactly 0.4.

Fixes:
- **A1** `xterra_loco/mjlab/rl/std_unfreeze.py`: `XTerraOnPolicyRunner.load` moves every std entry
  above THIS run's cap to 0.9 × cap and zeroes its Adam moments (prints `[INFO] std unfreeze`).
- **A2** `mjlab_writer.twist_envelope`: deploy.yaml `twist_command.lin_vel_x` is the trained
  envelope (speed-exam `x_max`/`x_reverse`, sprint lane `sprint_range[1]`) instead of the starting
  box: Sprint/Sprint2 → [−1, 6]. `runs/p3_s5f/params/deploy.yaml` corrected to [−1, 6] (original
  in `analysis/a4/deploy_p3_s5f_original.yaml`).
- **A3** EvalContact/Sprint/Sprint2 are registered at stage 5 regardless of `XT_STAGE`.
- **A4** battery (`analysis/a4/run_a4.sh`, summary `analysis/a4/summary.md`): stairs 8/10 cm ×
  3 headings × 0/10 kg, turning at 3/4/5 m/s, straight at 5, suite and course:

| model | dash cmd 5 (s) | 8 cm stairs falls | 10 cm falls | suite fails | course 2 / 3 / 5 m/s | roll-rate std at 5 m/s |
|---|---|---|---|---|---|---|
| 9799 | 22.50 | 0/6 | 1/6 | 3 | corridor / corridor / stairs | 0.61 |
| **10600** | **20.83** | **0/6** | 1/6 | **2 (drop_2m only)** | **corridor / corridor / corridor** | **0.47** |
| 10700 | 20.92 | 0/6 | 1/6 | 2 (drop_2m only) | corridor / blocks / blocks | 0.42 |
| 11000 | 20.60 | 3/6 | 1/6 | 3 | corridor / blocks / corridor | 1.03 |

10600 is the multi-metric pick: 0.23 s slower than 11000 on the dash, no stairs falls, every
course run past the stairs, drop and hurdles.

### Sprint2 result (run `2026-11-08_02-56-12_p3_s5g_sprint2`, 10600 → 12099; checkpoints in `runs/p3_s5g/`)

A1 confirmed: 9 std dims moved under the 0.4 cap at resume; leg std fell 0.36 → 0.27 (median), the
wheel std climbed back to the 0.4 cap. Training: sprint-lane mean speed 3.53 → 3.80 m/s,
`sprint_speed` 0.31 → 0.53, cap 3.54 → 3.88, smoothness −0.19 → −0.11; flat early-termination 13 → 19 %.

5-heading evaluator dash (cmd 5): 10700 23.61, 10800 21.64, 10900 22.45, 11000 21.02, 11100 20.74,
11200 21.87, 11300 21.29, **11400 20.58**, 11500 21.08, 11600 21.65, **11700 20.38**,
**11800 20.13 ± 0.04 s / 5.27 m/s** (best so far), 11900 20.96, 12000 21.50, 12099 21.42.

Battery (`analysis/s5g/`; the first pass crashed some cells with MemoryError, re-run with fewer jobs):

| model | dash (s) | stairs falls 8 cm / 10 cm (of 6 each) | suite fails | course 2 / 3 / 5 m/s | yaw at vx 5 (cmd 0.5) |
|---|---|---|---|---|---|
| 10600 | 20.83 | 0 / 1 | 2 (drop_2m) | corridor / corridor / corridor | 0.15 |
| s11400 | 20.58 | 0 / 0 | 2 (drop_2m) | stuck@push / corridor / blocks | 0.22 |
| s11700 | 20.38 | 0 / 1 | 2 (drop_2m) | corridor / blocks / blocks | 0.21 |
| **s11800** | **20.13** | **0 / 0** | 2 (drop_2m) | stuck@push / blocks / corridor (bypassed the obstacles) | 0.19 |

s11800 is the fastest and the most stair-stable checkpoint; its course runs at 3 and 5 m/s are worse
than 10600's (falls on the blocks; at 5 m/s it went around the obstacles).

## Phase3-Course (Run 1) — slow down by itself on stairs and obstacles

Why (`analysis/course_diag/README.md`): at a 5 m/s course command the sprint checkpoints hit the
blocks at 2.4–3.3 m/s and the stairs at 1.7–2.7 m/s (trained: obstacles 2–10 cm, stairs ≤ 1 m/s),
leg jerk and roll rate triple from cmd 1 to cmd 5 on the same obstacle, and above a 3–3.5 m/s
command the smoothness / posture penalties are cut on every terrain. 7800, which slows itself
on the blocks (1.15 m/s) and stairs (0.82), gets through them at cmd 5.

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Course` = Phase3-Sprint2 plus:
- `XTerraVelocityCommandCfg.terrain_target_caps` = {stairs 1.0, obstacles 1.5, random_rough 4.5}
  m/s: caps `XTerraVelocityCommand.target_command` (‖xy‖ per terrain column), NOT the observed
  command. A read-only command term `twist_target` (`TwistTargetCommandCfg`) exposes it; every
  reward's `command_name` / `_cmd` points at it. So on stairs a 5 m/s command pays for 1.0 m/s,
  `sprint_speed` and the speed gate read 1.0 (no sprint pay), and the speed-relaxed smoothness /
  posture penalties stay at full weight. The terrain exam's expected displacement integrates the
  target, so slowing down on stairs is not demoted.
- The observed command is no longer capped on stairs / rough (`terrain_speed_caps` drops them;
  stairs yaw cap 0.3 kept) and the sprint lane (3.5–6 m/s, straight) also runs on obstacles and
  stairs.
- Obstacle boxes 2–20 cm (was 2–10; the course blocks are 10–20 cm).
- The caps RISE as the fleet earns them (curriculum `terrain_target_caps`,
  `terrain_target_caps_from_falls`, FIRST in the curriculum because `terrain_levels` moves the
  resetting envs' `env_origins` and progress is measured from them): each column starts at the
  cap above and moves ±0.25 m/s per evaluation (≥ 200 ended episodes per column and one
  30 s episode = 1500 steps since the last evaluation). Up when the column's fall fraction ≤
  flat's + 5 points and the robots cover ≥ 80 % of the target displacement (stairs ≥ 60 %:
  11800 climbs at 0.45–0.85 of a 1 m/s command on the evaluator); down when it falls > flat's
  + 15 points. Ceilings: stairs 3.0, obstacles 3.0 (below the 3.0–3.5 m/s `speed_relaxed`
  gate, so smoothness / posture penalties stay at full weight there), rough 6.0. Logged as
  `Curriculum/terrain_target_caps/cap/<column>` (+ `fall/`, `progress/`, `fall_ref` of the
  last evaluation); state in `_xt_speed_tcap*` (checkpointed).
- Obs groups, the speed exam (flat, uncapped) and Sprint2's PPO settings are unchanged.

Not in Run 1 (deferred by evidence): B1's stair heading penalty and stair width floor (11800
already 0/12 stair falls); the corridor / turning-at-speed changes are Run 3 (Run 2 became
the Course redo).

Run (Mars, from the best Sprint2 checkpoint):

    python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Course \
        --num_envs 4096 --device cuda:0 --max_iterations 1500 --experiment_name mjlab/dhav1w/highspeed \
        --run_name p3_s5h_course --logger tensorboard --headless --resume_from logs/him_rsl_rl/mjlab/highspeed/highspeed/2026-11-08_02-56-12_p3_s5g_sprint2/model_11800.pt

### Run 1 result (run `2026-11-08_06-01-53_p3_s5h_course`, 11800 → 13299) — the caps never moved

TensorBoard, last 200 iterations vs Sprint2's last 200:

| | Sprint2 | Run 1 |
|---|---|---|
| fall fraction, flat / stairs / obstacles / rough (spawn column) | 0.18 / 0.07 / 0.18 / 0.16 | 0.16 / **0.37** / **0.34** / 0.15 |
| sprint-lane mean vx | 3.84 | 3.16 |
| speed exam cap | 3.82 | 3.93 |

All three caps stayed at their floors (stairs 1.0, obstacles 1.5, rough 4.5) for the whole run.
Four defects, all fixed for Run 2:

1. **Progress was NaN.** `Curriculum/terrain_target_caps/progress/*` was finite at one evaluation
   (iteration 11809: stairs −14.8, obstacles +7.1, rough −0.05, all impossible) and NaN in the
   other 960 of 1000 logged points. The column mean summed `tested * ratio` over every ending
   episode, so one env with a non-finite or flung state (`bad_root_state`, ~3 % of
   terminations) poisoned the column; NaN never passes the bar, so no cap could rise.
2. **The cap followed the spawn tile.** `target_command` read `terrain_types` (the spawn column).
   Tiles are 24 m; a 5 m/s sprinter covers ~150 m in a 30 s episode. A flat-spawned robot was
   paid for 5 m/s across stair and block tiles, a stairs-spawned one stayed capped on flat
   ground, and falls were charged to the spawn column (which also inflated the flat reference).
3. **The speed exam and the sprint metric counted capped steps.** The observed command is no
   longer capped on stairs, so a robot correctly slowing to 1 m/s under a 3–4 m/s command
   entered the speed exam's band as a 2–3 m/s error, and the sprint-lane metric mixed capped
   tiles in (the 3.16 above).
4. **The fall rule could not pass and one column blocked all.** Falls were compared per spawn
   episode with flat (stairs 0.37 vs flat 0.16: above the 0.31 demote line), and the evaluation
   waited until every column had 200 episodes.

## Phase3-Course (Run 2) — the cap of the tile under the robot

Same task id (`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Course`); changes:

- `XTerraVelocityCommand.current_tiles()`: (row, column) of the tile under each robot's base from
  its world xy (mjlab centres the grid on the origin; column = sub-terrain); −1 on the flat
  border or for a non-finite position. `target_command` caps by THAT tile's column
  (`terrain_target_caps`); `target_capped` is the mask of robots whose target is below the
  observed command right now.
- Steps with a capped target are excluded from the speed exam's band accumulators and from
  `sprint_v_sum` / `sprint_cnt`; the gait clock's flat sprint accumulators (sprint lane top) use
  the flat tile under the robot, not the spawn column.
- `TileExam` (on the twist term, device-side, no per-step host sync): per tile, exposure
  (robot-steps), capped steps, along-target speed clipped to ±cap, cap sum, falls. Off-grid and
  non-finite robots go to a discard slot.
- `terrain_target_caps_from_falls` (rewritten): falls are terminations charged to the tile the
  robot ends on. Per column, over its exam rows only (`exam_min_row`: stairs ≥ 13 = 9.8–12 cm
  risers, the course's are 10 cm; obstacles ≥ 9 = 10.5–20 cm, the course's blocks are 10–20 cm;
  rough ≥ 10), hazard = falls per 1500 steps of exposure, progress = mean clipped along-target
  speed / cap while capped. Raise 0.25 m/s when hazard ≤ flat's + `promote_margin` and progress ≥
  0.8 (stairs 0.6); lower when hazard > flat's + `demote_margin`. A column is judged only with
  `min_exposure_episodes` of exposure and `min_capped_episodes` of capped steps; a column short
  of data keeps its window and does not hold back the others. Logged:
  `Curriculum/terrain_target_caps/{cap,hazard,progress,exposure}/<column>`, `hazard_ref`.

Calibration (`analysis/run2_calib/calib.py`: model_11800 in this env, 1024 envs × 3000 steps, fleet
rows sampled from the checkpoint, the cap exam recording but never judging). Hazard = falls per
30 s on the tiles; progress = clipped along-target speed / cap while capped.

| exam rows | 11800 observing the capped command | 11800 observing the raw command (Run 2's start) |
|---|---|---|
| flat (reference, all rows) | 0.045 | 0.039 |
| stairs ≥ 13, cap 1.0 | 0.113, progress 0.83 | **2.00**, progress 0.81 |
| obstacles ≥ 9, cap 1.5 | 0.067, progress 0.97 | 0.41, progress 0.98 |
| rough ≥ 10, cap 4.5 | 0.284, progress 0.80 | 0.28, progress 0.79 |

So a policy that slows on stairs / blocks passes `promote_margin` 0.10 (it is reachable), and the
raw policy is far above `demote_margin` 0.25. Rough at 4.5 m/s fails the bar even when obeying:
its cap will rise only if rough gets as safe as flat. `min_exposure_episodes` 100 /
`min_capped_episodes` 25: at 4096 envs one window holds ~460 / ~240 episodes on the stairs exam
rows (hazard 0.1 measured to about ±0.015). Slopes (uncapped, 25°) sit at 0.27–0.38 in both
modes; not addressed here.

Run (Mars, again from the best Sprint2 checkpoint; Run 1's checkpoints trained against the
spawn-tile target and are not used):

    python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Course \
        --num_envs 4096 --device cuda:0 --max_iterations 3000 --experiment_name mjlab/dhav1w/highspeed \
        --run_name p3_s5i_course2 --logger tensorboard --headless --resume_from logs/him_rsl_rl/mjlab/highspeed/highspeed/2026-11-08_02-56-12_p3_s5g_sprint2/model_11800.pt

Watch `Curriculum/terrain_target_caps/hazard/stairs` fall from ~2 towards flat's `hazard_ref`;
the stairs and obstacles caps can start rising only once it is within 0.10. hazard / progress
read NaN until a column's first evaluation (~62 iterations).

### Run 2 result (`2026-11-08_11-01-27_p3_s5i_course2`, 11800 -> 14799; checkpoints in `runs/p3_s5i_full/`)

Caps: stairs never left 1.0 (hazard 2.16 -> 0.46 against flat's ~0.03), obstacles 1.5 -> 2.0 ->
1.5, rough 4.75 from 12363. All 30 checkpoints dash-screened (`analysis/s5i/dash_all.md`), the best
four through the battery (`analysis/s5i/summary_m14799_m13500_m13600_m13900.md`):

| | 11800 | 12200 | 13500 | 13900 | **14799** |
|---|---|---|---|---|---|
| 100 m dash | 20.13 s | 20.18 s | 19.58 s (bounds) | 19.98 s (bounds) | **19.46 s (rolls)** |
| suite | 20/22 | 20/22 | 19/22 | 20/22 | 20/22 (drop_2m only) |
| stair probe falls (8/10 cm x cmd 1/3/5 x 3 headings) | 8/18 | 9/18 | 5/18 | 0/18 | **0/18** |
| course cmd 1 / 2 / 3 / 5 | fin / push / blocks / corridor | fin / corridor / corridor / blocks | fin / corridor / corridor / corridor | fin / corridor / corridor / corridor | fin / corridor / corridor / hurdles |

Correction (per-wheel analysis of the dash traces, Run 4 design doc): 13500 and 13900 are diagonal
trots (FL-RR wheel-height correlation +0.62 / +0.67, front wheels airborne 52-53 % of the cruise),
not bounds; 14799 does not purely roll either (each front wheel airborne 34 %, pitch +10 deg).

14799 climbs the probe stairs at 0.4-0.9 m/s whatever the command (the 1.0 m/s stairs target).
Every finalist stops at the corridor at cmd >= 2.

## Phase3-Turn (Run 3): slow to turn, turns at speed, side pushes

Why the corridor fails (`analysis/run3`, course logs of the finalists): the operator holds the
test speed through the 1.4 m corridor and its 90 deg turn and caps yaw at 1 rad/s, i.e. a 2-3 m
turn radius at 2-3 m/s.

- Turn: 13900 / 12200 enter centred at ~2.7 m/s, turn at 0.73-0.80 rad/s (radius ~3.5 m) and hit
  the outer wall at the corner. 14799 alone in the corridor (no push): finished at 1.0 and
  1.2 m/s (0.34 s of wall contact at 1.2), stuck at 1.5, fell at 2.0.
- Push: the course push (150 N x 0.2 s = 30 N*s, straight to the side) at 2 m/s rolls 14799 to
  -43 deg and spins it at +2.5 rad/s against a -1 rad/s command; it then tracks the saturated
  -1 rad/s at 0.5-0.85 and reaches the corridor mouth 2.5 m (cmd 2) / 1.3 m (cmd 3) off the line.
  Training pushes were 15-25 N*s in a random direction.

Changes (task `...-Phase3-Turn` = Phase3-Course plus):

- Slow to turn: the TARGET ``||v_xy||`` (rewards, terrain exam) is capped at `1.0 / |wz_cmd|`
  (`turn_accel_budget`, m/s^2), together with the terrain caps (the tighter wins). The observed
  command is unchanged, so a 3 m/s, 1 rad/s operator command pays for 1 m/s; the same cap applies
  when the operator saturates yaw to recover from a push. The dash (wz = 0) is never capped. The
  suite's flat_turn (2.0, 0, 0.6) now targets 1.67 m/s. Turn-capped steps leave the speed exam
  and the sprint metric like terrain-capped ones.
- Turns in the sprint lane: 35 % of sprint envs get wz = +-U(0, 1) rad/s (report B2); about 70 %
  of those have a target below the 3.5 m/s sprint floor, so the lane also teaches braking from
  3.5-6 m/s into a turn.
- `sprint_speed` x exp(-(wz - wz_cmd)^2 / 0.25^2) on turning commands, so speed bought by
  ignoring the turn does not pay (report B2). Not applied: B2's pay cap at cmd + 0.2 and the
  signed-shortfall exam (declined earlier).
- Pushes: same 150-250 N, now 0.10-0.15 s (15-37.5 N*s), half of them straight at the side
  (`lateral_frac` 0.5).
- Not in Run 3: B3 width floor (needs its own A/B arm against this run), B5 / B6, hurdles.

Gate for a Run 3 checkpoint: dash no worse than 19.76 s (14799 + 0.3 s), course past the corridor
at cmd 2 and 3, stair probes and suite no worse than 14799.

Run (Mars, from Run 2's best):

    python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Turn \
        --num_envs 4096 --device cuda:0 --max_iterations 3000 --experiment_name mjlab/dhav1w/highspeed \
        --run_name p3_s5j_turn --logger tensorboard --headless --resume_from logs/him_rsl_rl/mjlab/highspeed/highspeed/2026-11-08_11-01-27_p3_s5i_course2/model_14799.pt

### Run 3 result (`2026-11-08_19-27-54_p3_s5j_turn`, 14799 -> 17798; checkpoints in `runs/p3_s5j_full/`, battery in `analysis/s5j`)

Training: yaw tracking up (track_ang_vel_z 0.32 -> 0.41, high-band yaw error 34 % -> 20 %),
fell_over -47 %, stairs hazard 0.51 -> 0.24 (cap still 1.0), obstacles cap 1.5 -> 2.0 at ~17200.
Evaluator: the corridor is fixed (every finalist finishes it alone at 1.5 and 2.0 m/s; 14799 was
stuck / fell) and the push rolls the robot 10-24 deg instead of 27-43. But only 17000 (19.44 s)
and 15800 (19.59 s) pass the dash gate, the last checkpoints run 20.1-20.5 s, stairs probes fall
1-4/18 (14799: 0), the suite drops to 18-19/22, and 17000 / 17200 stall on the 12 cm hurdles.
15800 is the first checkpoint to finish the course at cmd 2. No checkpoint passes the whole gate;
14799 stays the best single checkpoint from Runs 1-3 (the soups below beat it).

Other observations: in the first ~200 iterations body-contact terminations jumped to 0.32 and the
reward fell to 78 (the new side pushes), recovered by 15200. `model_14800`, saved two updates
after the resume, crawls at 0.93 m/s on the dash while 14900 is back to 19.97 s (guess, not
checked: the first updates under the new rewards knocked the policy and it recovered). Of
15800's course failures at cmd 3 / 5, the push leaves it 0.8 m off the line and it pins
nose-first on the end of the corridor's left wall, 1.5 m before the entrance. The fleet
`sprint_v` metric now also counts lightly turning sprint envs, so its 3.88 -> 3.75 m/s drop is not
like-for-like.

| | 14799 | 15800 | 17000 | 17200 |
|---|---|---|---|---|
| 100 m dash | 19.46 s | 19.59 s | **19.44 s** | 19.89 s |
| suite | **20/22** | 18/22 | 19/22 | 20/22 |
| stairs probe falls | **0/18** | 4/18 | 1/18 | 3/18 |
| course cmd 1 / 2 / 3 / 5 | fin / corr / corr / hurdles | **fin / fin** / push / push | hurdles x4 | blocks / hurdles / fin / hurdles |
| corridor alone 1.5 / 2 / 2.5 / 3 | stuck / fell / fell / fell | fin / fin / fin / stuck | fin / fin / stuck / fin | fin / fin / stuck / stuck |

Checkpoint averaging ("soups") beats every Run 2 / Run 3 checkpoint on the dash: see
"Checkpoint soups" after Run 4.

## Phase3-Robust (Run 4): long stairs, bars, the dash lane, the trot's brake

Design and evidence: `docs/superpowers/specs/2026-11-09-run4-robust-design.md`. In short:

- The dash is a 1-2 s start plus 100 m at the cruise speed, and the cruise is a gait: the fast
  checkpoints (13500 5.63 m/s, 13900 5.58, 15200 5.66) trot at ~0 deg pitch with the front wheels
  airborne half the time; the slow ones (16600 4.92, 17798 4.94) run nose-down 15-17 deg with the
  front wheels pressed into the ground and dragging (the rim is capped at 3.44 m/s, so a grounded
  wheel above that brakes). `bound_gait` paid the bound, not the trot, and `wheel_brake` at -1e-3
  logged -0.008: dragging was free.
- The suite's stairs scenes (`_scene_builder.build_stairs_scene`, xTerra's default
  `n_steps=64`) are 64 consecutive 10 cm risers with 0.2 m treads; the suite runs 12 s at cmd 1
  and scores only falls, not reaching the top (14799 passes while reaching riser 25-40, the
  13500 + 14799 soup riser 19-25). Training hills had at most 4 risers. Run 3's probe falls all
  happen 35-40 risers in (stall, slide back, roll over), i.e. a faster climber reaches the
  long-climb failure inside the 12 s. The course itself has 3 stairs (4 in HARD).
- The course's hurdles are 12 cm x 5 cm bars; the obstacles column's boxes are 0.3-1.0 m wide, so
  no bar was ever trained.
- Adjacent checkpoints differ by up to 1 s on the dash and 0-4 stairs falls, and no logged metric
  tracked the evaluator (fleet `sprint_v` 3.75 while the cruise was 4.9-5.4).

Changes (task `...-Phase3-Robust` = Phase3-Turn plus):

- Stairs `max_steps` 4 -> 12 (exam rows: 9-12 risers of 9.8-12 cm).
- New column `bars` (`terrains/bars.py`, `BoxBarsTerrainCfg`): concentric square bars 5-10 cm
  deep (one depth per tile), 1.5-2.5 m apart, 4 cm -> 15 cm high by difficulty; spawn share 0.10; target cap (1.5, 3.0), exam row >= 10;
  in the sprint terrains. Spawn shares: flat 0.30, rough 0.175, slopes 0.025 + 0.025, obstacles
  0.175, stairs 0.20, bars 0.10 (no evaluator scene has a slope).
- Dash lane (`rel_dash_envs` 0.25 of the flat-spawned envs): at every episode reset, one straight
  command U(5, 6) m/s held for the whole episode from the standing start; sprint envs for every
  exam. `Metrics/twist/dash_v_sum / dash_cnt` = mean speed over the first 18 s: the dash proxy to
  pick checkpoints by (14799 would read ~5.1).
- `sprint_turn_frac` 0.35 -> 0.20; `wheel_brake` -1e-3 -> -3e-3; `bound_gait` removed.
- Runner: a resume whose terrain column count changed keeps every env's terrain level and
  re-draws its column by the new proportions (`resample_terrain_types`); before, levels restarted
  at 0.
- Not in Run 4: B3 width floor (every checkpoint narrows to 0.30 m on stairs, fallers and
  non-fallers alike), a trot-shaping term, a low-KL polish phase, softer landings at speed.

Gate for a Run 4 submission candidate: dash <= 18.9 s, stairs probes 0/18, suite >= 20/22, course
cmd 1 and 2 finished, corridor alone at 2.0 m/s. Soups of the best checkpoints (adjacent, and with
13500 / 14799) go through the same battery.

Status: implemented and tested, **not committed and not trained yet**. Tests:
`tests/test_robust_task.py` (bars geometry, 12-riser layout, env cfg vs Turn, play cfg, column
re-draw, terrain restore across a column change, task registration) and
`tests/test_robust_env_runtime.py` (a real 112-env Robust env: dash envs = the flat envs, command
held through the 4.5 s resample, dash metric, reset re-draw, bars / stairs columns step finite);
with the existing turn / course / sprint / std tests 60 unit + 13 runtime tests pass. A
2-iteration laptop train from 15800 (64 envs) loaded the policy, std unfreeze and curriculum state
and wrote a deploy.yaml identical to Run 3's.

Run (Mars, from Run 3's 15800):

    python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Robust \
        --num_envs 4096 --device cuda:0 --max_iterations 3000 --experiment_name mjlab/dhav1w/highspeed \
        --run_name p3_s5k_robust --logger tensorboard --headless \
        --resume_from logs/him_rsl_rl/mjlab/highspeed/highspeed/2026-11-08_19-27-54_p3_s5j_turn/model_15800.pt

Expect `[WARN] terrain grid columns changed (6 -> 7); terrain levels kept, columns re-drawn` at
start. Pick checkpoints by `Metrics/twist/dash_v_sum / dash_cnt` (above ~5.1 beats 14799).

## Checkpoint soups — the current submission candidate

A soup is ONE checkpoint whose actor and critic weights are the (weighted) mean of several
checkpoints of the same lineage (`scripts/soup_checkpoints.py`; not an ensemble: same size, same
speed, same deploy files). Soups live in `runs/soups/` with a copy of `params/` (deploy.yaml is
identical across Runs 2 and 3). Dash sweep (5 headings, cmd 5, `analysis/soups/dash_sweep.md`):

| soup | 100 m | parents |
|---|---|---|
| **13500 + 14799 + 17000** | **18.25 s (5.48 m/s)** | 19.58 / 19.46 / 19.44 |
| 13500 + 14799 + 15800 | 18.46 | 19.58 / 19.46 / 19.59 |
| 13500 + 14799 | 18.66 | 19.58 / 19.46 |
| 13500 + 15800 | 18.73 | 19.58 / 19.59 |
| 13500 x 0.3 + 14799 x 0.7 | 18.77 | |
| 13500 + 13900 + 14799 | 18.78 | 19.58 / 19.98 / 19.46 |
| 13900 + 14799 | 18.81 | 19.98 / 19.46 |
| 14799 + 15800 | 18.82 | 19.46 / 19.59 |
| 13500 + 13600 + 13900 + 14799 | 18.83 | |
| 13500 x 0.7 + 14799 x 0.3 | 18.89 | |
| 14799 + 17000 | 19.22 | 19.46 / 19.44 |
| 15800 + 17000 | 19.27 | 19.59 / 19.44 |
| 12200 + 13500 + 14799 | 19.64 | 20.18 / 19.58 / 19.46 |
| 15700 + 15800 + 15900 | 19.78 | 20.02 / 19.59 / 20.30 |
| 16900 + 17000 + 17100 | 19.98 | 20.18 / 19.44 / 20.24 |

13500 has the cruise (5.63 m/s, trot), 14799 the start (5 m/s in 3.2 s); their mean has both.
Battery (`analysis/soups/battery.sh TAG CKPT`, summaries `analysis/soups/analyse_*.log`):

| | 14799 | 13500 + 14799 | 13500 + 14799 + 15800 | **13500 + 14799 + 17000** |
|---|---|---|---|---|
| 100 m dash | 19.46 s | 18.66 s | 18.46 s | **18.25 s** |
| suite | 20/22 | 20/22 | 20/22 | 20/22 (drop_2m only) |
| stairs probes | 0/18 | 2/18 (cmd 5, 10 cm) | 2/18 (8 cm, cmd 3 and 5) | 2/18 (cmd 5, 10 cm) |
| course cmd 1 / 2 / 3 / 5 | fin / corr / corr / hurdles | fin / corr / push / corr | fin / push / corr / blocks | fin / corr / corr / corr |
| corridor alone 1.5-3.0 | fails | fails | fails | fails |

No soup keeps the corridor skill of 15800 or 17000: a soup has only what its parents share.

**13500 + 14799 + 17000** (`runs/soups/s13500_14799_17000.pt`), in detail:
- 100 m dash (video run, heading 0): 18.20 s = 5.49 m/s average, 5 m/s reached at 2.7 s, 5.95 m/s
  over 50-100 m, top 6.07 m/s. Command 5 / 5.5 / 6: 18.25 / 18.26 / 18.33 s (drift up to 18 m over
  170 m at cmd 6): a command above 5 adds nothing, the leg-propelled gait is at its ceiling.
- Suite: every flat, turn, push (250 N x 0.1 s, 0 and 10 kg), uneven 6 / 10 cm, step 10 cm,
  stairs 8 / 10 cm, drop 10 / 30 cm run passes; drop_2m fails (as every model).
- Course (standard: blocks 10-20 cm, hurdles 12 cm), one run per command:

  | cmd | result | distance / time | average | top |
  |---|---|---|---|---|
  | 1 | finished | 53.5 m / 56.9 s | 0.94 m/s | 1.71 |
  | 3 | fell in the corridor | 44.7 m / 19.6 s | 2.28 | 3.37 |
  | 5 | fell in the corridor | 45.5 m / 20.7 s | 2.20 | 4.22 |

  At cmd 5 it slows itself on the obstacles (uneven 3.82 m/s, blocks 1.19, stairs 1.06, drop 2.32,
  hurdles 2.54, push 3.14), crosses all of them and survives the push; it falls on the 90 deg turn.
- Course with blocks and hurdles lowered to 10 cm (no code change: `eval_course_dhav1w.py`
  `--block-height 0.10 0.10 --hurdle-height 0.10`; uneven 8 cm and stairs 10 cm unchanged):
  cmd 1 finished (55.6 s, 0.96 m/s), cmd 2 stuck on the blocks (one run; it crosses the same blocks
  at 1, 3 and 5), cmd 3 fell in the corridor (2.29 m/s), cmd 5 fell in the corridor after 43.8 m in
  14.0 s (3.13 m/s average, top 5.05).
- Videos: `analysis/videos/soup3/` (`dash_100m.mp4`, `course_1/3/5.mp4`) and
  `analysis/videos/soup3_10cm/` (`course_1/2/3/5.mp4`). Course videos are 640 x 360: MuJoCo's
  default offscreen buffer is 640 px wide and the course scene does not widen it.
- For the submission it still needs `scripts/export_policy_jit.py` (TorchScript) and the 4-file
  folder; not done yet.

