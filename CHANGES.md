# CHANGES: from xTerra's baseline to m38a @7595

This file records, in training order, every change between xTerra's starter task and the submitted policy,
checkpoint 7595 of run `m38a`. It is written so that the organisers can follow each step and re-run it where the
inputs exist.

## 0. How this file maps to the repository

The policy was not trained in one run. It is a chain of 68 stages. Each stage starts from the end checkpoint of
the stage before it (or, for the soup, from three earlier checkpoints) and changes the task, the rewards, the
curriculum, the randomisation or the training algorithm.

For a stage named `NN_name` (`01_p2_run1` ... `68_m38a`) the repository holds:

| folder | content |
|---|---|
| `checkpoints/NN_name/` | the end checkpoint used by the next stage (`model_<N>.pt` = full training state; `model_<N>_jit.pt` = TorchScript export where one exists) |
| `configs/NN_name/` | `env.yaml`, `agent.yaml`, `deploy.yaml` as written by the run; `STAGE.txt` (parent and task); the run's settings line (`<run>_settings.txt`) where the launcher wrote one (stages 37 to 54) |
| `logs/training/NN_name/` | TensorBoard event files of the run (one `_partK` file per run folder when a stage was resumed several times) and the run log where one exists |
| `checkpoints/teachers/` | the teacher policies (TorchScript) that the copy stages learned from, named `<teacher>_for_<stage>.pt`, and the fixed turn teacher `a1e_919_turn_hold.pt` |
| `checkpoints/MANIFEST.txt` | md5 and size of every checkpoint file |

Stages 36 to 68 can each be re-run with `bash train/run_stage.sh NN_name`. The stage file `train/stages/NN_name.env`
holds every environment variable of the original training process. Stage 53's teacher is rebuilt from the shipped
`m13` policy and the Phase4 tracker by `bash train/teachers/build_m14_teacher.sh`, which also compares the result
with `checkpoints/teachers/tv6_for_m14.pt`; the teachers of stages 54 to 57 are shipped as the files the training
used; the nine teachers of stages 58 to 66 are rebuilt from shipped files by `bash train/teachers/build_teachers_58_66.sh`,
which compares each with the shipped teacher (largest action difference 0 for all nine); stage 67's teacher is rebuilt
from the shipped m36b export by `bash train/teachers/build_teacher_67.sh`, stage 68's from the shipped m38 export by
`bash train/teachers/build_teacher_68.sh`. The submitted files are in
`submission/` (`final.pt` = TorchScript of `m38a` @7595, `final_weights.pt` = the raw checkpoint, `deploy.yaml`, `agent.yaml`, `MODEL_CARD.md`).

**Update counter.** The number after `@` is the training runner's update counter, not a count from scratch. It
restarts at 0 at every warm start (weights only, fresh optimiser and curricula): stages 02, 13, 15, 16, 18, 19, 20
and 21. From stage 21 (arm 12) on, every stage is a full resume (`--resume_from`: weights, optimiser, counter and
curriculum state), so "3289" counts updates since arm 12 started. Checkpoint labels are zero-based: `model_N` is
saved after N+1 updates of its run. The checkpoint picked from a run is often not the last one; the column
"updates" below is the label difference between parent and child.

**Overview of the chain.**

| # | stage | parent | updates | task (`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-...`) | method |
|---|---|---|---|---|---|
| 01 | p2_run1 | scratch | 1000 | Phase2 | PPO |
| 02 | p2_run5 | p2_run1 @1000 (warm start) | 3500 over 4 runs | Phase2 | PPO |
| 03 | p3_s1d | p2_run5 @3500 | 799 | Phase3, `XT_STAGE=1` | PPO |
| 04 | p3_s2 | p3_s1d @4299 | ~1500 | Phase3, `XT_STAGE=2` | PPO |
| 05 | p3_s3 | p3_s2 @5800 | 1500 | Phase3, `XT_STAGE=3` | PPO |
| 06 | p3_s4m | p3_s3 @7299 | 501 | Phase3, `XT_STAGE=4` | PPO, mirror actor |
| 07 | p3_s5bb | p3_s4m @7800 | 1999 | Phase3, `XT_STAGE=5` | PPO |
| 08 | p3_sprint | p3_s5bb @9799 | 801 | Phase3-Sprint | PPO |
| 09 | p3_sprint2 | p3_sprint @10600 | 1200 | Phase3-Sprint2 | PPO |
| 10 | p3_course | p3_sprint2 @11800 | 1700 / 2999 | Phase3-Course | PPO |
| 11 | p3_turn | p3_course @14799 | 2201 | Phase3-Turn | PPO |
| 12 | p3_soup | 13500 + 14799 + 17000 | 0 | - | weight average |
| 13 | p4_track | p3_soup (warm start) | 4000 | Phase4-Track | PPO |
| 14 | p4_track2 | p4_track @3999 | 1501 / 2999 | Phase4-Track2 | PPO |
| 15 | entry59 | p4_track2 @5500 (warm start) | 60 | separate code line | PPO + supervised step |
| 16 | warm_entry59 | entry59 @59 (warm start) | 120 | Phase4-FastV65 | critic warm-up, then PPO |
| 17 | own2 | warm_entry59 @119 | 81 | Phase4-FastV65 | PPO |
| 18 | stab2 | own2 @200 (warm start) | 251 | Phase4-Stab2 | PPO |
| 19 | arm10 | stab2 @250 (warm start) | 151 | Phase4-Arm10 | PPO + masked sprint anchor |
| 20 | arm11 | arm10 @150 (warm start) | 151 | Phase4-Arm11 | same |
| 21 | arm12 | arm11 @150 (warm start) | 51 | Phase4-Arm12 | same |
| 22 | arm15 | arm12 @50 | 149 | Phase4-Arm15 | same |
| 23 | arm15b | arm15 @199 | 51 | Phase4-Arm15b | same |
| 24 | arm16b | arm15b @250 | 99 | Phase4-Arm16b | same |
| 25 | arm20d | arm16b @349 | 21 | Phase4-Arm20d | same + standing BC |
| 26 | arm20g | arm20d @370 | 25 | Phase4-Arm20g | same + second anchor |
| 27 | w2a | arm20g @395 | 74 | Phase4-Arm21W2A | BC + DAgger, no PPO |
| 28 | w3a | w2a @469 | 59 | Phase4-Arm21W3A | BC + DAgger, no PPO |
| 29 | w3b | w3a @528 | 59 | Phase4-Arm21W3A | BC + DAgger, no PPO |
| 30 | ys3 | w3b @587 | 33 | Phase4-Arm21YS | BC + DAgger + PPO |
| 31 | a1d | ys3 @620 | 230 | Phase4-ObjA1 | BC + DAgger, no PPO |
| 32 | a1e | a1d @850 | 69 | Phase4-ObjA1 | BC + DAgger, no PPO |
| 33 | b1a | a1e @919 | 39 | Phase4-ObjB1 | PPO (joint BC weight 0) |
| 34 | b1c | b1a @958 | 69 | Phase4-ObjB1c | PPO + BC hold |
| 35 | b1d | b1c @1027 | 49 | Phase4-ObjB1c | PPO + BC hold |
| 36 | d2a | b1d @1076 | 99 | Phase4-ObjD2 | PPO + command-gated BC holds |
| 37 | d2b | d2a @1175 | 65 | Phase4-ObjD2 | same |
| 38 | d2f | d2b @1240 | 159 | Phase4-ObjD2 | same |
| 39 | d2g | d2f @1399 | 129 | Phase4-ObjD2 | same |
| 40 | e2 | d2g @1528 | 159 | Phase4-ObjD2 | same + motor-limit labels |
| 41 | e3 | e2 @1687 | 159 | Phase4-ObjD2 | same |
| 42 | e5 | e3 @1846 | 94 | Phase4-ObjD2 | same |
| 43 | e6 | e5 @1940 | 60 | Phase4-ObjD2 | same |
| 44 | p1 | e6 @2000 | 80 | Phase4-ObjD2 | PPO + copy of a rule teacher |
| 45 | p2 | p1 @2080 | 80 | Phase4-ObjD2 | same |
| 46 | s3b | p2 @2160 | 100 | Phase4-ObjD2 | same, copy weight 1000 |
| 47 | s3d | s3b @2260 | 10 | Phase4-ObjD2 | same |
| 48 | m3 | s3d @2270 | 110 | Phase4-ObjD2 | same |
| 49 | m5 | m3 @2380 | 40 | Phase4-ObjD2 | same |
| 50 | m11 | m5 @2420 | 79 | Phase4-ObjD2 | same |
| 51 | m12 | m11 @2499 | 241 | Phase4-ObjD2 | same |
| 52 | m13 | m12 @2740 | 240 | Phase4-ObjD2 | same |
| 53 | m14 | m13 @2980 | 309 | Phase4-ObjD2 | same |
| 54 | m15 | m14 @3289 | 309 | Phase4-ObjD2 | same |
| 55 | m16f | m15 @3598 | 309 | Phase4-ObjD2 | same |
| 56 | m16g | m16f @3907 | 199 | Phase4-ObjD2 | same |
| 57 | m17a | m16g @4106 | 309 | Phase4-ObjD2 | same (+ `XT_D2_OBS_TOP`) |
| 58 | m18v | m17a @4415 | 309 | Phase4-ObjD2 | same (+ slope rows pinned) |
| 59 | m20b | m18v @4724 | 309 | Phase4-ObjD2 | same |
| 60 | m22 | m20b @5033 | 309 | Phase4-ObjD2 | same (+ drifting action delay) |
| 61 | m25 | m22 @5342 | 309 | Phase4-ObjD2 | same (+ wheel limit W 33-35) |
| 62 | m26 | m25 @5651 | 349 | Phase4-ObjD2 | same |
| - | ww1 (side run, not a parent: base gait of the stage 63-66 teachers) | m22 @5342 | 158 (5500 used; run ended at 5651) | Phase4-WheelW | `WheelTrackBCPPO` (copy of m22, teacher shown wheel speeds x 40 / W) |
| 63 | m32 | m26 @6000 | 100 | Phase4-ObjD2 | same (+ knee hinges, calf-hip termination, gap floors) |
| 64 | m34 | m32 @6100 | 299 | Phase4-ObjD2 | same |
| 65 | m35 | m34 @6399 | 299 | Phase4-ObjD2 | same (+ teacher rows on climbs and mild rough) |
| 66 | m36b | m35 @6698 | 299 | Phase4-ObjD2 | same (+ teacher rows on all unloaded rough) |
| 67 | m38 | m36b @6997 | 299 | Phase4-ObjD2 | same (+ front-thigh offset teacher, chosen by SSD) |
| 68 | m38a | m38 @7296 | 299 | Phase4-ObjD2 | same (+ knee-fold floor teacher, chosen by SSD round 2) |

Three parents differ from the older development record and are corrected here from the run logs and settings:
stage 07 resumed from 7800 (its first saved checkpoint is 7900); stage 38 (d2f) started from d2b @1240; stage 43
(e6) started from e5 @1940, while d2g @1528 was only its BC hold target.

Speeds below are measured in xTerra's MuJoCo evaluator driver or in the team's scenario evaluator built on it.
"Peak" is the largest instantaneous forward speed of the trunk in a run (what the leaderboard reports); "held" is
a steady-state mean. Results are given as recorded at the time of each stage, with the motor law used then.

---

## 1. Changes that apply to all stages

### 1.1 Fixes to xTerra's tooling

- `sim2sim` crashed on every run without `--analyze`; `--actuator-report` crashed; the trace's `min_wheel_z`
  looked up body names that do not exist; the offscreen framebuffer was fixed at 960 x 540. All fixed.
- Windows: `MUJOCO_GL=egl` is no longer forced on Windows (MuJoCo rejects it); cp1252 crashes on piped output were
  removed; all script file I/O is explicit UTF-8.
- `train_hs_dhav1w.sh`: `setsid` fallback for Git Bash; stdout-log and TensorBoard paths match where `train.py`
  writes; the default task became our Phase2 task.
- Play and evaluation episodes were cut to 14 s (the training episode length was applied in play mode). Fixed.
- `--resume` reset the speed curriculum. Terrain levels, columns and curriculum state are now saved in every
  checkpoint and restored on resume.

### 1.2 Policy model, export and deploy contract

- **Velocity estimator inside the actor** (Zhou, Liu & Wang, IROS 2025). `v_hat = Estimator(o[18:342])`, an MLP
  324 -> 256 -> 128 -> 3 (ELU) on the actor's own 6-frame history of gyro, gravity, joint positions, joint
  velocities and last actions (the command terms are sliced out). The actor is MLP 363 -> 512 -> 256 -> 128 -> 16
  on `[o, stopgrad(v_hat)]`. The estimator is trained by MSE to the true body velocity, with its own Adam, on the
  same rollouts as PPO. The deploy input is unchanged: one 360-d vector in, 16 actions out. Code:
  `xterra_loco/mjlab/rl/estimator.py` (`EstimatorMLPModel`, `EstimatorPPO`).
- **Mirror-symmetric actor** from stage 06 on (`actor.mirror: true` in `agent.yaml`):
  `mu(s) = 0.5 [f(s) + M_a f(M_s s)]`, with `M_s` / `M_a` the left-right mirror maps of observation and action.
  The maps are built from the fixed observation layout and are not saved, so checkpoints load with or without it.
- **Submission format: TorchScript.** xTerra's loader rebuilds only a plain MLP from `actor_state_dict` and fails
  on a 363-wide first layer; the same loader accepts a TorchScript file as it is. The runner writes
  `model_<N>_jit.pt` next to every `model_<N>.pt` (estimator, mirror and slices included), checked bit-identical to
  the training-time forward. `scripts/export_policy_jit.py` exports an older checkpoint. `load_checkpoint` matches
  `model_\d+\.pt` only, so a resume never picks up a `_jit` file.
- **`deploy.yaml` keeps xTerra's schema.** `deploy/mjlab_writer.py` is unchanged except for opening the file as
  UTF-8 and, from stage 09 on, writing the trained forward envelope into `twist_command.lin_vel_x` (it used to
  write the curriculum's starting box). Gains, actuator
  values, action scales and the observation list were never changed in any `deploy.yaml`. The only hand edits to a
  shipped `deploy.yaml` were command limits: the forward limit, and from `m13` the lateral limit (+-0.5 -> +-1.0).
  The submitted `deploy.yaml` of m17a was the one submitted with m13 and m14 (forward limit 7.0, lateral +-1.0). The
  submitted `deploy.yaml` of m36b, m38 and m38a has forward limit 7.0 and lateral +-0.5; it is the file used in every
  m36b, m38 and m38a test (md5 b3ab10a6..., the same as for m26, m34 and m35).

### 1.3 Runner and training algorithm

- `train.py --resume_from <ckpt>`: full resume from any path. `--warm_start <ckpt>`: actor and critic weights
  only; optimiser, counter and curricula start fresh.
- Non-finite observations from a physics blow-up in one environment are replaced (NaN -> 0, inf -> +-100),
  counted in `Metrics/nonfinite_obs_envs`, and that environment is reset (added at stage 05, after rsl-rl's NaN
  check stopped a run).
- **Std unfreeze** (from stage 09): rsl-rl builds the action distribution from `std_param.clamp(*std_range)`, so a
  std entry above the cap gets no gradient. On load, every entry above the run's cap is moved to 0.9 x cap and its
  Adam moments are zeroed (`rl/std_unfreeze.py`).
- When a resume changes the number of terrain columns, every environment keeps its level and its column is
  re-drawn by the new proportions (`resample_terrain_types`).
- **Estimator order** (22-23 Nov, stages 16-17): the estimator used to be trained before PPO, so its drift counted
  as policy change and pinned the adaptive learning rate at its floor. PPO now runs first; the old order is kept
  behind `--estimator_before_ppo`.
- **Critic warm-up** (`--actor_freeze_updates`, after PIRLNav): after a warm start into a changed task only the
  critic learns for the first updates; the estimator is frozen and the learning rate pinned.
- **Masked anchor** (from stage 19): after each PPO update, one pass of a separate Adam (LR 1e-5) pulls the actor
  mean toward a frozen copy of the policy at the start of the run, on masked transitions only (unloaded, no
  payload or pushes, commanded at 4 m/s or more, within 1 m of the flat column's centre line). Later stages add a standing BC pass and a second masked anchor (stages 25-26).
- **Distillation and joint BC classes** (`rl/relabel_bc.py`, `rl/joint_bc.py`), used from stage 27 on:
  `RelabelBCPPO`, `PostureBCPPO`, `StepTurnBCPPO`, `KneeGuardBCPPO` (BC + DAgger, no PPO step), `JointBCPPO`
  (`L = L_PPO + lambda L_BC` in one Adam step) and `TrackBCPPO` (joint PPO + BC with holds and teacher labels chosen
  by the command in the newest observation frame). They are described at the stage that first used them.

### 1.4 Matching the evaluator's physics

- **Self-collisions in training** (from stage 04). The training robot had `conaffinity=0`, so its own geoms never
  collided, while the MJCF that sim2sim and xTerra's evaluator load does collide them. Stage 04 trains with
  self-collisions on; a `self_contact` sensor covers every leg subtree.
- **Evaluator wheel contact** (from stage 08). Training built the wheels with condim 3 and friction 0.6; the
  evaluator's MJCF uses condim-6 wheels (friction 0.8 / 0.02 / 0.01, i.e. torsional and rolling friction) and
  solimp 0.001. On flat ground at 5 m/s this alone took checkpoint 9799 from 5.79 m/s to 4.65 m/s. Every task from
  `Phase3-Sprint` on uses `EVAL_COLLISION`, which reproduces the MJCF contact settings geom by geom.

### 1.5 Motor laws

| hip / thigh joint speed | official linear law (`dhav1w_constants`) | measured dyno curve (organisers, 21 Nov) |
|---|---|---|
| 0 rad/s | 40 N m | 38.7 N m |
| 9.9 rad/s | 19.2 N m | 38.7 N m |
| 12 rad/s | 14.8 N m | ~34 N m |
| zero torque at | 19.03 rad/s | 24.3 rad/s |

- The measured curve is implemented as `tau = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2)` (motor side), the knee
  with twice the torque at half the speed.
- **In training:** from stage 16 (task family Phase4-M / FastV65) each reset draws the linear law or the measured
  curve (50 / 50), with per-joint offsets, a braking scale and derating near joint limits on part of the robots.
  From stage 19 on every environment runs the exact nominal measured curve.
- **Braking.** Until 28 Nov the leg motors could brake at the torque plateau at any speed. The organisers then
  stated that the braking limit is the motoring curve flipped. With it, a joint past its no-load speed (24.3 rad/s
  at the motor, 12.2 rad/s at the knee) has no torque in either direction. `scripts/_actuator.py` now defaults to
  the measured curve with flipped braking (`--leg-curve measured`, `--leg-brake mirror`; `--leg-curve linear` and
  `--leg-brake plateau` restore the old laws). In training, 75 % of the environments use flipped braking from stage
  48 (`m3`) on (`XT_M2_MIRROR=0.75`).
- Team motor rules (set on 26 Nov, trained for from stage 40 on): requested torque at 95 % or more of the
  torque-speed limit for at most 35 % of a run, per motor; wheels at most 40 rad/s. Gains and actuator values are
  never changed.

### 1.6 Evaluation tools added

- `scripts/test_suite_dhav1w.py`: sim2sim scenario suite (flat, turn at speed, 250 N push, bumps, stairs, drops,
  with and without 10 kg), with `--vx` sweeps.
- `scripts/soup_checkpoints.py`: weighted mean of checkpoints of one lineage (stage 12).
- A team scenario evaluator built on xTerra's MuJoCo driver (with `scripts/_actuator.py` and
  `scripts/_contacts.py`; any robot-robot contact at any physics step counts as a failure) was used for the
  46-case and later 93-case batteries, the 100 m dash, obstacle groups, pushes, action delay and payload cases.
  `scripts/eval_policy_dhav1w.py` gives the per-command table of the model card. From 24 Nov development decisions used sensor noise and several paired seeds, because
  single noise-free runs of the launch proved too sensitive to small differences.

---

## 2. Stages

### Phase2 task: the first trained policy

The new task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase2` (`phase2_env_cfg.py`,
`rl_cfg.dhav1w_phase2_ppo_runner_cfg`) holds every change from xTerra's baseline task `...-Phase1`
(`phase1_env_cfg.py` + `phase1_highspeed_env_cfg.py`). The baseline task is left as it was and is not a parent.

#### 01_p2_run1: Phase2 from scratch

- **Parent:** none (scratch). **Task:** Phase2. **Updates:** 1000. `env.yaml` records 1536 environments.
- **Architecture and PPO:** velocity estimator in the actor (section 1.2). `entropy_coef` 0.01 -> 0.005; action
  std cap 4.0 -> 0.6 (the wheel std had grown past 1.0, i.e. +-5 rad/s of target noise). Other PPO settings as in
  the baseline (LR 1e-3 adaptive, gamma 0.99, lambda 0.95, clip 0.2, 24 steps, 5 epochs, 8 minibatches).
- **Speed curriculum** (`speed_from_tracking`): the baseline raised the forward cap with the mean terrain level,
  which never neared the top. Ours raises the cap by 0.1 m/s when, over a window of at least 200 episodes and 50,000
  at-cap steps on flat-spawned robots (after 1 s of settling per command), the relative error is below 20 % or the
  absolute error below 0.15 m/s and falls below 8 %; it lowers it on large errors or more than 20 % falls. Cap range
  0.5 to 4.0 m/s.
- **Terrain curriculum** (`terrain_levels_tracking`): promote when the robot did not fall and covered at least 90 %
  of a commanded displacement of at least 4 m; demote on a fall or below 40 %. The baseline's rule measured
  command luck (net displacement of random command segments).
- **Termination:** `fell_over` at 70 deg roll or pitch added back (the hardware cutoff).
- **Episodes and commands:** 30 s episodes (was 14), twist resampled every 4.5 s (was 7), lateral +-0.5 m/s (was
  +-1.0), 30 % heading-controlled (was 50 %), a 10 % probe lane just above the cap (never scored), a 15 %
  axis-only lane (pure yaw or pure lateral), base-pose command pinned to nominal.
- **Rewards:** forward tracking kernels sized for the 4 m/s ceiling (`std_max` 0.40 -> 1.60); yaw and lateral
  kernels widened and linear terms added (yaw was never learned: a robot that did not turn scored about
  exp(-16)); base height measured as clearance above the terrain (it was charging the robot for terrain
  elevation).
- **Terrain and randomisation:** the 2 m drop column replaced by discrete obstacles 2 to 10 cm; pushes every 5 to
  10 s (was 1 to 3 s); wheel friction 0.25 to 1.5 (was 0.04 to 1.5).

#### 02_p2_run5: Phase2 continued

- **Parent:** p2_run1 @1000. `p2_run2` is a warm start (counter reset to 0); its log does not name the parent, and
  p2_run1 @1000 is the only earlier checkpoint. `p2_run3`, `p2_run4` and `p2_run5` resume at 100, 600 and 900.
  **Task:** Phase2, unchanged. **Updates:** 100 + 500 + 300 + 2600; end checkpoint 3500. `env.yaml` records 3072
  environments.
- **Result:** `model_3500` reaches about 3.55 m/s top speed in sim2sim.

### Phase3 task: stages 1 to 5

`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3` (`phase3_env_cfg.py`, `rl_cfg.dhav1w_phase3_ppo_runner_cfg`) builds
on Phase2. Stages are cumulative and chosen with `XT_STAGE`. Observation and action widths do not change, so each
stage resumes from the previous one. The stage code has moved since these runs (see section 3).

#### 03_p3_s1d: Stage 1, cheap fixes, PS envelope, energy

- **Parent:** p2_run5 @3500 (the counter continues). **Task:** Phase3, `XT_STAGE=1`. **Updates:** 799 over four run
  folders (`p3_s1` ... `p3_s1d`).
- **Overshoot:** `directional_progress` pays at most 1.05 |cmd| (it paid up to 4 m/s whatever the command).
- **Energy:** `mechanical_cot`, sum of positive joint power over (m g max(|v_cmd|, 0.5)), weight -0.05.
- **Wheel scrub:** `wheel_slip`, sideways axle velocity only, -0.05. The first runs of this stage used the parity
  `feet_slide` (it charged driving fast; replaced after 200 iterations) and then a full-slip form with energy -0.1;
  that removed the leg-assisted gait (3.69 -> 3.08 m/s), so the final recipe charges only sideways scrub and halves
  the energy weight.
- **Added parity terms:** `joint_torque_rate_l2` (-5e-8), `joint_pos_limits` (legs, -1.0). Yaw kernel std back to
  `clip(0.4 |cmd|, 0.1, 0.5)`; axis-only lane down to 10 % of the axis cap.
- **PS envelope:** push kick +-0.8 m/s; payload COM +-0.07 m in x/y and -0.03 to +0.14 m in z.
- **Speed gate:** raising also needs an absolute at-cap error below 0.35 m/s; the cap drops while it is above
  0.50 m/s (at 4 m/s a 15 % relative error had passed while 0.6 m/s short).

#### 04_p3_s2: Stage 2, stairs, PS push, energy bonus, contacts

- **Parent:** p3_s1d @4299. **Task:** Phase3, `XT_STAGE=2`. **Updates:** about 1500 over seven resumed run folders.
  `env.yaml` records 2048 environments.
- **Stairs column** (`terrains/stair_hills.py`): concentric box staircases over the whole tile, 1 to 4 risers of 1 to
  11 cm by level, 20 % of the robots, commands capped at 1.5 m/s there. The column count changes 5 -> 6, so terrain
  levels restart at 0.
- **Energy bonus** replaces the linear penalty: `K_track * exp(-CoT / 0.4)`, +0.5, with CoT from absolute power
  (as xTerra's evaluator computes it). The linear penalty could always be lowered by going slower (3.55 -> 3.08 m/s);
  the bonus is multiplied by tracking quality.
- **Stepping terms:** `lift_limb_on_face` +0.5 (wider trigger), `body_lift_when_stalled` +0.25, `wheel_stumble`
  -0.5, `leg_terrain_contact` -1.0, `self_collision` -1.0 with self-collisions switched on (section 1.4).
- **PS push as a force:** 150 to 250 N in a random horizontal direction for 0.1 s every 5 to 10 s.
- **Payload** drawn once per episode (was re-drawn every 4 to 6 s).
- **Exploration** (after the first run of this stage, updates 4300 to 4694, where entropy and leg std kept rising): `entropy_coef` 0.005 -> 0.003, std cap 0.6 -> 0.5,
  push maximum 300 -> 250 N.
- A first Stage 2 variant (curbs 2 m apart, per-terrain wheel friction and a wheel command delay) was trained and
  discarded; it is not a parent.
- **Result:** `model_5800` climbs 12 steps of 8 cm with 35 cm treads, but by a nose-up hop, and stalls at 10 cm.

#### 05_p3_s3: Stage 3, stair stepping

- **Parent:** p3_s2 @5800. **Task:** Phase3, `XT_STAGE=3`. **Updates:** 1500, 2048 environments.
- **Why:** under the Stage 2 rewards pushing on a riser and hopping were the optimum.
- **Riser flag** (training only): a wheel with horizontal-dominant contact force while the robot is stalled is
  flagged; one wheel per pair is eligible at a time. Terms gated by it: `riser_lift` +1.0 (eligible wheel in
  swing), `riser_push` -1.0 (pressing on a riser without lifting), `pair_double_lift` -1.0 (the hop),
  `terrain_rise` +3.0 (ground under the base rising, hop-proof), `heading_hold` -0.5 on straight commands;
  `body_lift_when_stalled` removed. While flagged, swing and posture penalties are relaxed.
- **Stairs:** risers 5 to 12 cm, treads 0.40 -> 0.20 m by level, promotion at 50 % of the commanded displacement,
  commands 1.0 m/s and 0.3 rad/s there.
- **Runner:** the non-finite observation guard (section 1.3).
- **Result:** stairs column level 10.0 -> 12.6, stairs falls 0.17 -> 0.085, speed cap 3.5 -> 4.0 m/s. In sim2sim
  all 20 steps of 8 and 10 cm stairs, with and without 10 kg. Regression: a left yaw drift of +0.086 rad/s on a
  straight 3 m/s command.

#### 06_p3_s4m: Stage 4, yaw robustness with a mirror-symmetric actor

- **Parent:** p3_s3 @7299. **Task:** Phase3, `XT_STAGE=4`. **Updates:** 501 (the run went 7300 to 7898; 7800 is
  used).
- **Why:** model_7299 turned left at +0.086 rad/s on a straight command in MuJoCo (14.6 m sideways over 31 m), from a
  lopsided rear stance. A first attempt with a +-4 N m yaw-moment randomisation and a symmetry penalty did not fix
  it and was discarded.
- **Changes:** mirror-symmetric actor (section 1.2); `constant_yaw_moment`, per episode tau_z ~ U(-1.5, 1.5) N m on
  the base (0 in 30 % of robots), so the policy learns to null real asymmetry; `stance_symmetry` penalty removed.
- **Result:** drift at 3 m/s over 12 s (0 / 10 kg): 7800 -0.1 / +0.4 m (model_7299: 14.6 m). 7800 climbs 8 of 8
  stair runs and finishes the obstacle course without payload; 3.68 m/s at a 4.0 command.

#### 07_p3_s5bb: Stage 5, speed by leg propulsion and the sprint lane

- **Parent:** p3_s4m @7800 (first saved checkpoint 7900). **Task:** Phase3, `XT_STAGE=5`. **Updates:** 1999.
- **Why:** past about 3.9 m/s the robot cannot roll faster. A grounded wheel above 45 rad/s is forced to brake
  (the DC motor ceiling goes negative past the no-load speed) and a free wheel transmits only tau / R. The legs
  have to propel. A first Stage 5 run only raised the speed-exam ceiling to 6 m/s; the exam never passed 4.2 m/s,
  so the policy never saw a fast command. This stage adds a sprint lane.
- **Changes (recorded `env.yaml`):** sprint lane: 70 % of the eligible flat and rough robots get a straight command
  of 3.5 to 6.0 m/s whatever the cap, never certified; terrain mix flat 0.30, rough 0.20 (capped 4.5 m/s), slopes
  0.05 + 0.05, obstacles 0.20, stairs 0.20; forward kernels and `directional_progress` sized for 6 m/s. A speed
  gate `g` (3.2 -> 4.2 m/s on the command) relaxes the terms that charged a stride (joint position penalty,
  wheel air dwell and contact cycles off, vertical and angular body rate, orientation, height, action rate,
  smoothness, energy bonus). New terms: `sprint_speed` +1.0 per m/s above 3.0 on sprint commands,
  `stance_retraction` +0.5 g (body outruns the stance axles), `wheel_air_time` +0.3 g, `bound_gait` +0.25 g,
  `wheel_overspeed` -0.005 per rad/s above 44.
- **Result:** on xTerra's evaluator at a 5 m/s command, 100 m in 22.50 s (4.65 m/s steady); each wheel is airborne
  65 % of the time. With the training wheel contact (condim 3) the same policy runs 5.79 m/s, which led to
  section 1.4.

### Phase3-Sprint, Course and Turn

From here every task has its own config file in `tasks/velocity/config/dhav1w/`, each building on the previous
one, all registered at stage 5 whatever `XT_STAGE` says.

#### 08_p3_sprint: the evaluator's wheels and a re-weighted sprint

- **Parent:** p3_s5bb @9799 (full resume). **Task:** `Phase3-Sprint` (`phase3_sprint_env_cfg.py`). **Updates:** 801
  (the run went to 11798; 10600 is used).
- **Changes:** evaluator wheel contact (section 1.4); speed gate 3.0 -> 3.5 m/s (a 3.5 command was 30 % gated);
  `soft_landing` capped at 300 N with fade 0.8; ground-force reference 100 -> 250 N; `action_rate` and
  `smoothness` fade 0.8; `sprint_speed` 1.0 -> 2.0; `wheel_air_time` 1.0, only past 0.05 s of air; new
  `wheel_brake` -1e-3 x |F| x skid speed (friction power lost to skidding wheels); speed-exam raise gates loosened
  (falls 0.15, absolute error 0.50).
- **Why:** a fine-tune on the evaluator's wheels alone plateaued: touch-priced penalties outweighed the speed
  rewards about 3 to 1.
- **Checkpoint choice:** 10600 by several metrics, not dash time alone:

| checkpoint | 100 m dash, cmd 5 | 8 cm stairs falls | 10 cm stairs falls | course runs |
|---|---|---|---|---|
| 9799 | 22.50 s | 0 / 6 | 1 / 6 | corridor / corridor / stairs |
| **10600** | **20.83 s** | **0 / 6** | 1 / 6 | corridor / corridor / corridor |
| 11000 | 20.60 s | 3 / 6 | 1 / 6 | corridor / blocks / corridor |

#### 09_p3_sprint2: lower exploration, std unfreeze

- **Parent:** p3_sprint @10600. **Task:** `Phase3-Sprint2` (`phase3_sprint2_env_cfg.py` + `phase3_sprint2_rl_cfg.py`).
  **Updates:** 1200 (run to 12099; 11800 is used).
- **Changes:** speed exam demotes only above 0.70 m/s absolute error (hysteresis 0.50 to 0.70); `entropy_coef`
  0.003 -> 0.001; std cap 0.5 -> 0.4; std unfreeze at load (section 1.3: 9 std entries moved under the cap).
  `deploy.yaml` now records the trained forward envelope ([-1, 6]). Rewards unchanged.
- **Result:** 11800: 100 m in 20.13 s (5.27 m/s), 0 / 0 falls on 8 and 10 cm stairs probes; its course runs at
  3 and 5 m/s were worse than 10600's.

#### 10_p3_course: slow down by itself on hard tiles (Course Run 2)

- **Parent:** p3_sprint2 @11800. **Task:** `Phase3-Course` (`phase3_course_env_cfg.py`). **Updates:** 3000; 13500 and
  14799 are both used (by the soup and by stage 11).
- **Why:** at a 5 m/s course command the sprint checkpoints hit blocks at 2.4 to 3.3 m/s and stairs at 1.7 to 2.7
  m/s, beyond what they were trained for, and above 3.5 m/s the smoothness and posture penalties were cut on every
  terrain.
- **Changes:** the reward TARGET (not the observed command) is capped by the column of the tile under the robot:
  stairs 1.0, obstacles 1.5, rough 4.5 m/s. A read-only command term `twist_target` exposes it and every reward
  reads it. Capped steps leave the speed exam and the sprint metric. The caps rise by 0.25 m/s per evaluation
  when a column's falls per exposure stay close to flat's and the robots cover at least 80 % of the target
  displacement (60 % on stairs); they drop when falls rise (`TileExam`, `terrain_target_caps_from_falls`). The
  sprint lane also runs on obstacles and stairs; obstacles 2 to 20 cm.
- A first Course run had four defects (NaN progress, caps by spawn tile, capped steps in the exam, one column
  blocking all) and was discarded; this stage is the corrected run.
- **Result:** stairs cap stayed 1.0 (hazard 2.16 -> 0.46), obstacles 1.5 -> 2.0 -> 1.5, rough 4.75.

| | 11800 | 13500 | **14799** |
|---|---|---|---|
| 100 m dash | 20.13 s | 19.58 s | **19.46 s** |
| suite | 20 / 22 | 19 / 22 | 20 / 22 (only the 2 m drop fails) |
| stairs probe falls | 8 / 18 | 5 / 18 | **0 / 18** |

Every finalist stopped at the course's corridor at commands of 2 m/s or more.

#### 11_p3_turn: slow to turn, turns at speed, side pushes (Turn Run 3)

- **Parent:** p3_course @14799. **Task:** `Phase3-Turn` (`phase3_turn_env_cfg.py`). **Updates:** 2201 (run to 17798;
  17000 is used).
- **Why:** the corridor needs a 90 deg turn at 2 to 3 m/s with yaw capped at 1 rad/s, and the course push rolled
  14799 to -43 deg.
- **Changes:** the target planar speed is capped at `1.0 / |wz_cmd|` (a 1.0 m/s^2 turn budget, the tighter of this
  and the terrain cap wins); 35 % of sprint robots get wz = +-U(0, 1) rad/s; `sprint_speed` multiplied by a yaw
  tracking kernel on turning commands; pushes 150 to 250 N for 0.10 to 0.15 s, half of them straight to the side.
- **Result:** yaw tracking up, `fell_over` -47 %, obstacle cap 1.5 -> 2.0. 17000: 100 m in 19.44 s, suite 19 / 22,
  stairs probes 1 / 18; the corridor alone is finished at 1.5 and 2.0 m/s. No checkpoint passed the whole gate.

#### 12_p3_soup: checkpoint soup

- **Parents:** p3_course @13500, @14799 and p3_turn @17000. **Method:** equal-weight mean of actor and critic
  weights (`scripts/soup_checkpoints.py`): one network of the same size, not an ensemble. **Updates:** 0.
- **Why:** 13500 has the faster cruise, 14799 the faster start; their mean has both.
- **Result:** 100 m in 18.25 s (5.48 m/s), top 6.07 m/s; suite 20 / 22 (2 m drop fails); falls in the course's
  corridor at commands 3 and 5. It was submitted; on the scoreboard of 13 Nov it was not ranked: it fell and
  self-collided in at least one of xTerra's hidden scenarios.

### Phase4: one velocity tracker

#### 13_p4_track: one tracker on the PS terrain, cap 6 -> 9 m/s earned

- **Parent:** p3_soup (warm start, counter reset). **Task:** `Phase4-Track` (`phase4_track_env_cfg.py`).
  **Updates:** 4000. End checkpoint 3999 in `checkpoints/13_p4_track/`.
- **Why:** the soup did not track commands above 3 m/s (a 3.5 command gave 5.27 m/s): `sprint_speed` paid raw
  speed from 3.0 to 6.0 m/s for any command of 3.5 or more. 6 m/s was our own ceiling. The organisers' answers
  described the test as a sprint with a short uneven section, no stairs, and one fall or one self-collision fails
  the run.
- **Changes** (on top of an unrun `Phase3-Safe` config, from which it keeps "any self-contact ends the episode"
  and 30 % of payload robots at the COM envelope's corners):

| | before | Track |
|---|---|---|
| terrain | flat, rough, slopes, obstacles to 20 cm, stairs, bars, drop | flat 0.40, rough to 10 cm 0.25, obstacles 2 to 10 cm 0.25, slopes to 15 deg 0.05 + 0.05 |
| fast commands | sprint lane 3.5 to 6.0, exam cap 3.6 | one lane, uniform up to the cap; cap 6.0 -> 9.0 |
| cap rises when | abs err < 0.50 m/s, falls < 15 % | at-cap err < 5 % and < 0.30 m/s, terminations < 5 % |
| forward tracking | std 0.4 abs(cmd) | std clip(0.2 abs(cmd), 0.25, 1.8), linear term over 9 m/s |
| speed and flight pay | `sprint_speed` 2.0, `wheel_air_time` 1.0 | removed |
| `stance_retraction` | any sweep up to 2 m/s | at most the sweep the command needs |
| stair terms | present | removed |
| wheels near each other | - | `wheel_clearance` -1 from 0.26 m between axles |
| lateral command at speed | any | none from 3.0 m/s forward |
| yaw budget on the target | 1.0 m/s^2 | 2.0 m/s^2 |

- **Result (model_3000, the latest local checkpoint of this run):** it tracks the command (3.5 -> 3.50, 4 -> 4.38,
  5 -> 4.79, 6 -> 4.87 m/s); 100 m in 21.7 s. The fast gait was lost in the first 1000 updates and partly relearned
  from about 1070. 46-scenario battery: no 70 deg fall, self-contact in two scenarios (soup: six).

#### 14_p4_track2: leaving the world is not a fall; same-side wheels kept apart

- **Parent:** p4_track @3999 (full resume). **Task:** `Phase4-Track2` (`phase4_track2_env_cfg.py`). **Updates:** 1501
  to checkpoint 5500 (the parent of the main line) and 2999 to checkpoint 6998 (the sideways donor of stages 52 and
  53).
- **Why (probe of Track's training endings):** about half of the "falls" were robots driving off the 50 m apron;
  self-contacts were mostly the front and rear wheel of one side passing 0.12 m apart in the 4.9 m/s gait.
- **Changes:** within 2 m of the apron's edge the episode ends as a time-out, not a fall (training only);
  `wheel_clearance_fore_aft` -2 per side from 0.38 m between axles; obstacle heights 5 to 12 cm (were 2 to 10).
  Everything else is Track's.
- **Result:** no result section was written for this run. Checkpoints 5500 and 6998 are the ones used later.

#### 15_entry59: imitation of recorded fast actions (separate code line)

- **Parent:** p4_track2 @5500 (warm start, counter reset). **Task:** a "Phase 7 course entry" task on a separate
  code line (algorithm `EntryPPO`, 64 environments); its code is not part of this repository. **Updates:** 60.
- **Method:** 60 PPO updates; each update also took one supervised step toward fixed, recorded launch and
  fast-trot actions, limited so that the 95th-percentile action change on 256 live states stays at or below 0.02
  (imitation then relaxation, Jin et al. 2022; supervision on the learner's own states, Ross et al. 2011).
- **Result:** 100 m at command 5: 21.34 -> 18.80 s.

#### 16_warm_entry59: critic warm-up

- **Parent:** entry59 @59 (warm start, counter reset). **Task:** `Phase4-FastV65` (`phase4_fast_env_cfg.py`).
  **Updates:** 120, the first 50 critic-only, LR 1e-4 adaptive, 192 environments.
- **Why:** every earlier warm start into a changed task had lost its gait within 5 to 15 updates.
- **Task FastV65** = `Phase4-MPen` (Track2 plus both leg motor laws, derating, exact 10 kg whole-robot payload cases
  on 10 % of resets, limb contacts as a -2 penalty per contact group instead of an ending) plus: half of the flat
  starts dash for the whole episode at 5.5 to 6.5 m/s; `wheel_brake` replaced by `wheel_brake_abs_spin` (-0.001; rim
  speed includes the leg sweep); ground-force tax -2e-5 -> -5e-6; base-height relaxation 0.5 -> 0.9 at speed;
  joint torques x0.2 at speed; `motor_operating_region` -0.5 (stay inside the torque-speed envelope of the current
  law); `touchdown_rim_match` -1.
- Lesson recorded: thawing the actor at LR 1e-4 on a fresh optimiser moved the policy by KL 0.93 in one update; later
  thaws use 1e-5.

#### 17_own2: FastV65 speed

- **Parent:** warm_entry59 @119 (full resume). **Task:** `Phase4-FastV65`. **Updates:** 81, 192 environments.
- **Result:** checkpoint 200: 100 m from standing 18.04 s on the linear law (5.98 held, 6.10 peak) and 17.42 s on the
  measured curve (6.26 held, 6.38 peak); 46-case battery 45 / 46 (self-contact in `steps_fast`); 10 kg with the COM
  7 cm forward falls. Faster dash bands (6.0 to 7.0) and a doubled progress reward did not help.

#### 18_stab2: stability on the PS envelope

- **Parent:** own2 @200 (warm start, counter reset). **Task:** `Phase4-Stab2` (`phase4_stab_env_cfg.py`).
  **Updates:** 251, 192 environments, LR 1e-5 adaptive, 50 critic-only updates with the estimator frozen.
- **Why:** own2 had never trained on the PS envelope: robots spawned near row 0, nothing met an obstacle at speed,
  and the PS payload was on 10 % of resets. It failed 7 of 32 PS-style cases.
- **Changes:** terrain columns reordered (obstacles | flat | rough | slopes) so flat borders both hazards; robots
  start on all 20 rows; 25 % of obstacle resets redrawn to rows 14 to 19; 50 % of flat resets aimed to cross into a
  hazard after 15, 25 or 40 m; PS payload on 75 % of resets (50 % the nine exact 10 kg cases, 25 % uniform 10 to
  12 kg at z +7 to +14 cm); `straight_course_error` -0.35; limb-contact penalty x2; shoves exactly 250 N x 0.1 s to
  the side.
- **Result:** checkpoint 250: 100 m 18.58 s (linear) / 17.84 s (measured), 5.80 / 6.15 m/s held; battery 46 / 46 at
  caps 6.0 and 5.5. Training checkpoints 100 to 300 were best; later ones slowed. Checkpoint sizes change from
  10.18 MB here to 10.25 MB at stage 19 (the critic grew); only a warm start crosses that boundary.

### Phase4 "arms": measured motor law, sprint anchor, terrain, payload, posture

All arms train on the measured leg curve (exact nominal motor on every robot), 4096 environments, 48 steps per
update, fixed PPO LR 3e-6 (stages 19 to 24) or 1e-5 (stages 25 to 26), estimator frozen, and the masked sprint
anchor of section 1.3 (toward the policy at the start of each run) on unloaded straight flat sprints at 4 m/s or
more.

#### 19_arm10: sprint rehearsal, speed exam, terrain practice

- **Parent:** stab2 @250 (warm start, counter reset). **Task:** `Phase4-Arm10` (`phase4_arm10_env_cfg.py`, measured
  Stab2 env). **Updates:** 151 of 401 planned, 15 critic-only.
- **Why:** every fine-tune of Stab2 @250 had lost its sprint; the anchor keeps it while the rest of the task moves.
- **Changes:** 25 % of flat robots rehearse unloaded sprints at 5.5 to 6.5 m/s; 30 % of flat robots take a
  straight speed exam from 4.25 m/s (step 0.25, up to 6.5); dashes on every terrain (15 %, flat 20 %); obstacles 2 to
  10 cm; rough scales with level; spawn rows up to 4; 20 s episodes; terrain promotion at 75 % / demotion at 40 %
  of the target distance, top row kept; payload: 30 % of resets one of the exact full-extent 10 kg cases, 10 %
  uniform 10 kg; `nose_down` -0.40 and `loaded_pitch_rate` -0.12.
- **Result:** 100 m 17.58 s, launch dip 12.5 deg, terrain level 3.3 -> 11.4; the exam stuck at 4.25 m/s (the policy
  overshoots there); falls 5.1 -> 8.0 %. Stopped at 150.

#### 20_arm11: speed exam above the overshoot band

- **Parent:** arm10 @150 (warm start, counter reset). **Task:** `Phase4-Arm11` (`phase4_arm11_env_cfg.py`).
  **Updates:** 151.
- **Changes:** the flat exam starts at 5.5 m/s, above the band where the gait overshoots, and is scored on seconds
  4 to 8 of each exam run, with tighter error limits at higher levels.
- **Result:** first run with all three curves moving the right way: exam 5.75 -> 6.25 -> 6.50, terrain 3.2 -> 8.7,
  falls 5.8 to 7.3 %, 100 m 17.60 s.

#### 21_arm12: no slopes, higher exam

- **Parent:** arm11 @150 (warm start with the terrain rows and exam request inherited; counter reset).
  **Task:** `Phase4-Arm12` (`phase4_arm12_env_cfg.py`). **Updates:** 51 of 251. From here on the counter is
  continuous.
- **Changes:** slopes removed (obstacles 0.29, flat 0.40, rough 0.31), robots on removed columns re-drawn with their
  rows kept; exam 6.5 -> 7.5 m/s; 15 % of flat robots practise above 6.5 m/s; tracking terms give loaded robots
  1.5 m/s of slack; `fast_tilt_rate` -0.12; `forward_high_nose_down` -0.20 for the forward-high load on rough.
- **Result:** checkpoint 50 scored 76 of the 93-case battery (measured law), the best at the time; later
  checkpoints of the run scored 70 and 66.

#### 22_arm15: payload curriculum only

- **Parent:** arm12 @50 (full resume). **Task:** `Phase4-Arm15` (`phase4_arm15_env_cfg.py`). **Updates:** 149.
- **Why:** every policy fell with 10 kg at whole-robot COM (+7, 0, +14) cm on 10 cm uneven ground; reward changes
  had not fixed it, so this arm changes only the training distribution.
- **Changes:** two cohorts with exactly 10 kg at COM (+0.07 alpha, 0, +0.14) m. Loaded launch: standing straight
  dashes on flat, levels alpha 0.5 -> 0.75 -> 1.0, then commands up to 5 and 6 m/s. Loaded uneven (4 %, own column):
  a 20 m run-up then a 4 m strip of crowns and potholes scaled to 3 / 6 / 10 cm. A level is passed at 85 % success
  over the last 200 episodes; 20 % of episodes rehearse a lower level. Both cohorts skip the background payload and
  pushes, and the sprint anchor never sees them.
- **Result:** the launch cohort reached its top level with 99 to 100 % success; the uneven cohort stayed at level 0
  (77 % of its failures were lane exits). 93-case battery 73 / 74 / 75 at 100 / 150 / 199.

#### 23_arm15b: line hold for the uneven cohort

- **Parent:** arm15 @199 (full resume). **Task:** `Phase4-Arm15b`. **Updates:** 51 (the run went to 298; 250 is
  used).
- **Changes:** the uneven cohort gets the evaluator's line hold as its yaw command,
  `wz = clip(2.0 wrap(heading_ref - atan2(dy, 2.0) - yaw), -1, 1)`. Cohort levels live in environment memory and are
  passed at resume by `A15_START_LAUNCH` / `A15_START_UNEVEN`; this run restarted the launch cohort at level 2
  instead of 4, so about 50 updates relearned launch levels.
- **Result:** lane exits dropped to 0; the uneven cohort reached level 2 (full load, 3 cm, 3 to 4 m/s). 93-case
  battery 75 at 250.

#### 24_arm16b: same-side wheel clearance margin

- **Parent:** arm15b @250 (full resume, `A15_START_LAUNCH=3 A15_START_UNEVEN=1`). **Task:** `Phase4-Arm16b`
  (`phase4_arm16b_env_cfg.py`). **Updates:** 99 of 100.
- **Why:** the evaluator fails a run on any robot-robot contact at any physics step. On 10 cm obstacles the front
  and rear wheel of one side touched by 0.5 to 10 mm; training charged only actual contact, so nothing protected
  the margin.
- **Change:** per side, `clip((g_safe - g) / 0.01, 0, 3)^2` with `g_safe` = 5 mm and `g` the signed surface clearance
  of two wheel cylinders (r 86 mm, half-width 27 mm), weight -0.5 x the forward tracking weight, every robot, every
  step. The estimate is within 0.7 mm of MuJoCo's exact distance near contact.
- **Result:** in training the obstacle-column minimum clearance rose from 114 to 151 mm.

#### 25_arm20d: standing posture and standing imitation

- **Parent:** arm16b @349 (full resume). **Task:** `Phase4-Arm20d` (`phase4_arm20a_env_cfg.py`, `arm20d_env_cfg`
  = the Arm 20c recipe + standing BC). **Updates:** 21 of 75, LR 1e-5, 5 critic-only. Not described in the older
  record; built from the config.
- **Why:** on the evaluator's 100 m dash 16b's launch squatted into a wide low stance (body height 0.304 m against
  0.47 m cruising), and running brought the front wheel back toward the rear one.
- **Changes:** half of the unloaded fast flat sprints first stand at zero command (1 s, 3 s or U(0.5, 3) s), as the
  evaluator stands before every case; while standing, a height floor at 0.41 m (`a20c_stand_height`, -1.0 x the
  forward tracking weight) and a joint-pose term toward the default (-0.5 x). A second masked BC pass with its own
  Adam (LR 1e-5) pulls the actor mean to zero raw action on standing transitions. The sprint anchor acts on every
  action. No running-posture terms (an earlier variant with them broke 10 cm steps).

#### 26_arm20g: wheel spacing near the standing pose

- **Parent:** arm20d @370 (full resume). **Task:** `Phase4-Arm20g` (`phase4_arm20g_env_cfg.py`). **Updates:** 25 of
  75, LR 1e-5, 5 critic-only. Not described in the older record as a run; built from the config.
- **Why:** a team rule: never bring the wheels closer than the parent, and keep the spacing near the standing pose.
  Measured on 20d @370 in the base frame: fore-aft spacing median 537 mm on flat (stride swings it 258 to 785 mm),
  track front 319 / rear 275 mm against 395 mm standing; on obstacles fore-aft minimum 154 to 188 mm.
- **Changes** (locomotion only, not during the zero-command stand):
  A: `-0.5 w sum_sides clip((|mean_0.3s(fore-aft) - 0.537| - 0.060) / 0.040, 0, 3)^2`;
  B: `-1.0 w sum_sides clip((d_safe - d3) / 0.03, 0, 3)^2`, 3-D same-side wheel-centre distance, `d_safe` 0.28 m on
  flat, 0.20 m elsewhere;
  C (from update 25): `-0.35 w sum_pairs clip((|track - 0.395| - 0.050) / 0.040, 0, 3)^2`, scaled to 0.15 w off flat
  unloaded running.
  Anchors: standing BC, flat sprint anchor, and a second masked anchor toward 20d @370 (own Adam, all 16 actions)
  on obstacle and uneven tiles and payload robots.
- **Result:** checkpoint 395 was the deployment candidate of 25 Nov (best of a 93-case comparison with Stab2 @250;
  74.0 of 93 at cap 6.0). It ran about 20 % faster than commanded between 2 and 5 m/s (command 3.0 -> 3.48, 4.0 ->
  4.93 m/s).

### Distillation stages: tracking, posture, turning on the spot, knee guard

#### 27_w2a: velocity tracking by command-relabelled distillation

- **Parent:** arm20g @395 (full resume). **Task:** `Phase4-Arm21W2A` (`phase4_arm21_env_cfg.py`, algorithm
  `RelabelBCPPO` in `rl/relabel_bc.py`). **Updates:** 74 of 75.
- **Why:** arm20g's offset was learned (the training sim showed it too); reward penalties on the speed error taught
  a second short-step gait instead of a slower trot.
- **Teacher:** arm20g @395 itself, fed a corrected forward command `f_inv`, the piecewise-linear inverse of its
  measured command-to-speed curve (desired -> shown: 2.5 -> 2.16, 3.0 -> 2.61, 3.5 -> 3.01, 4.0 -> 3.35, 4.5 -> 3.65,
  5.0 -> 4.06, 5.5 -> 4.48, 6.0 -> 5.24; unchanged below 0.5 m/s and backward). Every one of the 6 history frames is
  remapped; nothing else changes.
- **Method:** DAgger: whole episodes are driven by the teacher with probability beta (1.0 x15, 0.5 x15, 0.25 x15,
  0 x30 updates), otherwise by the student; every sample is labelled by the teacher. Loss: MSE between the 16
  action means, 3 epochs, minibatch 8192, fresh Adam at 3e-5 on the actor MLP only. No PPO step; critic, estimator,
  std and normalisation frozen. Env: Arm20g + a held-command lane U(2.5, 5.5) m/s held 6 to 10 s on flat unloaded
  straight robots.
- **Result:** final BC error 0.0003. Speed held: 2.49 / 2.98 / 3.49 / 4.18 / 4.64 / 5.07 m/s at commands 2.5 to 5.0
  (arm20g 2.87 / 3.48 / 4.32 / 4.93 / 5.52 / 5.92), the same from standing and with stepped commands. Same gait
  family. At a declared cap of 5.5 m/s: 93-case battery 79.0 mean of three seeds (arm20g 82.0); self-contact cases
  0 / 54 (arm20g 4 / 54); 100 m 19.0 s (arm20g 17.7 s), because honest tracking costs sprint time at that cap.

#### 28_w3a: posture correction by teacher distillation

- **Parent:** w2a @469 (full resume). **Task:** `Phase4-Arm21W3A` (`PostureBCPPO`). **Updates:** 59 of 60.
- **Why:** W2A kept arm20g's launch nose-dive (10.9 / 12.8 deg mean / worst) and tucked legs (rear track 276 mm
  against 395 standing).
- **Teacher:** frozen W2A @469 plus posture layers chosen in a no-training screen: a hip-target correction (front
  gain 0.25, rear gain 0.5) and a launch layer (pitch feedback gain 0.7 plus a front-wheel-forward correction).
  Run settings: `XT_W3A_K=0.25,0.08,0.5,0.08` and `XT_W3A_LAUNCH`. The layers carry per-robot state, so labels are
  recorded at act time. Teacher-to-evaluator parity 1.2e-7.
- **Method:** BC + DAgger, beta 1.0 x10, 0.5 x10, 0.25 x10, 0 x30; LR 1e-5; no PPO.
- **Result:** launch dip 6.5 / 6.9 deg (teacher 6.6), time to 4 m/s 1.51 s (W2A 1.61), rear / front track 327 /
  346 mm (276 / 322), 100 m 18.21 s (18.03). Tracking from standing within 5 % at commands 3 to 5. 93-case battery
  73.7 mean, unchanged; obstacles better, top-speed pushes worse.

#### 29_w3b: rear-only posture step

- **Parent:** w3a @528 (full resume). **Task:** `Phase4-Arm21W3A`. **Updates:** 59 of 60.
- **Teacher:** W3A @528 with a rear-only posture layer (`XT_W3A_K=0,0,0.25,0.08`). Method as stage 28.
- **Result (as recorded in the YS3 comparison):** yaw on the spot (0, 0, +-1) held 70 %, 100 m 18.37 s, 93-case
  battery 75.0, self-contact cases 2 / 54.

#### 30_ys3: turning on the spot by stepping

- **Parent:** w3b @587 (full resume, confirmed by the run log). **Task:** `Phase4-Arm21YS`
  (`phase4_arm21y_env_cfg.py`, `StepTurnBCPPO`). **Updates:** 33 of 60.
- **Why:** a (0, 0, wz) command should turn the robot on the spot by lifting and placing the legs, not by
  skid-steering. PPO with step rewards never produced 30 mm steps.
- **Teacher:** a scripted turn "A3" on top of W3B: W3B is told yaw x1.3 and vx / vy = -1 x its own velocity
  estimate; diagonal trot in place, period 0.4 s, 60 mm lift, stance sweep gain 1.5, attitude feedback, wheel targets
  0; engages below 0.5 m/s. The teacher's clock is phase-synced to the student's gait (`XT_ST_SYNC=1`), otherwise
  stepping is lost once the student drives.
- **Result:**

| | W3B @587 | YS3 @620 |
|---|---|---|
| (0, 0, +-1) yaw held / drift | 70 % / 0.93 m | 94-95 % / 0.06-0.07 m |
| (0, 0, +-0.5) yaw held / drift | 58 % / 1.0 m | 93 % / 0.03-0.06 m |
| (0, 0, 1) with 10 kg | falls 2 / 2 | 0 falls |
| 100 m, cap 6.0 | 18.37 s | 18.35 s |
| 93-case battery | 75.0 | 74.7 |
| self-contact cases | 2 / 54 | 0 / 54 |

#### 31_a1d: knee guard by distillation (Objective A)

- **Parent:** ys3 @620 (full resume). **Task:** `Phase4-ObjA1` (`arm21a1_runner_cfg`, `KneeGuardBCPPO`).
  **Updates:** 230 of 300 (stopped). Not described in the older record; built from the run log and the config.
- **Why:** in the dash YS3's calf rides its straight joint stop (-0.86 rad); with the organisers' derating near a
  limit simulated, YS3's held speed dropped 5.81 -> 4.63 m/s.
- **Teacher:** YS3 @620 plus a sprint-gated knee wrapper (`knee_labels`): guard `XT_KG_GUARD=0.05,0.15,0.30,0.02,15`,
  leg offsets `XT_KG_OFFS=0.03,-0.08,0,0`, gate `XT_KG_GATE=5.0,6.0` m/s.
- **Method:** BC + DAgger (teacher-driven episodes first, then the student), no PPO step.

#### 32_a1e: knee guard, last 70 updates

- **Parent:** a1d @850 (full resume, `XT_A1_INIT`). **Task:** `Phase4-ObjA1`. **Updates:** 69 of 70. Same teacher
  and settings as stage 31.
- a1e @919 is the start of Objective B and, as a TorchScript file, the fixed gentle-turn teacher of stages 36 to 39
  (`checkpoints/teachers/a1e_919_turn_hold.pt`). Every later ObjD2 launch needs this file to exist.

### Objectives B and D: action delay, tracking and turning (PPO with BC holds)

The tasks of stages 33 to 53 live in `phase4_arm21s_env_cfg.py`. Their environment is the YS3 training env
(`Arm21Y0`: W3B env + yaw-in-place lane) plus a straight sprint cohort (`Arm21S1`), with per-stage switches set by
environment variables. Every option added later is off by default, so earlier runs are unchanged by it.

#### 33_b1a: fixed whole-episode action delay

- **Parent:** a1e @919 (full resume). **Task:** `Phase4-ObjB1` (`arm21b1_env_cfg`). **Updates:** about 39 of 40.
  Not described in the older record; built from the run log and the config.
- **Why:** Objective B is robustness to action delay (latency) and pushes; the policies so far had never trained
  with a delay on all actuators.
- **Changes:** each episode draws one action delay for all actuators, held for the whole episode: 0, 2, 4 or 6
  physics steps (0 / 10 / 20 / 30 ms) with shares 0.2 / 0.2 / 0.3 / 0.3 (`XT_B_LAGS`, `XT_B_LAGP`). `JointBCPPO` with
  BC weight 0 (plain PPO), LR 1e-5 fixed, 10 critic-only updates.

#### 34_b1c: delay with a contact ending and a BC hold

- **Parent:** b1a @958 (full resume). **Task:** `Phase4-ObjB1c` (`arm21b1c_env_cfg`). **Updates:** 69 of 70.
  Not described in the older record; built from the run log and the config.
- **Changes:** the first leg-leg or wheel-wheel contact on a flat tile ends the episode (latched leg-pair
  sensors), with a failure reward of -100 (`XT_B_FAIL`). A BC hold to b1a @958 acts only on zero-delay episodes
  (`XT_B_BCMASK=1`, `XT_B_BC_LAGMAX=0`), weight lambda 50, so the no-delay sprint is kept while the delayed episodes
  learn.

#### 35_b1d: stronger hold

- **Parent:** b1c @1027 (full resume). **Task:** `Phase4-ObjB1c`. **Updates:** 49 of 50.
- **Changes:** BC weight 50 -> 100. The run log names b1a @958 as the BC hold (an earlier note had assumed a1e
  @919).
- b1d @1076 is the start of Objective D.

#### 36_d2a: tracking and turning with command-gated holds

- **Parent:** b1d @1076 (full resume). **Task:** `Phase4-ObjD2` (`arm21d2_env_cfg`, `TrackBCPPO`). **Updates:** 99
  of 100. LR 1e-5, BC weight 100. Not described in the older record; built from the run log and the config.
- **Env:** B1c plus a "D cohort" command override on flat free robots (reverse, creep, low, mid, gentle turns, hard
  turns at 5.5 to 7 m/s with yaw), and rewards `d_track`, `d_over` (overshoot), `d_yaw`, `d_calf` (calf near its
  straight stop), `d_tuckx` (front wheel tucked behind the hip), `d_trackw` (track width).
- **Algorithm (`TrackBCPPO`):** PPO + BC in one loss. The hold target is chosen from the newest command frame: zero
  command and straight sprint (vx >= 5.5) -> frozen parent (b1d @1076) at weight 1; gentle turns (0 <= vx <= 4.5,
  |wz| >= 0.3) -> the a1e @919 TorchScript at weight 0.1; hard turns and other straight commands free; everything
  else -> parent at weight 0.01. The BC loss is divided by the number of held rows.

#### 37_d2b: command mix and rough quota

- **Parent:** d2a @1175. **Task:** `Phase4-ObjD2`. **Updates:** 65 of 160. Settings (`configs/37_d2b/`): LR 2e-5,
  hold b1d @1076, sprint cohort 0.25, D cohort on all free flat robots and a 0.25 quota on rough, command mix
  `0.25,0.20,0.10,0.15,0.20,0.10`, weights track 1.0, over 2.0, yaw 1.0, calf 1.0, tuckx 2.0, trackw 0.35, linear
  tracking 1.0.

#### 38_d2f: knee stop and tuck in straight running

- **Parent:** d2b @1240 (correction: an older note said b1d @1076). **Task:** `Phase4-ObjD2`. **Updates:** 159 of
  160.
- **Why:** the rear knees sat past the calf's straight stop 46 to 48 % of the time in straight running at 4 m/s,
  wheel on the ground; it is the same posture as the tuck.
- **Changes:** `d_calf` on every moving row except the held sprint, charged on the predicted angle
  `q + 0.02 max(qdot, 0)` (`XT_D2_CALF_ALL=1`, `CALF_PRED 0.02`, margin 0.15, weight 4.0); `d_tuckx` 3.0 with a 6 cm
  allowance; the tuck and track band 2.0 to 5.2 m/s including turns; gentle-turn hold 0.02; command mix
  `0.05,0.05,0.25,0.30,0.20,0.15`.

#### 39_d2g: braking from a sprint

- **Parent:** d2f @1399. **Task:** `Phase4-ObjD2`. **Updates:** 129 of 130.
- **Why:** a command step from a 6 m/s sprint into reverse made every policy brake at 9 to 12 m/s^2 and pitch 9 to
  24 deg nose-down.
- **Changes:** the speed-tracking terms follow a reference that comes down at 3.5 m/s^2 instead of the raw step
  (`XT_D2_RAMP_DEC`); `d_brake` 2.0 charges being ahead of that ramp; `d_pitch` 2.0 charges nose-down pitch beyond
  8 deg while more than 1 m/s faster than the command; at a resample, robots above 3.5 m/s get reverse, creep or zero
  with probability 0.5; 40 % of sprint rows get a short hold so a second command arrives at speed. Command mix
  `0.15,0.10,0.20,0.25,0.20,0.10` (kept to the end of the chain).
- **Result:** peak 6.148 m/s, sprint pitch -4.1 deg, closest wheel distance on obstacles 169.1 mm.

### Objective E: motor limits

#### 40_e2: wheel request bound and rear-leg trims

- **Parent:** d2g @1528. **Task:** `Phase4-ObjD2` with the E block (`XT_D2_E_ON=1`). **Updates:** 159 of 160.
  Not described in the older record; built from the settings line and the trainer code.
- **Why:** team motor rules (section 1.5). At the top command d2g's wheel targets sat at the 45 rad/s clip.
- **Changes (in the BC targets, `TrackBCPPO`):** the wheel action may ask at most 0.90 x the wheel's torque-speed
  line at the observed wheel speed, with motoring faded out from 38 rad/s, applied to the hold targets and as a
  hinge on the student's own wheel means (weight 0.2), ramped in over 60 updates (`XT_D2_E_WPROJ=0.90`,
  `WFADE=38`, `WRAMP=60`); rear thigh +0.06 rad and rear calf -0.08 rad added to the parent's hold targets, faded in
  with the forward command from 5 to 6 m/s (`XT_D2_E_ROFF=0.06,-0.08`). Hold target from here on: d2g @1528. Turn
  rows are held to the parent instead of the a1e teacher (`XT_D2_TURN_PARENT=1`, weight 0.2); otherwise free rows held
  at 0.2 (`XT_D2_WFREE`); sprint cohort 0.4. The budget multipliers of the E block stay at 0, so its torque-budget
  reward is inactive. BC weight 100 (the launcher's default) for stages 36 to 45.

#### 41_e3: stronger trims on both legs

- **Parent:** e2 @1687. **Task:** `Phase4-ObjD2`. **Updates:** 159 of 160. Not described in the older record.
- **Changes:** trims rear thigh +0.08, rear calf -0.10, front thigh +0.03, front calf -0.03 rad
  (`XT_D2_E_ROFF=0.08,-0.10,0.03,-0.03`); wheel bound 0.94 with fade from 39 rad/s, ramp 30 updates, continuing from
  0.7 of the ramp (`E_S0=0.7`). Hold target d2g @1528.

#### 42_e5: trims on flat tiles only

- **Parent:** e3 @1846. **Task:** `Phase4-ObjD2`. **Updates:** 94 of 170. Not described in the older record.
- **Why:** with the trims tied to the speed command they were also on over obstacles, and the battery lost obstacle
  cases.
- **Changes:** trims only on flat tiles with an unloaded robot (`XT_D2_E_FLAT=1`, flag recorded per transition);
  ramp complete from the start (`E_S0=1.0`, `WRAMP=1`); the masked-anchor pass itself stays off
  (`XT_D2_NOANCHOR1=1`), its recorder is used only for the flat flag. Hold target d2g @1528.

#### 43_e6: smaller front trims

- **Parent:** e5 @1940 (correction: an older table gave d2g @1528, which is only its hold target). **Task:**
  `Phase4-ObjD2`. **Updates:** 60 of 110.
- **Changes:** front trims 0.03 -> 0.02 rad (`XT_D2_E_ROFF=0.08,-0.10,0.02,-0.02`); otherwise e5.
- **Result:** wheels capped at 40 rad/s and legs inside the 35 % rule; sprint pitch -6.2 deg; 93-case battery
  86 / 87 / 83; closest wheel distance on obstacles 176.6 mm.

### Posture: copy of a rule teacher

From stage 44 the BC target on chosen rows is a *teacher*: the parent policy wrapped in a stateless TorchScript
module of hand-written rules (joint offsets, pitch feedback, wheel-speed caps, command remapping), each a function
of the 360 observation numbers only. The wrapper is tested in the evaluator first, then copied into the network
(`XT_D2_P_JIT`, labels ramped in over `XT_D2_P_RAMP` updates, weight `XT_D2_P_W`). No wrapper is shipped. The
method is described in `docs/METHOD.md`; the rule tools are in `train/teachers/` (`pwrap.py` and others). Seen
three times: the checkpoint about 80 updates in keeps the obstacle wheel distance and the one at 160 has lost it,
so stages 44 and 45 use checkpoint 80 of their run.

#### 44_p1: sprint posture

- **Parent:** e6 @2000. **Task:** `Phase4-ObjD2`. **Updates:** 80 of 160.
- **Teacher:** `checkpoints/teachers/em3w_for_p1.pt` (`pwrap.py` around e6 @2000): front legs shorter, pitch
  feedback on the rear legs, on rows commanded above 5 m/s (default gate), ramp 30, weight 1. E-block trims and
  wheel bound off. Hold target e6 @2000.
- **Result:** peak 6.046 m/s, sprint pitch -1.8 deg, 93-case battery 86 / 86 / 86, closest obstacle wheel distance
  169.8 mm.

#### 45_p2: posture at commands 1 to 5

- **Parent:** p1 @2080. **Task:** `Phase4-ObjD2`. **Updates:** 80 of 160.
- **Teacher:** p1 @2080 with front calf, thigh and hip offsets on rows commanded between 0.5 and 5.5 m/s
  (`XT_D2_P_CX=0.5`, `XT_D2_P_CXMAX=5.5`): two nested `pwrap.py` layers on p1 @2080,
  `gate=0.5:1,gout=3.5:4.5,fc=0.10,ft=-0.05,fh=0.03`, then `gate=3.5:4,gout=5:5.5,fh=0.04,rh=0.02`. The original file
  was lost; `checkpoints/teachers/m3_for_p2_rebuilt.pt` is rebuilt from these settings by
  `train/teachers/build_p2_teacher.sh` (section 3). Hold target p1.
- **Result:** peak 6.051 m/s (6.023 with 30 ms delay), about 5.96 held at command 7; launch dip 3.0 to 3.4 deg at
  every command; 93-case battery 87 / 86 / 87, self-contact 0; obstacles 105 of 108; closest obstacle wheel distance
  180.9 mm. Weak spots: mid-range tracking (command 4 -> 3.32 m/s). Under flipped braking (organisers, 29 Nov) the
  battery fell to 77 / 80 / 77 and 16 of 36 delayed dashes touched wheels (a front knee unloaded past 12.2 rad/s has
  no torque and straightens). p2 @2160 was packaged as the final policy on 29 Nov, before the speed stages below.

### Speed stage 3 and the calm gait (copy weight 1000)

From stage 46 the copy term weight is 1000 (`XT_D2_LAM`), so copying dominates PPO; LR 2e-5; 10 critic-only updates
first; 4096 environments, 48 steps, seed 42. Stages 46 to 48 ran on a second training machine (section 3).

#### 46_s3b: deeper rear-knee fold in the sprint

- **Parent:** p2 @2160. **Task:** `Phase4-ObjD2`. **Updates:** 100 of 110.
- **Teacher:** `trc2_for_s3b.pt` = p2 with a rear-knee fold of 0.12 rad while the rear thigh swings forward, plus
  rear knee +0.02 rad, on straight flat unloaded rows commanded above 5 m/s (`XT_D2_E_FLAT=1`, `XT_D2_P_CX=5`); every
  other row of that command band held to p2 at weight 1. Hold target p2 @2160.
- **Result:** peak 6.165 / 6.146 m/s at 0 / 30 ms delay; obstacles 103 of 108; pitch -2.2 deg.

#### 47_s3d: rear thigh back, front knee shorter

- **Parent:** s3b @2260. **Task:** `Phase4-ObjD2`. **Updates:** 10 (the checkpoint was taken at the end of the
  critic-only warm-up of a 110-update run, so the actor changed in at most one update).
- **Teacher:** `tc7_for_s3d.pt`, spec `kff=0,gate=5:6,wg=30:36,kfr=0.12,rt=0.01,rc=0.02,fc=-0.025` (rear thigh back
  0.01, rear knee +0.02, front knee -0.025 rad, rear fold 0.12), labels at full weight from the first update. Hold
  target p2 @2160.
- **Result:** peak 6.139 / 6.101 m/s at 0 / 30 ms; obstacles 52 of 54; pitch -2.0 deg. s3d @2270 was
  packaged as the submission (forward limit 7.0 in `deploy.yaml`). The organisers' written evaluation of it tested
  flat ground, 15 and 25 deg slopes, every command of the declared range, two pushes and a 10 kg off-centre payload.

#### 48_m3: calm start, flipped braking, pushes at speed

- **Parent:** s3d @2270. **Task:** `Phase4-ObjD2`. **Updates:** 110 of 310. Hold target p2 @2160 (the hold follows
  the start checkpoint only from stage 49 on).
- **Teacher:** `tm3_for_m3.pt`, `pwrap.py` spec `ga=1.0:30:36:5,cq=5:2.5,cqc=5`: at a command above 5 the policy is
  shown at most the wheel rolling speed + 1 m/s while the wheels are slow, and a strong trunk shake lowers the seen
  command. Labels on every row commanded above 5 m/s (the flat-only filter of stages 46 and 47 is off).
- **Task switches added (`XT_M2_*`, settings line):** flipped leg braking on 75 % of robots; the evaluator's line
  hold as yaw command on 50 % of dash robots above 5 m/s (until then every fast row had yaw command 0); 30 % of
  previously unpushed sprint robots pushed; on rows commanded above 5 m/s, `m2_gap` -2.0 below a 0.205 m same-side
  wheel-centre distance, `m2_knee` -0.25 on knee extension faster than 11 rad/s and `m2_rec` -1.0 on the velocity
  error for 4 s after a push; contact termination on every tile; hard-turn yaw 0.2 to 1.0 rad/s; rest rows held at
  0.2; trims off. These switches stay on to stage 53.
- **Why:** under flipped braking obstacles failed because the robot launched into them.
- **Result:** peak 6.20 m/s; obstacle courses pass far more often than with s3d.

#### 49_m5: rear-thigh timing lead

- **Parent:** m3 @2380. **Task:** `Phase4-ObjD2`. **Updates:** 40 of 310. Hold target m3 @2380
  (`XT_S3_ANCHOR_INIT=1`).
- **Teacher:** `tm5_for_m5.pt` = m3 with `pwrap.py` `ld=0.2,ldm=rt`: `out = new + 0.2 (new - previous action)` on the
  rear thighs in the sprint, so they move a little earlier.
- **Result:** peak 6.37 m/s, 100 m 17.70 s (m3 6.199 / 18.02 s).

### Speed, stride and sideways (copy of stacked rule teachers)

From stage 50 every row is labelled by the teacher (`XT_D2_P_CX=-100`); the teacher equals the parent wherever its
rules are off.

#### 50_m11: launch boost, hip rule, quiet ground, command correction

- **Parent:** m5 @2420. **Task:** `Phase4-ObjD2`. **Updates:** 79 of 80. Hold target m5 @2420. Labels ramped in over
  10 updates.
- **Teacher:** `tuv_for_m11.pt`, a stack of rule wrappers around m5: a launch boost (`lboost.py`), the hip rule
  with a turn gate (`hipcap.py`), the quiet-ground rule (`qcalm.py`) and a forward command correction
  (`cmdmap3.py`). Their final settings are listed at stage 51.
- **Why:** the hip rule alone, copied on every row (a side run, `m8`), stopped the legs spreading on slippery floors
  but halved the turn on the spot, because the stepping turn swings one front hip 15 deg outward; here the rule is
  off while a yaw or lateral command is present at low forward command.
- **Result:** peak 6.34 m/s; 3 of 36 dashes with 30 ms delay touch wheels.

#### 51_m12: longer rear-thigh stride

- **Parent:** m11 @2499. **Task:** `Phase4-ObjD2`. **Updates:** 241 of 310. Hold target m11 @2499.
- **Teacher:** `tub_for_m12.pt` = the m11 rules plus `pwrap.py "agrt=0.10,fc=-0.01,..."`: a 10 % longer rear-thigh
  stroke in the sprint (`out = new + g (new - centre)`) and the front knee 0.01 rad shorter. A 70-update copy from
  an earlier base had taken only 0.02 of this effect; the longer run from m11 took all of it.
- **The rules of this teacher (kept in the m13 teacher):**
  - `lboost.py "bf=4,br=4,w=20:32"`: wheel speed targets +4 rad/s while the mean wheel speed is below 20 to
    32 rad/s at a command above 5 to 6 (-0.27 s over 100 m; it also lets the robot climb a 25 deg slope).
  - `pwrap.py "agrt=0.10,fc=-0.01,..."`: the stride rule above.
  - `hipcap.py "cap=0.0,k=4,w=10:20,y=0.1:0.3"`: hip abduction limited so the legs do not spread on slippery ground;
    off while a yaw or lateral command is present at a forward command below 1.5 to 2.5 m/s.
  - `qcalm.py "q=1.1:2.0,vq=2.9:3.5,v=4.4:5.0,cf=3.5"`: below 4.4 to 5.0 m/s of the policy's own speed estimate, a
    trunk shake above the threshold lowers the seen forward command to 3.5, so the trot only starts over quiet
    ground.
  - `cmdmap3.py <map> "top=5.0,g=2.5:2.9:0.75,wf=0.1:0.4,rmin=-3.0"`: the policy is shown the command at which it
    delivers the asked speed (measured map), in full up to 2.5 m/s, three quarters above 2.9, identity from 5,
    faded out with a yaw command. Command 1 gives 0.99 (was 0.77), command 4 gives 3.9 (was 3.4), reverse -1 gives
    -0.98 (was -0.39).
- **Result:** peak 6.454 m/s, 100 m 17.34 s (6.50 m/s / 17.07 s at 10 ms delay).

#### 52_m13: sideways stepping

- **Parent:** m12 @2740. **Task:** `Phase4-ObjD2` with `XT_D2_LAT=0.4`. **Updates:** 240 of 310. Hold target m12
  @2740.
- **Teacher:** `tl2_for_m13.pt` = `latblend.py <m12> <p4_track2 @6998> "y=0.02:0.06,x=0.5:1.0,ymap=vy_map_L1.txt,
  ymin=0.15"`: with a lateral command at a forward command below 0.5 to 1.0 m/s the action is the Phase4 tracker's
  (stage 14, checkpoint 6998), shown a corrected lateral command; otherwise exactly m12.
- **Task change:** 40 % of the command-cohort rows on flat tiles get a pure sideways command of +-0.15 to 1.0 m/s.
  Until then no flat row carried a lateral command.
- **Result:** peak 6.422 m/s, 17.43 s (6.488 / 17.11 s at 10 ms, 6.345 / 17.40 s at 20 ms); no wheel contact at
  0 / 10 / 20 ms, 4 of 36 at 30 ms; sideways 0.5 -> 0.52, 1.0 -> 0.97, -1.0 -> -0.95 m/s; obstacle group 84 of 96;
  pushes 62 of 69 (one fall, front push while braking). Submitted on 1 Dec with the lateral limit in `deploy.yaml`
  raised to +-1.0.

#### 53_m14: full velocity-vector tracking (submitted on 1 Dec)

- **Parent:** m13 @2980 (full resume). **Task:** `Phase4-ObjD2`. **Updates:** 309 (310 iterations: 10 critic-only
  and 300 actor updates). Hold target m13 @2980. Re-run with `bash train/run_stage.sh 53_m14`.
- **Teacher:** `tv6_for_m14.pt`, built from m13 in three steps (`train/teachers/build_m14_teacher.sh`):
  1. `topmap.py "c0=6.0,c1=6.5,ct=7.0"` -> P1: an asked 6.0 to 6.5 m/s is shown as 6.0 to 7.0, so a command of 6.5
     gives the top speed.
  2. X9 = `topmap(gshift(bturn(deltalat(m13, p4_track2 @6998))))`: `deltalat.py` sideways inside the trot (donor
     = the Phase4 tracker), `bturn.py` yaw inside the trot, `gshift.py` a carried frame below 3.2 m/s (part of the
     forward motion is hidden in the wheel inputs, so the robot steps sideways or turns as if standing while the
     wheels carry it), `topmap.py`.
  3. `veto.py P1 X9 "q=2.0:2.6,d=0.03:0.08"` -> tv6: back to P1 while the trunk shakes or the yaw / lateral command
     is changing.
  Each step is checked with `teacher_eq.py` (identical to m13 when standing, turning on the spot, in reverse and at
  (3, 0, 0.5) where the rules are meant to be off).
- **Task settings (stage file):** every row labelled at weight 1 (`XT_D2_P_CX=-100`, `XT_D2_P_W=1`, labels from
  the first update); 15 % of flat cohort rows pure sideways (`XT_D2_LAT=0.15`, +-0.15 to 1.0 m/s); 30 % combined
  vx / vy / wz rows with vx 0.5 to 6.5 m/s (`XT_D2_VEC=0.30`); 20 % of the remaining straight flat rows in a top band
  of 5.6 to 7.0 m/s (`XT_D2_TOP=0.2`); action delay 0 to 30 ms; flipped braking on 75 %; pushes, 10 kg payload with
  COM shifts, wheel friction randomisation, flat, rough and obstacle tiles of 2 to 10 cm. Copy weight 1000, LR 2e-5,
  entropy 0.001, seed 42.
- **Result** (`submission/MODEL_CARD.md`): 100 m dash over 36 seeds 6.475 m/s peak and 17.31 s (6.527 / 17.02 s at
  10 ms, 6.363 / 17.36 s at 20 ms); no wheel contact at 0 / 10 / 20 ms, 9 of 36 at 30 ms. Obstacle group 190 of 216
  over 12 seeds. Pushes and delay / noise group 96 of 102, no push fall. Payload group 7 of 7. Moving vector commands
  now tracked: (3, 0.5, 0) -> 3.06 / 0.50; (3, 0, 0.5) -> 2.86 / 0.51; (2, 0, 1) -> 1.89 / 0.92 (m13 ignored
  sideways above about 1 m/s forward). Known limits are listed in the model card (slopes slow, 30 ms delay, top
  speed about 6.5 m/s, high rear-knee and wheel use in the sprint).

#### 54_m15: wheel-speed rule for the legs, rear-knee stride, braking ramp

- **Parent:** m14 @3289. **Task:** `Phase4-ObjD2`, same settings as stage 53. **Updates:** 309 (310 iterations).
  Hold target m14 @3289. Re-run with `bash train/run_stage.sh 54_m15` (stage file rebuilt from the run's settings
  line; regenerated line identical).
- **Teacher:** `rkl0c41_for_m15.pt`, three rules around m14:
  1. `wshow3.py "a=4,v=5.0:5.6,wk=0,wc=41"`: in the sprint the network is run twice. The legs come from a pass that
     sees its wheels 4 rad/s faster than they are (a longer stride); the wheels come from the pass on the true wheel
     speeds, with the wheel speed target limited to 41 rad/s. Showing faster wheels to the whole policy had held the
     wheel motors at their limit 81 % of the time; this split keeps them at m14's level.
  2. `pwrap.py "agrk=0.10"`: rear-knee stroke 10 % longer in the sprint.
  3. `bramp.py "d=3.5"`: when the command drops far below the policy's own speed estimate, it is shown a command that
     comes down gradually (estimate - 3.5 m/s), so a stop from top speed does not lock the wheels at once.
- **Result:** peak 6.645 m/s, 100 m 16.91 s (6.72 / 16.63 s at 10 ms, 6.45 / 17.22 s at 20 ms); same-side wheel gap
  298 / 269 / 247 mm at 0 / 10 / 20 ms; obstacle group 97 of 108, no fall; payload group 21 of 21; pushes and
  sim-to-real 79 of 102, no fall.

#### 55_m16f: longer front-knee stride in the sprint

- **Parent:** m15 @3598. **Task:** `Phase4-ObjD2`. **Updates:** 309. Training seed 43. Re-run with
  `bash train/run_stage.sh 55_m16f` (the stage file the run was launched with).
- **Teacher:** `v2_for_m16.pt` = m15 with `pwrap.py` sprint rules (on above about 5.6 m/s of the policy's own speed
  estimate, straight running only): front-knee stroke 14 % longer, rear-thigh stroke 3 % longer, rear-knee stroke 5 %
  shorter (the shorter rear knee keeps the rear calf off its hip), front calf -0.05 rad, rear calf +0.01 rad (keeps
  the wheel gap and the nose level); at command 7 the network is shown 7.45, only once the robot is already fast.
- **Labels on flat, straight, unloaded rows only** (`XT_D2_E_FLAT=1`); every other row is held to m15.
- **Result:** peak 6.884 m/s, 100 m 16.49 s (6.770 / 16.54 s at 10 ms, 6.462 / 17.14 s at 20 ms); wheel gap 299 / 275 /
  251 mm; obstacle group 98 of 108 with 4 falls on 10 cm blocks; payload 21 of 21; pushes 75 of 102, no fall.

#### 56_m16g: rear calf kept off the hip

- **Parent:** m16f @3907. **Task:** `Phase4-ObjD2`. **Updates:** 199 (200 iterations). Re-run with
  `bash train/run_stage.sh 56_m16g`.
- **Teacher:** `rc3f2_for_m16g.pt` = m16f with `pwrap.py` sprint offsets rear calf +0.03 rad, front calf -0.02 rad.
- **Labels on flat, straight, unloaded rows only**; every other row held to m16f.
- **Why:** on soft and uneven grounds at top speed m16f's rear calf touched its own hip.
- **Result:** peak 6.883 m/s (6.792 at 10 ms, 6.395 at 20 ms); wheel gap 300.0 / 266.2 / 254.5 mm; no self-contact on
  24 field grounds x 3 seeds; obstacle group 88 of 108 with 3 falls; payload 21 of 21; pushes 74 of 102.

#### 57_m17a: obstacles entered at speed (the submission until 4 Dec)

- **Parent:** m16g @4106. **Task:** `Phase4-ObjD2` with the new option `XT_D2_OBS_TOP=0.35`. **Updates:** 309.
  Re-run with `bash train/run_stage.sh 57_m17a`.
- **Why:** at command 7, m16g met the first sharp 10 cm edge while still speeding up (3-4.5 m/s) and the front wheel
  touched the rear wheel on the same side. Training never showed this case: on obstacle and rough tiles the
  curriculum capped the command at 3.5-4 m/s, and the top commands appeared on flat tiles only.
- **Task change:** `XT_D2_OBS_TOP=0.35` (with `XT_D2_OBS_VX=5.6,7.0`, `XT_D2_OBS_COLS=obstacles,random_rough`):
  35 % of the eligible unloaded command rows on obstacle and rough tiles get a straight 5.6-7.0 m/s command with the
  evaluator's line hold, uncapped (about 10 % of all robots). The option is off by default
  (`phase4_arm21s_env_cfg.py`).
- **Teacher:** `f2_for_m17.pt` = m16f + the stage-56 calf rule + `qcalm.py "q=1.1:2.0,vq=2.9:3.5,v=4.4:5.0,cf=3.0"`:
  while the trunk shakes and the policy's own speed estimate is below 4.4-5.0 m/s, it is shown at most 3.0 m/s, so
  it enters rough ground in the rolling gait. Labels on every row (`XT_D2_E_FLAT=0`).
- **Result** (`submission/MODEL_CARD.md`): obstacle group 102 of 108, no fall (m16g 88 with 3 falls); peak 6.896 m/s,
  100 m 16.57 s (6.797 at 10 ms, 6.370 at 20 ms); wheel gap 300.3 / 272.4 / 245.9 mm; payload 21 of 21; 71 of 72
  field-ground runs without self-contact. Cost: slower on rough soft grounds (up to +3 s per 100 m).

### After m17a: slopes, smoothing, delay robustness and the wheel limit (stages 58-66)

After m17a the team lead set an ordered list of objectives: sim-to-sim agreement, erratic movements, stance and
efficiency, sim-to-real robustness in simulation, then payload, high-friction yaw and terrain speed. On 4 Dec the
organiser announced the real wheel limit (actual maximum wheel speed 33-35 rad/s); it became objective 5. Every stage
below is a copy stage (`TrackBCPPO`, `Phase4-ObjD2`) launched with the stage file in `train/stages/`, and every
teacher is rebuilt by `train/teachers/build_teachers_58_66.sh`. Unless a stage says otherwise, the motor law is the
measured leg curve with braking limited by the same curve, and results are 12-seed batteries of the scenario
evaluator.

#### 58_m18v: climbing slopes with the legs

- **Parent:** m17a @4415. **Updates:** 309. Re-run with `bash train/run_stage.sh 58_m18v`.
- **Why:** m17a and its line rolled uphill on the wheels alone (2.3 m/s on 15 degrees at command 7).
- **Teacher:** `slopeF25ys2_for_m18t.pt` = m17a + `vbias.py "b=3.5,s=0.10:0.24,c=3:4,wm=0,wcap=41,b25=0.01,ys=2"`: the
  speed estimate the network reads is raised uphill (fading out towards 25 degrees), and the shown yaw command gets a
  yaw-rate feedback (keeps the heading on steep slopes).
- **Task:** slope rows pinned at every terrain level; copy weight x0.1 on climbing rows (PPO decides there).
- **Result:** uphill 15 degrees 3.05 m/s (m17a 2.3), 25 degrees 1.5-1.7 (1.4-1.5); flat dash unchanged (6.90 m/s,
  16.5 s). More heading drift on slopes without a heading hold.

#### 59_m20b: smoother front calves (objective 2)

- **Parent:** m18v @4724. **Updates:** 309. Re-run with `bash train/run_stage.sh 59_m20b`.
- **Teacher:** `smoothc06_for_m20.pt` = m18v + `smooth.py`: front-calf target change limited to 0.6 rad per step;
  labels on flat, unloaded, straight rows only (`XT_D2_E_FLAT=1`, `XT_D2_BAND_W=-1`).
- **Result:** front-calf target jumps -18 %, braking smoother; battery 258 vs 251 of 306; 36 paired dashes equal.

#### 60_m22: action delay that drifts within a run (objective 4)

- **Parent:** m20b @5033. **Updates:** 309. Re-run with `bash train/run_stage.sh 60_m22`.
- **Why:** a one-factor sensitivity sweep (17 factors) found that only a delay that drifts and holds ~100 ms breaks
  the parent (same-side front and rear wheels touch 80-160 ms after the delay jumps up).
- **Task:** actuator delay drifting 0-20 ms within an episode (held 20-500 ms) on 35 % of robots, copy weight x0.1
  there (`XT_B4_JIT_*`). **Teacher:** `smoothc06_m20b_for_m22.pt` (the stage-59 rule on m20b).
- **Result:** nominal dash 0 of 12 failures, closest same-side wheel distance 189 mm (m20b 172); 0.026 s faster over
  100 m at 20 ms.

#### 61_m25: the wheel limit (objective 5)

- **Parent:** m22 @5342. **Updates:** 309. Re-run with `bash train/run_stage.sh 61_m25`.
- **Task:** wheel limit W (actual maximum wheel speed, modelled as wheel joint damping) ramped from 36 to a random
  33-35 rad/s by update 40 (`XT_W5_SCHED`).
- **Teachers:** `g1_for_m25.pt` = m22 + `gsat.py 37 0.6 2.0 5 0.20 0.95` (the legs fill what the speed-limited wheels
  cannot give: the wheel speed shown to the network is raised only while the wheels are at their limit) on flat,
  unloaded, straight rows; `f112_turn_for_m25.pt` = m22 with its wheel-speed inputs scaled x1.1218 inside the first
  layer (`fold.py`) on turn rows; m22 holds every other row.
- **Result** (W 35 / 34 / 33): peak 6.52 / 6.44 / 6.35 m/s, 100 m 17.4 / 17.8 / 18.2 s; 15 degrees 2.09 m/s.

#### 62_m26: the wheel teacher on climbs, wider W

- **Parent:** m25 @5651. **Updates:** 349 of 400 (the run ended at 6050; checkpoint 6000 had the fewest failures of
  the saved ones and is the parent of stage 63). Re-run with `bash train/run_stage.sh 62_m26`.
- **Task:** teacher g1 also on climbing rows (`XT_W6_SLOPE_TEACH=1`); W 33-35 on 80 % of robots, 31.5 or 37.5 on 20 %.
- **Result:** 100 m 17.27 / 17.51 / 17.80 s, peak 6.545 / 6.470 / 6.374 m/s at W 35 / 34 / 33; 5 failures of 468
  battery runs; 20 ms dash 18.0-18.4 s. m26 @6000 is the hold and anchor policy of stages 63-66.

#### ww1: m22 on a wheel limit randomised 30-40 rad/s (side run; model_5500)

- **Not a stage of the chain:** no stage starts from it. Its checkpoint 5500 (`model_5500`) is the base gait that the
  teachers of stages 63-66 wrap. Shipped: `checkpoints/ww1/` (raw checkpoint and its own TorchScript export),
  `configs/ww1/` (configs, `STAGE.txt`, code state), `logs/training/ww1/` (curves, launched stage file),
  `train/stages/ww1.env`. Re-run with `bash train/run_stage.sh ww1` (details in `train/LINEAGE.md`, "Side run ww1").
- **Parent:** m22 @5342. **Updates:** 309 (5342 to 5651); checkpoint 5500 is the one used.
- **Why:** after the organiser's 4 Dec wheel change, a copy of m22 that keeps its gait while the wheels top out
  lower, without a fixed W it could key its gait to.
- **Task:** `Phase4-WheelW` = m22's copy stage with a top wheel speed W per env, set through the wheel joint damping
  (event `wheel_max_speed`): half the draws from 34-36 rad/s, half from 30-40, ramped from 40 over 150 updates; 30 %
  of the envs whose 2-6 s interval fires get a new W mid-episode (`XT_WW_*`). Actor observations, actions, gains, clips
  and `deploy.yaml` are unchanged.
- **Teacher:** m22 @5342 itself, shown the wheel speeds scaled by 40 / W (`WheelTrackBCPPO`,
  `xterra_loco/mjlab/rl/wheel_bc.py`; privileged observation `wheel_obs_scale`). m22 is also the start and hold
  target, so at W = 40 every label is m22.
- **Result:** used because its rear knee did not fold into the hip in 12 test dashes under the organiser's braking law
  (`checkpoints/teachers/inputs/README.md`).

#### 63_m32: motor rules and no knee fold

- **Parent:** m26 @6000. **Updates:** 100 (stopped at 6134 after the +100 check; 6100 kept, the next stage resumes
  it). Re-run with `bash train/run_stage.sh 63_m32`.
- **Why:** under the organiser's braking law the rear knee, past its no-load speed, can fold the calf into its own hip;
  and the motor rule (each joint at >= 95 % of its torque limit for < 35 % of the dash) failed on the knees and wheels.
- **Teacher:** `m32_teacher.pt` (rt03) = model_5500 (see "Known gaps") + X6 command feedback k 3 (`x6teach.py`) +
  wheel cap 0.90 above 27 rad/s (`kcap.py`) + rear-knee earlier return 0.10 (`kret.py`) + rear thighs +0.03 rad
  (`joff.py`).
- **Task:** own calf-hip contact ends the episode; knee flexion hinge at the no-load speed; wheel-gap floors per
  delay; the same corrections on held rows as on teacher rows (`XT_M32_HOLDFIX`).
- **Result:** 0 self-contacts in 180 runs; 100 m 17.65 / 17.87 s at W 34 / 33; dash wheel gap 284-298 mm.

#### 64_m34: both motor rules met

- **Parent:** m32 @6100. **Updates:** 299. Re-run with `bash train/run_stage.sh 64_m34`.
- **Teacher:** `m34_teacher.pt` (rt3x) = as rt03 with rear-knee return 0.12 and a front-knee trim 0.08 (`kfront.py`).
- **Task:** front-knee extension hinge from 0.8 x no-load speed; a wheel-speed bound for the student (W >= 31).
- **Result:** motor rules pass 9 of 9 dashes (knee 33.2-34.4 %, wheel 19.9-28.7 %); 100 m 17.65 / 17.85 / 18.08 s,
  peak 6.39 / 6.33 / 6.26 m/s at W 35 / 34 / 33.

#### 65_m35: the proportional shake rule

- **Parent:** m34 @6399. **Updates:** 299. Re-run with `bash train/run_stage.sh 65_m35`.
- **Teacher:** `m35_teacher.pt` (rt3q10) = model_5500 + the slope rule (`vbias.py`) + the team lead's proportional
  shake rule (`x6qteach.py`: the command drop grows with the shake above the flat-ground level) + the rt3x trims.
- **Task:** teacher labels also on true climbs and on mild rough rows (command > 3).
- **Result:** 100 m 17.62 / 17.84 / 18.06 s; 10 cm blocks 4 failures in 36; slopes 3.48 m/s at 15 degrees; motor rules
  9 of 9 (knee <= 34.8 %).

#### 66_m36b: rough ground at speed

- **Parent:** m35 @6698. **Updates:** 299. Re-run with `bash train/run_stage.sh 66_m36b`.
- **Teacher:** `m36b_teacher.pt` (rt3r25) = rt3q10 with a rough-ground speed-estimate bias of 2.5 m/s (`rbias.py`,
  used only while the body shakes more than flat ground does at that speed).
- **Task:** teacher labels on all unloaded rough and obstacle rows at full copy weight; rough-tile top commands
  3.5-7.0 m/s.
- **Result** (`submission/MODEL_CARD.md`, `logs/eval/m36b/`): 100 m 17.53 / 17.72 / 17.92 s, peak 6.41-6.49 /
  6.37-6.41 / 6.28-6.32 m/s at W 35 / 34 / 33; uneven 4 cm at command 7 4.03 m/s (m35 2.99); blocks 5 cm 3.32 m/s
  (2.57); 10 cm blocks 14 failures in 108 runs (m35 22); 0 failures in 36 pushes per W; motor rules: knee 34.9 % at
  W 33 / 34, 35.1-35.3 % at W 35.

### Stage 67: sim-to-real (5 Dec)

**Sim-to-real tests.** The scenario evaluator gained switches for the gaps between simulation and the real robot
(`eval/scenario/eval_obj4.py`, all off by default) and a sweep that runs them as distributions
(`eval/scenario/hw2_sweep.py`, results in `logs/eval/m38/hw2/`):
- timing: fixed, drifting (0-20 and 6-30 ms) and jumping (6 -> 20 ms) action delay, random and scripted single /
  double missed commands (`XT_TICKMISS_*`), a stale sensor frame, the policy loop at 45.5 / 55.6 Hz;
- motors: kp / kd x0.8-1.2, braking above the no-load speed (`XT_OVERSPEED`), battery sag (`XT_VSAG`), weaker legs,
  joint friction / armature (`XT_JOINT`);
- sensors: IMU mounting tilt and filter lag (`XT_IMU`), attitude error under acceleration (`XT_IMU_ACC`);
- operator and ground: joystick-style ramps, full yaw / sideways at speed, release and relaunch, full reverse at
  cruise, the stick past the 7.0 clip, 10 kg payload, grass friction 0.5 / 0.35 / 0.2 and a grip step;
- scoring: fall, self-contact, unfinished run, and for braking a real stop (planar speed < 0.25 m/s through the last
  0.5 s, no reversal); qualification on fresh seeds 10000-10059 that no choice was made on.

The tests found one mechanism behind most of m36b's failures under timing faults and stiffer motors: at full speed
the front and rear wheels on one side touch (centre gap below ~172 mm).

#### 67_m38: sim-to-real (the submission until 5 Dec night)

- **Parent:** m36b @6997. **Updates:** 299. Re-run with `bash train/run_stage.sh 67_m38`.
- **Teacher:** `g04_for_m38.pt` = m36b with the two front thigh targets offset by -0.04 rad, gated by the forward
  command (0 below 5.0 m/s, linear to full at 6.5 m/s; `train/teachers/gjoff.py`, rebuilt by
  `build_teacher_67.sh`). The offset was chosen with Steer-Search-Distil (`docs/METHOD.md`, section 6): a
  one-parameter grid over rear (+0.06 to +0.15 rad) and front (-0.03 to -0.07 rad) thigh offsets on common random
  numbers; the rear offsets made the calf touch the hip under kp x1.2; front -0.04 rad passed and, as a wrapper,
  failed 29 of 960 fresh-seed runs against m36b's 223.
- **Task and recipe:** the stage-66 stage file with this teacher and learning rate 1e-5. The training tree carries
  later options (`XT_M37_*`: missed ticks, gain spread, braking above no-load, motor scaling); stage 67 used none.
- **Result** (`submission/MODEL_CARD.md`, `logs/eval/m38/`), fresh seeds 10000-10059, command 7, W 34, 60 seeds x
  4 tasks (dash, push, brake, uneven 4 cm), failures m36b -> m38: drifting delay 0-20 ms 81 -> 6, delay jump 56 -> 0,
  double missed command 34 -> 9, kp x1.2 52 -> 30; also 2 % missed commands with 6 ms delay 9, kp x1.2 with kd x1.2 13,
  battery sag 0, nominal 0. Drifting delay 6-30 ms / 5 % missed commands / friction 0.2 / grip step 0.5 -> 0.2
  (36 seeds, dash + uneven): 50 -> 12, 12 -> 10, 9 -> 5, 10 -> 9 of 72. IMU tilt, filter lag and acceleration tilt,
  45 / 55 Hz loop, joint friction 0.2-0.5 N m, joystick cells under drifting delay (11 -> 0 of 36), 10 kg payload,
  full reverse at cruise (5 -> 1 of 24), command past the clip: no new failures. Battery (12 seeds per W): 100 m
  17.91 / 18.11 / 18.32 s, peak 6.29 / 6.22 / 6.16 m/s at W 35 / 34 / 33 (m36b 17.53 / 17.72 / 17.92 s); 0 failures
  on dash, 20 ms dash, braking, turning, uneven, slopes, steady commands; 0 of 36 pushes per W; 10 cm blocks 19 of 108
  (m36b 14). Held speed at command 7 (W 35): 6.17 m/s (m36b 6.23); motor rules 9 of 9, knee <= 34.9 %.

### Stage 68: the knee-fold floor (5 Dec night)

**Hard-constraint suite.** The team's test suite (`logs/eval/m38a/suite_1348/`) gathers the team's evaluators (the
scenario suite, a teammate's m40 simulator cells, the Blade Runner and DUNE ladder / field checks, and the rl_ownfast
critic battery) into 3303 cases, merged to 1482 by removing near-duplicate physical conditions, then to 1348 by removing
conditions outside the challenge (delay > 30 ms, payload > 10 kg, slope > 25 deg, obstacle > 10 cm, wheel W < 30
rad/s, non-grass surfaces). Pass = no fall, no self-contact, no body contact, finished. Ten seeds per model (seed k
adds 1000 k to every case's simulator seed): m36b 1245.3, m40 1249.1, m38 1252.4 per seed. m38's largest failure class
was self-contact (52 of 96 failures on seed 0; 46 knee into hip): in those runs the calf target folds to -2.4 ... -2.9 rad
against about -2.19 (front) / -1.98 (rear) in a clean dash.

#### 68_m38a: knee-fold floor (the submission)

- **Parent:** m38 @7296. **Updates:** 299. Re-run with `bash train/run_stage.sh 68_m38a`. Trained on a cluster GPU
  (RTX 6000 Ada, about 40 min; CUDA allocator `expandable_segments:False` for that machine's driver, allocator only).
- **Teacher:** `f220_for_m38a.pt` = m38 with the calf targets clamped at >= -2.2 rad (front) and >= -2.0 rad (rear);
  every other output is m38's (`train/teachers/steer.py`, rebuilt by `build_teacher_68.sh`, largest action difference
  0). Chosen with Steer-Search-Distil (`docs/METHOD.md`, section 7): 11 wrappers of m38 (braking ramp, calf / thigh rate
  limits, knee floors) on the 1348 cases, seed 0; the knee floor alone removed the self-contact class; f220 scored 1296
  (+44 over m38, 52 fixed, 8 broken), +0.24 s per 100 m.
- **Task and recipe:** the stage-67 stage file with this start and teacher (learning rate 1e-5). Same training code.
- **Result** (`submission/MODEL_CARD.md`, `logs/eval/m38a/`):
  - Suite, 1348 cases: seed 0 1291 (the seed the teacher was chosen on); seeds 1-9 1287.6 per seed against m38 1252.4,
    m40 1248.9, m36b 1245.4 (better than m38 on 9 of 9 seeds). Self-contact on seed 0 52 -> 25 (knee into hip 46 -> 17),
    body contact 15 -> 5. Still failing: payload stops, 8-10 cm blocks at speed, the DUNE joint-stop and heat checks
    (as every model).
  - Another team branch's 76-case sweep (`eval_scenario_dhav1w.sh` of vel-est-split-arch, wheel 40), 30 seeds: 71.8 / 76
    per seed against m38 71.1 and m36b 68.5. Fixed: off-centre 25 kg payloads (m25_y-7: 30 -> 0 of 30), drop-and-brake
    (30 -> 0). Worse: unrecovered large sideways pushes (65 against m38's 33 of 2280 runs).
  - Sim-to-real qualification, fresh seeds 10000-10059, command 7, W 34, 60 seeds x 4 tasks, failures m38 -> m38a:
    kp x1.2 30 -> 1, kp x1.2 with kd x1.2 13 -> 4, drifting delay 0-20 ms 6 -> 5, 2 % missed commands with 6 ms delay
    9 -> 6, double missed command 9 -> 15, delay jump 0 -> 0, battery sag 0 -> 0, nominal 0 -> 0 (all eight: 67 -> 31 of
    1920); double miss during the 250 N push 9 -> 10 of 60.
    Fresh seeds 10000-10035, dash + uneven, of 72: drifting delay 6-30 ms 12 -> 13 (0 in the dash), 10-40 ms 38 -> 21,
    5 % missed commands 10 -> 12, friction 0.2 5 -> 6, grip step 9 -> 1. IMU tilt / lag / acceleration tilt, loop rate
    45.5 / 50 / 55.6 Hz, joint friction, joystick cells, grass friction, 10 kg payload, full reverse, the stick past the
    clip (12 seeds x 4 tasks): no failures; stale sensor frame on uneven 4 of 12 (m38 3).
  - Battery (12 seeds per W; same machine as an m38 re-run): 100 m 18.37 / 18.64 / 18.95 s, peak 6.07 / 5.98 / 5.89 m/s
    at W 35 / 34 / 33 (m38 there 17.91 / 18.10 / 18.34 s); 20 ms delay costs 0.64-0.76 s (m38 1.05-1.08); 0 failures
    on dash, 20 ms dash, braking (stop in 9.1 m against 9.6), 0 of 108 top-speed pushes, turning, uneven, slopes
    (3.06 / 2.12 m/s at 15 / 25 deg, W 34), steady commands, 10 kg payload (4.72 m/s, shifted 4.59 / 4.49); drifting
    0-20 ms delay 1 of 36 (one self-contact); 10 cm blocks 18 of 108 (m38 23).
  - Motor rule (`eval/scenario/motor_rules.py`, physics rate, 9 of 9 dashes): worst knee 28.9-30.4 % (m38 33.7-34.8 %,
    m36b 34.1-35.2 % with the same script); thigh 14-16 % (m38 24 %); any wheel above 35 rad/s 0-6 % of the dash.
  - Other checks (`logs/eval/m38a/extra/`): leg peak torque x U[0.75, 1] with random mirror / plateau braking, 20 cases:
    20 / 20 (m38 19, m36b 20); half gravity, 20 cases x 10 seeds: 172 / 200 (m38 171, m36b 176); a 0.5 m road between
    15 deg slopes with swerves, drifting delay and 2 % packet loss: 10 / 10 seeds (all three).

**Evaluator changes in this stage.** `eval/scenario/eval_obj4.py` counts, with `XT_EVAL_DUTY=1`, the applied torque at
>= 95 % of the signed limit per physics step (`a95`, next to the requested-torque count `c95`); `eval/scenario/motor_rules.py`
runs and reports the motor rule from it (it reproduces the published m36b and m38 tables within 0.4 points; the
original laptop script was not kept). `eval/scenario/hw2_sweep.py` called `scripts/eval_obj4.py` from inside
`eval/scenario/` and failed from a fresh clone; it now calls `eval_obj4.py`. Its loop-rate factors `hz45` / `hz50s` /
`hz55` read `<package>/deploy_hz<NN>.yaml`, copies made by a script that was not kept; `hw2_sweep.py` now writes them
from the package's `deploy.yaml` when they are missing (identical to the copies used for m36b and m38).

---

## 3. Known gaps

- **The p2 teacher file was lost and is rebuilt.** The posture teacher of stage 45 was rebuilt from its recorded
  settings (`train/teachers/build_p2_teacher.sh` -> `checkpoints/teachers/m3_for_p2_rebuilt.pt`): same base file as the
  original (p1 @2080, identical md5), same two layers; the `pwrap.py` of that day and today's give identical actions.
  It cannot be compared with the lost file itself.
- **Phase1 to Phase3 code changed after those runs.** Stage numbers in `phase3_env_cfg.py` were renumbered while
  the work went on (old stages 3 / 4 / 5 became 4 / 5 / 6, then the speed stage was inserted as 5), and the first
  Stage 2 variant was reverted. Today's `phase3_env_cfg.py` at a given `XT_STAGE` is therefore not byte-for-byte
  what ran. The code each of stages 01 to 14 actually ran on is copied, exactly, into `train/code_states/<NN_name>/` (named after the last checkpoint each produced)
  (`bash train/code_states/verify.sh` checks the copies); `train/LINEAGE.md` lists the commit per stage and the command
  that re-runs it from that copy. Some of
  those commits were made shortly after the run, so a few early stages are reconstructed rather than exact; the
  command notes say which.
- **Entry 59 (stage 15)** ran on a separate code line. Its code state is in `configs/15_entry59/code_state/`: the
  base commit, the git diff stored at the run's start, the new Phase 7 files and the recorded demonstrations
  (`entry_demo.npz`). The algorithm, runner config and demonstrations predate the run; the task-config file in that
  folder was saved a few hours later, so the run's own `env.yaml` is the authoritative task config.
- **Console logs** exist in full for stages 15 to 53. For stages 08 to 11 and 14 the last ~2000 lines (the end of
  training) survived in the training machine's terminal history (`*_console_tail.log.gz`). Stages 01 to 07 and 13
  printed to terminals that were not kept. Every stage's curves, configs and checkpoints are shipped.
- **Stages 46 to 48 (s3b, s3d, m3) ran on a second training machine** with the same code and launcher. Results there
  are not bit-identical to the main training machine.
- **Training tree.** The code in `xterra_loco/` is the training machine's tree as it trained stages 67 and 68 (m38,
  m38a; stage 68 ran on a copy of it that differs only in comment wording). The task options used by stages 33 to 68 are all present in it and default to off (later options, `XT_M36_OBS_GAP` and
  `XT_M37_*`, are also off unless set), but earlier stages ran on earlier states of the same files.
- **model_5500.** The teachers of stages 63 to 66 wrap `model_5500`, a checkpoint the team lead trained on 4 Dec
  outside this chain (from m22, with the wheel limit randomised 30-40 rad/s). It is not a stage of the chain; it is
  shipped as a teacher input (`checkpoints/teachers/inputs/model_5500_jit.pt`) and is inside every one of those
  teacher files.
- **ww1 (the run behind model_5500).** model_5500 is checkpoint 5500 of the side run ww1 (section 2, "ww1"), trained
  in the own-fast tree on the team's Tinkering machine from 3 Dec 21:58 UTC (4 Dec 03:28 IST). Its raw checkpoint
  (`checkpoints/ww1/model_5500.pt`, md5 `aa0131c9b0294987f3cbb60d6ba776e2`, the file on the training machine), its own
  export (same actions as the teacher input), configs, launched stage file, curves and code state are shipped. Its
  stage file was rebuilt from the stage-57 file (slope share 0.12, not m22's 0.15; the run's `env.yaml` confirms
  0.12). No console log was kept.
- **Stages 58 to 68 have not yet been re-run from a fresh clone.** Their stage files are the files the runs were
  launched with (paths rewritten), and their teachers rebuild exactly.
- **Teacher provenance.** `tuv_for_m11.pt` is the locally built copy of the m11 teacher, not the file fetched from
  the training machine. `tv6_for_m14.pt` is the file the training used; `build_m14_teacher.sh` compares a rebuild
  with it.
- **Results are as recorded at each stage.** Until 28 Nov the leg motors could brake at the plateau, and before 24
  Nov many numbers are on the linear law. Results of different stages are not all comparable.

---

## 4. Explored and not used

Each line is a run or task that was tried and is not on the path to m38a.

- 5 Dec, sim-to-real: m37a (from m36b with missed commands, gain spread and braking above no-load in training; not
  better than m36b); rear-thigh offsets (calf-hip contact under kp x1.2); the constant front-thigh offset folded into
  the output bias (most robust, but a hand-edited network, used only as a teacher); m39 (m38's recipe + weaker-motor
  randomisation; no better); m40 / m40k (copy of the constant-offset teacher, without / with stiffer-gain rows; no more
  robust than m38 and slower at mid commands).
- 5 Dec night, Steer-Search-Distil round 2 on the 1348-case suite (`logs/eval/m38a/ssd/`): braking ramp 1.0 / 2.0 m/s
  (-1 / -1 against m38), calf rate limits 0.6 / 0.45 rad per step (+3 / +5), thigh rate limit 0.7 (-14), knee floors
  f245, f230, g245_210, g245_200, g235_220 (+26 to +34); f220 (+44) was distilled. m40 @7100 (copy of the constant
  front-thigh offset): 1249.1 per seed on the suite, below m38.

- Phase3 Stage 2, first variant: per-terrain wheel friction and a wheel command delay; lost the 10 cm curb climb.
- Phase3 Stage 4, first attempt: +-4 N m yaw moment and a stance-symmetry penalty; drift swung between checkpoints.
- Phase3 Stage 5, first run: speed-exam ceiling 6 m/s without a sprint lane; never passed 4.2 m/s.
- Phase3 stages 6 to 8 (sideways trot sync, wheel feed-forward, hardware polish): defined, not on the path.
- `Phase3-EvalContact` fine-tune of 9799 on the evaluator's wheels: plateaued at about 10200.
- `Phase3-Course` Run 1: target caps never moved (NaN progress, caps by spawn tile).
- `Phase3-Robust` (long stairs, bars, dash lane) and `Phase3-Safe` (self-contact ending, payload corners, 2 m drop):
  implemented, never trained.
- `Phase4-Deploy` / `DeploySpeed`: ending on every limb contact from update 0 made the policy stop using its legs.
- `Phase4-M` / `MPen`: smoke tests only; MPen became the base of FastV65.
- `Phase4-Fast` bands V70 / V70R / V75 and a doubled progress reward: slower than V65.
- Speed trials from the stage-12 soup: fastest on the measured law but off line and 40 of 46 on the battery.
- `Phase4-Stab3` to `Stab7` (full targets on hazards, LR ceiling, payload severity curriculum, sprint rehearsal,
  loaded pitch-rate cost): all lost speed.
- Weight soups of Stab2 checkpoints: no significant difference from Stab2 @250.
- `Phase4-Polish` (launch profiles and launch cohort): kept the sprint, did not fix the launch dip.
- `Phase4-Meas` / `Gait` / `Launch` fine-tunes on the measured law: lost the sprint, controls included.
- `Phase4-Night56` half-bound and flying-trot runs: terrain rose, sprint decayed.
- Weight blend of Stab2 @250 with the half-bound checkpoint: marginal, with failures of its own.
- Arm 8 (loaded uneven lane) and arm 9 (arm 8 + masked anchor): sprint kept by arm 9 but loads worse.
- Arm 11b (arm 11 continued): terrain up, falls and launch dip up.
- Arms 12c / 12d (self-slowing payload terms): worse falls and dip.
- Arm 13 (push recovery and ripple cohorts) and arm 14 (overshoot cost): below gate.
- S1 (direct speed incentive above 6 m/s): cruise 6.19 -> 5.95 m/s.
- Arms 15c / 15c2 (speed-before-height uneven table): parent regression; not continued.
- Arm 16 (loaded-launch pitch cost): judged on single noise-free runs; not continued.
- Arm 17 (loaded cohorts stand before launch): not continued.
- Arm 19 (loaded pothole curriculum) and arm 20 (event-triggered front-leg support): no forward-high success.
- Arms 20a / 20a2 / 20a3 / 20b (running-posture terms): broke 10 cm steps.
- Arms 20e / 20f / 20h / 20j (launch imitation variants): 20f cut the obstacle wheel gap 179.6 -> 154 mm.
- CleanScratch-1 (new task from scratch): stopped at 2.0 m/s without yaw.
- RL stepping-turn runs Y0 / Y1B / Y2C: never produced 30 mm steps.
- SX and S-RL sprint runs from YS3: topped out at about 5.9 to 6.0 m/s held.
- Clone line of a team-internal flying-trot policy (R3D0b, R3D1) and torque-compliance runs (TQ*, RTPD, TQF): fast
  but self-contact on obstacles and 58 to 60 % all-wheel flight.
- Objective A variants a1b / a1c (weight 5 and weight 1, 120 updates): a1d / a1e kept.
- B1b (contact ending without a hold): no-delay speed fell 6.18 -> 5.70.
- B2 / B2b / B3 (push recovery costs, track-frame drift, rough speed caps): did not fix 20 ms on rough.
- Objective C runs (C1 payload on bars, C2 front-shift distillation, Plan M load-gated merge): parked.
- Objective D1 (command-gated copy of a1e's turning, no PPO): superseded by D2.
- d2c / d2d / d2e (delay overshoot, turn-only knee cost): not screened or stopped.
- d6a / d6b (turn scrub, dwell and guard terms at speed): reduced scrub only by turning less.
- e1 (dual-multiplier motor budget): plateau at about 5.95 m/s.
- e7 to e10 (flat-only wheel bound, straight-only trims, turn holds, wheel bound alone): lower wheel gap or speed.
- p3 @2319 (command correction distilled): obstacle wheel distance 174.7 mm; rejected.
- Command-correction lookup table in front of p2: dropped; it is a wrapper, not the trained network.
- s3a / s3c (other speed stage-3 teachers): not continued.
- m1 and the hand-over wrapper toward the clone donor: faster but weaker on pushes and obstacles.
- m2a (contact ending on every tile, push episodes at top speed), m4 (stomp): rejected.
- m8 (hip rule on every row): halved the turn on the spot.
- m9 (boost on slopes only): 10 cm blocks 7 of 18.
- m10 (m11 recipe with the stride, 80 updates): 12 of 36 delayed dashes touched wheels.
- Knee-torque governor `gov9.py` and its copies: peak 6.25 m/s, knee share unchanged.
- m15l / m15l2 launch reward runs after m14: no change, or everything moved.
- Other sprint rule teachers after m14 (`wshow2.py`, `tpush.py`, `gquiet.py`): not trained into a shipped model.
- m16a-e (other draws and settings of the stage-55 recipe) and m17b (stage 57 with the quiet-ground rule on m16g as
  the teacher: obstacle group 97 of 108): not used.
- After m17a (3-4 Dec, not on the path): m18s, m18t, m18u (slope teachers: stall or low clearance at 25 degrees);
  m19 (stopped); m20 (smoothing labels on every row lost the 10 cm blocks); m21 (stance shift: 100 m +0.054 s);
  m22b, m23, m23b (more drifting delay, wheel-gap hinge: new failures in clean cells or no gain); m24p (plain PPO
  under the wheel limit: 4.7 m/s); m27-m29 (teacher T6 folded the rear knee into the hip under the braking law);
  m30 (fastest under the limit, peak 6.59, but failed the wheel-gap and motor rules); m31, m33 (gap floors / wheel
  hinge variants of m32); m36, m36a, m36c (other routings of the stage-66 rough-ground teacher).
