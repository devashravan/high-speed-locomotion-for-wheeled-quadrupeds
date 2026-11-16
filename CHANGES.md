# CHANGES: branch `rith-run`

All changes since the branch point `eba1e80` ("Add new_env_cfg.py", Soumil's restructured branch). Everything is **additive**:

- 11 files, +1299 lines, 0 deleted;
- no existing task, config or MDP term changes behaviour;
- the actor observations, actions, network, PD gains, action scales, wheel clip, 50 Hz rate and `deploy.yaml` format are all unchanged (deploy contract intact).

| Commit | Summary |
|---|---|
| `a0e0ca7` | `highspeed_run` tasks: Stage 5 (speed) + Hound recipe, trot / bound |
| `a7173d5` | `highspeed_run` fixes: per-episode dash from a 2.5 m/s cap, std cap 0.5 |
| `f5ea671` | `highspeed_stride` tasks: stroke gait inside the motor operating region |
| `72759a4` | `highspeed_stride2`: fall-tolerant exam above 3.4 m/s, softer running pushes, more stride pay |

## Results so far (MuJoCo sim2sim, 100 m flat from standing)

| Policy | 100 m | Cruise speed | Gait |
|---|---|---|---|
| Submitted Soumil `model_7299` | 27.2 s | top 3.80 m/s | rolling + small leg assist |
| Manit `p5_student` | 24.6 s | ~4.05 m/s | rolling |
| `highspeed_run` trot run 2, `model_2800` | 33.3 s | ~3.0 m/s | rolling (failed) |
| `highspeed_stride_warm`, `model_2000` | 21.76 s | ~4.8 m/s | flying trot |
| **`highspeed_stride2`, `model_3500`** | **20.2 s** | **~5.25 m/s** | flying trot |

Our proxy reads ~3% high, so `model_3500` should be about 5.1 m/s on the leaderboard (leader 5.15, xTerra baseline 5.54). It has not yet been run through the 23-scenario stability gate.

---

## 1. `highspeed_run` (`a0e0ca7`, `a7173d5`)

New files: `config/dhav1w/highspeed_run_env_cfg.py`, `highspeed_run_rl_cfg.py`.

Base: `new_env_cfg` (Soumil stages 1–4) + an estimator label group + soumil_old's Stage 5 ported. The speed gate is g = clip((|vx_cmd| − 3.2)/1.0, 0, 1). As g goes 0 → 1, these stride penalties fade:

- `joint_pos_penalty` ×(1 − 0.9g);
- `wheel_air_dwell` and `wheel_contact_cycles` off;
- `lin_vel_z` ×(1 − 0.9g), `ang_vel_xy` ×(1 − 0.8g);
- `flat_orientation`, `base_height`, `action_rate`, `smoothness` ×(1 − 0.5g);
- the energy bonus is off at speed.

Plus `wheel_overspeed`.

Hound recipe (Shin et al.):

| | Change |
|---|---|
| A2 | 25% of time-outs restart from their final state (`record_continue_state`, `continue_from_recorded_state`); first command within ±2 m/s of the speed |
| A3 | at-rest starts ramp the command over 1 s |
| A4 | ceiling 7 m/s. Dash episodes: 35% of flat-column episodes command vx ~ U(4.5, 7), excluded from the speed exam, only once the cap reaches 2.5 m/s (`XTerraRunVelocityCommand` in `mdp/commands.py`) |
| A5 | forward tracking ×(1 + g) |
| A6 | trot variant `trot_gait` +1.0·g (mirror OFF); bound variant `bound_gait` 1.0 (mirror ON) |
| B1 | `landing_descent` (touchdown downward speed) −2·g |
| B2 | `swing_height` (8 cm clearance) −1·g |
| C1 | entropy 0.005, action std cap 0.5 |
| C2 | terrain: flat 0.40, rough 0.15, slopes 0.10 + 0.10, obstacles 0.15, stairs 0.10 |

New MDP code: `rewards.speed_gated`, `trot_gait`, `wheel_swing_height`; `commands.XTerraRunVelocityCommand(Cfg)`; `domain_randomization.record_continue_state`, `continue_from_recorded_state`.

Tasks:

- `xTerra-Mjlab-Velocity-HighSpeedRunTrot-Dhav1w-Phase3`
- `xTerra-Mjlab-Velocity-HighSpeedRunBound-Dhav1w-Phase3`

**Results:**

- Run 1 (`a0e0ca7`) was stuck at a 0.5 m/s cap: dash falls were counted in the exam, and the std cap of 1.0 was too high. Both fixed in `a7173d5`.
- Run 2 froze at a 3.8 m/s cap, real speed ~3.4 m/s. **It rolls** on all four wheels in MuJoCo; the trot reward pays 0 while rolling.

## 2. `highspeed_stride` (`f5ea671`)

New files: `config/dhav1w/highspeed_stride_env_cfg.py`, `highspeed_stride_rl_cfg.py`. Builds on the trot `highspeed_run` env.

**Physics behind it.** The motors follow τ_max = sat·(1 − |ω|/ω_nl):

| Motor | sat | ω_nl |
|---|---|---|
| hip / thigh | 40 N·m | 19 rad/s |
| calf | 80 N·m | 9.5 rad/s |
| wheel | 14 N·m | 45 rad/s |

Running purely on the legs at 5 m/s would need the thigh at ~14 rad/s, with ~25% of its torque left. With a stroke gait, the wheels roll at ~3.3 m/s and the stance legs sweep their wheels back under the body (v = ωR + s), so 5 m/s needs only a ~1.6 m/s stroke.

| | Change |
|---|---|
| S1 | `stance_stroke` +1.0·g: signed stroke speed (trunk − axle forward speed) of grounded wheels, clip 2 m/s. Backwards on the ground pays, forwards on the ground costs |
| S2 | `beyond_roll_speed` +1.5 (from Manit Phase 5): the share of the command above 3.2 m/s actually reached |
| S3 | `stance_leg_power` +0.5·g: net grounded-leg power / 200 W, only while slower than commanded |
| H1 | **Hound MOR** `motor_operating_region` −0.5: PD torque demand outside each leg motor's torque–speed region. `joint_torques` fades out at speed, `joint_torque_rate` ×(1 − 0.9g) |
| R1 | `action_rate`, `smoothness` ×(1 − 0.8g); `ground_reaction_force_moving` ×(1 − 0.8g); `soft_landing` ×(1 − 0.5g) |
| R2 | swing clearance 8 → 5 cm |
| C1 | speed exam relative-error-only above a 3.4 m/s cap (`curriculums.speed_from_tracking_stride`, from Manit Phase 5); optional start cap |
| C2 | dash 4.0–6.5 m/s |
| RL | entropy 0.008 |

Tasks:

- `xTerra-Mjlab-Velocity-HighSpeedStride-Dhav1w-Phase3`: from scratch.
- `xTerra-Mjlab-Velocity-HighSpeedStrideWarm-Dhav1w-Phase3`: cap starts at 3.0; `--warm_start` from run 2 `model_2800`.

**Results:**

- Warm run: a stroke trot appeared within ~300 iterations. `model_2000` cruises ~4.8 m/s (100 m 21.76 s).
- Both runs froze at a 4.7 cap on at-cap falls (~12.5% vs the 8% bar). Tracking was fine.

## 3. `highspeed_stride2` (`72759a4`)

New files: `config/dhav1w/highspeed_stride2_env_cfg.py`, `highspeed_stride2_rl_cfg.py`.

| | Change |
|---|---|
| T1 | above a 3.4 m/s cap the exam raises the cap with falls < 15% (was 8%) and lowers it only above 25%; cap starts at 4.5 |
| T2 | pushes ×(1 − 0.5g) at running commands (`domain_randomization.speed_scaled_push_impulse`): 75–125 N at g = 1, unchanged below 3.2 m/s |
| T3 | `stance_stroke` 1.5, `beyond_roll_speed` 2.0 |
| T4 | dash 4.5–7.0 m/s |

Task: `xTerra-Mjlab-Velocity-HighSpeedStride2-Dhav1w-Phase3`, `--warm_start` from `stride_warm` `model_2000`.

**Results** (run `2026-11-06_13-41-10`):

- Training: cap 6.3, rel_err ~0.22, at-cap falls ~0.18.
- `model_3500` cruises **5.23 m/s** (100 m in 20.2 s).

Measured gait at a 6 m/s command:

- flying trot at 3.7 Hz; no wheels down 38% of the time;
- wheels 38.2 rad/s mean, at their torque limit 98.5% of the time;
- stance stroke 1.8–2.2 m/s;
- calf at its MOR edge 25% of the time.

Known problems:

- yaw tracking at speed is only ~50% (cmd ±0.5 → ±0.25 rad/s);
- constant roll lean −7.5° (asymmetric hip splay);
- touchdown skid up to 1.2 m/s on the rear wheels;
- on uneven ground speed drops to ~3.6 m/s, with a growing ±1.8 m lateral oscillation (steering loop + weak yaw at speed).

## 4. `highspeed_stride_stability` (branch `umang-x-rith`)

New files: `config/dhav1w/highspeed_stride_stability_env_cfg.py`, `highspeed_stride_stability_rl_cfg.py`. Ported unchanged from `umang-old` commit `247de41` (V2-Mid): `terrains/obstacle_terrains.py`, `mdp/step_metrics.py`, `tests/test_obstacle_terrains.py`.

**Why.** On the continuous course at a 6.0 / 6.5 m/s command, `model_3500` hits 52° roll on the blocks, loses its heading after them and doesn't finish. rith-run trains on only 15% of 2–10 cm heightfield obstacles, mostly below the 8.6 cm wheel radius and possible to drive around, so stepping is never required. V2-Mid (V2 + V2-Hard + V2-Step + Mid) taught the VPIES policy to cross blocks, then stairs and the drop. V2's progress clip, 70° `fell_over`, linear yaw term and stall-relaxed air dwell are already in this chain (`new_env_cfg`). `lift_limb_on_face_contact` and `body_lift_when_stalled` are the same code on both branches.

| | Change |
|---|---|
| M1 | V2-Hard's `curb_rings` (no bypass) and `blocks` (separated) columns, 2 → 14 cm, appended last. Mix: flat 0.30, rough 0.10, slopes 0.075 + 0.075, obstacles 0.10, stairs 0.10, curb_rings 0.15, blocks 0.10 |
| M2 | `‖cmd_xy‖` ≤ 3.0 m/s on `curb_rings` / `blocks` (existing `terrain_speed_caps`); promotion bar 0.5 there. Stairs cap 1.0 → 2.0 m/s (model_3500 climbed the course stairs at ~2.3 m/s; yaw cap 0.3 unchanged). The fleet cap, flat exam and dash lane are untouched |
| M3 | `lift_limb_on_face` +0.6, stall gate 0.5 × \|cmd\| |
| M4 | `body_lift_when_stalled` +0.25, only for commands > 0.3 m/s with projected speed < 0.15 m/s |
| M5 | `joint_deviation_hip` −0.10 → −0.25 (hip splay on obstacle edges, and the −7.5° roll lean) |
| M6 | hop-vs-step metrics (`Episode_Metrics/`: `base_vz_abs`, `base_clearance_max`, `base_high`, `airborne_wheels`, `flight`, `long_air`) |
| M7 | speed cap starts at 6.0 m/s; 6000 iterations |

Task: `xTerra-Mjlab-Velocity-HighSpeedStrideStability-Dhav1w-Phase3`, experiment `mjlab/dhav1w_highspeed_stride_stability`, `--warm_start` from `highspeed_stride2` `model_3500.pt`.

**Verified (CPU, mjlab 1.5.3):**
- `pytest tests`: 20 pass.
- All 20 existing tasks' env / play / rl configs are identical to `rith-run`.
- The new task differs from stride2 only in M1–M7. Observations, actions, events and terminations are identical; decimation 4 × 0.005 s.
- 2-iteration runs: stride2 donor → StrideStability `--warm_start`, which transfers actor and critic.
- `deploy.yaml` is identical apart from the recorded starting `lin_vel_x` (4.5 → 6.0).
- Resampled commands peak at 3.0 m/s on curb_rings and blocks, 2.0 on stairs, and ~7 on flat (dash).

**What to watch:**
- `Episode_Reward/lift_limb_on_face` > 0, and `terrain_levels/fall_frac/{curb_rings,blocks}`.
- `speed_cap_x` holding near 6.
- `flight` / `base_high` per column (the flat stride already has flight, so read the obstacle columns).
- 100 m dash time every ~500 iterations: it must stay at about 20–21 s.
- Course at 2.5 / 3.0 m/s with `--corridor-speed 1.0`.

**Run 1 (Tinkering, 1536 envs, from stride2 `model_3500`), at about iteration 2,760:**
- The speed cap fell 6.0 → 5.6, then recovered to 6.0.
- The terrain mean rose 0 → 7.6 (max 19).
- Block falls went 14% → 6%; curb rings ~24% and stairs ~21% are flat.
- `flight` holds at ~0.054 and `base_high` rose to ~0.03.
- `model_800`'s 100 m dash took 22.6 / 22.2 s at 6.0 / 6.5.
- **M3 and M4 barely fire** (`lift_limb_on_face` ~0.001, `body_lift_when_stalled` ~0.0005 per episode, against ~0.75 for `track_lin_vel_x`). The stall bar `clip(0.5 |cmd|, 0.10, 0.50)` is V2-Mid's, trained near 1 m/s. At 2.5–3.0 m/s the robot climbs over, steers around or falls, and almost never drops below 0.5 m/s. That leads to §5.

## 5. `highspeed_stride_stability2` (branch `umang-x-rith`)

New files: `config/dhav1w/highspeed_stride_stability2_env_cfg.py`, `highspeed_stride_stability2_rl_cfg.py`. Builds on `highspeed_stride_stability`.

| | Change |
|---|---|
| S1 | `lift_limb_on_face` stall bar `clip(0.5 \|cmd\|, 0.10, 1.5)`. The max goes 0.50 → 0.5 × the 3.0 m/s obstacle-column cap, so on every column where crossing is trained the gate is exactly "lost half the commanded speed". Above 3 m/s (heightfield obstacles / rough) it stays at 1.5 m/s, so wheels that brush a bump while the robot accelerates toward a fresh 6 m/s command are not paid. The face-contact gate keeps it off flat ground. Weight 0.6 → 1.0 |
| S2 | `body_lift_when_stalled` unchanged (absolute 0.15 m/s). It has no face gate, so a relative bar would pay the trunk bobbing during every acceleration |
| S3 | `curb_rings` / `blocks` height 2–14 → 2–20 cm, the course's block range (`_course_builder.py`: 10–20 cm) |

Task: `xTerra-Mjlab-Velocity-HighSpeedStrideStability2-Dhav1w-Phase3`, experiment `mjlab/dhav1w_highspeed_stride_stability2`, `--warm_start` from `highspeed_stride_stability` ~`model_3000.pt`. The runner cfg is unchanged (6000 iterations).

**What to watch:**
- `Episode_Reward/lift_limb_on_face` should rise clearly above 0.001 (~0.01–0.05), together with falling `fall_frac/{blocks,curb_rings}`. If it rises without those falling, it is leaking on rough ground.
- The terrain levels on curb_rings and blocks (same row = taller now).
- The 100 m dash at ~21–22 s.

**Results.** Run `2026-11-06_20-25-56_from_stab3000`, 4000 iterations. Course eval, one seed per speed:
- `model_2500` finishes the course (uneven, 10–20 cm blocks, stairs, drop, corridor at 1.0 m/s) at all four speeds, 2.5 / 3.0 / 3.5 / 4.0.
- `model_2500` runs 100 m in 21.46 / 21.32 s at 6.0 / 6.5 m/s.
- `model_3500` and `model_3999` lose the course at 3.5–4.0. `model_1500` gets stuck on the blocks at 2.5.

For comparison, gait_sprint4 `model_300` (`rith-run`):
- 100 m in 17.84 s (6.5 m/s); 19.84 s at 6.0 with 10 kg.
- Course, seeds 0–2: 3/3 at 2.5, 1/3 at 3.0 and 3.5, **0/3 at 4.0** (falls on the blocks).
- 100 m of 10 cm blocks: 3/3 at 4.0, 1/3 at 5.5.

## 6. `highspeed_stride_stability3` (branch `umang-x-rith`)

New files:
- `mdp/obstacle_speed.py`;
- `config/dhav1w/highspeed_stride_stability3_{env,rl}_cfg.py`;
- `tests/test_obstacle_speed.py`;
- `scripts/tb_key_scalars.py`.

Builds on `highspeed_stride_stability2`.

**Why.** stab2 `model_2500` is the obstacle expert of the planned two-expert policy; gait_sprint4 is the speed expert. The gate hands over at 3–5 m/s, so the two experts must overlap there. But stab2's curb-ring and block columns never command more than 3.0 m/s.

| | Change |
|---|---|
| T1 | `obstacle_speed_cap_from_levels`: the curb-ring / block command cap starts at 3.0 m/s. It rises by 0.25 m/s at most every 100 iterations while those columns' mean terrain level is ≥ 7 (~8.3 cm, the wheel radius), up to 4.5. It drops by 0.25 (not below 3.0) when the level falls below 5. A fixed 4.5 would put 20 cm blocks at 4.5 m/s from the first iteration; a fall-rate gate would fight the terrain curriculum. Stairs stay at 2.0 |
| T2 | `lift_limb_on_face` → `lift_limb_on_face_impact`. "Losing speed at a face" = face contact AND `\|cmd\| − v > 0.4 \|cmd\|` AND filtered forward acceleration < 0.5 m/s² (not speeding up). There is no 1.5 m/s ceiling: the acceleration test now does the ceiling's job, so the run-up after a fresh fast command is ignored. Weight 1.0 |
| T3 | Log-only `Episode_Metrics/face_contact` and `face_speed_deficit`. Their ratio is the mean speed deficit at a face, which calibrates T2's 0.4 |

Task: `xTerra-Mjlab-Velocity-HighSpeedStrideStability3-Dhav1w-Phase3`, experiment `mjlab/dhav1w_highspeed_stride_stability3`, `--warm_start` from stab2 `model_2500.pt`, 4000 iterations.

**Verified (CPU, mjlab 1.5.3):**
- `pytest tests`: 27 pass.
- All 22 existing tasks are identical to `f6770c4`. The new task differs from stab2 only in T1–T3.
- A 3-iteration warm start from `model_2500` runs; deploy.yaml is identical.
- In a live env, block / curb-ring commands peak at 3.0 m/s at the start and at 4.5 after the cap has been raised. Stairs stay at 2.0.

**What to watch** (`scripts/tb_key_scalars.py` mirrors these into a second TensorBoard):
- `Curriculum/obstacle_speed/{cap, level_mean, level/blocks, level/curb_rings}`. If the level never reaches 7 at a 3.0 cap, the cap won't move; lower `level_up`.
- `Episode_Metrics/face_speed_deficit / face_contact`.
- `lift_limb_on_face` against `fall_frac/{blocks,curb_rings}`.
- `speed_cap_x` and `atcap_rel_err`: flat speed must hold.

**Next: the two-expert policy.** BeeTLe (IROS 2025, a blind multi-expert policy) uses the same 3-stage curriculum we planned:
1. train the experts;
2. train the attention RNN **supervised on terrain labels with the experts frozen** (94% accuracy);
3. drop the cross-entropy loss and refine everything with RL.

Two details worth copying:
- each expert has its **own critic**, and the critics are blended with the same weights as the actions;
- the gradient reaching each expert is scaled by its blend weight.

One caution from its results: on flat ground the blended policy covered **less distance than plain PPO/SAC** (339 vs 347/425 m). Expect the dash to cost something.

## 7. `highspeed_stride_robust` (branch `umang-x-rith`)

New files:
- `mdp/robust.py`: termination, rewards, events and curricula;
- `rl/clearance_ppo.py`: PPO with the predictive wheel-clearance pass;
- `rl/std_unfreeze.py`: ported unchanged from rith-run / Soumil;
- `config/dhav1w/highspeed_stride_robust_{env,rl}_cfg.py`;
- `scripts/readme_check_dhav1w.py`;
- `tests/test_robust.py`.

Builds on `highspeed_stride_stability3`. Warm start: stability2 `model_2500`.

**stability3 result** (run `2026-11-10_17-32-11`, read at iteration 2130). The obstacle cap went 3.0 → 4.5 m/s in 500 iterations, because the terrain level stayed above its bar while block / curb falls rose to 31–45 %. The fleet cap held at 6.1. Lesson: gate on falls, not on the level alone (R7).

**Evals of the candidates** (seeds 0–2):

| Checkpoint | Mixed course, 2.5 / 3.0 / 3.5 / 4.0 m/s | 100 m at 6.0 |
|---|---|---|
| stability2 `model_2500` | 3/3, 3/3, 3/3, 2/3 | 21.5 s |
| gait_sprint4 `model_300` | 3/3, 1/3, 1/3, 0/3 | 18.4 s |

| | Change | Basis |
|---|---|---|
| R1 | Terrain inside the PS envelope: no stairs or slope columns, curb rings / blocks 2–12 cm. Mix: flat 0.40, rough 0.20, heightfield obstacles 0.10, curb rings 0.20, blocks 0.10 | PS "flat + uneven terrain, up to ~10 cm obstacles"; team decision (rith-run doc 40.1) |
| R2 | Evaluator wheel contact (wheels condim 6, friction 0.8 / 0.02 / 0.01, solimp 0.001; body geoms condim 3). Per-episode rolling resistance 0.005–0.02 m and contact softness. Fleet cap starts at 5.0 | rith-run measured a ~1.1 m/s gap between condim 3 and the evaluator |
| R3 | `self_contact` termination (> 1 N, every substep; probability ramped 0.2 → 1 over 300 iterations). `failure_penalty` −100 on any non-time-out termination. Predictive wheel-clearance loss in PPO: one PD step ahead, 60 ms, leg FK, hinge at 0.202 m | PS "No self collisions"; rith-run Sprint9 termination (same-side wheel contacts 9/14 → 3/14 cases); stochastic terminations as in CaT (Chane-Sane et al. 2024) |
| R4 | `thigh_stroke_share` +0.5, `calf_speed_over_reserve` −1.0, both × the 3.2 → 4.2 m/s gate | rith-run motor usage: thigh at 9 % of peak power at 6 m/s, on its power limit at 7.6 m/s |
| R5 | Robust lane (60 % of envs) with one severity. Payload box: trunk ±7 / ±7 / −3..+14 cm → ±13.3 / ±13.3 / −3..+26.6 cm (= ±7 / ±7 / +14 cm of robot COM at 10 kg). Push: lateral with probability 0.7, at a point ±0.20 m along the trunk and −5..+15 cm high, full size at any speed | PS COM box and "lateral push of 250 N for 0.1 s"; README "too much DR … means slow" |
| R6 | Wheel friction re-drawn per wheel every 2–6 s (0.25–1.5). Before this it was one draw per run | PS "surface friction cannot be assumed"; grass field |
| R7 | Terrain rows promote only while the column's fall share is ≤ 15 %. Per-column speed caps rise at ≤ 10 % falls (and the level bar) and fall above 25 %. The severity rises while the robust lane falls ≤ 5 points more than the nominal lane | stability3 result above |
| R8 | `stand_still` −0.5 → −1.5 | README stance at zero command: `model_2500` rests 0.113 rad off at the RL thigh |
| RL | `unfreeze_std`: all 16 action stds of `model_2500` were above the 0.5 cap (zero gradient) | rsl_rl clamp; Soumil's fix |

Task: `xTerra-Mjlab-Velocity-HighSpeedStrideRobust-Dhav1w-Phase3`, experiment `mjlab/dhav1w_highspeed_stride_robust`, 4000 iterations.

**Verified (CPU, mjlab 1.5.3):**
- `pytest tests`: 38 pass. The leg kinematics match the MJCF to 1e-6 m.
- All 23 existing tasks are identical to `d762725`.
- A 3-iteration warm start from `model_2500` runs. deploy.yaml differs only in the recorded `lin_vel_x` (6.0 → 5.0).
- Live env:
  - columns 4 / 2 / 1 / 2 / 1;
  - commands peak at 3.0 m/s on curbs / blocks, 4.5 on rough / obstacles and ~7 on flat;
  - pushes are 150–250 N and ~70 % lateral; the lever torque is 0 on the nominal lane and up to ~44 N·m of yaw on the robust lane at severity 1;
  - friction differs per wheel after a patch event;
  - the wheels are condim 6.

**`scripts/readme_check_dhav1w.py` on stability2 `model_2500`:**
- deploy limit: PASS at 6.0;
- stance: FAIL (0.113 rad at the RL thigh; height 0.445 vs 0.440 m; tilt 1.6°);
- dash at 3.0: 34.2 s, CoT 0.48;
- dash at 6.0: 21.5 s, CoT 0.86.

**To confirm with xTerra:**
- Is the ±7 / ±7 / +14 cm COM box the whole robot's COM or the payload's? At 10 kg, +14 cm of robot COM puts the payload COM ~46 cm above it.
- Where is the 250 N push applied?
- Is one self-contact a failure in the hidden evaluation?

## Next (planned, not implemented): `highspeed_stride3`

See the project doc `claude/beyond-4p8-plan.md`.

- turning commands in the fast and dash episodes;
- left/right mirror data augmentation;
- touchdown rim-speed matching;
- `stance_stroke` clip 2 → 3 m/s;
- calf speed reserve + 3 cm swing;
- speed exam only on nominal payload / friction envs.

## How to run

```bash
# warm start, e.g. stride2 from stride_warm model_2000
CUDA_VISIBLE_DEVICES=0 python scripts/mjlab/train.py \
  --task xTerra-Mjlab-Velocity-HighSpeedStride2-Dhav1w-Phase3 \
  --experiment_name mjlab/dhav1w_highspeed_stride2 --logger tensorboard --device cuda:0 --headless \
  --warm_start logs/him_rsl_rl/mjlab/dhav1w/highspeed_stride_warm/phase3/<run>/model_2000.pt
```

Before submitting:

- set `deploy.yaml` `lin_vel_x` to the trained top command (it records the starting range ±0.5);
- submit the `_jit.pt` file;
- pass the stability gate.

Full session log: `docs/doc.md`.
