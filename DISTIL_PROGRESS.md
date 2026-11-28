# Distillation progress report (branch `Arpit_Distil`)

This report covers distilling A10's sprint into our MoE policy, together with the experiments that branch off from it (controls, direct-PPO gait work, curriculum). It continues `MOE_IMPLEMENTATION_REPORT.md` (sections up to M.34) and follows the same rules:
- every number is read from a log, sweep or file;
- an untested explanation is marked **[hypothesis]**;
- failed experiments are recorded as well as successful ones.

Plan documents:
- `PLAN_distillation_a10.md`: the first plan, 2026-11-27.
- The "Final Research Review, Distillation Audit and Implementation Specification" supplied on 2026-11-28 (called *the spec* below). Section 2 audits it against the repository.

---

## 0. Context carried over

### 0.1 Our line up to the student

The full lineage is in `MOE_IMPLEMENTATION_REPORT.md` (H, M); the measured-curve sweep is M.33.

| Checkpoint | Run | Measured sweep (93) | Flat dash | Notes |
|---|---|---|---|---|
| `clear_6800` | `…_clear` (M.23) | 80, 13 self-coll., 3 falls | 19.12 s, 5.38 m/s | wheels saturated 99 % |
| `csw_speed_8800` | `2026-11-26_14-47-15_csw_speed` (M.25) | 81, 10, 3 | 19.27 s, 5.38 | parent of csw_sprint |
| **`csw_sprint_10800`** | `2026-11-27_03-21-33_csw_sprint` (M.31) | **85, 8, 0** | 19.02 s, 5.47 / 5.60 peak | **student and retention teacher** |
| `csw_sprint_10000` | same run | 83, 8, 2 | 18.96 s, 5.49 | fastest of ours |
| `only_stride_9299` | M.26 | 89, 4, 3 (E 18/18) | 20.38 s, 5.09 | wheels saturated 99 %; falls on `stack_bars` at ~2 s |

**Why 10800** (`PLAN_distillation_a10.md` §1.1):
- It has no falls.
- Every one of its 8 failures is a 6–89 ms same-side front–rear wheel touch (`FL|RL`, `FR|RR`) in `mixed`, `stack_bars` and `stack_uneven`.
- The flat-dash plot settles at 5.5 m/s against a 6.0 command with the trunk within ±2°. That is the steady-state gait ceiling of M.30.

### 0.2 The teacher A10

- **Source:** the teammates' split-VPIES ladder, stage A10 "sprint" (commit `5dd0594`, run `2026-11-26_10-58-24_a10_sprint`), `model_200`, warm-started from A8b `model_500`.
- **Ladder doc:** `phase2_split_vpies_progress.md` §7 (full copy supplied 2026-11-28; the committed copy stops at A6). It reports 6.09 m/s held at a 6.0 command (MuJoCo, DC model), at the price of pitch sd 0.28 → 0.64°, roll sd 0.69 → 1.06°, and a same-side wheel gap of 11.8 → 10.6 cm.
- **Interface** (checked, `PLAN_distillation_a10.md` §1.2):
  - Same 60 values per frame (term order, scales, noise) and the same 16 actions as ours.
  - History 50 frames against our 12.
  - `SplitVpiesActor`, available as a JIT file only: (N, 3000) → (N, 16).
  - Trained on the DC leg motor, not the measured curve.

---

## 1. Branch setup (2026-11-28)

- `Arpit_Distil` was created from `origin/Arpit_MoE` at `a1c7ee4`, which includes M.23–M.34. The upstream is unset, so a push can't land on `Arpit_MoE` by accident.
- The local `Arpit_MoE` (at `164f418`, 10 behind origin) is unchanged.
- **The uncommitted edits were carried over** (still uncommitted on `Arpit_Distil`):
  - `scripts/_actuator.py`: the evaluator's `--actuator-model measured`. **This is not committed on any branch**, yet every M.33 sweep depends on it. Commit it on this branch.
  - `scripts/_course_builder.py`, `scripts/eval_course_dhav1w.py`, `scripts/sprint_feasibility_to.py`.
  - `submission/{MODEL_CARD.md, agent.yaml, deploy.yaml, final.pt}`.
- `scripts/rank_sweeps.py`: the local edit (`--payload-cap`) was dropped in favour of origin's version, which has the same filter as `--max-payload` plus the measured-curve knee rule.
- **Backups:**
  - `git stash list`: `stash@{0}` and `stash@{1}` hold the pre-branch edits, both 9 files including the old `rank_sweeps.py`.
  - The untracked local `REPORT_stage_analysis.md` was identical to origin's (apart from line endings). It was moved to the session scratchpad before the switch.

---

## 2. Audit of the spec against the repository

Status values:
- **exists**: in the code and active in the csw_sprint task.
- **exists, inactive**: the code exists, but the task doesn't use it.
- **failed before**: a recorded experiment lost speed or robustness.
- **needs correction**: present but wrong or incomplete.
- **new**: nothing equivalent in the repository.

The effective csw_sprint config was dumped by loading the task (`scripts/distil/dump_cfg.py`); it is listed in §2.3.

### 2.1 Environment, actuator, curriculum

| Spec item | Status | Evidence |
|---|---|---|
| Measured actuator model as the training model | **exists** | `MeasuredDcMotorActuatorCfg` on hip/thigh/calf (DcMotor fields unchanged for `deploy.yaml`), wheels `DcMotorActuatorCfg` 14 N·m / 45 rad/s; `motor_scatter` torque ×0.92–1.08, speed ×0.95–1.03, brake mix 0–1 |
| Measured actuator model in the evaluator | **needs correction** | only in the uncommitted `scripts/_actuator.py` (braking keeps the full effort limit, "no data yet") |
| Actor routing mode | **exists: dense** | `MoeActor` `num_experts=2`, `routing='dense'`, `top_k=1` (unused under dense), gate (128, 64), speed-supervised routing `route_v0` 3.8 m/s, `route_coef` 0.5, high expert 1. The spec's top-1 zero-gradient concern does not apply |
| Push as force, not velocity | **exists** | `horizontal_push_impulse`: 200–300 N, 0.1–0.2 s, cooldown 5–10 s (row-scaled), 70 % lateral; the critic sees `external_wrench`. Spec: 0.1 s, so ours is a superset |
| Payload 10–15 kg, COM ±7/±7/+14 cm | **exists** | `whole_body_payload` 10–15 kg, 25 % none |
| Friction 0.15–1.2 | **needs correction** | ours 0.25–1.5 (hard), 0.6–1.0 (easy), 0.3–1.0 in stacks; 0.15–0.25 is never trained. The judge-like F group (μ 0.2–0.3 cases) passes for every checkpoint (M.33) |
| Latency | **exists** | `actuator_latency` 1–3 policy steps (4–5 in stacks) + physics-step delay 0–8 |
| Independent speed caps per terrain, flat cap separate | **exists** | `terrain_speed_caps_from_tracking` (per column, Wilson bound, `promote_abs_err`), `speed_levels` fleet cap (raise ceiling 6.5), `tracking_weight_from_speed_cap` |
| Curriculum state saved in checkpoints | **needs correction** | `runner.py` saves `xt_curriculum` (caps, levels); `stack_levels` restarts at 0.3 on resume (M.32) |
| Training terrain against the judge's | **needs correction** | M.34: rows 12–19 are harder than the judge's (bars 15 cm, potholes 12 cm under 12 cm bumps); the uneven and bars caps collapse there (M.32) |
| Adaptive command scheduling (BlackPanther2) | **exists, inactive** | `commands.py` `sprint_acs_frac` / `_sprint_acs`; M.15: falls 6 → 3, sweep 95 → 99, but a 0.16 s slower dash than 36899 |
| Self-collision as a termination (CaT-like) | **exists** | `terminations.self_collision` (> 1 N), from Clear (M.22/M.23) |

### 2.2 Rewards (direct-PPO branch B of the spec)

| Spec idea | Status | Term in csw_sprint (weight) / history |
|---|---|---|
| Sprint speed income | **exists** | `sprint_speed` +1 (≥ 3.5 m/s, capped at the command), `sprint_top_speed` +2 (≥ 5 m/s; A10's term, M.31), `directional_progress` +1 (7.5 cap) |
| Effort relaxed at sprint | **exists** | `speed_relaxed` ×0.5 from 4.5 → 5.5 m/s on `swing_negative_work`, `joint_torque_rate`, `soft_landing`, `ground_reaction_force_moving`, `leg_torque_soft_limit` (M.31) |
| Thigh-driven stance sweep | **exists** | `stance_retraction` +1 (max 3 rad/s), `stride_stroke_length` +2 (M.25, Speed). `stance_thigh_sweep` exists but is inactive |
| Drive posture / load sharing | **failed before** | `only_drive` (M.30): legs at the torque limit 6 % vs 59 %, dash 1 s slower; `csw_drive` (M.32) collapsed (stroke 0.08, cap 5.8). Not to be repeated |
| Front touchdown reach | **exists** | `front_touchdown_reach` +3 (`touchdown_reach`) |
| Swing negative work | **exists** | `swing_negative_work` −0.002 (A6's value, ×0.5 at sprint). The ladder (A8b) found that pricing it higher shortens the stroke |
| Swing / flight caps, duty floor, hard knee stop | **failed before** | ladder A, A2, A5 (speed lost); our ToGait, FlyTrot, LongFlight, JointRef (`MOE_IMPLEMENTATION_REPORT.md` O) |
| Marginal sprint analysis | **exists (measurement)** | M.30 (ladder A9: +0.1 m/s earns 0.07/s against 1.23/s of effort); M.34 (attitude terms ~1.5 % of speed income) |
| Attitude, yaw and lateral tracking | **exists** | `roll_attitude` −30, `sprint_pitch` −10, `heading_hold` −2, `track_bias_yaw/y` −3, `track_yaw_at_speed` +1, `off_direction` −1 |
| Wheel headroom (derating proxy) | **exists** | `wheel_command_excess`, `wheel_speed_band` (37/40), `wheel_idle_spin`, `wheel_torque_at_speed` (M.25) |
| Signed wheel clearance | **exists** | `wheel_pair_clearance` −5 (cylinder geometry, radius 0.086, half-length 0.027, safe gap 5 cm), `wheel_calf_clearance` −5, `front_thigh_back_stop` −10 |
| Knee back-drive limit | **exists** | `calf_over_no_load` −15 (measured curve, 12.15 rad/s), `calf_limit_overrun` −80 |

### 2.3 RL / architecture

| Spec item | Status | Evidence |
|---|---|---|
| Unchanged PPO continuation control from 10800 | **new** | `clear_cont` is the control of the Clear line only (M.26); there is no csw_sprint continuation |
| Multi-teacher kickstart PPO (A10 + 10800) | **new** | rsl-rl `Distillation` is single-teacher, student-driven, mean-MSE, no symmetry (read 2026-11-27) |
| Retention replay buffer | **new** | |
| Teacher-driven run-ups (JSRL) | **new** | RSI from the TO (M.6–M.7) is the closest: reference *states*, not a guide *policy*; the stride wasn't sustainable (M.12) |
| History widening H12 → H30/H50 | **exists (code), failed (as a phase input)** | `rl/history_widen.py` (Net2Net, zero-initialised new frames, Adam moments copied); H6 → H12 worked (H.20); H30 phase tasks: estimator ignored, scratch H30 line worse (M.9–M.11) |
| Velocity estimator | **exists** | MoE estimator (256, 128) on the command-free history, `estimator_target` = `base_lin_vel` |
| Lagrangian / constrained PPO | **new** | |
| Residual sprint module | **new** | |
| Onboard timing | **exists elsewhere** | teammates' Raspberry Pi 4B timing script (`62d29fe`, split-VPIES branch) |
| Multi-GPU | **exists** | MoE PPO syncs its estimators across GPUs (`b98104b`) |

---

## 3. Phase 0: A10 validation (local, CPU MuJoCo, 2026-11-28)

### 3.1 Flat 100 m dash from standing

Command 6.0 m/s unless noted, line hold, `runs/a10_200/a10_200/params/deploy.yaml`. One deterministic run per row. Output (local, not kept): `scratchpad/a10_eval/<case>/metrics.json`.

| Case | Motor | Dash s | Held / peak m/s | t90 s | Self-coll. | Min clearance (pair) | Knee peak / 12.15 | Wheel peak rad/s | Wheel / leg torque-limited | Pitch / roll err rms ° | CoT steady |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A10, DC (its training model) | auto | 17.43 | 6.09 / 6.25 | 2.40 | no | 7.4 cm (FL calf–trunk) | 1.15 | 39.2 | 85 % / 71 % | 2.77 / 1.09 | 0.668 |
| **A10, measured** | measured | **17.24** | **6.17 / 6.32** | 2.28 | no | 7.2 cm (FR calf–trunk) | **1.21** | 39.2 | 79 % / 44 % | 2.73 / 1.02 | 0.769 |
| A10, measured, wheels clipped ±8 (40 rad/s) | measured | 17.34 | 6.12 / 6.27 | 2.28 | no | 7.3 cm | 1.22 | 37.7 | 30 % / 44 % | 2.72 / 1.03 | 0.764 |
| A10, measured, cmd 6.5 | measured | 17.14 | 6.22 / 6.35 | 2.98 | no | 7.1 cm | 1.24 | 39.1 | 71 % / 44 % | 2.61 / 1.09 | 0.765 |
| A10, measured, 10 kg | measured | 18.19 | 5.87 / 5.96 | 2.90 | no | 7.3 cm | 1.13 | 39.1 | 87 % / 43 % | 3.56 / 0.92 | 0.598 |
| A10, measured, 20 ms latency | measured | 17.67 | 5.90 / 6.16 | 1.80 | no | **0.2 cm (FR–RR wheels)** | 1.24 | 38.6 | 56 % / 46 % | 1.60 / 1.60 | 0.861 |
| *10800, measured (M.33 sweep, `A/dash_flat_s0`)* | measured | *19.02* | *5.47 / 5.60* | – | no | – | < 1 (no flat knee runs) | – | *27 % / 19 %* | – | – |

**Readings:**
1. **A10 reproduces and keeps its speed on the measured motor.** It holds 6.17 m/s against 6.09 on the DC model, and its dash is 1.78 s faster than 10800's. The Phase-0 speed gate (≥ 5.9 m/s held, measured) **passes**.
2. **Clipping the wheel labels to 40 rad/s costs 0.05 m/s and 0.10 s** and cuts wheel torque-limited time 79 → 30 %. A10's wheel targets peak at 39.2 rad/s anyway: its own `wheel_target_max` is 42 and the knee at 40. The clipped teacher is the one to imitate (spec §6.2).
3. **No flat self-collision in any run.** But at 20 ms latency the same-side wheels pass within 2 mm (FR–RR) — the exact pair 10800 fails on. **A10's labels must not be used under high latency [hypothesis: its gait timing under delay is what closes the gap].**
4. **Knee back-drive on the flat:**
   - A10 peaks at 1.13–1.24 × 12.15 rad/s on a plain flat dash.
   - 10800 has no knee run on the flat dash (M.33).
   - Distilling A10 can bring knee overspeed onto flat ground; `calf_over_no_load` stays in the PPO reward. The judge's knee rule is still unconfirmed (M.33).
5. **10 kg costs A10 0.30 m/s** (5.87 held), so A10 is below the 5.9 gate with a payload. Routing A10 only at ≤ 10 kg is supported by data at 10 kg, not above.

### 3.2 93-case measured sweep of A10

**Setup:**
- Local run: `scripts/eval_scenario_dhav1w.sh --jobs 4`, `--actuator-model measured`, deploy file vx 6.0 / vy ±1.2 / wz ±1.5 (`python scripts/make_sweep_deploy.py runs/a10_200/a10_200/params/deploy.yaml`, defaults). The evaluator scripts (`scripts/eval_scenario_dhav1w.{sh,py}`, `_sweep_summary.py`, `_track_builder.py`) are committed on this branch from 2026-11-28; this copy runs group C at 10 kg only (`PAYLOAD_KGS` adds heavier), the server's copy 10-25 kg, hence 93 against 114 cases.
- Output: `analysis/scenario_sweep_dhav1w/stages_measured/a10_200/` (93 cases, payload ≤ 10 kg).
- The server ran the same sweep at 114 cases (payload to 25 kg): 83/114 passed. Groups D–H agree with the local run apart from the uneven seed that fails (local `uneven_4cm_s0`, server `_s2`). Locally A and B are all clean; the server failed `dash_uneven_s0`, `dash_uneven_s2` and `backward_s0` **[cause not checked: the server copy is not local yet]**.

**Ranking** (`rank_sweeps.py --max-payload 10 --max-knee 99`):

| Sweep | Self-coll. runs | Falls | Knee > 12.15 runs | Hard E+H passes | Flat dash s | Passes |
|---|---|---|---|---|---|---|
| only_stride_9299 | 4 | 3 | 34 | 23 | 20.36 | 89 |
| **csw_sprint_10800** | **8** | **0** | **35** | **19** | **19.01** | **85** |
| csw_sprint_10000 | 8 | 2 | 35 | 17 | 18.94 | 83 |
| clear_6800 | 13 | 3 | 33 | 14 | 19.10 | 80 |
| **a10_200** | **23** | **8** | **79** | **5** | **17.24** | **69** |

**Per group, passes (A10 against 10800) and knee-overspeed runs:**

| Group | A10 passes | A10 failures | A10 knee > 1 (peak) | 10800 knee > 1 (peak) |
|---|---|---|---|---|
| A dash (flat, uneven) | 4/4 | – | 4/4 (1.44) | 3/4 (1.26) |
| B commands | 11/11 | – | 7/11 (1.23) | 0/11 |
| C payload ≤ 10 kg | 6/7 | `m10_corner` stuck at 21.5 m | 6/7 (1.18) | 1/7 |
| D pushes | 23/23 | – | 15/23 (1.26) | 0/23 |
| E terrain | 5/18 | uneven 4/8 cm, blocks 10 cm, mixed: self-collision. step 10 cm (all 3) and mixed_s0: roll fall | 18/18 (2.47) | 18/18 (1.54) |
| F friction | 10/10 | – | 10/10 (1.29) | 4/10 |
| G sensors / latency | 10/11 | `latency_30ms`: self-collision 0.39 s | 10/11 (1.48) | 0/11 |
| H stacked | 0/9 | stack_flat ×3 and stack_uneven ×3: self-collision 0.16–0.29 s; stack_bars ×3: roll fall | 9/9 (1.81) | 9/9 (1.57) |

**Collision pairs over all runs:**

| Pair | A10 | 10800 |
|---|---|---|
| FR–RR wheels | 21 | 3 |
| FL–RL wheels | 12 | 5 |
| front calf–rear wheel, front thigh–rear calf | 13 | 1 |

**Readings:**
1. **A10 is a specialist: fast and clean on flat ground, poor elsewhere.**
   - It passes everything in A, B, D and F. That includes all 23 pushes at 6.15 m/s held, and 3.2 m/s on the half-speed push cases.
   - It passes 5 of 18 terrain runs and none of the 9 stacked runs.
   - This matches the ladder doc, which trained A10 for the sprint only.
2. **Its failure is the same one as ours, larger.** Same-side wheel touch is 33 of A10's runs against 8 of 10800's.
   - Under the stacked perturbations on *flat* ground (`stack_flat`: payload + latency + push + friction), the FR–RR wheels touch for 0.16–0.25 s.
   - So A10's labels are unsafe on stack envs even on flat ground, and above 20 ms latency (§3.1 reading 3: 2 mm gap at 20 ms; 30 ms collides).
3. **A10 drives the knee past 12.15 rad/s almost everywhere**, in 79 runs against 35:
   - flat dash peak 1.44;
   - half of the push and command cases, where 10800 stays below 1.
   - **Risk for distillation:** imitating A10 on flat sprints can carry knee overspeed into B/D-type commands. If the judge enforces the knee rule (unconfirmed, M.33), that matters. Gate addition (§4.4): E1's knee-overspeed runs outside E and H must not exceed the control's.
4. **Routing thresholds that follow** (C2 `_route`, unchanged from §4.2 except the latency limit):
   - **A10 labels on:** flat column, not a stack env, vx_cmd ≥ 4.5, |vy|, |wz| ≤ 0.3, payload ≤ 10 kg, latency ≤ 1 policy step, i.e. ≤ 20 ms (20 ms passes with a 2 mm wheel gap; 30 ms collides).
   - **10800 labels everywhere else.** That includes all of E and H, where A10 is worse than the student.
   - The payload limit stays at 10 kg because `m10_corner` (10 kg at the corner COM) got stuck.

### 3.3 History feasibility (H12 / H30 / H50)

**Method:**
- `scripts/distil/record_policy.py` records every A10 input (T × 3000) and output (T × 16) from an evaluator rollout.
- The teacher is the wheel-clipped (±8) A10, on the measured motor.
- Recorded rollouts (`scripts/distil/record_all.sh`; recordings kept locally in `analysis/distil/rec/`, gitignored): flat dash 6.0, ramp to 6.3, random commands, pushes at 5.5, 10 kg with COM shift, 6 cm uneven, 20 ms latency, turns, lateral, stop-go, sensor noise and μ 0.3. That is 12 rollouts, 13.5 k steps.
- `scripts/distil/fit_history.py`:
  - Slices the newest H frames of every term out of A10's 50-frame input, which is our actor's layout at history H. The layout was checked: the newest command frame is the current command.
  - Fits a 512-256-128 ELU MLP (our expert's shape) with variance-normalised MSE for 60 epochs.
  - Tests on whole held-out rollouts: `dash60`, `push55` and `stopgo`.

**Results** (normalised MSE = MSE / label variance; 1.0 = predicting the mean):

| H | Train | Held-out | Hip | Thigh | Calf | Wheel | dash60 | push55 | stopgo |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.030 | 0.035 | 0.018 | 0.023 | 0.010 | 0.087 | 0.019 | 0.033 | 0.048 |
| **12** | 0.020 | **0.032** | 0.012 | 0.021 | 0.008 | 0.087 | **0.013** | 0.024 | 0.055 |
| 30 | 0.015 | 0.034 | 0.014 | 0.027 | 0.010 | 0.083 | 0.012 | 0.023 | 0.060 |
| 50 | 0.012 | 0.036 | 0.017 | 0.032 | 0.012 | 0.083 | 0.012 | 0.023 | 0.068 |

**Readings:**
1. **The P1 gate passes: distil into H12, no widening.**
   - H12's held-out error (0.032) is lower than H50's (0.036).
   - On the sprint rollout (`dash60`) H12 is within 8 % of H50 (0.013 against 0.012).
   - Longer histories fit the training rollouts better and the held-out ones worse (overfitting on 10 k samples). A10's actions are almost a function of the last 12 frames, so the student's architecture can stay as it is.
2. **The wheel channel is the hard part at every H** (0.083–0.087, about 0.29 label std ≈ 0.7 action units ≈ 3.5 rad/s). History doesn't explain it.
   - **[hypothesis]** It comes from A10's internal wheel feed-forward (`wheel_target_max` 42, from its own velocity estimate), plus the ±8 clip, which flattens labels at the top. Neither is in the 60-value frame.
   - So the wheel weight in `W_j` should not be raised to chase this error. The PPO term keeps the wheel speed honest.
3. **Caveats:**
   - The test uses teacher-driven states only (behaviour cloning). Closed-loop compounding error is what the student-driven labels of E1 (DAgger-style) address.
   - One seed, CPU MuJoCo, 13.5 k steps.

---

## 4. Implementation plan (repository-specific, 2026-11-28)

This plan supersedes the training sections of `PLAN_distillation_a10.md`; that file's checkpoint choice (§1) and literature (§2) still hold. **Nothing below is implemented or launched yet.** The order is fixed by the dependencies in §4.4: each step needs the gate before it.

### 4.1 Facts the design rests on (read from the code, 2026-11-28)

1. **The teacher's input is a wider copy of our actor group.**
   - Both `deploy.yaml` files list the same 7 terms in the same order: command, `base_ang_vel` ×0.25, gravity, `joint_pos_rel`, `joint_vel_rel` ×0.05, `last_action`, pose command.
   - Both use `term_major_oldest_first` with first-frame backfill.
   - Only the history differs (50 against 12).
   - So the teacher input is a second observation group with the actor's terms at `history_length=50` and **no noise** (clean labels). It feeds no network, so `--warm_start` from 10800 stays strict-compatible.
2. **Non-actor groups reach the PPO minibatch.** `MoeStdSchedulePPO._extra_actor_loss` already reads `batch.observations["estimator_target"]`. rsl-rl's `RolloutStorage` is built from the env's full observation dict (`ppo.py:440`), so a `teacher_a10` group is stored and minibatched with no runner change.
   - Cost: 4096 envs × 24 steps × 3000 × 4 B ≈ 1.2 GB of GPU memory.
   - Fallback if memory is short: compute labels in `act()` and store only 16 values.
3. **The BC hook is `_extra_actor_loss(batch)`.** `MoePPO.update` adds its return to the actor loss before the optimiser step. `MoeRoutePPO` puts the route BCE and the mirror loss there. `MoeStdSchedulePPO` adds its speed quantile.
   - **Trap:** the mirror loss re-runs the actor on mirrored observations, which overwrites `self.actor.output_mean` (`moe_route_ppo.py:172–176`).
   - So the override must read `mu = self.actor.output_mean` **before** calling `super()._extra_actor_loss(batch)`. Test T4 checks this.
4. **Excluding envs from PPO already exists.** `MoePPO.set_mean_action_envs(get_mask)` acts with the mean for masked envs, and `compute_returns` zeroes their advantages (`moe_ppo.py:171–201`). It is wired by `runner._attach_mean_action_envs` for the speed exam. The JSRL run-ups (step P7) reuse this path, with the teacher's action in place of the mean.
5. **Load paths.**
   - `--warm_start` (strict, fresh optimiser, LR = donor's last) is right for every stage below: new task, same networks.
   - `--resume` restarts the adaptive LR at 1e-3 unless `--learning_rate` is given (memory note `resume-lr-burst`).
   - `stack_levels` is not restored by either path (§2.1).

### 4.2 Code changes (all opt-in; no existing config, task or checkpoint changes)

| # | File | Change |
|---|---|---|
| C1 | `scripts/_actuator.py` | commit the measured evaluator that already exists (needs the user's OK) |
| C2 | `xterra_loco/mjlab/rl/kickstart_ppo.py` (new) | `KickstartPPO(MoeStdSchedulePPO)`, described below |
| C3 | `xterra_loco/mjlab/rl/config.py` | `KickstartPpoCfg(MoeStdSchedulePpoCfg)` with the fields below; `class_name = "xterra_loco.mjlab.rl.kickstart_ppo:KickstartPPO"` |
| C4 | `xterra_loco/mjlab/tasks/velocity/mdp/observations.py` | `distill_route(env, …)`: per-env routing facts, returned as one small tensor: terrain column id, stack-env flag, payload kg, latency steps, command (vx, vy, wz). Read from the state the events and curricula already keep; exact sources fixed in step P2 |
| C5 | `xterra_loco/mjlab/tasks/velocity/config/dhav1w/distil_a10_env_cfg.py` (new) | builds on the csw_sprint env cfg (same `play`). Adds observation groups `teacher_a10` (actor terms, history 50, no noise, no corruption) and `distill_route` (C4). Nothing else changes |
| C6 | `…/config/dhav1w/distil_a10_rl_cfg.py` (new) | builds on `dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg()` (deep copy). Swaps the algorithm config for `KickstartPpoCfg`; experiment name `mjlab/dhav1w_distil_a10` |
| C7 | `…/config/dhav1w/__init__.py` | register `xTerra-Mjlab-Velocity-HighSpeed-AbsCapsClearStackWheelSpeedSprintH12BlendXmlDistilA10-Dhav1w-Phase1` with `Dhav1wMoeStrideRunner` (unchanged runner, so the deploy-contract check still runs) |
| C8 | `tests/test_kickstart_ppo.py` (new) | T1–T9 below |
| C9 | (later, if P5 fails) `xterra_loco/mjlab/rl/runner.py` | restore `stack_levels` in `xt_curriculum` |

**`KickstartPPO` (C2):**
- `__init__(…, teachers: dict, bc_weights: str, …)` loads:
  - A10 as a TorchScript module (`torch.jit.load`, eval mode, `requires_grad_(False)`), wheel dims clamped to ±`label_wheel_clip` (8.0, i.e. 40 rad/s; §3.1 reading 2);
  - the retention teacher as a frozen deep copy of the student's actor taken right after the warm-start load (so it is exactly 10800, with no second file).
- `_route(batch) -> (w_A, w_B)`: per-sample 0/1 weights from `batch.observations["distill_route"]`.
  - **A10 when all of these hold:**
    - flat column, not a stack env;
    - vx_cmd ≥ `a10_vx_min` (4.5);
    - |vy_cmd| ≤ 0.3 and |wz_cmd| ≤ 0.3;
    - payload ≤ 10 kg (raised to 15.5 kg after the server smoke, §5.3);
    - latency ≤ 1 policy step (§3.2 reading 4).
  - **Retention (10800) for all other samples.**
  - The thresholds are config fields and are set from §3.2's competence table.
- `_extra_actor_loss(batch)`:
  1. Read `mu = self.actor.output_mean` (before the mirror pass, §4.1 fact 3).
  2. Compute labels under `no_grad`: `a_A = A10(batch.observations["teacher_a10"])` and `a_B = retention(batch.observations)` (mean).
  3. Compute `L_k = Σ_i w_k,i · Σ_j W_j (mu_ij − a_k,ij)² / max(Σ_i w_k,i, 1)`, normalised over the active samples only (spec: active-state normalisation). `W_j` = 1 / label variance per dimension from the §3.3 recordings, clamped to [0.1, 10].
  4. Return `super()._extra_actor_loss(batch) + λ_A(it)·L_A + λ_B(it)·L_B`.
- **Schedules** (fields, in iterations):
  - λ_A 0.5 → 0.1 over 1500;
  - λ_B 1.0 held for 300, then → 0.1 at 1500 (a floor, not 0: Wołczyk et al. 2024 find retention lost when the anchor goes to 0);
  - ~~both 0 during a 100-iteration critic warm-up~~ dropped: P3/P4 resume 10800's critic (§5.1).
- `_extra_logs`: adds `distil/loss_A`, `loss_B`, `share_A`, `lambda_A`, `lambda_B` and `agree_A` (normalised MSE of the student against A10 on A-routed samples).
- `save`/`load`: adds the iteration and the schedule state. The teachers are not saved; they are rebuilt from the config paths.

### 4.3 Tests (C8, all on CPU, small env counts)

| Test | What it checks |
|---|---|
| T1 layout | the newest frame of `teacher_a10` equals the newest frame of the actor group (same 60 values). The 50-frame block, reshaped term-major, gives the sim2sim input of `scripts/sim2sim_mujoco_dhav1w.py` on the same state |
| T2 teacher in the training env | A10 driving the mjlab env (flat, measured motor, 300 steps, cmd 6.0) reaches ≥ 5.8 m/s. This catches a scale, order or actuator mismatch between mjlab and the MuJoCo evaluator |
| T3 zero loss at the teacher | a student whose mean equals the labels gets `L_A = L_B = 0` |
| T4 mirror ordering | gradients of `L_A` reach the expert weights. `mu` is the PPO-pass mean, not the mirrored one: perturbing the mirror path doesn't change `L_A` |
| T5 masking | samples with `w = 0` contribute no gradient; with all weights 0 the loss is exactly the parent's |
| T6 retention at start | right after warm start from 10800, `L_B = 0` (the frozen copy equals the student) |
| T7 save / load | round trip of the schedule state; `--resume` continues λ from the saved iteration |
| T8 contract | `_assert_dhav1w_deploy_contract` passes; `params/deploy.yaml` of a 1-iteration run is identical to 10800's apart from the run fields |
| T9 architecture | the actor `state_dict` keys and shapes equal `model_10800.pt`'s (so `final.pt` stays loadable by sim2sim and the submission scripts) |

### 4.4 Experiment queue and gates

**Order:** P0 → P1 → (P3 and P4 in parallel) → P5 → P6 → (P7 or P8, chosen by the decision rules).

| Step | What | Where | Gate to pass |
|---|---|---|---|
| P0 | A10 measured validation: dash (§3.1) and 93-case sweep (§3.2) | local | dash held ≥ 5.9 m/s ✔; sweep table → the routing thresholds |
| P1 | history feasibility (§3.3) | local | H12 held-out normalised MSE within 1.5× of H50 on the sprint rollouts → distil into H12. Otherwise, widen first (`history_widen.py`, H12 → H30) |
| P2 | C1–C8 and tests T1–T9 | local, then server | local: **done, all pass** (§5); server: a 20-iteration smoke run and GPU memory still to do |
| P3 | **control**: csw_sprint task, `--resume` from `model_10800` (§5.1), 3000 iterations, nothing else changed | server, 1 GPU | none (it is the reference). Sweep every 500 iterations |
| P4 | **E1 distil**: DistilA10 task, `--resume` from `model_10800`, 3000 iterations, A10 + retention | server, 1 GPU (parallel with P3) | the curve shows `agree_A` falling, `loss_B` < 0.1 and the speed cap rising |
| P5 | measured sweeps of P3 and P4 at 1000 / 2000 / 3000, ranked by `rank_sweeps.py --max-payload 10 --max-knee 99` | local or server | **G-distil:** E1 beats the control at the same iteration on dash time by ≥ 0.5 s, with sweep passes ≥ control − 2, falls ≤ control, and knee-overspeed runs outside E and H ≤ control (§3.2 reading 3) |
| P6 | ablations only if P5 passes: E2 A10 without retention (λ_B = 0); E3 A10 routing widened to vx ≥ 3.5 | server | each must beat E1 on one gate metric to be kept |
| P7 | JSRL run-ups (teacher drives the first 1–3 s on A-routed envs, advantages masked) | server | only if E1 matches A10 in `agree_A` but not in held speed (a state-distribution gap) |
| P8 | constrained PPO (Lagrangian on the wheel-gap and self-collision costs) | server | only if the self-collision failures (8 of 10800's) persist in both E1 and the control |

**Why the control runs in parallel:** 3000 more iterations of plain PPO may close part of the gap on their own (the speed cap was still rising at 10800, M.31). Without the control a gain can't be credited to distillation; the spec makes this its first requirement.

### 4.5 Decision rules (filled in from the data as it arrives)

| Evidence | Then |
|---|---|
| Control alone reaches dash ≤ 18.3 s at ≥ 85 passes | **direct PPO** is enough. Continue the control line; distillation is not needed |
| E1 is faster than the control and keeps the sweep (G-distil passes) | **distillation**: continue with P6 |
| E1 is faster but loses robustness outside the A10 region | **MoE specialisation**: apply `L_A` to the high expert (expert 1) only and keep the gate supervised by speed. The routing is already speed-based (`route_v0` 3.8), so A10's region maps onto expert 1 |
| Neither is faster; the cap stalls on uneven, bars or stacks | **adaptive curriculum**: fix the `stack_levels` restore (C9), enable ACS (`sprint_acs_frac`, M.15) and cap rows 12–19 at the judge's heights (M.34) |
| Self-collision failures persist in both | **constrained PPO** (P8) |
| P1 says H12 can't represent A10 | widen to H30 before E1 (code exists; it failed as a *phase* input in M.9–M.11, not as a student input) |

---

## 5. P2: implementation (2026-11-28, uncommitted)

### 5.1 What was built (against the plan in §4.2)

| # | File | As built |
|---|---|---|
| C1 | `scripts/_actuator.py` | committed (`d2ec7f5`) |
| C2 | `xterra_loco/mjlab/rl/kickstart_ppo.py` (new) | `KickstartPPO(MoeStdSchedulePPO)`; see the changes below |
| C3 | `xterra_loco/mjlab/rl/config.py` | `KickstartPpoCfg(MoeStdSchedulePpoCfg)` appended |
| C4 | `xterra_loco/mjlab/tasks/velocity/mdp/observations.py` | `distill_route` (7 values) appended. Sources: `terrain_column_mask`, `stack_scale`, `payload_system_privileged`, the first delayed actuator's `_delay_buffer._current_lags`, the twist command |
| C5 | `…/config/dhav1w/sprint_trot_stride_…_clear_stack_wheel_speed_sprint_distil_a10_h12_env_cfg.py` (new) | `apply_distil_groups`: `teacher_a10` = deep copy of the actor group at history 50, no corruption; `distill_route` |
| C6 | `…/config/dhav1w/moe_distil_a10_rl_cfg.py` (new) | swaps only the algorithm class; same experiment name as csw_sprint (`mjlab/dhav1w_moe_speed_unlock_scratch`) |
| C7 | `…/config/dhav1w/__init__.py` | two tasks: `…SprintDistilA10H12BlendXml-Dhav1w-Phase1` and the ablation `…SprintDistilRetainOnlyH12BlendXml-Dhav1w-Phase1` (teacher off) |
| C8 | `tests/test_kickstart_ppo.py` (new) | 11 unit tests plus 2 env tests (`-m slow`) |

**Changes from §4.2, decided while building:**
- **`--resume` instead of `--warm_start` for both P3 and P4.** A warm start resets the speed and terrain curricula, which would cost both runs the climb back to the 6.x m/s cap. A resume restores them, along with the optimizer, the std stage (3) and the route state.
  - This works because the DistilA10 task keeps csw_sprint's experiment name and networks: `--load_run 2026-11-27_03-21-33_csw_sprint --checkpoint model_10800.pt` finds it.
  - `stack_levels` still restarts at 0.3 in both runs (§2.1), so the comparison stays fair.
- **No critic warm-up.** The resume keeps 10800's trained critic, so there is no fresh critic to protect.
- **Retention anchor.** It is a frozen copy of the actor, taken when `KickstartPPO.load` runs (after the resume load). It is saved in every checkpoint under `kickstart_state.retention` (+5 MB), so later resumes keep 10800 as the anchor and not the drifted student. The retention-only ablation is a separate task, not a flag.
- **Lag threshold in physics steps.** `a_max_lag_steps` = 4 physics steps (20 ms). Training draws 1–3 steps (5–15 ms) outside stack episodes and 4–5 inside them. Stacks are excluded anyway, so the lag rule only matters if the training latency is raised later.
- **BC weights.** `bc_action_weights` = 1 / A10's action variance (§3.3), averaged per joint type (hip 0.295, thigh 0.602, calf 0.201, wheel 0.177), so they are mirror-symmetric. `distil/agree_A` is then the per-dimension normalised MSE of §3.3.

### 5.2 Test results (local CPU)

| Test | Result |
|---|---|
| T1 layout | **pass**. The newest 12 frames of every term in `teacher_a10` equal the actor group exactly; `distill_route` carries the live command |
| T2 A10 in the training env | **pass at 5.80 m/s** (bar 5.6) over 150 steady env-steps from 4 s, flat column, no payload or pushes, with the training env's randomised motor scatter, latency and friction. A diagnostic run of the same setup read 5.95–6.30 m/s once the command held. The command manager rewrites a command written from outside (resamples, heading, standing envs), so the test counts only steps whose 50-frame command history is all 6.0. **The teacher's labels in the training env are about 0.3 m/s faster than 10800** |
| T3 zero loss at the label; normalised over active samples | pass |
| T4 `mu` from the PPO pass, not the mirror pass | pass (the mirror pass does change `output_mean`; the logged `loss_A` matches the PPO-pass mean to 1e-6) |
| T5 masking; all-zero coefficients equal the parent loss | pass |
| T6 retention equals the loaded policy; `loss_B` = 0 at start | pass |
| T7 save / load keeps the schedule and the original anchor | pass |
| T8 deploy contract | **pass**. Smoke run (below): `_assert_dhav1w_deploy_contract` ran; `params/deploy.yaml` is identical to `runs/csw_sprint_10800/params/deploy.yaml` |
| T9 architecture | **pass**. Strict resume of `model_10800.pt`; actor keys and shapes of the new checkpoint equal 10800's |
| Training direction (synthetic) | the teacher term moves the student towards A10 in A10's region (`loss_A` halves in 30 updates); with retention, `loss_B` is less than half of what it is without |

**Smoke run.** `train.py --resume` from `model_10800`, 2 iterations, 16 envs, 8 steps, CPU (`logs/…/2026-11-28_00-54-48_smoke_distil_a10`, local only):
- It ran clean. It continued at iteration 10800 with the checkpoint LR (7.59e-05), std stage 3 and route iteration 10808.
- `distil/loss_B` was 0.0035 then 0.071, and `lambda_A` / `lambda_B` were logged.
- `share_A` was 0: with 16 envs the speed curriculum was not restored ("num_envs changed"), so no command reached 4.5 m/s. The A10 path on live data is covered by T2 and the unit tests, not by this run.
- **To watch on the server:** `moe/kl_all` rose to 0.13 and the adaptive LR fell to its 1e-5 floor in two iterations. This may only be the tiny batch, but compare the KL of P3 and P4 over the first 50 iterations.

### 5.3 Server smoke run and two changes (2026-11-28)

**Run.** `~/arpit-distil` (a worktree of `Arpit_Distil` at `b9de132`), run `2026-11-28_02-02-46_smoke_distil_a10`: `--resume` of `model_10800`, 4096 envs, iterations 10800–10814. Read from TensorBoard and compared with the csw_sprint run (`2026-11-27_03-21-33_csw_sprint`) around 10800.

| Signal | Smoke (10800–10814) | csw_sprint (10700–10800, and its own resume at 8803–8815) | Reading |
|---|---|---|---|
| Curricula on resume | speed cap 6.4, terrain mean 12.5, std stage 3, stack level 0.3 | – | restored (stack level restarts, as known) |
| `distil/agree_A` | 0.52 → 0.07 in 13 iterations | – | the student copies A10 quickly (offline H12 fit: 0.03, §3.3) |
| `distil/share_A` | 0 → **0.025** | – | **too few A samples**; see change 2 |
| `distil/loss_B` | 0.001 → 0.60 (10810) → 0.38 | – | the A10 pull spreads to states A10 does not label; retention pulls back |
| `moe/kl_all` | **0.41** (first update), 0.58 (10809), 0.04 (10813) | 0.014 mean, 0.012–0.014 after its resume | **30–40× the run's own KL** |
| learning rate | 7.6e-5 → **1e-5 floor** from the first update | 5e-5 mean | the adaptive LR reads the BC step as too large; see change 1 |
| `Episode_Termination/self_collision` | 0–0.83 per iteration | 0.75 mean (max 1.21); 0.79 after its resume | normal for this line, not caused by distillation |
| `fell_over` | 0–0.09 | 0.13 mean | normal |

**Change 1: λ_A warm-up** (`a_warmup_iters` = 100; `KickstartPPO.coefs` multiplies λ_A by min(1, k / 100)).
- Cause: 10800 starts far from A10 (`loss_A` 8.4 at λ_A 0.5, against a PPO surrogate of ~0.03), so the first updates moved the policy far enough to pin the adaptive LR at its floor.
- Why it matters for the comparison: the control (P3) would keep its normal LR, so a slower P4 could not be told apart from the LR collapse.
- The ramp lets PPO and the retention term absorb the A10 pull gradually. Watch `moe/kl_all` and the LR over the first 150 iterations.

**Change 2: A10 payload limit 10 → 15.5 kg** (`a_max_payload_kg`).
- Training gives 75 % of robots 10–15 kg, so the 10 kg limit admitted only the 25 % with no payload. That is ≈ 0.27 (flat) × 0.25 × the share of sprint commands ≈ 2.5 %, as measured.
- 15.5 covers every training draw. Expected share: about 4×, ≈ 10 % **[estimate, to be read from `share_A`]**.
- Evidence that A10's labels are usable there: it was trained with 0–15 kg, and the server sweep passed its 15 kg cases except the corner COM shift. That case also failed at 10 kg, and `distill_route` has no COM entry to filter it.
- Cost: A10 is slower with a payload (5.87 m/s held at 10 kg, §3.1), but still above 10800's 5.47.

Tests: `test_lambda_A_warm_up` added; the config test checks both values; 12 unit tests pass. Before P3/P4: **re-run the 20-iteration smoke with these changes** and check that the LR stays above its floor and `share_A` rises to ≈ 0.1.

**Smoke 2** (`2026-11-28_02-12-27_smoke2_distil_a10`, `dd00769`; TensorBoard had iterations 10800–10809 when read):

| Signal | Smoke 1 (no warm-up, 10 kg) | Smoke 2 (warm-up 100, 15.5 kg) | csw_sprint |
|---|---|---|---|
| `moe/kl_all` | 0.41, 0.25, 0.14 … 0.58 (10809) | **0.012–0.018** | 0.014 |
| learning rate | 1e-5 floor from the first update | **3.4e-5–7.6e-5** (1e-5 at 10809) | 5e-5 mean |
| `distil/loss_B` | 0.60 at 10810 | **0.001 → 0.05** | – |
| `distil/agree_A` | 0.52 → 0.07 | 0.75 → 0.16 (λ_A only 0.005 → 0.045) | – |
| `distil/share_A` at 10809 | 0.016 | **0.029** (1.8×) | – |
| self-collision / fell_over | 0–0.83 / 0–0.09 | 0–0.25 / 0–0.04 | 0.75 / 0.13 |

**Readings:**
1. **Change 1 works for the start of the ramp.** KL and the LR stay in csw_sprint's own range, and the policy stays near 10800 (`loss_B` 12× smaller than smoke 1). λ_A reaches its full 0.5 only at iteration 10900, so the real check of a full-weight A10 term is in P4's first 150 iterations.
2. **At 10809 both smokes jump:** `share_A`, `agree_A`, the value loss (3.6 / 4.0) and the LR cut. csw_sprint's own resume shows the value-loss jump too. It is the resume transient: every env restarts together, so episodes and command resamples are synchronised. **[hypothesis: the first synchronised wave of sprint commands]**
3. **`share_A` is still rising with episode length** (episodes were only 4.5 s old). 1.8× smoke 1 at the same iteration, short of the ≈ 4× estimate. Read its plateau in P4 after ~200 iterations; if it stays below ~0.05, the next lever is the command mix, not the payload.

### 5.4 P3 / P4 first read (2026-11-28)

Runs (server, both `--resume` of `model_10800`, `dd00769`): P4 `2026-11-28_02-17-17_distil_a10` (cuda:3, read at 11444) and P3 `2026-11-28_02-17-22_csw_sprint_cont` (cuda:0, read at 11195; it runs ~0.6× P4's speed). A third reference is the original csw_sprint run, which itself kept training past 10800 ("CS"). Values are means over the iteration window.

| Signal | P4 distil 10900–11196 | P4 11196–11444 | P3 control 10900–11196 | CS 10900–11300 |
|---|---|---|---|---|
| `moe/kl_all` | 0.0154 | 0.0157 | 0.0141 | 0.0139 |
| learning rate (share of iterations at the 1e-5 floor) | 3.1e-5 (6–11 %) | 3.3e-5 (6 %) | 5.0e-5 (0 %) | 5.4e-5 (0 %) |
| speed cap | 6.4 → **6.5** at ~10930 | 6.5 | 6.4 | 6.4 |
| terrain mean | 12.5 → 12.7 | 12.8 | 12.5 → 12.7 | 12.6 → 12.9 |
| `terrain_levels/fall_frac/flat` | **0.23** | **0.22** | 0.09 | 0.09 |
| `self_collision` (per iteration) | **0.90** | 0.87 | 0.76 | 0.73 |
| `fell_over` | 0.14 | 0.15 | 0.12 | 0.13 |
| mean reward | 69.4 | 67.2 | 73.6 | 72.8 |
| `track_lin_vel_x` / `_fine` | 1.40 / 1.00 | 1.40 / 1.01 | 1.40 / 1.01 | 1.41 / 1.03 |
| `distil/agree_A` | 0.071 → 0.059 | 0.056 → **0.045** | – | – |
| `distil/share_A` | 0.048 | 0.048 | – | – |
| `distil/loss_B` | 0.146 → 0.115 | 0.111 → 0.108 | – | – |
| λ_A / λ_B at the read | 0.33 / 0.74 (11444) | | | |

**Readings:**
1. **The warm-up fixed the instability at full weight.** λ_A reached 0.46 at ~10960 with KL at 1.1× the control. The LR runs ~0.6× the control's and touches its floor in 6–11 % of iterations: the A10 term still pushes the policy, but it no longer stalls PPO.
2. **The student is copying A10.** `agree_A` 0.045 is close to the offline H12 fit (0.032, §3.3) and still falling. `loss_B` (0.11) is above the 0.1 gate of §4.4 but falling.
3. **The first speed-cap rise of this line came with distillation:** 6.4 → 6.5 at ~10930, while the control and CS stayed at 6.4 over the same iterations.
4. **The cost is on the flat column, A10's own region.** Falls per flat episode are 2.4× the control's (0.22 vs 0.09), and were already 0.197 at 10810–10900, before the cap rose, so the higher cap does not explain them alone. Self-collision terminations are ~1.2× the control's. This matches A10's own sweep, where 23 of 93 runs failed on self-collision (§3.2): **[hypothesis]** the student takes on A10's self-colliding gait along with its speed.
5. **`share_A` plateaued at 0.048**, just under the ~0.05 bound set in §5.3. The payload change gave ~1.7×, not the estimated 4×.
6. Not judged yet: the gate is the measured sweep (P5), not the training curves. The flat falls may be partly the stricter 6.5 cap exam, and λ_A is still 0.33 (0.1 at 12300).

**Next:** keep both running. P5 sweeps at model_11800 for both (P3 reaches it later). If the sweep shows the flat-dash falls or self-collisions above the control's, the §4.5 rule "faster but loses robustness" applies, and the candidates are: (a) lower λ_A or end it earlier; (b) the self-collision cost (P8) together with distillation.

### 5.5 P3 / P4 second read: can they still improve? (2026-11-28)

P4 read at 12429 (λ_A reached its 0.1 floor at 12300), P3 at 11796. Means over 300-iteration windows, first → last.

| Signal | P4 distil 10800 → 12300 | P3 control 10800 → 11700 |
|---|---|---|
| speed cap | 6.46 → **6.5, flat since ~10930** | 6.4 → **6.3** (fell) |
| at-cap relative error / absolute error | 0.121 → 0.129 / 0.72 → 0.77 m/s | 0.138 → **0.167** / 0.82 → **0.97** m/s |
| at-cap rise reach fraction | 0.69 → 0.67 | 0.61 → **0.49** |
| **at-cap sprint fall fraction** | **0.075** (flat) | **0.023–0.030** |
| flat fall fraction (terrain curriculum) | 0.22 (flat; did not fall as λ_A dropped) | 0.08 |
| `track_lin_vel_x_fine` | 0.96 → 1.07 (rising) | 0.94 → 1.01 |
| terrain mean | 12.5 → **13.6** | 12.5 → 13.1 |
| uneven speed cap | 4.3 → **1.0** | 4.5 → 2.7 (still falling) |
| uneven fall fraction (cap exam) | 0.16 → 0.24 | 0.16 → 0.23 |
| uneven routed to the high expert | 0.16 → 0 | 0.20 → 0 |
| self-collision / fell_over | 0.86 → 0.84 / 0.13 → **0.18** | 0.66 → 0.68 / 0.11 → **0.16** |
| mean reward, KL, std | flat (67, 0.015, 0.417) | flat (69, 0.014, 0.414) |
| `agree_A` / `loss_B` | 0.095 → 0.045 / 0.11 → **0.16** (λ_B now 0.1) | – |

**Readings:**
1. **Neither run is improving its top speed.** P4 has been at 6.5 for ~1500 iterations; P3 lost 0.1 m/s. Reward, KL and std are flat in both: the optimisation has converged under these curricula.
2. **P4 holds a real sprint gain over the control:** it tracks a higher cap with lower error (0.77 vs 0.97 m/s) and reaches it more often (0.67 vs 0.49). **The price is 3× the at-cap sprint falls (0.075 vs 0.025)**, and that rate is what keeps the cap from rising further. With λ_A at its 0.1 floor, the teacher no longer pulls harder, so the remaining iterations are not expected to remove the falls.
3. **The uneven-terrain cap is collapsing in both runs** (and was already falling in csw_sprint, 5.25 → 4.0 over 9000–11300). The terrain rows keep climbing while the uneven cap exam fails more often, and the gate sent all uneven samples to the low-speed expert. Not caused by distillation; it is a line-wide curriculum trade (rows for speed). **[hypothesis: the uneven cap exam is judged on the harder rows the fleet is promoted to]**
4. `loss_B` rose as λ_B fell to 0.1: the student is now drifting from 10800 outside A10's region, which is where the robustness would be lost.

**Verdict:** continuing either run as is will not make the model faster; more iterations mainly trade uneven-terrain speed for terrain rows. P4's sprint gain is real in training but must survive the measured sweep. **Next:** sweep P4 at model_12400 and P3 at model_11800 now, instead of waiting for 13800.

### 5.6 P5 first sweeps: P4 at 12400, P3 at 11800 (2026-11-28)

Server, `~/arpit-distil` (93 cases, payload 10 kg), `--actuator-model measured`, deploy limits vx [-1, 6] / vy ±1.2 / wz ±1.5 (`make_sweep_deploy.py` defaults). Local copy: `analysis/scenario_sweep_dhav1w/distil_measured/`. The server's 10800 sweep equals the local M.33 sweep to the digit (85, 8, 0, 19.01 s), so the server and local sweeps can be compared directly.

| Sweep | Passes | Self-coll. runs | Falls | Knee > 12.15 (all / outside E, H) | E+H passes | Flat dash | Flat vx held / peak | Uneven dash (s0–s2) | Highest vx peak (case) |
|---|---|---|---|---|---|---|---|---|---|
| csw_sprint_10800 (start) | 85 | 8 | 0 | 35 / 8 | 19 | 19.01 s | 5.47 / 5.60 | 22.9–23.3 s | 5.98 (`G/kp_1.2`) |
| **P3** csw_sprint_cont_11800 | **88** | **4** | 2 | 35 / 8 | **22** | 20.26 s | 5.11 / 5.28 | 24.7–25.8 s | 5.74 (`G/kp_1.2`) |
| **P4** distil_a10_12400 | 73 | 20 | 3 | **71 / 44** | 9 | **17.21 s** | **6.16 / 6.30** | **20.2–20.3 s** | **6.66** (`G/kp_1.2`) |
| A10 (teacher, local) | 69 | 23 | 8 (7 by this count) | 79 / 52 | 5 | 17.24 s | 6.17 / 6.32 | 19.5–20.2 s | 6.88 (`G/kp_1.2`) |

**Readings:**
1. **P4 has A10's speed.** Flat dash 17.21 s against A10's 17.24 s and 10800's 19.01 s (−1.8 s). 10 kg: 18.27 s against 20.00 s. Uneven dash ~20.3 s against ~23 s. Latency 20 ms: 17.37 s.
2. **P4 has A10's failures too, slightly fewer:** 20 self-collision runs (A10 23, 10800 8), almost all same-side wheel touches (FL–RL, FR–RR), in E (bars, step, blocks, uneven 8 cm, mixed), H and `latency_30ms`. New against 10800: `dash_uneven_s0`, `bars_10cm` ×3, `step_10cm` ×3, `stack_flat_s2`. Flat-dash leg speed reaches 1.22× the knee limit (10800: 0.94); 44 knee runs outside E and H (10800: 8). This confirms the §5.4 hypothesis: the student took A10's gait, wheel gap and knee overspeed included.
3. **The control got slower.** P3 is the most robust checkpoint of this line (88 passes, 4 self-collisions) but 1.25 s slower than 10800 on the flat dash (held 5.11 against 5.47), as its falling speed cap (6.4 → 6.3, §5.5) predicted.
4. **G-distil (§4.4): FAIL.** Dash: P4 beats the control by 3.05 s (pass). Passes 73 < 88 − 2, falls 3 > 2, knee runs outside E/H 44 > 8: **3 fails**. The iterations differ (12400 against 11800), but the gaps are far larger than anything 600 iterations moved either run (§5.5).
5. **§4.5 then gives "faster, but loses robustness outside the A10 region"** → MoE specialisation (A10 term on the high expert only). P8 (constrained PPO on the wheel-gap and self-collision costs) also applies, since the self-collision failures persist in both lines.

### 5.7 Why P4 learnt A10 and lost model_10800's robustness

Both BC terms pull on the **same shared weights**. The blind actor cannot see terrain, so wherever its inputs look like "flat, fast, straight" it gives one answer. P4 gave that answer A10's labels at about 10× the per-sample weight of the retention labels (item 3 below), and the answer generalised into the rough, laden and yawing states that look the same to the actor. §7 lists each cause with its evidence.

## 6. Open items

- ~~§3.2 sweep~~ done; ~~§3.3 history test~~ done (H12 passes); ~~commit `scripts/_actuator.py`~~ done (`d2ec7f5`).
- Server copy of the A10 sweep (`a10_200_server`): check why `dash_uneven_s0/_s2` and `backward_s0` failed there but passed locally.
- ~~P2 local~~ done (§5). P2 code is **uncommitted**; the server needs it (commit + push `Arpit_Distil`, or copy the files) and `runs/a10_200/a10_200/model_200_jit.pt`.
- Next: P3 and P4 on the server (§4.4).
- `stack_levels` restore on resume (§2.1).

## 7. P4 as feedback: causes and the v2 correction (2026-11-28, uncommitted)

The user's goal for the restart:
- Start again from model_10800 with corrections only.
- Keep all of 10800's robustness: terrains, payload, pushes, frictions, yaw and lateral tracking.
- Use A10's gait on flat ground only.
- Reach a top speed of about 5.5–6 m/s, and at least 10800's.
- Keep a torque safety margin on every motor, since organisers derate motors driven past their limit.
- Fix 10800's crouched start and inward rear legs.
- Ignore group H (stacked cases) for now.

### 7.1 Causes, with evidence from P4's sweep (model_12400 against model_10800)

| # | Cause | Evidence | v2 fix |
|---|---|---|---|
| 1 | **A10's region was the spawn column, not the ground under the robot.** | At sprint speed a robot leaves its 40 m tile within seconds (`offtile_frac` 0.5–0.6), so flat-spawned robots took A10 labels while running on the neighbouring rough column. | `distill_route(physical=True)`: on-terrain is the tile under the base (`tile_at`). |
| 2 | **Training never asked for top speed on rough ground; the sweep does.** | The bars cap was 1.0–1.25 m/s and the uneven cap collapsed from 4.3 to 1.0 (§5.5). Every E case commands up to 6 m/s, so the blind student met a state it never trained and answered with its flat-sprint (A10) gait. Group E tilt was 30.8° for P4 against 8.8° for 10800. | Over-ask on capped columns (`terrain_cap_overask_frac` 0.3): the actor and both teachers see the uncut command, while rewards score the capped one. The retention teacher labels these states. The cap `floors` keep each column at or above 10800's restored caps (uneven 4.5, drop 5.5, obstacles 4.75, rough 4.5, blocks 2.75). |
| 3 | **A10's term pulled ~10× harder per sample than retention.** | Each term divided by its own active count: λ_A 0.5 / 0.048 against λ_B 1.0 / 0.95. λ_B was also annealed to 0.1 by 1500 updates, and `loss_B` rose from 0.11 to 0.16 (§5.5). | `bc_reduction="batch"`: λ_A / λ_B is now the per-sample ratio. λ_A goes 4 → 1 over 1500 updates. λ_B stays at 1 for the whole run. |
| 4 | **Torque saturation was copied and allowed.** | On the flat dash, leg torque saturation is 0.45 of the time for P4 against 0.19 for 10800, and thigh p99 \|τ\| is 0.97 of 40 Nm against 0.86–0.89. Knee overspeed is 1.22× the limit, and 44 knee runs fall outside E/H against 8. P4's `leg_torque_soft_limit` covered only thighs and calves, was relaxed to 0.97 at 5.0–5.5 m/s and had its weight halved above 4.5 m/s. | `motor_torque_margin`: 85 % of the speed-dependent torque on all 16 motors, at every speed, weight −8. Both teachers' labels are clamped into the same 85 % (`label_torque_bounds`, from each actuator's own control law). Motor scatter now draws 0.85–1.05 of the torque (was 0.92–1.08). |
| 5 | **Yaw tracking was traded away.** | Yaw RMS error was 0.47 vs 0.20 rad/s (A), 0.30 vs 0.14 (C) and 0.25 vs 0.13 (F). Heading hold uses small \|wz\| commands, which fell inside A10's region (\|wz\| ≤ 0.3), and A10's own yaw error is the worst of the three policies. | A10's region narrowed to \|vy\|, \|wz\| ≤ 0.15. A10's wheel dimensions get half weight, since the wheel differential steers. |
| 6 | **Latency.** | P4 failed `latency_30ms`. The A10 region allowed lag up to 4 steps. | Training lag is drawn from 1–4 steps (was 1–3). The A10 region now takes lag ≤ 3 only. |
| 7 | **10800's posture.** | 10800 starts a dash with front thighs at 0.29 rad, rear thighs at 0.98 and the base at 0.43 m, and its rear hips sit 0.12–0.16 rad inward. A10 runs 0.77 / 0.74 at 0.47 m, with rear hips 0.06–0.08 rad inward. | While moving: `rear_hip_inward` (≤ 0.03 rad inward, −30), `front_thigh_low` (≥ 0.45, −20), `rear_thigh_high` (≤ 0.95, −20). `base_height_moving` is doubled to 2. The retention term puts the hips at 0.3 weight so the posture reward can move them. |

### 7.2 What was built

The code is uncommitted. Nothing existing changes behaviour: every new option defaults to P4's behaviour.

- **`KickstartPPO`:** `bc_reduction`, `teacher_action_weights`, `retention_action_weights` and `label_bounds_obs_group`. New logs: `distil/nmse_A`, `distil/nmse_B` (§3.3 scale) and `distil/clip_A`, `distil/clip_B` (share of label entries the torque bounds moved). `agree_A` is now `nmse_A`.
- **Observations:**
  - `distill_route(physical=...)`.
  - `label_torque_bounds(margin)`: the raw-action interval whose PD torque stays within the margin. It evaluates each actuator's `control_law` with a far target each way, then inverts the PD law and the action map.
- **Curriculum:** `terrain_speed_caps_from_tracking(floors=...)`.
- **Rewards:** `hip_inward` and `joint_band`, both gated on a moving command.
- **New files:**
  - `…sprint_distil_a10_v2_h12_env_cfg.py`.
  - `moe_distil_a10_v2_rl_cfg.py`.
- **Tasks:**
  - `…SprintDistilA10V2H12BlendXml-Dhav1w-Phase1`.
  - `…SprintDistilRetainOnlyV2H12BlendXml-Dhav1w-Phase1`, the v2 env with no A10 term, as the control.

These are unchanged: the actor observations, actions, actuators, policy rate and networks. So `--resume` of model_10800 works, and `deploy.yaml` is the same.

**Tests** (`tests/test_kickstart_ppo.py`, 20 in total, all pass on CPU):
- **Batch reduction:** checks the per-term dimension weights and the argument validation.
- **Label clamping:** labels outside the bounds are clamped; labels inside are untouched.
- **v2 config:** route, rewards, over-ask (training only), floors, latency, algorithm fields, and that the actor and actions are unchanged.
- **Real env, label bounds:** a raw action at a bound, through the action map and the motor's own law, gives exactly 0.85 × the available torque.
- **Real env, routing:** the physical route equals the spawn column at reset.
- **Posture signs:** checked on a synthetic env.

### 7.3 Risks and what to watch

- **Over-ask can slow the flat sprint.** In M.8 (PPO only) it pulled the fleet cap from 6.1 to 5.2. Here A10's term anchors flat ground; watch `Curriculum/…/speed_cap_x` and `distil/share_A`.
- **The 85 % torque margin costs top speed.** 10800's thighs already reach 0.86–0.89 of 40 Nm at p99, and A10's sprint needs more. Expect a top speed between 10800's (5.47 held) and P4's (6.16 held). The target is ≥ 5.5 m/s held.
- **The posture rewards and the retention anchor pull against each other** on the thighs, which keep full retention weight. If `distil/nmse_B` stays high while the posture terms don't fall, lower the posture weights.
- **Watch:**
  - `distil/clip_A` (expected high: A10 sits on its torque limit) and `distil/clip_B`.
  - `loss_B` must not rise the way P4's did.
  - `cap/<column>` should stay at or above its floor.
  - `Episode_Reward/motor_torque_margin`.
  - The yaw tracking reward.
  - At-cap sprint falls.

### 7.4 Plan and gate

Two runs, both `--resume` of model_10800 for 3000 iterations, with the same experiment name as P4:
- **v2:** `DistilA10V2`.
- **Control:** `DistilRetainOnlyV2`.

Sweep both every ~1000 iterations with the measured motor and the 6 m/s deploy limits, against 10800 (85 passes, 8 self-collision runs, 0 falls, 19.01 s), ignoring group H.

**v2 passes** when all of these hold:
- Passes outside H are ≥ 10800's.
- Self-collisions and falls are no more than 10800's.
- Knee runs outside E are ≤ 8.
- Yaw RMS error is within 10800's + 20 %.
- The flat-dash held speed is ≥ 5.5 m/s.
- Leg torque saturation on the flat dash is ≤ 10800's 0.19.
