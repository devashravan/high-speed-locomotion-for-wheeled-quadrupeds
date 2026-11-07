# Stage 5d — trajectory-generator teacher (arXiv 2601.10723's method, running gaits), distilled into the blind student

Date: 2026-11-07. Branch: `soumil_old`. Status: draft v2 for Soumil's review, not implemented; v2.1 (§3A library, §3B step 7) changed by the
pre-flight gate; v2.2 (§3 IK frame, §3B steps 2, 3, 5, 6, 7, 9, §10 decision 5) changed after the Task 6 review;
v2.4 (§3A clock redraw above v_max and flat-sprint metrics, §3C residual history, §5 action-rate family, §6 sprint-lane
widening, §7 go/no-go 4, §8 probe lock / load and student gait, §10 decisions 11-12, §11) changed after the final review.
Replaces the reverted stage 5c (tag `stage5c-attempt1`), whose post-mortem is in `CHANGES.md`.
v2 folds in an adversarial review: 34 findings, 22 serious; each serious one was put to two independent
refuters; 20 survived and are applied here, 2 were refuted (listed in section 13). All 12 minor findings are applied.

Evidence this spec rests on (read these before changing a number):

- `reports/Fast legged gait RL literature.md` and its notes under `research_notes/Fast legged gait RL literature/`
- `research_notes/TG teacher design/mjlab_action_term_api.md` — mjlab action pipeline, decode formulas, pitfalls
- `research_notes/TG teacher design/dhav1w_leg_ik.md` + `ik_check.py` — closed-form IK verified to 4e-16 m against MuJoCo
- `research_notes/TG teacher design/gait_feasibility.md` + `gait_feasibility.py` + tables — stance/swing rates and torques vs our actuators, time-optimal swing bound (`thigh_tmin`), PD lag (Table G)
- `research_notes/TG teacher design/reusable_code_inventory.md` — what to keep from the branch and the tag
- `research_notes/TG teacher design/teacher_reward_and_training_recipe.md` + `estimate_magnitudes.py` — reward sizing

## 1. Objective and targets

Teach the robot named running gaits (running trot, bound, rotary gallop) in which the legs propel the body
faster than the wheels can roll, and deploy that behaviour inside the unchanged contract: a stateless
360 → 16 TorchScript policy on 6 frames of proprioception at 50 Hz.

mjlab reads ~1.5 m/s higher than xTerra's sim2sim evaluator (model_9799: 6.10 under the probe harness vs ≈ 4.6; v2.3, probe calibration. The earlier 5.3 came from a harness where 7-12 of 32 robots ran off the play terrain and reset).

| | mjlab flat probe | sim2sim evaluator |
|---|---|---|
| model_9799 today (skating) | 6.10 m/s (probe harness, cmd 5.0, flat, delayed actuators; 5.75 undelayed) | 4.6 m/s, 100 m in 22.4 s |
| gate to continue to distillation | > 9799 + 0.2 m/s in the same harness, fall-free, phase-locked (section 8, v2.3) | — |
| leaderboard leader | ≈ 5.85 | 5.15 |
| xTerra baseline | ≈ 6.25 | 5.54 |

Rolling ceiling: 40 rad/s × 0.086 m = 3.44 m/s. Everything above it is leg propulsion; model_9799 already
gets 1.9 m/s of it in mjlab by skating. What is not established anywhere is that a structured running gait
beats the skate. The feasibility model puts 5.5 m/s at this leg's ceiling (time-optimal swing ratio
0.61–1.10 across the library at 5.5 m/s): a locked gait that plateaus at 5.0–5.3 m/s is a legitimate
"physics" answer, not a bug (section 10).

## 2. The paper's method, and exactly what we keep and change

arXiv 2601.10723 (Yang et al. 2026): gait library → per-leg phase clock → trajectory generator (TG) producing
nominal axle positions → inverse kinematics (IK) → PD joint targets; nominal wheel velocity from the command;
the RL policy outputs only residuals (Δφ per leg, Δp per axle, Δv per wheel); a 12-term reward with no gait
term; PPO from scratch, 4096 envs, 4000 epochs.

| Element | Paper / repo | Here | Why |
|---|---|---|---|
| Structure | library → clock → TG → IK → residuals | same | the gait exists from iteration 0; nothing to discover |
| Gait rows | driving; trot 1.2 Hz, swing 0.4; walk 0.8 Hz, swing 0.225 | driving; running trot, bound, rotary gallop (table in 3A) | paper rows cannot fly; our rows are restricted to where the time-optimal swing fits the thigh's torque-speed curve |
| Stance | axle held fixed under the hip; wheel commanded to body speed / R | axle retracts at v_ret = v_cmd − v_hub while the wheel rolls at v_hub ≤ 3.44 m/s; running rows centred under the hip (x_c = 0) | body speed = ω·r + v_ret; body speed / R (58 rad/s at 5 m/s) is past the 45 rad/s brake point; the default-pose rear centring runs out of reach |
| Swing | Hermite lift, h_s 0.1 m; x = −0.05·sin(2πψ) | Hermite z-lift, h_s 3–6 cm; time-optimal x profile (fast reversals at both ends, end velocity −v_ret) | a smooth quintic exceeds the thigh's DC curve on most rows (review S0); 10 cm lifts exceed the knee at 3 Hz |
| PD tracking | not addressed | model-based position lead q_des = q_IK + (τ_ID + Kd q̇)/Kp in the decoder (v2.1: full inverse dynamics, half-step advance) | Kp 40 gives the thigh a 2.46 Hz natural frequency: 0.26–0.42 cycle of lag over the library (feasibility Table G) |
| Frequency | fixed per row; Δφ additive offset | sampled per episode; Δφ additive, clipped ±0.10 cycle (timing correction only); no Δf | keeps the clock policy-independent, identical in teacher and student envs |
| Gait selection | 1 s power predictor | driving row below 3.5 m/s, running rows sampled per episode above; the probe picks the student's row offline | the predictor would always pick driving |
| Reward | 12 terms, no gait term, −0.3‖a‖ | stage-5 speed stack + 4 clock-indexed guards + split residual penalties (section 5) | the policy could cancel the gait through Δp; guards make that cost more than it pays |
| Deployment | TG + clock at run time | TG only in the teacher; stateless student by DAgger (section 8) | contract |

## 3. Components

Leg order everywhere: FL, FR, RL, RR. Joint order inside a leg: hip (abduction, x axis), thigh, calf, wheel.
The 16-d deploy vector is the stock interleaved order `Pos_FL, Vel_FL, Pos_FR, Vel_FR, …` = [hip, thigh, calf,
wheel] × (FL, FR, RL, RR); leg columns {0,1,2, 4,5,6, 8,9,10, 12,13,14}, wheel columns {3, 7, 11, 15}.
IK frame: body-fixed, at the hip joint. **v2.2, changed after Task 6 review:** TG targets are produced
directly in the body-fixed hip frame on all rows (v2.1 produced them in the yaw-free gravity-aligned hip
frame and rotated them by roll and pitch, as in the paper's repo; see §10 decision 5). Physical constants (Kp, Kd, damping, wheel losses, radius,
limits) are imported from `dhav1w_constants.py`, never written as literals.

### A. `GaitClockCommand` — `mdp/commands.py` (revived from `stage5c-attempt1`, edited)

Per env: row index, f [Hz], swing fraction s, lift h_s [m], phase φ ∈ [0,1), per-leg offsets, time since the
clock switched on. Leg phase φ_i = frac(φ + offset_i); planned swing iff φ_i ≥ 1 − s;
swing progress ψ = (φ_i − (1 − s)) / s.

Clock on iff |vx_cmd| ≥ v_on = 3.5 m/s (the sprint-lane floor; above the 3.44 m/s rim, so every running row
has L > 0). Library (offsets FL, FR, RL, RR; s = swing fraction).

**Library v2.1, changed by the pre-flight gate** (`scripts/tg_preflight.py`, CHANGES.md "Stage 5d / Pre-flight").
The cells are those whose single-leg swing, under the real DcMotor clip with the §3B step 7 v2.1 lead, passes
the step-0 gate at every corner (both h_s; at 5.0 m/s, and at 5.5 m/s where the row is drawn above 5.0).
f is a single value, 2.5 Hz. Every 3.0–3.5 Hz cell and s 0.60 fail; gallop 2.5 / 0.75 fails at 5.5 m/s.

| Row | Offsets | (f [Hz], s) cells | h_s [m] | Weight | drawn for |
|---|---|---|---|---|---|
| driving | — (clock off) | — | — | always when \|vx_cmd\| < 3.5 | \|vx_cmd\| < 3.5 |
| running trot | (0, 0.5, 0.5, 0) | f 2.5 × s 0.65–0.70 | 0.04–0.06 | 0.45 | \|vx_cmd\| ≥ 3.5 |
| bound | (0, 0, 0.5, 0.5) | f 2.5 × s 0.65 | 0.04–0.06 | 0.35 | \|vx_cmd\| ≥ 3.5 |
| rotary gallop | (0.6, 0.5, 0.0, 0.1) | f 2.5 × s 0.70–0.75 | 0.04–0.06 | 0.20 | 3.5 ≤ \|vx_cmd\| ≤ 5.0 only |

Above 5.0 m/s only trot and bound are drawn (their weights renormalised). v2 had trot f 2.5–3.0 × s 0.60–0.70,
bound {f 2.5–3.0 × s 0.60–0.65} ∪ {f 3.0–3.5 × s 0.65} and gallop f 2.5–3.0 × s 0.70–0.75: the cells with
time-optimal swing ratio t_min/t_sw ≤ 0.8 at 5.0 m/s, hub 3.44 (feasibility Table B3). At 5.5 m/s the v2
feasible subset was trot 2.5 Hz / s 0.65–0.70, trot 3.0 Hz / s 0.70, bound 2.5 Hz / 0.65, gallop 2.5 Hz / 0.75
and 3.0 Hz / 0.70–0.75 (review S0, S4). Flight exists for the two-beat rows iff s > 0.5
(flight fraction 2s − 1); the gallop row flies iff s > 0.6. Lifts are floored at 4 cm (review minor: a 3 cm
lift makes the clearance guard too weak) and capped at 6 cm (knee speed).

- Row, f, s, h_s drawn at episode reset and when the twist command crosses v_on; in sample mode also, in
  place and by the same draw, whenever the clock is on and |vx_cmd| exceeds the current row's v_max (v2.4,
  final review: a gallop env whose command rose 4.5 → 5.5 without a crossing ran gallop above 5.0); never
  mid-episode otherwise.
- `_update_command`: φ ← frac(φ + f·step_dt), IN PLACE (`add_().remainder_()`); runs while off.
  Command vector (10): `[sin 2πφ_i, cos 2πφ_i] × 4, s, f/4`, zero while off.
- Onset phase: `mode="sample"` (teacher) draws φ ~ U(0,1) at reset and at each upward crossing of v_on;
  `mode="fixed"` (student, probe) pins φ = 0 at reset and at each upward crossing, so the label at a command
  step is single-valued (φ = 0 is inside the teacher's U(0,1) distribution).
- `set_fixed(row, f, s, h_s)`; exposes `planned_stance()`, `swing_progress()`, `lock_now()` (contact > 10 N
  matches the plan), `time_on`, per-env `h_s`; metrics `phase_lock_sum/cnt`, `frac_<row>`, `tg_clamp_frac`,
  `sprint_flat_{cmd,v}_sum` / `sprint_flat_cnt` (sprint envs on the flat column, v2.4).
  All buffers preallocated in `__init__`; every per-step write in place (rollouts run under `inference_mode`).

### B. `GaitTGDecoder` — new `xterra_loco/mjlab/tg/decoder.py` (pure torch, stateless, shared)

Used by the teacher's action term (C) and by the distillation labeller (section 8), with identical inputs:
the `gait_clock` command term, the twist command, the robot's TRUE `projected_gravity_b` and (v2.2) TRUE
forward base velocity `vx_body = root_link_lin_vel_b[:, 0]` (both read from the env, not from the noisy
observation copy), and the 20-d residual. Outputs: 12 joint targets, 4 wheel velocity
targets, nominal axle targets p_n (12), decoded raw-16.

1. Phase: φ'_i = frac(φ_i + clamp(Δφ_i, ±0.10)).
2. Speeds (shared helper `tg_speeds(vx_cmd, on, s, f, vx_body)`, also used by the `tg_state` observation).
   **v2.2, changed after Task 6 review** (achieved-speed reference): v_ref = clamp(vx_cmd, vx_body − 1.0,
   vx_body + 1.0) m/s; v_hub = min(|v_ref|, 3.44)·sign(v_ref); v_ret = |v_ref| − |v_hub| (≥ 0);
   T_st = (1 − s)/f, T_sw = s/f; sweep L = v_ret · T_st (0 on the driving row). The clock (on/off, row draw)
   still follows vx_cmd. v2.1 used vx_cmd directly: a step command from standstill saturated the wheel torque
   (traction-limited overspin, ~20–24° nose-up) and the driving row flipped at launch.
   `tg_state` reads the same true velocity (privileged; the labeller reads it from the student env).
3. Centring: driving row x_c = default-pose axle (+0.0056 m front, −0.0842 m rear; reproduces the
   0.44049 m stance and the 0.537 m wheelbase); running rows x_c = 0 on all four legs (wheelbase 0.447 m;
   keeps every library row inside the ±0.222 m soft reach up to 6.2 m/s). x_c ramps linearly from the
   driving value to 0 over the first 0.2 s of `time_on` (a function of the clock, stateless w.r.t. the policy):
   α = clamp(time_on / 0.2 s, 0, 1), 0 while off. **v2.2, changed after Task 6 review:** the sweep L, the lift
   h_s and the step-7 lead are multiplied by the same α, so the first on-step equals the driving row (v2.1:
   swing legs got the full lift and the lead at time_on 0, up to 1.72 rad of joint jump at switch-on).
   y_c = ±0.14412 m (left +); z_c = −0.3545 m.
4. Nominal axle target (body-fixed hip frame, v2.2; gravity-aligned hip frame in v2.1):
   - stance (φ'_i < 1 − s): x = x_c + L/2 − L·(φ'_i/(1 − s)), z = z_c.
   - swing: z = z_c + h_s·H(ψ), H the paper's cubic Hermite pair (−16ψ³ + 12ψ² for ψ ≤ 0.5,
     16ψ³ − 36ψ² + 24ψ − 4 after). x = x_c + L·X(ψ), X a time-optimal recovery with X(0) = −1/2,
     X(1) = +1/2 and X'(0) = X'(1) = −s/(1 − s) (= −v_ret·T_sw/L, written in the form that stays finite at
     L = 0): a braking reversal at full 40 N.m over the first ~15–20 % of the swing, drive along the
     derated curve 40(1 − |ω|/19.03) through the middle, braking reversal over the last ~15–20 %.
     Implemented as a table precomputed offline per normalised (v_ret, T_sw, L) with
     `gait_feasibility.thigh_tmin`'s integrator at 0.8 derating and stretched to T_sw, or an equivalent
     4-segment piecewise profile; whichever is chosen must pass the utilisation test in section 11.
   - driving row: x = x_c, z = z_c.
   y = y_c in all cases.
5. Residual: p_des = p_n + clamp(Δp, ±0.15 m) (Δp in the body-fixed hip frame); clamp the radius into
   0.17–0.45 m from the hip and thigh-plane reach ≤ 0.428 m. **v2.2, changed after Task 6 review:** no
   roll/pitch retargeting. v2.1 rotated p_des from the gravity-aligned frame into the body by roll and pitch;
   in the real env that is a positive feedback with the wheel-torque pitch-up (the body pitches nose-up, the
   retargeted stance reaches forward, the base pitches further): 4–10 flips per 0.6 s on the driving row vs 0
   with level gravity. The teacher terrain is flat + rough, so slopes do not need it; the nominal stance now
   tilts with the body and the residual Δp corrects pitch.
6. IK (closed form, `dhav1w_leg_ik.md`): L_Y = 0.14412 (= 0.09815 + 0.04597), s_y = +1 left, −1 right,
   L2 = 0.25, L3 = 0.22088. z' = −sqrt(max(p_y² + p_z² − L_Y², ε)); θ_hip = atan2(p_z, p_y) − atan2(z', s_y L_Y);
   c3 = clamp((p_x² + z'² − L2² − L3²)/(2 L2 L3), −1, 1); θ_calf = −acos(c3);
   θ_thigh = atan2(−p_x, −z') − atan2(L3 sin θ_calf, L2 + L3 cos θ_calf). Never NaN.
   **v2.2:** IK is also run on the UNCLAMPED p_des (q_free), for the step-7 derivatives only; q_IK (of the
   clamped p_des) stays the target. With zero residual no library target reaches full extension
   (max thigh-plane radius 0.436 m < L2 + L3 = 0.471 m at 6 m/s); a residual Δp can (0.642 m), where q_free
   saturates at the IK's acos clamp.
7. Position lead (review S3/S9; **v2.1, changed by the pre-flight gate**; **v2.2, changed after Task 6
   review**). Half-step advance: steps 4–6 are evaluated at φ'_i + f·step_dt/2, because the target is held
   for one 20 ms control step. q̇_nom and q̈_nom come from central differences in φ (δφ = 1e-3), scaled by
   f and f², of the UNCLAMPED IK path q_free (v2.2; v2.1 differentiated the reach-clamped path, whose kink
   put a stencil spike of up to 12.8 rad into the lead at 6 m/s; now ≤ 1.70 rad). Then, on all three leg
   joints (hip, thigh, calf), split by the planned contact at the advanced phase (v2.2):
   - planned swing: q_des = q_IK + α (τ_ID + Kd q̇_nom)/Kp, with
     τ_ID = M(q) q̈_nom + C(q, q̇_nom) q̇_nom + g(q) + b q̇_nom (`tg.dynamics.leg_lead`);
   - planned stance: q_des = q_IK + α Kd q̇_nom/Kp (velocity feed-forward only; the airborne ID and
     gravity lead is wrong for a loaded leg);
   - α the switch-on ramp of step 3.
   Remaining peak (recorded, not changed): at lift-off the time-optimal swing brakes at full torque
   (calf q̈ ≈ −950 rad/s² at 6 m/s), a lead of ≈ 1.7 rad entered within one control step; the control-step
   target change over a bound cycle is 0.79 rad at 5.0 m/s, 1.38 at 5.5, 1.73 at 6.0.
   - τ_ID is the full 3-D inverse dynamics of the hip → thigh → calf → wheel chain, with the wheel locked to
     the calf. M includes the armature. g uses `projected_gravity_b`. Parameters come from the compiled MJCF;
     b = 0.1, Kd 1, Kp 40 from the actuator cfgs. It is tested against `mj_inverse` to 1e-6 N m.
   - There is no friction feed-forward: compensating the 0.2 N m frictionloss overshoots MuJoCo's soft
     constraint.
   - The lead is identically zero on the driving row (v2.1: `projected_gravity_b` feeds the ID; v2.2: the
     swing-leg ID only). It goes through the POSITION target only; the leg
     velocity/effort channels stay zero because the 16-d student cannot emit them.
   - Why v2 was rejected: its lead (diagonal M_j only, 0.168 / 0.175 / 0.058, hip 0, no advance) failed all
     40 v2 corners. The calf coupling M_tc 0.050 is about as large as M_cc, and with a zero hip lead the leg
     sags 0.07 rad under its own weight.
8. Clamp q_des to `entity.data.soft_joint_pos_limits` (hip ±0.754, thigh [−1.502, 2.361], calf
   [−2.703, −0.957]); count any clamp that moves a target > 1 mm into `tg_clamp_frac`.
9. Wheels (review S1): ω_hub = v_hub / R. Nominal ω_n = ω_hub + (F_W·tanh(ω_hub) + B_W·ω_hub)/Kd_W with
   F_W = WHEEL_JOINT_FRICTIONLOSS (0.2), B_W = WHEEL_JOINT_DAMPING (0.0339), Kd_W = WHEEL_DAMPING (0.5):
   the loss feed-forward that makes the free-spin equilibrium exactly ω_hub (43.1 rad/s at the 3.44 m/s rim;
   a plain 40 rad/s target settles at 37.1). Same for stance and swing (pre-spin to the touchdown ground speed)
   plus the paper's Eq. 3 lateral/yaw correction. ω_des = clamp(ω_n + clamp(Δv, ±8), ±DHAV1W_WHEEL_VEL_LIMIT = 45).
   Driving row: the same with ω_hub = v_ref / R capped at 40 (v2.2; v2.1 used vx_cmd).
10. Decoded raw-16 in the deploy order: legs (q_des − q_default)/scale (hip 0.125, thigh/calf 0.25),
    wheels ω_des / 5.

Residual raw units (policy output → physical): Δφ = 0.02·a cycle, Δp = 0.05·a m, Δv = 2·a rad/s; clips above.

### C. `GaitTGAction` — new `xterra_loco/mjlab/tg/action.py` (mjlab `ActionTerm`, teacher env only)

`action_dim = 20` (Δφ 4 | Δp 12 | Δv 4). mjlab's `ActionManager.action / prev_action / prev_prev_action` hold
this 20-d residual; nothing stock reads a term's `raw_action` except `mdp.last_action(action_name=...)`.

- `process_actions` (once per control step, before physics, on the state the policy observed): run the
  decoder; write `q_des` (12), `ω_des` (4), `p_n`; shift three preallocated (N, 16) buffers in place,
  `r16_prev_prev ← r16_prev ← r16 ← decoded` (same timing as the ActionManager's own shift), and the same
  shift on two (N, 20) residual buffers, `residual_prev_prev ← residual_prev ← residual ← a_t` (v2.4).
- `apply_actions` (per substep): `set_joint_position_target` on the 12 leg joints and
  `set_joint_velocity_target` on the 4 wheels, exactly as the stock `Pos_*` / `Vel_*` terms do (encoder bias
  subtracted at apply; actuators untouched).
- `raw_action` returns `r16` (16-d, deploy units). `residual_action` returns the 20-d output for the
  residual penalties. `reset(env_ids)` zeroes all buffers, as `ActionManager.reset` does.

### D. Teacher env cfg — `config/dhav1w/phase3_env_cfg.py: dhav1w_phase3_tg_teacher_env_cfg(play, clock_mode, fixed)`

Base: `dhav1w_phase3_env_cfg(stage=5)`. Then, in this order:

1. `cfg.actions = {"tg": GaitTGActionCfg(...)}`; `cfg.commands["gait_clock"] = GaitClockCommandCfg(...)`.
2. Re-point the `actions` observation term in the `actor` and `critic` groups:
   `dataclasses.replace(t, params={"action_name": "tg"})` (func stays `mdp.last_action`). Without this
   `last_action` returns the 20-d residual and the actor group becomes 384-d. The actor and critic LAYOUTS
   are unchanged (actor 360, critic 414); only that term's parameter differs, and only in the teacher task.
3. Build the `teacher` and `teacher_critic` groups (below) from the already re-pointed terms, with a builder
   that copies the `actions` term from the cfg it is given (the student env passes its own stock term).
4. Rewards per section 5; terrain flat 0.5 / random_rough 0.5; 20 s episodes; pushes, payload, noise and
   delays unchanged.

Observation groups (the `actor`, `critic`, `estimator_target` layouts are untouched):

- `teacher` (385 = 360 + 3 + 4 + 10 + 8): the seven actor terms × 6 frames (360, same noise as `actor`) |
  `base_lin_vel` raw (3) | `foot_contact` (4) | `gait_clock` (10) | `tg_state` (8). History 6 on the first
  seven terms, 0 on the rest. `tg_state` is an observation function of the `gait_clock` term and the twist only
  (never the action term), through the shared `tg_speeds` helper: [ω_n/45 × 4, s, f/4, h_s/0.1, v_ret/3].
  No previous-residual term: it has no producer in the student env (review S8, S17); the decoded 16-d
  `actions` slot × 6 frames is the teacher's previous-action signal.
- `teacher_critic` (stage-5 critic group + 18 = 432): the critic terms copied per term, then `gait_clock` and
  `tg_state`.
- Widths are derived in code from a term table (`TEACHER_TERMS`, as the tag did) and asserted against the
  built env; no literal widths in tests.
- Teacher mirror maps (left/right): actor 360 as `mirror_maps`; base_lin_vel (1, −1, 1); contacts perm
  (1, 0, 3, 2); clock pairs perm (2, 3, 0, 1, 6, 7, 4, 5, 8, 9); tg_state wheel block perm (1, 0, 3, 2),
  scalars +1. Action map (20): Δφ (1, 0, 3, 2); Δp blocks permuted FL↔FR, RL↔RR with the y component
  negated; Δv (1, 0, 3, 2).

Registered tasks: `…-Phase3-TG-Teacher` (sample mode) and `…-Phase3-TG-Student` (section 8).

### E. Teacher model and runner — `rl/teacher.py`, `rl_cfg.py`

`TeacherMLPModel` (revived from the tag; obs 385, out 20, mirror on with the maps in D), plain PPO,
`Dhav1wTGTeacherRunner(XTerraOnPolicyRunner)` (not `Dhav1wVelocityRunner`, whose deploy assert expects the
8 stock action terms). At start it asserts: actor group 360 with the `actions` term 16 wide, `teacher` and
`teacher_critic` equal to the term tables. No warm start, no init file.

## 4. What the policy sees and does (summary)

| | Teacher (PPO) | Student (DAgger) |
|---|---|---|
| obs | 385-d `teacher` | 360-d `actor` (unchanged) |
| action | 20-d residuals → decoder → 12 q + 4 ω | 16-d deploy vector |
| clock | in the env, observed | in the env, NOT observed; phase implicit in joint state |
| gait | library row sampled per episode | pinned to the probe's pick |

## 5. Teacher rewards (mjlab additive sum; per step × dt as the reward manager does)

Kept from stage 5, verbatim weights: `track_lin_vel_x` (percmd, 1.0), `track_lin_vel_x_lin` 0.3,
`track_avg_lin_vel_xy` 0.5, `track_lin_vel_y*` 1.0/1.0, `track_ang_vel_z*` 1.0/1.0, `directional_progress`
1.0, `sprint_speed` (cmd ≥ 3.5, v − 3.0 clamped at 3.0; weight ramp below), `wheel_overspeed` −0.005,
`wheel_slip` (lateral) −0.05, `joint_torques`, `joint_torque_rate`, `joint_pos_limits` −1.0, terminations,
`self_collision`, `leg_terrain_contact` −1.0, `heading_hold`, `stand_still`, `no_command_motion`,
`off_direction`. `ground_reaction_force_moving`: reference force raised to 250 N in the teacher (at the
stage-5 reference it taxes the nominal running gait ~−0.1/step, review minor).

Gated on the clock, as a step at v_on (`speed_gate` with v0 = v1 = 3.5): `wheel_air_dwell`,
`wheel_contact_cycles`, `joint_pos_penalty`, `base_height` are multiplied by (1 − clock_on), so they act
only on the driving row (review S10).
Relaxed with `speed_gate(3.2 → 4.2)` (existing `_speed_relax`): `lin_vel_z` 0.9, `ang_vel_xy` 0.8,
`flat_orientation` 0.5, `energy_eff` 1.0 (off; the energy pass is a later teacher run), `soft_landing`
capped at 300 N and halved at speed.

Action-rate family on the 20-d RESIDUAL a_t, the policy output (**v2.4, final review**; supersedes v2–v2.3's
"act on the decoded 16-d targets", which charged the TG's own nominal motion: −0.34/step at 5.0 m/s and −1.04
at 5.5 under the stage-5 weights for a zero residual, paying the policy to flatten the gait; arXiv 2601.10723's
smoothness term is on a_t). The stock terms are not used (they read `am.action` through `_action_term_cols`
and assert on `Pos_*`/`Vel_*` names). `residual_action_rate_l2(env, action_name="tg", blocks)` and
`residual_smoothness(env, action_name="tg", blocks)` read `residual_action`, `residual_prev`,
`residual_prev_prev`; legs = the Δφ + Δp blocks (16 dims), wheels = the Δv block (4 dims). The decoded
`r16` history and `decoded_action_rate_l2` / `decoded_smoothness` stay for the actor obs and diagnostics.

| Term | Residual blocks | Weight |
|---|---|---|
| `action_rate` | Δφ + Δp (16) | stage-5 weight, `_speed_relax` 0.5 |
| `smoothness` | Δφ + Δp (16) | stage-5 weight, `_speed_relax` 0.5 |
| `wheel_action_rate` | Δv (4) | −0.01 |
| `wheel_action_smoothness` | Δv (4) | −0.005 |

Dropped: `bound_gait`, `wheel_air_time`, `stance_retraction` (the TG imposes the stride).

Clock-indexed guards (0 when the clock is off). Desired contact probability (Walk These Ways form):
t_i = φ_i / (2(1 − s)) in planned stance, 0.5 + ψ_i/2 in planned swing;
C_i = Φ(t_i)(1 − Φ(t_i − 0.5)) + Φ(t_i − 1)(1 − Φ(t_i − 1.5)), Φ = Normal(0, 0.07).cdf.

| Term | Formula | Weight |
|---|---|---|
| `swing_force` | mean_i (1 − C_i)·min(F_i / 100 N, 1) | −4.0 |
| `stance_slip` | existing `xr.wheel_slip(lateral_only=False, max_slip=1.0)`: contact-point slip = hub velocity − ω_wheel·r | −0.5 |
| `swing_clear` | mean over planned-swing legs of min(|c_i − h_s·H(ψ_i)| / h_s, 1), c_i = `foot_terrain_patch` centre ray − 0.086, clamped [0, 0.5] | −1.5 |
| `stance_load` | mean over planned-stance legs of 1 − exp(−F_i² / 25²) | +0.5 |

Residual penalties (L1 per raw dim, on `residual_action`): Δφ −0.05, Δp −0.01, Δv −0.01.

Sizing (`estimate_magnitudes.py`): running at 4.9 m/s ≈ 7.4/step vs skating at 4.6 ≈ 4.8; the residual
penalty alone cannot hold the gait (cancelling a 4–6 cm lift through Δp costs < 0.05/step), the guards do.

Fallback if the lock does not move (section 7): the multiplicative gate. One wrapper term
`gait_gated` = Σ(task terms 1–6 above) × exp(−Σ aux / 0.25) with aux = the RAW unweighted guard values in
[0, 1] (`swing_force` raw, `stance_slip` raw / 1.0, `swing_clear` raw); the guards are then kept at −1e-3
for logging only.

`Episode_Reward/<term>` on TensorBoard = mean per-step raw × weight × episode length / 20 s.

## 6. Curriculum and commands (from scratch)

- Twist command: stage-5 `XTerraVelocityCommand` + `speed_from_tracking` exam (x_min 0.5, x_max 4.0, step 0.1,
  cooldown 480 steps). Teacher-only exam overrides: `max_fall_frac_up` 0.12, `max_abs_err_up` 0.50,
  `max_abs_err_down` 0.70, `min_fall_frac_down` 0.25 (model_9799 stalled at 3.7–3.9 on the stock 0.08 / 0.35).
- Sprint lane: off until the exam cap reaches 3.0 m/s; then `rel_sprint_envs` 0.7 on flat + rough with
  `sprint_range` (3.5, hi), hi starting at 4.5, +0.25 (max 6.0) whenever, over the episodes that ended in the
  last 50 iterations, the FLAT-terrain sprint envs track: mean achieved body vx ≥ mean commanded vx − 0.3
  (v2.4, final review: the gait clock accumulates `sprint_flat_cmd_sum`, `sprint_flat_v_sum`, `sprint_flat_cnt`
  for sprint envs on the flat column; random_rough is capped at 4.5 m/s, so the old flat + rough mean
  `sprint_v_sum ÷ sprint_cnt` > hi − 1.0 read at most 4.38 for a perfect tracker and stalled hi at 5.5).
  The switch-on iteration is stored as `env._xt_speed_sprint_on_iter` and hi as `env._xt_speed_sprint_hi`
  (0-d tensors, so the existing `_curriculum_state` / `_restore_curriculum` carry them), logged as
  `Curriculum/sprint_lane/sprint_on_iter` and `Curriculum/sprint_lane/sprint_hi`.
- Gait row per episode as in 3A; the driving row below 3.5 m/s so the teacher also learns to roll.
- `sprint_speed` weight 0.5 → 1.0 via `mdp.reward_curriculum` between iterations sprint_on_iter and
  sprint_on_iter + 1000.

## 7. Training — `rl_cfg.dhav1w_phase3_tg_teacher_ppo_runner_cfg()`, `scripts/train_tg_teacher.sh`

PPO, 4096 envs × 24 steps, 5 epochs × 4 minibatches, lr 1e-3 adaptive (KL 0.01, clamp [1e-5, 1e-2]),
entropy 0.01 until the lock ratio ≥ 0.75, then 0.003 (switched in `Dhav1wTGTeacherRunner.learn` by setting
`self.alg.entropy_coef`), init std 1.0 on the 20 residual dims (cap 1.5), γ 0.99, λ 0.95, mirror on,
5000 iterations (≈ 5 h at 3.6 s/it), checkpoints every 250.

Watch: `Episode_Reward/swing_force`, `swing_clear`, `stance_load`, `Metrics/gait_clock/phase_lock_sum÷cnt`,
`tg_clamp_frac`, `Metrics/gait_clock/sprint_flat_{cmd,v}_sum÷sprint_flat_cnt`, `Metrics/twist/sprint_v_sum÷sprint_cnt`,
`Curriculum/speed_levels/speed_cap_x`, `Curriculum/sprint_lane/sprint_on_iter`, `Curriculum/sprint_lane/sprint_hi`,
`Loss/entropy`.

Go/no-go, relative to the sprint lane switch-on (review S11):

- lane still off at iteration 2000 → stop: the exam is failing, not the gait.
- lock ≤ 0.55 at sprint_on_iter + 500 → stop, apply the multiplicative-gate fallback (one more run, no more).
- lock < 0.75 at sprint_on_iter + 1500 → no-go.
- at sprint_on_iter + 2000: `Curriculum/sprint_lane/sprint_hi` ≥ 5.5 and flat deficit
  (`Metrics/gait_clock/sprint_flat_cmd_sum` − `sprint_flat_v_sum`) ÷ `sprint_flat_cnt` ≤ 0.3 m/s, else no-go
  (v2.4, final review; replaces "sprint speed < 4.3 m/s", which a perfect tracker on the 4.5-capped rough
  column could barely meet). The flat accumulators skip the first 1.5 s after each twist resample
  or reset, so the acceleration transient does not count as a tracking deficit (v2.4).

## 8. Probe, gate, student

### Probe — `scripts/probe_teacher.py` (revived from the tag; clock accessors moved to the command term)

Flat ground, no noise/push, 32 envs, 10 s (5 s warm-up), commands {5.0, 5.5, 6.0} m/s, payload {0, 10 kg},
every library cell × h_s {0.04, 0.06}. Per row: mean/peak speed, stride frequency (touchdowns/s per leg),
duty, flight fraction, `phase_lock`, `tg_clamp_frac`, mean |Δp|, CoT, falls. `phase_lock` and `tg_clamp_frac`
are the gait clock's own `_sum` / `_cnt` accumulators differenced from a snapshot at the end of the warm-up
(v2.4, final review: the training convention, which scores the phase the action was decoded from; reading
`lock_now()` after `env.step` scored the next phase). The checkpoint is loaded actor-only with
`iteration` False, so no curriculum, terrain or entropy-switch state reaches the play env. Whole setting under
`torch.inference_mode()`; UTF-8 stdout. Rows outside the 5.5 m/s feasible subset (3A) are reported but
marked expected-fail at 5.5 and 6.0 m/s.

Gate (v2.3, probe calibration; relative): the probe runs a 9799 control row (stage-5 task, same harness) for every (command, payload); some fall-free row with mean_v > v_9799(cmd, payload) + 0.2, lock ≥ 0.75, stride within ±0.3 Hz of f, duty within
±0.10 of 1 − s, `tg_clamp_frac` < 1 %. Pick: fastest, then lowest CoT within 0.15 m/s.

### Student — `…-Phase3-TG-Student`, `rl/distill.py`, `rl/runner.py`

Env: the stage-5 env with its stock 8 `Pos_*`/`Vel_*` terms (16-d, contract intact) + `gait_clock` in fixed
mode at the pick + the `teacher` group built by the same builder from the student's stock `actions` term.
The pick must be a trot or bound cell (v2.4, final review): the student is commanded up to 6.0 m/s and gallop's
v_max is 5.0, so TG labels above 5.0 would come from a cell the sample-mode teacher never ran there.
Obstacle and slope columns get `terrain_speed_caps` of 3.1 m/s in the student env only, so every
command ≥ 3.5 m/s lands on flat or random_rough, the terrain the TG teacher saw (review S15). Every teacher
term must evaluate in this env (unit test, section 11).

Labellers (rsl_rl `Distillation` builds the teacher with `env.num_actions`, hence the wrapper):

- `TeacherLabeller` = `TeacherMLPModel` (385 → 20) → `GaitTGDecoder` → decoded raw-16, deterministic. It is
  bound to the env after construction (`self.alg.teacher.bind_env(env.unwrapped)` in
  `XTerraDistillationRunner.__init__`) so the decoder reads the `gait_clock` term, the twist and the true
  `projected_gravity_b` exactly as `GaitTGAction` does. Its state dict keys equal the PPO teacher's
  `actor_state_dict`, so `alg.load(ckpt, {"teacher": True}, strict=True)` works.
- Low-speed labeller = model_9799's actor (`EstimatorMLPModel`, frozen, eval), held as `alg.low_teacher`, NOT a
  child of the TG wrapper. Strict-loaded on a fresh start from `XTERRA_LOW_TEACHER_CKPT` (default
  `runs/p3_s5b/model_9799.pt`); saved by `MixedDistillation.save()` as `low_teacher_state_dict` and restored by
  `load()` (a full resume without the key raises). `learn` requires both labellers loaded (review S16).
- Routing per env by |vx_cmd| ≥ 3.5 → TG labeller, else the low-speed labeller.

`MixedDistillation` from the tag: β-mixed rollouts (β 1 → 0 over 300 updates), label = the routed labeller's
deterministic decoded action, + estimator loss 1.0, MSE, gradient_length 8, lr 5e-4, 5 epochs,
64 steps × 4096 envs, 1000–1500 iterations. Student init = model_9799 (strict); immediately after that load the
student's std is reset with `distribution.std_param.fill_(0.1)` (only on a fresh init, not on `--resume_from`),
because the strict load copies 9799's std (review S18). `--resume_from` of a student checkpoint ignores the
init env vars.

Acceptance (student vs teacher, mjlab, flat, pinned row). The student does not observe the clock, so the
raw lock against the env clock reads ~0.55 for a perfect runner; it uses an offset-aligned lock instead
(review S14): per env over the 5 s window, with the student's measured stride frequency f̂ and
φ_ref(t) = frac(f̂·t + δ), lock_aligned = max over δ ∈ {0, 0.01, …, 0.99} of
mean_t mean_legs[(F_i > 10 N) == planned_stance_i(φ_ref)].

- speed ≥ teacher − 0.2; stride within ±0.3 Hz; duty ±0.10; flight ±0.10; lock_aligned ≥ 0.75;
  pair offset ((t_td,RL − t_td,FL)·f̂ mod 1) within ±0.10 of the row's offsets.
- transitions 0 → 5, 5 → 0, 5 → 3 m/s and a 10 s zero-command hold without stepping.
- then the unchanged battery (`top_speed.py`, 100 m dash < 22.4 s, `robust_probe`, `test_suite_dhav1w.py`,
  `eval_obstacle_course.py`, `eval_course_dhav1w`), 0 and 10 kg.

Export (review S19): re-apply the tag's `_as_actor_checkpoint()` in `scripts/export_policy_jit.py` (a
checkpoint with `student_state_dict` and no `actor_state_dict` is exported from a temporary copy with
`actor_state_dict = student_state_dict`), so `--submission logs/him_rsl_rl/mjlab/highspeed/highspeed/<date>_p3_s5d_tg_student/model_<N>.pt` produces `final.pt`,
`deploy.yaml`, `agent.yaml`. Keep the tag's `tests/test_export_fallback.py`.
`deploy.yaml lin_vel_x` max = measured steady top speed + 0.3.

Optional polish: PPO on the plain stage-5 task warm-started from the student (actor lr 1e-5, entropy 0,
std kept), only if the battery shows a stairs/obstacle regression.

## 9. Order and gates

| Step | Work | Done when |
|---|---|---|
| 0 | pre-flight. (a) verify `data.ctrl[:, :16]` is zero in a running env (mjlab keeps the MJCF's 16 motors beside its own). (b) single-leg MuJoCo swing test of the decoder's swing with the real DcMotor clip, PD 40/1 and the position lead, at every library corner at 5.0 m/s; also the same run without the lead (expected ~0.37 cycle lag) | (a) written up; a failure is a separate bug report. (b) GATE: touchdown x error < 2 cm, x-velocity error < 0.2 m/s, thigh/calf tracking < 0.1 rad RMS, touchdown within 0.03 cycle of plan, at every corner; otherwise rework the profile before any teacher code |
| 1 | A, B (decoder + IK), unit-tested | tests in section 11 green |
| 2 | C, D, E; layout and action tests; 10-iteration laptop smoke at 64 envs; zero-residual rollout | smoke trains; actor group 360; `Episode_Reward/swing_*` logged; a zero-residual rollout at 5 m/s on flat with the lead on has lock ≥ 0.75 and duty within ±0.10 of 1 − s |
| 3 | teacher on the cluster (`train_tg_teacher.sh`) | go/no-go of section 7 |
| 4 | probe | GATE of section 8; pick recorded |
| 5 | student env, labellers, distillation smoke | behaviour loss falling in a 10-iteration smoke |
| 6 | student on the cluster | acceptance of section 8 |
| 7 | battery, export, submission decision | `export_policy_jit.py --submission` on the student checkpoint writes the 4 files; only if 6 passes and the sim2sim top speed beats 4.6 |

## 10. Decisions taken (and what we learn if the gate fails)

1. Clock in a command term, not in the action term (same clock in both envs; distillation stays stateless).
2. No frequency residual (paper has none; keeps the clock policy-independent).
3. Library = cells inside the time-optimal thigh bound (3A); lifts 4–6 cm.
4. Wheel commanded to the target that holds hub speed under the DC cap (loss feed-forward, ≤ 45 rad/s);
   stance retraction carries the rest.
5. Body-fixed TG frame for all rows (**v2.2, changed after Task 6 review**; v2/v2.1 used the paper's
   gravity-aligned frame, whose roll/pitch retargeting fed the wheel-torque pitch-up back into the leg
   targets); running rows centred under the hip.
6. Position lead in the decoder; Δφ is a small timing correction.
7. Clock on at 3.5 m/s; driving row and stride penalties below it.
8. Additive guards first; multiplicative gate as the documented fallback.
9. From scratch; two-labeller distillation routed at 3.5 m/s; student init model_9799 with std reset to 0.1.
10. Teacher terrain flat + rough only; student terrain stage-5 mix with obstacle/slope columns capped at 3.1 m/s.
11. Action-rate family on the 20-d residual, not the decoded targets (**v2.4, final review**): the decoded rate
    charges the TG's nominal stride (−0.34/step at 5.0 m/s, −1.04 at 5.5), so the policy would be paid to
    cancel the gait; the residual rate is zero for the open-loop TG.
12. Sprint-lane widening and go/no-go 4 judged on flat-terrain sprint tracking (**v2.4, final review**):
    random_rough is capped at 4.5 m/s, so a flat + rough mean caps a perfect tracker at 4.38 and stalls hi at 5.5.

If step 4 misses: the probe's stride/duty/flight/lock columns separate the two answers. A locked gait that is
slow (plateau near 5.0–5.3 m/s, which the feasibility model predicts as this leg's ceiling) is a physics
answer: this robot's actuators cannot run faster than it skates, and the stage stops with that result in
CHANGES. An unlocked gait is a reward answer: apply the gate fallback, one more run, no more.

## 11. Testing

Unit (pytest, CPU):

- IK round-trip < 1e-6 m on 1000 random reachable targets; branch selection; never NaN at the clamps.
- Swing x profile: X(0), X(1), end slopes; finite at v_cmd = 3.5 m/s (L → 0) on every running row.
- Swing feasibility: the decoder's swing through IK and the DcMotor model gives thigh utilisation ≤ 1.0 at
  every library corner at 5.0 m/s, hub 3.44.
- Reach: every library corner at v_cmd 6.0 m/s keeps the nominal x inside ±0.222 m at z_c and the IK calf
  below −1.044 rad, without clamping.
- Position lead zero on the driving row; finite-difference derivatives match analytic ones on a test path.
- Wheel loss feed-forward: free-spin equilibrium equals ω_hub within 0.1 rad/s in a single-wheel sim.
- Decoder parity: zero residual, driving row, identity base orientation → `torch.allclose(q, default_joint_pos,
  atol=1e-9)` and raw-16 = 0; second case at 10° pitch shows the known 6.2 cm body-x shift of the target.
- Clock: advance, wrap, in place under inference mode; onset phase pinned in fixed mode.
- Action term: `raw_action` is 16-d in deploy order; buffer shift and reset; actor group 360 with the
  re-pointed `actions` term; the action-rate rewards read the residual buffers (v2.4), the decoded ones stay
  for diagnostics.
- Mirror maps: involution and equivariance for the 385-d teacher obs and the 20-d action.
- Teacher group parity: built in the teacher env and in the student env, identical active terms and dims;
  every term evaluates in the student env (no reference to a `tg` action term).
- Labeller: with noise off, for the same robot/clock state, the labeller's decoded raw-16 equals
  `GaitTGAction.r16`; routing at 3.5 m/s.
- Distillation runner: student std = 0.1 after the 9799 init; resume restores both labellers.
- Export fallback: student checkpoint exports identically to the equivalent actor checkpoint.

Smoke: 10 iterations of teacher and student at 64 envs. Probe control row: model_9799 on the stage-5 task
through the probe harness (≈ 6.10 m/s at cmd 5.0, 0 kg; v2.3, probe calibration).

## 12. Known risks

- No published wheeled quadruped beats its rim speed by stepping; the structured gait may be slower than the
  skate. The feasibility model puts 5.5 m/s at this leg's ceiling. The gate is where we find out, at the cost
  of one teacher run.
- The time-optimal swing is feasible on paper at 5.0 m/s for the listed cells; step 0's single-leg test is
  the first real check and gates everything after it.
- The 2.5 Hz rows are the torque-safe end but, at fixed s, have the longest stance and the largest sweep;
  with x_c = 0 they stay inside the reach to 6.2 m/s.
- A 6-frame student of a clocked teacher is unvalidated in the literature; the acceptance metrics are ours.
- Gate verdicts sit within 0.005 cycle / 0.01 m/s of thresholds on several corners; the air test has no stance
  load.
- The nominal landing is 2–3 cm long at 15–20 ms command lag; the residual policy must absorb it.
- The mjlab-vs-sim2sim offset is ≈ 1.5 m/s for 9799 (6.10 vs ≈ 4.6; v2.3, probe calibration) and was measured on a skate; it may differ for a running gait.

## 13. Review record

Refuted (two refuters each, both refuted):

- "The labeller decodes the noisy teacher-group gravity, so labels differ from the executed command." Refuters:
  the label error is small next to the residual and swing scales. Moot anyway: v2 binds the labeller to the env
  so it reads the true gravity (section 8).
- "`stance_slip` keyed on the commanded retraction charges the whole acceleration transient at 10× the
  stage-1 weight." Refuters: no measurement on either side; the term is the existing stage-5 function at the
  recipe's weight. Kept as specified; `Episode_Reward/stance_slip` is on the watch list.

Survived with one refuting vote (applied, dissent noted): the bound row's (f, s) cells (dissent: 2.5 Hz has
more pitch; kept because it is the only bound cell inside the thigh bound at 5.5 m/s), the clock switch-on
alignment (dissent: effect small; applied because it also removes the L = 0 case), the student terrain caps
(dissent: the battery's obstacle speeds are below 3.2 m/s; applied because it costs nothing).
