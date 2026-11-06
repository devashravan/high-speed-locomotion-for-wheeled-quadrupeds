# TG Teacher → Distilled Student Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement arXiv 2601.10723's gait-library → clock → trajectory generator → IK → residual-RL method as a simulation-only teacher with running gaits for DHAV-1W, and distil it into the unchanged stateless 360 → 16 student.

**Architecture:** A `GaitClockCommand` owns the per-env phase; a stateless torch `GaitTGDecoder` turns clock + twist + gravity + a 20-d residual into 12 leg joint targets and 4 wheel velocity targets (time-optimal swing, retracting stance, closed-form IK, PD position lead, wheel loss feed-forward). The teacher env drives the robot through a `GaitTGAction` wrapping the decoder; the student env keeps the stock 16-d action terms and is labelled by the same decoder bound to the env.

**Tech Stack:** Python 3.12, PyTorch, mjlab (`.venv/Lib/site-packages/mjlab`), rsl_rl (`Distillation`, PPO), MuJoCo, pytest.

**Spec:** `docs/superpowers/specs/2026-11-07-tg-teacher-design.md` (v2). Section numbers below (§) refer to it. Supporting notes: `research_notes/TG teacher design/*.md`.

## Global Constraints

- Branch `soumil_old`. Commit only when Soumil says so: every "Commit" step means *propose the message, commit on his yes*. Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Do not edit xTerra's eval code (`scripts/eval_*`, `scripts/sim2sim_mujoco_dhav1w.py`, `scripts/test_suite_dhav1w.py`). The `actor` / `critic` / `estimator_target` group LAYOUTS stay 360 / 414 / stock; in the teacher task only, the `actions` term of `actor` and `critic` gets `params={"action_name": "tg"}` (§3D step 2).
- Student deploy contract unchanged: 360-d (6 frames × 60), 16 actions, stock order `Pos_FL, Vel_FL, Pos_FR, Vel_FR, Pos_RL, Vel_RL, Pos_RR, Vel_RR` = [hip, thigh, calf, wheel] × (FL, FR, RL, RR); leg cols {0,1,2,4,5,6,8,9,10,12,13,14}, wheel cols {3,7,11,15}.
- Laptop: `.venv/Scripts/python.exe`, Git Bash, set `PYTHONUTF8=1`. Write files with LF endings (`write_bytes`, never `write_text`). Cluster: conda `dhav`, `cd ~/hsl`, jobs via `sbatch` only.
- Physical constants are imported from `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py` (`DHAV1W_WHEEL_RADIUS` 0.086, `WHEEL_JOINT_FRICTIONLOSS` 0.2, `WHEEL_JOINT_DAMPING`, `WHEEL_DAMPING` 0.5, `DHAV1W_WHEEL_VEL_LIMIT` 45, `STIFFNESS_*` 40, `DAMPING_*` 1, `HIP_NO_LOAD_SPEED` 19.0315), never retyped.
- Leg geometry (from `dhav1w_leg_ik.md`): hip joint at (±0.2235, ±0.0535, 0) in base; L_Y = 0.14412 (side sign +1 left, −1 right); L2 = 0.25; L3 = 0.22088353; default axle in hip frame x_c +0.0056 front / −0.0842 rear, z_c −0.3545; standing height 0.44049; soft limits hip ±0.754, thigh [−1.502, 2.361], calf [−2.703, −0.957].
- Clock on iff |vx_cmd| ≥ v_on = 3.5 m/s. Rolling ceiling v_hub_max = 3.44 m/s.
- Library (§3A): trot (0,.5,.5,0) f 2.5–3.0 × s 0.60–0.70; bound (0,0,.5,.5) {f 2.5–3.0 × s 0.60–0.65} ∪ {f 3.0–3.5 × s 0.65}; gallop (0.6,0.5,0.0,0.1) f 2.5–3.0 × s 0.70–0.75; h_s 0.04–0.06 m; weights 0.45 / 0.35 / 0.20.
- Residual raw units: Δφ = 0.02·a cycle (clip ±0.10), Δp = 0.05·a m (clip ±0.15), Δv = 2·a rad/s (clip ±8). Wheel target clip ±45.
- Every per-step tensor write is in place into buffers preallocated in `__init__` (rollouts run under `torch.inference_mode()`).
- Revived tag files are read with `git show stage5c-attempt1:<path>` and then edited; they are not merged wholesale.

## Review Focus

1. Commands between 3.44 and 3.5 m/s, and the first steps after the clock switches on: no NaN, no 8 cm step in the rear targets (x_c ramp over 0.2 s) — pinned in Task 5 (`test_decoder_switch_on_ramp_continuous`).
2. Reset in the middle of an episode under `inference_mode` (probe loops reset after rollouts): clock, action term and decoder buffers stay writable — pinned in Task 4 and Task 6 (`test_*_writable_after_inference_step`).
3. Negative / lateral / yaw commands while the clock is on (|vx| ≥ 3.5 backwards, vy ≠ 0): v_hub keeps the command's sign, wheels get the Eq. 3 correction, no reach clamp fires on a straight sprint — pinned in Task 5 (`test_decoder_reverse_and_lateral`).
4. Payload 10 kg and pushes in the teacher env: the decoder never reads mass, so targets are unchanged; only `tg_clamp_frac` may rise — logged; pinned in Task 9's probe columns.
5. A student checkpoint resumed with `--resume_from` keeps both labellers, β and the std — pinned in Task 10 (`test_resume_restores_both_labellers`).

---

### Task 1: Test scaffolding and closed-form leg kinematics

**Files:**
- Create: `xterra_loco/mjlab/tg/__init__.py`, `xterra_loco/mjlab/tg/kinematics.py`
- Create: `tests/__init__.py`, `tests/conftest.py` (revive the tag's `stub_env` / `make_clock`; extend `stub_env` with `gravity` [B,3] and `heights` kwargs)
- Test: `tests/test_tg_kinematics.py`

**Interfaces:**
- Produces: `leg_fk(q: Tensor[B,4,3]) -> Tensor[B,4,3]` (axle in each leg's body-fixed hip frame); `leg_ik(p: Tensor[B,4,3]) -> Tensor[B,4,3]` (hip, thigh, calf); constants `HIP_POS_B` [4,3], `SIDE` [4] = (+1,−1,+1,−1), `L_Y`, `L2`, `L3`, `X_C_DEFAULT` [4], `Y_C` [4], `Z_C`, `SOFT_LO` / `SOFT_HI` [3]; `gravity_aligned_to_body(p_ga: Tensor[B,4,3], gravity_b: Tensor[B,3]) -> Tensor[B,4,3]` (roll/pitch rotation, yaw-free).

- [ ] **Step 1: Write the failing tests**

```python
def test_ik_round_trip():            # 1000 random reachable joint sets per leg inside soft limits
    p = leg_fk(q); q2 = leg_ik(p)
    assert (leg_fk(q2) - p).abs().max() < 1e-6
def test_fk_matches_mujoco():        # mj_kinematics on dhav1w.xml, 200 random poses, axle sites FL..RR
    assert err.max() < 1e-9
def test_default_pose():             # q_default from DHAV1W init_state
    p = leg_fk(q_default)
    assert torch.allclose(p[..., 0], torch.tensor([0.0056, 0.0056, -0.0842, -0.0842]), atol=1e-3)
    assert torch.allclose(p[..., 2], torch.full((4,), -0.3545), atol=1e-3)
def test_ik_never_nan():             # targets outside the workspace (radius 0.05 and 0.8 m)
    assert torch.isfinite(leg_ik(p_bad)).all()
def test_gravity_aligned_identity_and_pitch():
    # identity gravity (0,0,-1): unchanged; 10 deg pitch shifts a z_c target 6.2 cm in body x
```

- [ ] **Step 2: Run, expect FAIL** — `PYTHONUTF8=1 .venv/Scripts/python.exe -m pytest tests/test_tg_kinematics.py -q` → ImportError.
- [ ] **Step 3: Implement** the IK exactly as §3B step 6 (clamp sqrt arg at 1e-8, c3 to [−1,1]); port the formulas from `research_notes/TG teacher design/ik_check.py`.
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `feat(tg): closed-form DHAV-1W leg FK/IK + test scaffolding`.

---

### Task 2: Swing and stance profiles (time-optimal recovery) with the thigh-utilisation test

**Files:**
- Create: `xterra_loco/mjlab/tg/profiles.py`, `xterra_loco/mjlab/tg/data/swing_table.pt` (generated), `scripts/tg_build_swing_table.py`
- Test: `tests/test_tg_profiles.py`

**Interfaces:**
- Consumes: Task 1 `leg_ik`.
- Produces: `hermite_lift(psi: Tensor) -> Tensor` (paper's cubic pair, 0 at ψ=0,1, 1 at 0.5); `swing_x(psi: Tensor, s: Tensor, table: SwingTable) -> Tensor` returning X(ψ) with X(0)=−½, X(1)=+½, X′(0)=X′(1)=−s/(1−s); `stance_x(u: Tensor) -> Tensor` = ½ − u for stance progress u ∈ [0,1); `SwingTable.load(path) -> SwingTable`.

Decision: the recovery shape is a precomputed normalised table indexed by (end-slope k = s/(1−s), ψ), built offline by `scripts/tg_build_swing_table.py` from `gait_feasibility.thigh_tmin`'s integrator at 0.8 derating (braking reversal at 40 N.m in the first and last 15–20 %, derated drive between), then linearly interpolated at runtime. 64 ψ samples × 32 k samples.

- [ ] **Step 1: Write the failing tests**

```python
def test_swing_boundary_conditions():   # every library s: X(0)=-0.5, X(1)=0.5, slopes -s/(1-s) (fd, tol 1e-2)
def test_swing_finite_at_zero_sweep():  # L = 0 (v_cmd 3.44): x = x_c everywhere, finite
def test_hermite_lift():                 # H(0)=H(1)=0, H(0.5)=1, continuous derivative at 0.5
def test_thigh_utilisation_le_one():
    # for every library corner (row, f, s) at v_cmd 5.0, hub 3.44: build the swing x,z path,
    # IK it, compute thigh torque M*qdd + b*qd + 0.2 (M 0.168 front / 0.175 rear) and the DC limit
    # 40*(1-|qd|/19.03) driving / 40 braking; assert max(util) <= 1.0
def test_reach_at_6ms():
    # every corner, v_cmd 6.0, x_c = 0: nominal |x| <= 0.222 m and IK calf <= -1.044 without clamping
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement** `profiles.py` and the table builder; run `scripts/tg_build_swing_table.py` to write `swing_table.pt`.
- [ ] **Step 4: Run, expect PASS.** If `test_thigh_utilisation_le_one` fails on a corner, the corner leaves the library (record the ruling in CHANGES) — do not loosen the test.
- [ ] **Step 5: Commit** `feat(tg): time-optimal swing table, Hermite lift, stance sweep`.

---

### Task 3: Pre-flight gate (spec step 0)

**Files:**
- Create: `scripts/tg_preflight.py`
- Modify: `CHANGES.md` (new "Stage 5d — trajectory-generator teacher" section, "Pre-flight" subsection)

**Interfaces:**
- Consumes: Task 1, Task 2.

- [ ] **Step 1: ctrl check.** `tg_preflight.py ctrl`: build the stage-5 env (`XT_STAGE=5`, 4 envs), step 10 times with zero action, print `env.sim.data.ctrl[:, :16]` max abs. Expected: 0. If not 0, write it up in CHANGES as a separate bug and continue (spec §9 step 0a).
- [ ] **Step 2: single-leg swing test.** `tg_preflight.py swing --corner all`: MuJoCo (CPU) model of one leg from `dhav1w.xml` with the base welded at standing height, the real DcMotor clip (`DHAV1W_HIP_ACTUATOR_CFG` / knee cfg semantics: τ = clip_dc(Kp(q*−q) + Kd(q̇*−q̇))), PD 40/1, 4 substeps per 20 ms; drive the joint targets from the profile of Task 2 + IK + the position lead of §3B step 7 (implement the lead here as a local helper; Task 5 moves it into the decoder); run 5 cycles per corner at v_cmd 5.0, hub 3.44; also once without the lead.
- [ ] **Step 3: Read the output.** GATE per corner: touchdown x error < 2 cm, touchdown x-velocity error < 0.2 m/s, thigh and calf RMS tracking < 0.1 rad, touchdown within 0.03 cycle of plan. Without the lead, expect ≈ 0.37 cycle lag at 3 Hz.
- [ ] **Step 4: If any corner fails:** remove it from the library (ruling in CHANGES) or rework Task 2's table; do not start Task 5 until every remaining corner passes.
- [ ] **Step 5: Commit** `chore(tg): pre-flight ctrl check and single-leg swing gate` with the CHANGES numbers.

---

### Task 4: `GaitClockCommand`

**Files:**
- Modify: `xterra_loco/mjlab/tasks/velocity/mdp/commands.py` (add `GaitRow`, `GAIT_TABLE`, `GaitClockCommand`, `GaitClockCommandCfg`; start from `git show stage5c-attempt1:xterra_loco/mjlab/tasks/velocity/mdp/commands.py`)
- Test: `tests/test_gait_clock.py`

**Interfaces:**
- Produces: `GaitRow(offsets: tuple[4], cells: tuple[tuple[f_lo, f_hi, s_lo, s_hi], ...], h_s: tuple[lo, hi], weight: float)`; `GAIT_TABLE: dict[str, GaitRow]` with keys `"trot", "bound", "gallop"`; `GaitClockCommandCfg(mode="sample"|"fixed", fixed=("bound", 3.0, 0.65, 0.05), v_on=3.5, twist_name="twist", contact_sensor_name="wheels_ground_contact", contact_threshold=10.0, resampling_time_range=(1e9, 1e9))`; term attributes `phase[B]`, `freq[B]`, `swing[B]`, `h_s[B]`, `row_idx[B]`, `offsets[B,4]`, `time_on[B]`, `on: Tensor[B] bool`; methods `leg_phase() -> [B,4]`, `planned_stance() -> [B,4] bool`, `swing_progress() -> [B,4]`, `lock_now() -> [B]`, `set_fixed(row, f, s, h_s)`; command vector [B,10] `[sin,cos]×4, s, f/4` (zero while off); metrics `phase_lock_sum`, `phase_lock_cnt`, `frac_<row>`, `tg_clamp_frac` (written by Task 6's action term via `add_clamp_count(n_clamped, n_stance)`).

Decisions: a row draws a cell uniformly then (f, s) uniformly inside it; rows drawn by weight; draw at reset and at each upward crossing of v_on (tracked with a `_was_on` buffer); `time_on` resets to 0 at each upward crossing and advances by step_dt while on; fixed mode pins φ = 0 at reset and at each upward crossing, sample mode draws U(0,1).

- [ ] **Step 1: Write the failing tests** (keep the tag's advance/wrap, layout, below-v_on and phase-lock tests, updated to the new table) plus:

```python
def test_cells_respected():        # 4096 samples: every (row, f, s) inside one of the row's cells; h_s in [0.04, 0.06]
def test_redraw_on_upward_crossing():  # vx 3.0 -> 4.0: new draw, time_on == 0; vx 4.0 -> 4.5: no redraw
def test_fixed_mode_pins_onset_phase():  # fixed: phase == 0 after reset and after an upward crossing
def test_clock_writable_after_inference_step():  # _update_command + _update_metrics under inference_mode, then set_fixed / reset
def test_off_below_v_on():         # vx 3.44: command all zero, on False
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `feat(tg): GaitClockCommand with feasible-cell library`.

---

### Task 5: `GaitTGDecoder`

**Files:**
- Create: `xterra_loco/mjlab/tg/decoder.py`
- Test: `tests/test_tg_decoder.py`

**Interfaces:**
- Consumes: Task 1 (`leg_ik`, `gravity_aligned_to_body`, constants), Task 2 (`hermite_lift`, `swing_x`, `stance_x`, `SwingTable`), Task 4 (clock term attributes).
- Produces:
  - `tg_speeds(vx_cmd: Tensor[B], clock_on: Tensor[B], swing: Tensor[B], freq: Tensor[B]) -> (v_hub, v_ret, sweep)`; shared with Task 6's `tg_state` observation.
  - `wheel_nominal(v_hub: Tensor[B], vy_cmd, wz_cmd) -> Tensor[B,4]` (loss feed-forward + paper Eq. 3).
  - `class GaitTGDecoder(torch.nn.Module)` with no parameters (buffers non-persistent); `__init__(num_envs, device, q_default: Tensor[16], table_path)`; `forward(clock, twist: Tensor[B,3], gravity_b: Tensor[B,3], residual: Tensor[B,20]) -> TGOut` where `TGOut` is a NamedTuple `(q_des[B,12], w_des[B,4], p_n[B,4,3], raw16[B,16], n_clamped[B])`.

Decisions: x_c per leg = driving default for the driving row, 0 for running rows, linear ramp over `time_on` ∈ [0, 0.2] s; position lead q_des = q_IK + (M q̈ + (Kd + b) q̇)/Kp with derivatives by central difference in φ (δφ 1e-3) scaled by f and f², M = (0.168 front thigh, 0.175 rear thigh, 0.058 calf), b 0.1, hip lead 0; clamp to soft limits after the lead; `n_clamped` counts stance legs moved > 1 mm by either clamp.

- [ ] **Step 1: Write the failing tests**

```python
def test_parity_driving_zero_residual():   # identity gravity, clock off, vx 1.0:
    assert torch.allclose(out.q_des, q_default_legs, atol=1e-9); assert out.raw16[:, LEG_COLS].abs().max() < 1e-9
def test_parity_pitch_shift():              # 10 deg pitch: body-x of the nominal target shifts 6.2 cm (tol 3 mm)
def test_lead_zero_on_driving_row():
def test_lead_matches_analytic():           # synthetic sinusoidal path: fd derivatives within 1e-3 of analytic
def test_wheel_feedforward():               # v_hub 3.44 -> w_n 43.11 (tol 0.05); v_hub 3.2 -> 40.13; v_hub 0 -> 0
def test_decoder_switch_on_ramp_continuous():  # vx 3.6, time_on 0 .. 0.3 s in 20 ms steps: max |dp_n| per step < 1 cm, all finite
def test_decoder_finite_at_v_on():          # every running row at vx 3.5 (L > 0 small) and residual +-clip: finite
def test_decoder_reverse_and_lateral():     # vx -5.0, vy 0.3, wz 0.5: v_hub = -3.44, wheel signs negative, Eq.3 split L/R; vx 5.0 straight: n_clamped == 0
def test_residual_clips():                   # residual raw 1e3 -> dphi 0.10, dp 0.15, dv 8; w_des within +-45
def test_raw16_order():                      # raw16 columns follow Pos_FL, Vel_FL, ... (hip scale 0.125, thigh/calf 0.25, wheel /5)
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement** in the §3B step order 1–10.
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `feat(tg): GaitTGDecoder (TG, IK, position lead, wheel feed-forward, raw-16)`.

---

### Task 6: `GaitTGAction`, observations, decoded rewards, guards, teacher env cfg

**Files:**
- Create: `xterra_loco/mjlab/tg/action.py`
- Modify: `xterra_loco/mjlab/tasks/velocity/mdp/observations.py` (add `tg_state`), `xterra_loco/mjlab/tasks/velocity/mdp/rewards.py` (add `decoded_action_rate_l2`, `decoded_smoothness`, `desired_contact_prob`, `tg_swing_force`, `tg_swing_clear`, `tg_stance_load`, `tg_residual_l1`, `clock_off_gated`, `gait_gated`), `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py` (add `dhav1w_phase3_tg_teacher_env_cfg`, `build_teacher_groups`, `TEACHER_TERMS`)
- Test: `tests/test_tg_action.py`, `tests/test_tg_rewards.py`, `tests/test_tg_teacher_env_cfg.py`

**Interfaces:**
- Consumes: Tasks 4, 5.
- Produces:
  - `GaitTGActionCfg(clock_name="gait_clock", twist_name="twist", asset_name="robot")`; `GaitTGAction.action_dim == 20`; `raw_action -> Tensor[B,16]` (= `r16`); `residual_action -> Tensor[B,20]`; buffers `r16`, `r16_prev`, `r16_prev_prev`.
  - `tg_state(env, clock_name="gait_clock", twist_name="twist") -> Tensor[B,8]` = [ω_n/45 ×4, s, f/4, h_s/0.1, v_ret/3], computed from the clock and twist only via `tg_speeds` / `wheel_nominal`.
  - Rewards (all return [B]): `decoded_action_rate_l2(env, action_name, cols)`, `decoded_smoothness(env, action_name, cols)`, `tg_swing_force(env, sensor_name, clock_name)` = mean_i (1 − C_i)·min(F_i/100, 1), `tg_swing_clear(env, height_sensor_name, clock_name)` = mean over swing legs of min(|c_i − h_s H(ψ)|/h_s, 1) with c_i = clamp(centre ray − 0.086, 0, 0.5), `tg_stance_load(env, sensor_name, clock_name)`, `tg_residual_l1(env, action_name, block: "phi"|"p"|"v")`, `clock_off_gated(env, _inner, _clock="gait_clock", **inner_params)` (= inner × (1 − on)), `gait_gated(env, ...)` (fallback, §5 last paragraph; registered but unused in the default cfg).
  - `desired_contact_prob(clock) -> Tensor[B,4]` = the §5 C_i formula, Φ = Normal(0, 0.07).cdf.
  - `TEACHER_TERMS` (name, one-frame dim, frames) → `TEACHER_OBS_DIM` = 385; `build_teacher_groups(cfg) -> None` adds `teacher` and `teacher_critic` from the cfg's own (possibly re-pointed) terms.
  - `dhav1w_phase3_tg_teacher_env_cfg(play=False, clock_mode="sample", fixed=("bound", 3.0, 0.65, 0.05)) -> ManagerBasedRlEnvCfg`.

Reward table to wire (§5): kept stage-5 terms untouched; `ground_reaction_force_moving` params `reference_force=250.0`; `wheel_air_dwell`, `wheel_contact_cycles`, `joint_pos_penalty`, `base_height` wrapped by `clock_off_gated` (their existing speed relaxation removed); `lin_vel_z` 0.9, `ang_vel_xy` 0.8, `flat_orientation` 0.5, `energy_eff` 1.0 keep `_speed_relax`; `soft_landing` capped 300 N and halved via `_speed_relax(…, 0.5)`; `action_rate` / `smoothness` replaced by decoded versions on leg cols (stage-5 weights, `_speed_relax` 0.5), `wheel_action_rate` −0.01 / `wheel_action_smoothness` −0.005 on wheel cols; `bound_gait`, `wheel_air_time`, `stance_retraction` popped; `stance_slip` = `xr.wheel_slip(lateral_only=False, max_slip=1.0)` −0.5 with the existing site/wheel cfgs; guards −4.0 / −1.5 / +0.5; residual L1 −0.05 / −0.01 / −0.01. Terrain flat 0.5 / random_rough 0.5; episode 20 s.

- [ ] **Step 1: Write the failing tests**

```python
# test_tg_action.py
def test_raw_action_is_16_deploy_order(): ...
def test_buffer_shift_and_reset(): ...           # 3 process_actions calls shift r16 -> prev -> prev_prev; reset zeroes env_ids only
def test_action_writable_after_inference_step(): ...
# test_tg_rewards.py
def test_desired_contact_prob_edges():  # mid-stance ~1, mid-swing ~0, value 0.5 at the stance/swing boundary
def test_swing_clear_no_dead_zone():    # grounded swing wheel at mid-swing: every +1 cm of lift up to h_s strictly improves (less negative)
def test_swing_force_linear_in_load():  # 0, 25, 50, 100 N on a swing leg: strictly ordered, 100 N saturates
def test_clock_off_gated():             # inner * 0 when on, inner when off
def test_decoded_rate_reads_r16():      # change only r16 cols: decoded_action_rate_l2 sees it, am.action untouched
# test_tg_teacher_env_cfg.py
def test_actor_group_360_and_actions_16():  # build env cfg, construct ObservationManager on a 4-env env: actor 360, actions term 16
def test_teacher_group_385_matches_terms(): ...
def test_teacher_critic_is_critic_plus_18(): ...
def test_stock_action_rewards_removed():    # no reward term uses _action_term_cols
def test_mirror_maps_involution_and_equivariance():  # 385 obs map and 20-d action map
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement** action term, observation, rewards, cfg, mirror maps (`teacher_mirror_maps()` in `xterra_loco/mjlab/rl/teacher.py`, revived from the tag and extended per §3D).
- [ ] **Step 4: Run, expect PASS**, then the whole suite: `PYTHONUTF8=1 .venv/Scripts/python.exe -m pytest tests -q`.
- [ ] **Step 5: Commit** `feat(tg): GaitTGAction, tg_state, decoded/clock-gated rewards, teacher env cfg`.

---

### Task 7: Teacher model, runner, curriculum, task registration, laptop smoke

**Files:**
- Modify: `xterra_loco/mjlab/rl/teacher.py` (`TeacherMLPModel` obs 385 → 20, `check_teacher_layout`), `xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py` (`TeacherModelCfg`, `dhav1w_phase3_tg_teacher_ppo_runner_cfg`, `Dhav1wTGTeacherRunner`), `xterra_loco/mjlab/tasks/velocity/mdp/curriculums.py` (`sprint_lane_switch`, `reward_weight_ramp`), `xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py` (register `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-TG-Teacher`)
- Create: `scripts/tg_zero_residual_rollout.py`
- Test: `tests/test_tg_teacher_runner.py`

**Interfaces:**
- Produces:
  - `dhav1w_phase3_tg_teacher_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg`: actor `TeacherModelCfg` (hidden dims = stage-5 actor's, init std 1.0, std_range (1e-6, 1.5), mirror True), `obs_groups={"actor": ("teacher",), "critic": ("teacher_critic",)}`, PPO lr 1e-3 adaptive KL 0.01, entropy 0.01, 5 epochs, 4 minibatches, 24 steps, γ 0.99, λ 0.95, max_iterations 5000, save_interval 250, experiment `mjlab/dhav1w_phase3_tg_teacher`.
  - `Dhav1wTGTeacherRunner(XTerraOnPolicyRunner)`: asserts actor 360 / actions 16 / `TEACHER_TERMS` / teacher_critic = critic + 18 at start; in `learn`, after each iteration, sets `self.alg.entropy_coef = 0.003` once the episode lock ratio (phase_lock_sum ÷ phase_lock_cnt from the extras) ≥ 0.75.
  - `sprint_lane_switch(env, env_ids, command_name="twist", cap_on=3.0, hi0=4.5, hi_step=0.25, hi_max=6.0, margin=1.0, window_iters=50)`: curriculum term; while `env._xt_speed_cap_x < cap_on` keeps `rel_sprint_envs = 0`; on crossing sets it to 0.7 and stores `env._xt_speed_sprint_on_iter` (0-d tensor); widens `env._xt_speed_sprint_hi` as §6; writes `sprint_range = (3.5, hi)`; returns logs `sprint_on_iter`, `sprint_hi`. (Names start with `_xt_speed` so the runner's curriculum save/restore carries them.)
  - `reward_weight_ramp(env, env_ids, term_name="sprint_speed", w0=0.5, w1=1.0, span_iters=1000)`: sets the term's weight linearly from `_xt_speed_sprint_on_iter` (0.5 before switch-on). mjlab has no built-in reward curriculum; this term is ours.
  - Teacher-only exam overrides in the env cfg: `max_fall_frac_up` 0.12, `max_abs_err_up` 0.50, `max_abs_err_down` 0.70, `min_fall_frac_down` 0.25.

- [ ] **Step 1: Write the failing tests**

```python
def test_runner_asserts_layouts(): ...                 # a cfg with the actions term NOT re-pointed raises at runner start
def test_sprint_lane_switch_and_widen(): ...           # stub env: cap 2.9 -> lane off; 3.0 -> on, sprint_on_iter set; mean speed > hi-1 for 50 it -> hi += 0.25, capped 6.0
def test_reward_weight_ramp(): ...                     # weight 0.5 before switch-on, 0.75 at +500, 1.0 at +1000
def test_curriculum_state_carries_sprint_scalars(): ...  # _curriculum_state() contains both new keys; _restore_curriculum restores them
def test_task_registered(): ...
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run, expect PASS**, then the laptop smoke:

```bash
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-TG-Teacher --num_envs 64 --device cuda:0 --max_iterations 10 --experiment_name mjlab/smoke --run_name tg_teacher_smoke --logger tensorboard --headless
```

Expected: 10 iterations, no assert, `Episode_Reward/tg_swing_force`, `tg_swing_clear`, `tg_stance_load` and `Metrics/gait_clock/phase_lock_*` printed, `model_9.pt` saved.

- [ ] **Step 5: Zero-residual gate (spec step 2).** `scripts/tg_zero_residual_rollout.py --row trot --f 2.75 --s 0.65 --h_s 0.05 --cmd 5.0 --envs 16 --seconds 8`: teacher env, play mode, flat, residual ≡ 0, under `inference_mode`. Expected: lock ≥ 0.75 and duty within ±0.10 of 1 − s for every row's centre cell; print speed and `tg_clamp_frac`. If it fails, fix the TG (Tasks 2/5) before the cluster run.
- [ ] **Step 6: Commit** `feat(tg): teacher model, runner, sprint-lane curriculum, task, smoke`.

---

### Task 8: Teacher cluster job and docs

**Files:**
- Create: `scripts/train_tg_teacher.sh`
- Modify: `CHANGES.md` (Stage 5d section: pieces table, smoke and zero-residual numbers, watch list and go/no-go of §7), `README.md` (task rows)

- [ ] **Step 1:** `train_tg_teacher.sh` (sbatch; job `p3_s5d_t`, gpu:1, 8 cpus, 32G, 8 h; conda `dhav`; `cd ~/hsl`; `NUM_ENVS=4096`, `MAX_ITER=5000`, `RUN_NAME=p3_s5d_tg_teacher`; `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUTF8=1`; `--experiment_name mjlab/dhav1w/highspeed --logger tensorboard --headless "$@"`). Header comment lists the §7 watch list and the four go/no-go rules with their tags.
- [ ] **Step 2:** `bash -n scripts/train_tg_teacher.sh` → no output; `file scripts/train_tg_teacher.sh` → no CRLF.
- [ ] **Step 3: Commit** `docs(tg): teacher cluster job, CHANGES stage 5d, README rows`. Hand Soumil the push / `sbatch` commands.

---

### Task 9: Probe

**Files:**
- Create: `scripts/probe_tg_teacher.py` (from `git show stage5c-attempt1:scripts/probe_teacher.py`)
- Test: `tests/test_probe_tg_teacher.py`

**Interfaces:**
- Consumes: Task 4 (`set_fixed`, `lock_now`), Task 6 (`tg_clamp_frac` metric, `residual_action`).
- Produces: `analyse(vx, found, power, dt, mass, warmup_s, n_falls) -> dict` (keep the tag's), `gate(rows, v_min=5.5, lock_min=0.75, f_tol=0.3, duty_tol=0.10, clamp_max=0.01) -> (bool, dict|None)`, `feasible_at(row, f, s, v) -> bool` (marks expected-fail cells at 5.5 / 6.0 from the §3A list).

Decisions: commands {5.0, 5.5, 6.0}, payload {0, 10} kg (10 kg via the existing payload event pinned), every library cell corner × h_s {0.04, 0.06}, 32 envs, 10 s, 5 s warm-up; whole setting under `inference_mode` including `set_fixed` and `reset`; `stdout.reconfigure(encoding="utf-8")`; columns as §8; pick fastest, then lowest CoT within 0.15 m/s; writes `analysis/probe_tg_teacher/<run>/summary.csv`.

- [ ] **Step 1: Write the failing tests** — `test_gate_requires_lock_stride_duty_clamp` (four rows each failing one criterion → not met; one passing → met), `test_expected_fail_marking`, `test_defaults_cover_library`.
- [ ] **Step 2: Run, expect FAIL.** **Step 3: Implement.** **Step 4: Run, expect PASS**, then a 2-setting smoke on Task 7's smoke checkpoint (must run both settings without crashing). Control row: model_9799 on the stage-5 task through the same harness ≈ 5.3 m/s.
- [ ] **Step 5: Commit** `feat(tg): probe with lock/stride/duty/clamp gate`.

---

### Task 10: Student env, labellers, distillation, export

**Files:**
- Modify: `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase3_env_cfg.py` (`dhav1w_phase3_tg_student_env_cfg(play=False, fixed=...)`), `__init__.py` (register `…-Phase3-TG-Student`, `XT_STUDENT_GAIT="row,f,s,h_s"`)
- Create: `xterra_loco/mjlab/rl/distill.py` (from the tag's `MixedDistillation`, extended), `xterra_loco/mjlab/tg/labeller.py`
- Modify: `xterra_loco/mjlab/rl/runner.py` (revive `XTerraDistillationRunner` from the tag; add env binding, low labeller, std reset), `rl_cfg.py` (`RslRlDistillationRunnerCfg`, `dhav1w_phase3_tg_student_runner_cfg`, `Dhav1wTGStudentRunner`), `scripts/export_policy_jit.py` (re-apply the tag's `_as_actor_checkpoint`)
- Test: `tests/test_tg_student.py`, `tests/test_export_fallback.py` (from the tag)

**Interfaces:**
- Consumes: Tasks 4–7.
- Produces:
  - `dhav1w_phase3_tg_student_env_cfg`: stage-5 env, stock 8 action terms, `gait_clock` fixed, `build_teacher_groups(cfg)` on the stock `actions` term, `terrain_speed_caps` += {obstacles: 3.1, hf_pyramid_slope: 3.1, hf_pyramid_slope_inv: 3.1}.
  - `class TeacherLabeller(TeacherMLPModel)`: same state-dict keys as the PPO teacher; `bind_env(env)`; `forward(obs)` → MLP (deterministic) → 20-d residual → `GaitTGDecoder` reading the env's clock term, twist and true `projected_gravity_b` → `raw16` [B,16].
  - `MixedDistillation(Distillation)`: adds `low_teacher` (frozen `EstimatorMLPModel`), `route_v=3.5`; label per env = TG labeller if |vx_cmd| ≥ 3.5 else low_teacher's deterministic action; `save()` adds `distill_num_updates` and `low_teacher_state_dict`; `load()` restores both (a full resume without `low_teacher_state_dict` raises); β 1 → 0 over 300 updates; estimator loss 1.0.
  - `XTerraDistillationRunner`: loads the TG teacher from `XTERRA_TEACHER_CKPT` (strict), the low labeller from `XTERRA_LOW_TEACHER_CKPT` (default `runs/p3_s5b/model_9799.pt`, strict), student init from `XTERRA_STUDENT_INIT` (strict) then `distribution.std_param.fill_(0.1)`; on `--resume_from` ignores all three env vars; calls `self.alg.teacher.bind_env(env.unwrapped)`; `learn` refuses unless both labellers are loaded.
  - Student runner cfg: lr 5e-4, 5 epochs, gradient_length 8, MSE, max_grad_norm 1.0, 64 steps × 4096 envs, 1500 iterations, std_range (0.1, 0.1).

- [ ] **Step 1: Write the failing tests**

```python
def test_teacher_group_identical_in_both_envs():   # active terms and dims equal; every term evaluates in the student env
def test_labeller_equals_action_term():             # noise off, same robot/clock state: labeller raw16 == GaitTGAction.r16
def test_routing_at_3_5():                           # vx 3.49 -> low_teacher label, 3.5 -> TG label
def test_student_std_reset_after_init():            # effective std == 0.1 on all 16 dims
def test_resume_restores_both_labellers():          # save -> new runner with --resume_from -> both state dicts equal, beta preserved
def test_student_terrain_caps():                     # obstacles / slopes columns cap 3.1
def test_export_accepts_student_state_dict():       # (tag test) student export == actor export
```

- [ ] **Step 2: Run, expect FAIL.** **Step 3: Implement.** **Step 4: Run, expect PASS**, then a 10-iteration student smoke at 64 envs on Task 7's smoke checkpoint: `Loss/behavior` and `Loss/beta` printed, behaviour loss falling.
- [ ] **Step 5: Commit** `feat(tg): student env, TG + 9799 labellers, MixedDistillation, export fallback`.

---

### Task 11: Student acceptance script, cluster job, docs

**Files:**
- Create: `scripts/student_gait_acceptance.py`, `scripts/train_tg_student.sh`
- Modify: `CHANGES.md`, `README.md`
- Test: `tests/test_student_acceptance.py`

**Interfaces:**
- Produces: `aligned_lock(contact: Tensor[T,B,4], f_hat: Tensor[B], offsets, s, dt, deltas=100) -> Tensor[B]` (§8 formula); `pair_offset(touchdowns, f_hat) -> Tensor[B]`; CLI running the student and the teacher on the pinned row at 5.0 / 5.5 m/s, 0 / 10 kg, plus transitions 0→5, 5→0, 5→3 m/s and a 10 s zero-command hold; prints the §8 acceptance table and PASS / FAIL.

- [ ] **Step 1: Write the failing tests** — `test_aligned_lock_perfect_runner_is_one` (synthetic periodic contacts at a random phase offset → ≥ 0.99), `test_aligned_lock_random_contacts_low` (< 0.6), `test_pair_offset_bound` (synthetic bound → 0.5 ± 0.01).
- [ ] **Step 2: Run, expect FAIL.** **Step 3: Implement.** **Step 4: Run, expect PASS.**
- [ ] **Step 5:** `train_tg_student.sh` (sbatch job `p3_s5d_s`; `TEACHER` required; `XT_STUDENT_GAIT` required; `XTERRA_LOW_TEACHER_CKPT`, `STUDENT_INIT` default `runs/p3_s5b/model_9799.pt`; 4096 envs, 1500 it, run `p3_s5d_tg_student`); `bash -n`; LF check. CHANGES / README rows for the student, the acceptance script and the export path (§8 export, §9 step 7).
- [ ] **Step 6: Commit** `feat(tg): student acceptance metrics, student cluster job, docs`.
