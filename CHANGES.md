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

## 4. Phase 0 measurements (docs/doc.md section 11)

`model_3500` and `model_2000` through the leaderboard proxy (full suite at a 5.5 throttle; again at 5.0 and 4.8) and a new gait diagnostic (`scripts/stride_diag_dhav1w.py`):

- **No falls anywhere**: 23/23 gate scenarios and 8/8 Monte-Carlo worlds, at every throttle.
- **Stability still FAILS for both, at every throttle, on self-collision**: the FR thigh hits the trunk in two MC worlds (right turn at 3.6–4.1 m/s with 7–10.5 kg, COM 5 cm back). Root cause: the right legs run tucked 0.3–0.4 rad under the body (left 0.1), which is also the −7° roll lean. **Keep `model_7299` submitted** until a stride3 checkpoint passes.
- The calves hit their extension stop (RL 12% of the time at 5 m/s, 0.07 rad deep): negative joint-limit margin.
- The 1.7 m/s "wheel slip" is not stance slip (0.09–0.18 m/s). The loss is at touchdown: 0.36–0.47 m/s mean, up to 1.1 m/s p90 on the rear wheels.
- Yaw at 5 m/s: 40–55% of the command tracked. Launch: 5 m/s only at 12 m.

## 5. `highspeed_stride3` Phases A / B / C (implemented, verified on CPU, not trained)

New files:

- `config/dhav1w/highspeed_stride3_{env,rl}_cfg.py`, `highspeed_stride3_hist_{env,rl}_cfg.py`, `highspeed_stride3_cat_{env,rl}_cfg.py`;
- `rl/symmetry.py` (Manit's mirror maps), `rl/symmetric_ppo.py`, `rl/cat_ppo.py`;
- `scripts/mjlab/extend_history.py`, `scripts/stride_diag_dhav1w.py`, `tests/test_stride3.py`.

Additions to `mdp/{rewards,commands,curriculums,domain_randomization,observations}.py`, `rl/config.py` and `config/dhav1w/__init__.py`.

| Task | What | Warm start from |
|---|---|---|
| `xTerra-Mjlab-Velocity-HighSpeedStride3-Dhav1w-Phase3` | **A**: yaw at speed inside a 2.5 m/s² lateral-acceleration envelope (turning, heading and rough-ground dashes; yaw tracking ×(1+g)); staged mirror symmetry + low-pass roll; touchdown rim match; stroke clip 3 m/s; calf speed reserve; swing 3 cm; `hip_tuck`, `calf_end_stop`, self-collision ×3; speed exam on μ ≥ 0.5 / ≤ 10 kg robots, fall bars 10/20%; running pushes back to full size; tilt margin; launch reward and 0.5 s start ramp | stride2 `model_3500.pt` |
| `...HighSpeedStride3NoMirror...` | A without the symmetry (ablation) | stride2 `model_3500.pt` |
| `...HighSpeedStride3Hist...` | **B**: A + 16-frame actor history (**architecture change**), grass-like ground DR, motor strength ±10%, more rough ground | best A, extended with `extend_history.py --to 16` |
| `...HighSpeedStride3CaT...` | **C**: B + Constraints-as-Terminations (motor region, calf speed and stop, tilt, hip tuck) | same 16-frame checkpoint as B |

Recommended order:

1. A and A-NoMirror in parallel.
2. B and C in parallel from the best A (C vs B is the CaT ablation).

Commands, watch list and acceptance bars: docs/doc.md section 12.

## 6. `highspeed_stride3_gait` (implemented, verified on CPU, not trained)

Soumil's crucial changes (except the clock teacher → student) applied to stride3. Why: `docs/soumil_gap_analysis.md`; details, verification and commands: `docs/doc.md` section 14.

New files: `config/dhav1w/highspeed_stride3_gait_{env,rl}_cfg.py`, `scripts/mirror_policy.py`, `tests/test_stride3_gait.py`, `docs/soumil_gap_analysis.md`. Additions to `mdp/rewards.py`, `config/dhav1w/__init__.py` and `scripts/stride_diag_dhav1w.py` (swing lift, drift, gait gate).

| Task | What | Warm start from |
|---|---|---|
| `xTerra-Mjlab-Velocity-HighSpeedStride3GaitMirror-Dhav1w-Phase3` | **mirror-equivariant actor** (Soumil Stage 4); positive terrain-relative swing clearance (6 cm); stroke and trot paid by the last swing's clearance (5 cm gate); bounded energy bonus at speed; `calf_end_stop` −30, `hip_tuck` limit 0.15; entropy 0.003 | stride3 `model_1500.pt` |
| `...HighSpeedStride3Gait...` | same env, stride3 mirror augmentation instead of the equivariant actor (ablation) | stride3 `model_1500.pt` |

Measured without training: the mirror wrapper on `model_1500` keeps 4.95 m/s, the 3.8 Hz trot and the launch, and cuts lateral deviation over 100 m from 0.13 to 0.06 m (10 kg: 0.22 to 0.05 m).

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

Full session log: `docs/doc.md` (sections 11–12: Phase 0 results and stride3).
