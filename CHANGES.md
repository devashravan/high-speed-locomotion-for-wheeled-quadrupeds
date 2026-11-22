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
| `highspeed_stride2`, `model_3500` | 20.2 s | ~5.25 m/s | flying trot (stability FAIL: 180 self-contacts) |
| **`highspeed_stride3_gait_mirror`, `model_1999`** | **21.6 s** | **top 4.88 m/s** | flying trot, **first fast policy to PASS the 23/23 stability gate** |

Our proxy reads ~3% high, so `model_3500` should be about 5.1 m/s on the leaderboard (leader 5.15, xTerra baseline 5.54), but it fails the stability gate (self-collision). `gait_mirror/model_1999` (≈4.7 m/s expected on the leaderboard) passes it and is the submission candidate; see section 6.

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

## 6. `highspeed_stride3_gait` (`d0dd004`; trained 2000 iterations, evaluated 7 Nov)

Soumil's crucial changes (except the clock teacher → student) applied to stride3. Why: `docs/soumil_gap_analysis.md`; details, verification and commands: `docs/doc.md` section 14.

New files: `config/dhav1w/highspeed_stride3_gait_{env,rl}_cfg.py`, `scripts/mirror_policy.py`, `tests/test_stride3_gait.py`, `docs/soumil_gap_analysis.md`. Additions to `mdp/rewards.py`, `config/dhav1w/__init__.py` and `scripts/stride_diag_dhav1w.py` (swing lift, drift, gait gate).

| Task | What | Warm start from |
|---|---|---|
| `xTerra-Mjlab-Velocity-HighSpeedStride3GaitMirror-Dhav1w-Phase3` | **mirror-equivariant actor** (Soumil Stage 4); positive terrain-relative swing clearance (6 cm); stroke and trot paid by the last swing's clearance (5 cm gate); bounded energy bonus at speed; `calf_end_stop` −30, `hip_tuck` limit 0.15; entropy 0.003 | stride3 `model_1500.pt` |
| `...HighSpeedStride3Gait...` | same env, stride3 mirror augmentation instead of the equivariant actor (ablation) | stride3 `model_1500.pt` |

Measured without training: the mirror wrapper on `model_1500` keeps 4.95 m/s, the 3.8 Hz trot and the launch, and cuts lateral deviation over 100 m from 0.13 to 0.06 m (10 kg: 0.22 to 0.05 m).

### Results

Runs: mirror `2026-11-07_03-07-23`, aug `2026-11-07_03-07-24`, both warm-started from stride3 `model_1500`, evaluated at `model_1999`. Full logs, strengths and weaknesses: `docs/doc.md` section 15.

| Leaderboard proxy (`--vmax 5.5`) | **mirror 1999** | aug 1999 | 7299 (submitted) | stride2 3500 |
|---|---|---|---|---|
| Top speed (1 s) | **4.88 m/s** | 4.62 | 3.80 | 5.20 |
| 100 m / with 10 kg | **21.6 / 21.7 s** | 23.0 / 24.2 | 27.2 / 29.3 | 20.8 / 22.7 |
| Stability gate | **PASS 23/23** | PASS 23/23 | PASS | FAIL |
| Self-collision contacts | 0 | 0 | 0 | 180 |
| Max lateral deviation over 100 m | **0.03 m** | 0.17 | 0.20 | 1.19 |
| Min joint-limit margin | −0.053 rad | −0.027 | −0.028 | −0.072 |
| Sim score (our weights) | 80.6 | 79.5 | 82.4 | 0 (gated) |

| Rough ground | stride3 1500 | **mirror 1999** |
|---|---|---|
| Wheel lift per swing: flat / 10 cm uneven / 10 kg | 4.5 / 4.0 / 3.2 cm | 4.8 / 4.7 / 4.4 cm |
| 100 m on 10 cm bumps (5–6 m/s commands) | 31.9–32.9 s | **28.7–29.0 s** |
| Obstacle course (10–20 cm blocks), 4–5 m/s | falls at blocks, 13–15 m | 43–44 m (corridor turn ends it) |
| Obstacle course with 10 cm blocks and bumps, 5 m/s | not run | **finished, 53.8 m in 22.6 s** |

Verdict: **`gait_mirror/model_1999` replaces `model_7299` as the submission candidate.** The aug ablation is slower and wanders more, so the mirror-equivariant actor is kept. Open weaknesses:
- the calf goes up to 0.053 rad past its stop;
- top speed is capped at ~4.9 m/s;
- yaw at 5 m/s is ~45–49% tracked;
- 10–20 cm blocks at 5+ m/s are marginal.

## 7. Sim gap found: the evaluator's wheels have rolling resistance, training's don't (7 Nov)

Team finding, verbatim:

> We found why our policies score ~1.1–1.5 m/s slower on xTerra's evaluator than in mjlab training: the two simulate different wheels. The evaluator (`scripts/sim2sim_mujoco_dhav1w.py`) loads xTerra's robot file `xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml` as written. There, each wheel collision geom has `condim="6" friction="0.8 0.02 0.01"`. Contact type 6 means MuJoCo applies sliding friction (0.8), twisting friction (0.02) and rolling resistance (0.01 m). Compiling the scene and printing `geom_condim`/`geom_friction` confirms it: 6 and [0.8, 0.02, 0.01]. mjlab training doesn't use those values. It builds the robot through `get_dhav1w_robot_cfg()` in `dhav1w_constants.py`, whose `FULL_COLLISION` config (also from xTerra's starting code) overwrites the wheel geoms with condim=3, friction 0.6 and a softer solimp width of 0.023. Contact type 3 is sliding friction only, so twisting friction and rolling resistance are switched off entirely. Rolling resistance of 0.01 m on a 0.086 m wheel is a drag of about 12% of the robot's weight (~26 N), so every policy we trained learned to run on drag-free wheels and was then scored with that drag. We proved it by running model_9799 in the unmodified evaluator and changing one setting at a time after the model loads (`scripts/sim_gap_sweep.py`), at a 5 m/s command for 30 s on flat ground. As scored, it runs 4.65 m/s (100 m in 22.46 s, matching our earlier measurement). Every solver difference (timestep 5 ms vs 0.5 ms, implicitfast vs RK4, impratio 10 vs 100, solver iterations) changes nothing (4.64–4.66 m/s). Lowering friction to 0.6 or softening the contact alone also changes nothing. Switching only the wheel contact type from 6 to 3 jumps it to 5.79 m/s (100 m in 18.46 s), which matches the ~5.75 m/s mjlab reports for the same policy. The fix is to train (or fine-tune 9799) with the evaluator's wheel contact (condim 6, friction 0.8/0.02/0.01, solimp width 0.001), without touching the evaluator or its robot file.

**Smoke test in mjlab** (cloud CPU, 7 Nov; details in docs/doc.md section 16). The `Stride3GaitMirror` training env was built twice: as is, and with `FULL_COLLISION`'s wheel entries set to condim 6, friction (0.8, 0.02, 0.01) and solimp (0.9, 0.95, 0.001).

| | Wheel condim | Wheel friction | solimp width | MuJoCo-Warp model |
|---|---|---|---|---|
| Training today | 3 | 0.6 / 0.02 / 0.01 (torsion and rolling unused) | 0.023 | condim 3 |
| Evaluator values | **6** | **0.8 / 0.02 / 0.01** | **0.001** | **condim 6** |

- **MuJoCo-Warp accepts condim 6.** The values reach the compiled Warp model, with no compile errors and no contact-overflow warnings. Training's solver options (timestep 5 ms, elliptic cone, impratio 10, 10 iterations) are unchanged.
- **Cost: about +9% per step** on CPU (128 envs: 4.28 s → 4.67 s per policy step). Expect roughly the same on the cluster GPUs.
- **Not yet measured:** a policy's speed in mjlab with and without the drag. The first attempt was invalid, because the play-env variables were set after the task configs were built. Rerun it before the long training run.
- **Consequences:**
  - Every MuJoCo number in this file (leaderboard proxy, `stride_diag`, course evals) already includes the drag, so comparisons between policies hold.
  - Only mjlab training-log speeds are optimistic, by ~1.1 m/s.
  - Real tyres on grass also have rolling resistance, so training with it should help the field run too.

**Next:** a fine-tune task with the evaluator's wheel contact. Randomize the rolling coefficient over 0.005–0.015 m rather than fixing it at 0.01. Warm-start from `gait_mirror/model_1999` (or `model_9799`).

## 8. Summary: what worked and what failed on `rith-run`

| | What | Result | Where |
|---|---|---|---|
| ❌ | `highspeed_run` trot / bound from scratch (Soumil Stage 5 + Hound) | rolls at ~3.4 m/s; the trot reward pays 0 while rolling; cap froze at 3.8 | §1 |
| ✅ | `highspeed_stride`: stance-stroke reward and Hound motor-region penalty | first running gait, a stroke trot at ~4.8 m/s (21.8 s) | §2 |
| ❌ | stride exam with an 8% fall bar | cap froze at 4.7 on falls in impossible robots (heavy payload, μ 0.25) | §2 |
| ✅ | `highspeed_stride2`: looser exam, softer running pushes, more stroke pay | 5.23 m/s, 100 m 20.2 s | §3 |
| ❌ | stride2 robustness | stability FAIL (180 self-contacts: right legs tucked 0.3–0.4 rad, FR thigh hits trunk); calves past their stop; −7° lean; yaw ~50% at speed | §3, §4 |
| ✅ | Phase 0 diagnostics (`stride_diag`, proxy at several throttles) | found self-collision and calf stop; touchdown-only slip; lowering the deploy cap doesn't help | §4 |
| ✅ | stride3 Phase A: `hip_tuck`, `self_collision` −3, mirror augmentation, `roll_lowpass`, touchdown rim match | lopsided gait and self-collision fixed in MuJoCo (equal hip margins, 0 self-contacts) at ~4.9 m/s | §5, doc.md §13 |
| ❌ / ⏸ | stride3 Phases B (16-frame history) and C (CaT); NoMirror ablation | implemented, never trained | §5 |
| ❌ | doc.md §13.3 "1–2 cm skim" diagnosis | wrong: that was the standard deviation of wheel height; real swings are 4–4.5 cm | §6, doc.md §15 |
| ✅ | `stride3_gait` mirror: mirror-equivariant actor, swing-clearance rewards, calf −30, entropy 0.003 | **first fast policy to PASS 23/23**: 21.6 s, 4.88 m/s, 0 self-contacts, 3 cm drift; 3–4 s faster on 100 m of bumps; finished the 10 cm obstacle course | §6, doc.md §15 |
| ➖ | `stride3_gait` aug (augmentation instead of the equivariant actor) | also passes 23/23, but slower (23.0 s) and drifts more (0.17 m) | §6 |
| ❌ | calf end-stop as a penalty (−10, then −30) | violation reduced 0.07–0.10 → 0.053 rad, not removed; hardware score 0.14 | doc.md §15.5 |
| ❌ | top speed past ~4.9 m/s, yaw at 5 m/s | plateau at ~4.9 m/s; yaw at 5 m/s 45–49% tracked | doc.md §15.5 |
| ❌ | `sim2sim` with `xmls/dhav1w.xml` | invalid: that file has no floor, so the robot fell through (use `scene_flat.xml`) | doc.md §15.3 |
| ✅ | sim gap found: condim 6 vs 3 (rolling resistance) | explains the ~1.1 m/s training-vs-evaluator gap; condim 6 runs in mjlab at +9% cost | §7, doc.md §16 |
| ❌ | `stride3_gait_eval`: evaluator contact + ground/motor DR + CaT (incl. motor region and calf speed, p_max 0.05) + sharper/larger tracking at speed, all at once from mirror 1999 | **stall band**: from standstill a 2.0–3.5 m/s command barely moves the robot (0.02–0.13 m/s); yaw at speed 0.80 → 0.30; top speed 4.79 < 4.88. Only the calf margin improved (−0.053 → +0.084 rad). Stopped at ~2100 it | §9, doc.md §18 |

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

## 9. `highspeed_stride3_gait_eval` (trained 7–8 Nov: ❌ FAILED, do not repeat as is)

One fine-tune of gait mirror `model_1999` on the evaluator's physics. Plan and reasoning: project doc `claude/next-run-plan.md`; details in the docstrings of `config/dhav1w/highspeed_stride3_gait_eval_{env,rl}_cfg.py`.

Task `xTerra-Mjlab-Velocity-HighSpeedStride3GaitEval-Dhav1w-Phase3`, experiment `mjlab/dhav1w_highspeed_stride3_gait_eval`, `--warm_start` from gait mirror `model_1999.pt`, 3000 iterations.

| | Change |
|---|---|
| E1 | `EVAL_COLLISION` (new in `dhav1w_constants.py`; `FULL_COLLISION` unchanged): wheels condim 6, friction 0.8 / 0.02 / 0.01, solimp width 0.001; body condim 3; self-collision on. Also in play mode |
| E2 | `wheel_contact_softness` per episode: rolling 0.005–0.015 m, contact time constant 0.02–0.03 s |
| E3 | `motor_strength_scale` ×U(0.9, 1.1) per episode |
| C1 | CaT (`cat` group, p_max 0.05): calf stop margin 0.02 rad, hip tuck 0.25 rad, tilt 35°, motor region, calf speed 90 %; new `CaTVelocityEstimatorPPO` (`rl/cat_ppo.py` now shares a `_CaTMixin`; the stride3 CaT class is unchanged in behaviour) |
| S1 | forward tracking ×(1 + 1.5g) (was 1 + g) |
| S2 | forward tracking std cap 2.8 → 1.2 m/s (`track_lin_vel_x`), 1.89 → 0.8 (`track_avg_lin_vel_xy`) |
| S3 | speed cap starts at 4.6 m/s, ceiling 6.5 |
| Y1 | lateral-acceleration envelope 2.5 → 3.0 m/s²; yaw tracking ×(1 + 1.5g) |
| P | lr 1e-4 at the start (fresh Adam on a warm start), entropy 0.003 |

Why: on condim-6 wheels a loaded stance wheel at 38 rad/s brakes (net −1.56 N·m, −18 N); it only pushes below ~34 rad/s, so 5.3 m/s needs a ~2.4 m/s stance stroke, which a drag-free policy never learned.

Tools: `scripts/mjlab/check_wheel_contact_dr.py <task>` (prints the trained wheel condim and per-env friction / solref ranges; must print `RESULT: OK` before training), `scripts/mjlab/condim6_speed_check.py` (a policy's speed with training vs evaluator wheels).

### Result: ❌ failed (run `2026-11-07_18-48-54`, cluster `~/rith-hsl`, GPU 1, stopped at ~2100 iterations)

Training looked fine: speed cap 4.6 → 4.8 by iteration 130, then held there (relative error 0.32 → 0.22, just above the 0.20 raise bar); at-cap falls 2–8 %. The proxy (`--vmax 5.5 --mc 8`, `analysis/leaderboard/gait_eval__model_{900,1900}_jit/`) showed otherwise:

| | mirror 1999 (donor) | eval 900 | eval 1900 |
|---|---|---|---|
| Top speed / 100 m | **4.88 / 21.6 s** | 4.68 / 23.5 s | 4.79 / 22.4 s |
| Stability gate | 23/23 | 23/23 | 23/23 (standing still is not a fall) |
| `sweep_vx` 2.0 / 2.5 / 3.0 / 3.5 from standstill | 2.01 / 2.47 / 2.87 / 3.57 | — | **0.02 / 0.04 / 0.07 / 0.13** |
| `sweep_vx` 1.5 / 3.75 | 1.52 / 3.90 | — | 1.66 / 4.28 |
| `yaw_speed` (2.7 m/s + yaw), `slalom`, `uneven10_v2` (2 m/s) | moves, yaw 0.73 tracked | vx −0.27 to −0.32 (backwards) | **vx 0.02–0.03** |
| Yaw-at-speed score | 0.80 | 0.47 | 0.30 |
| Min joint margin / hardware score | −0.053 / 0.14 | – / 0.76 | **+0.084 / 0.70** |
| CoT score | 0.40 | 0.51 | 0.50 |

Confirmed in the viewer: at a 2.5 m/s command from standstill the robot hardly moves. The policy is bimodal: it rolls up to ~1.5 m/s, sprints from a ≥ 3.75 m/s command, and stalls in between. The stall band was already there at iteration 900.

**Do not repeat:**

1. **CaT with the motor-region and calf-speed constraints at p_max 0.05** (prime suspect, not isolated). A violation scales the step reward and the bootstrap by up to (1 − 0.05) per step: ~50 violating steps of a launch leave 0.95^50 ≈ 8 % of the future value, while standing still costs nothing. Above ~3.7 m/s the speed-gated rewards outweigh that; between 2 and 3.5 m/s they don't, so "don't launch" won. If CaT is used again: only calf stop, hip tuck and tilt, p_max ≤ 0.02.
2. **Many changes in one warm-started run.** E1–E3, C1, S1–S3 and Y1 went in together, so the cause can't be pinned down. Change one or two things per run.
3. **Picking checkpoints by top speed and the gate alone.** The gate passed 23/23 while the robot refused to move at 2–3.5 m/s. Check `sweep_vx_2…3.5`, `yaw_speed_*`, `slalom` and `terrain_uneven10_v2` in `scenarios.csv` (`vx_mean` must follow `cmd_vx`) for every candidate.

What worked and is worth keeping: CaT on the calf stop (margin −0.053 → +0.084 rad, hardware score 0.14 → 0.70) and the evaluator contact itself (speed on evaluator physics rose 4.68 → 4.79 between iterations 900 and 1900). `model_1999` stays the submission candidate.

## 10. `highspeed_stride3_gait_sprint` (training; ✅ `model_700`: 5.79 m/s, 18.7 s, 23/23)

One run aimed at 5.15+ m/s on the evaluator while keeping gait mirror `model_1999`'s stability. Task `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint-Dhav1w-Phase3`, experiment `mjlab/dhav1w_highspeed_stride3_gait_sprint`, `--warm_start` gait mirror `model_1999.pt`, 2500 iterations, lr 1e-4. Docstrings: `config/dhav1w/highspeed_stride3_gait_sprint_{env,rl}_cfg.py`.

Evidence: Soumil's Sprint (`tg-teacher-wip` 274c757) took 9799 from 4.65 to 5.12 m/s steady (100 m 22.50 → 20.60 s) on the evaluator's wheels; our §9 run showed the evaluator contact helps speed and that calf CaT fixes the calf margin, but that CaT with the motor-region and calf-speed constraints (p_max 0.05) plus many other changes produced a stall band.

| | Change |
|---|---|
| E1 | `EVAL_COLLISION` (evaluator wheel / body contact), also in play |
| P1 | speed gate 3.2 → 4.2 becomes 3.0 → 3.5 on every gated reward term |
| P2 | `soft_landing` max_force 300 N, fade 0.5 → 0.8; `ground_reaction_force_moving` reference 100 → 250 N |
| P3 | `sprint_speed` +2.0 (ported from Soumil, capped at the command): linear pay per m/s above 3.0 on ≥ 3.5 m/s commands |
| P4 | `wheel_brake` −1e-3 (ported): \|F\| × forward skid of grounded wheels |
| P5 | speed exam fall bars above 3.4 m/s 10/20 % → 15/25 %; start cap 4.6 |
| G1 | **step-start lane** (`commands.XTerraSprintVelocityCommand`): 15 % of flat / rough episode starts at rest with a step command U(1.5, 4.5) m/s, no ramp, 30 % also turning: the exact start that stalled in §9 |
| G2 | CaT on calf stop (0.02 rad), hip tuck (0.25 rad) and tilt (35°) **only**, p_max 0.02 (`cat_constraint_delta(use_mor=False, use_calf_speed=False)`) |

Not used (from the failed §9 run): sharp tracking kernel, ×1.5 tracking boosts, yaw envelope 3.0, CaT on motor region / calf speed, ground and motor DR.

Tools: `scripts/stall_guard.py analysis/leaderboard/<label> …` checks that `vx_mean` follows the command in every sweep, yaw, slalom, terrain, payload and friction scenario (exit 1 on a stall or fall). On the existing results: mirror 1999 PASS, gait_eval 1900 FAIL (9 stalls).

### Result so far (run `2026-11-08_02-44-08`, cluster `~/rith-hsl`, evaluated at `model_700`)

Training (iteration ~720): speed cap 4.6 → 6.0 (ceiling) by iteration 450; at the cap abs err 1.0, rel err 0.18 (fleet ~4.5 m/s in the high band, payload / friction / push / rough / turning episodes included); at-cap falls ~16 %; `sprint_speed` 0 → 1.2; `wheel_brake` ~−0.02; action std at its 0.5 cap.

| | gait mirror 1999 | **gait_sprint 700** |
|---|---|---|
| Proxy top speed (1 s) / 100 m | 4.88 / 21.6 s | **5.79 / 18.7 s** |
| 10 kg: top / 100 m | 4.90 / 21.7 s | **5.37 / 20.1 s** |
| Gate / MC worlds / stall guard | 23/23, 8/8, PASS | 23/23, 8/8, **PASS** |
| Course flat 104 m (5.5 cmd): time / avg / top | 22.1 s / 4.69 / 4.93 (6.0 cmd) | **19.3 s / 5.38 / 5.79** (5.64 steady) |
| Course 10 cm uneven 108 m | 28.7–29.0 s, lateral RMS 0.12–0.16 m | **26.6 s**, avg 4.05, top 4.69; lateral RMS 0.36 m, max 0.96 m, roll 21° |
| Course 10 cm blocks 108 m | – | 34.0 s, avg 3.17; **roll 53°, pitch 32°, 6.9 m off the line, 37 % of the section driven around (bypassed)** |
| Overshoot (sweep) | ≤ 3 % | **+10–17 %** at every command (2.0 → 2.33, 4.0 → 4.59, 5.0 → 5.39) |
| Yaw at speed / hardware score / leg torque saturation | 0.80 / 0.14 / 0.19 | 0.71 / 0.17 / 0.39 |
| Min joint margin | −0.053 rad | −0.007 rad |

Videos: `analysis/course100/sprint700_{flat,uneven,blocks}/videos/course_5.5.mp4`. Summary tool: `scripts/course_summary.py <course out dir>` (1 s top speed and average speed per run and section).

### Later checkpoints of the same run (stopped after ~2400 iterations)

| | 700 | 1000 | 1200 | 1400 | 2200 | 2300 | 2400 |
|---|---|---|---|---|---|---|---|
| Top speed / 100 m | 5.79 / 18.7 | 5.58 / 19.3 | 5.66 / 19.2 | 5.82 / 18.8 | 5.77 / 18.9 | 5.53 / 19.7 | 5.54 / 19.6 |
| Stall-guard failures | **0** | **0** | 4 | 1 | 10 | 10 | 9 |
| Blocks: roll / off-line max | 53° / 6.9 m | 50° / 4.4 m | 38° / 9.3 m | 44° / 5.5 m | 50° / – | stuck at 24 m | 25° / – |

The stall band (2.0–3.5 m/s from standstill, some checkpoints rolling backwards) came back from ~1200 on and grew, as in §9: CaT, even at p_max 0.02 with only calf / hip / tilt, outweighs a 15 % step-start lane over time. **`model_700` is the candidate** (`model_1000` backup).

### Why `model_700` is good (what each change did)

Full results and analysis: `docs/doc.md` §19.

1. **`EVAL_COLLISION` (E1).** Training sees the evaluator's rolling resistance. A loaded stance wheel at ~38 rad/s brakes on condim-6 contact, so speed must come from the leg stroke, which the policy now learns. mjlab and evaluator speeds now agree (Soumil: 4.66 vs 4.65 m/s).
2. **Sprint gate 3.0 → 3.5 (P1), touchdown prices capped (P2), `sprint_speed` (P3), `wheel_brake` (P4).** Speed pays more than a running stride costs. The cap went 4.6 → 6.0 by iteration 450 and the proxy top speed 4.88 → 5.79 m/s.
3. **Step-start lane (G1).** It kept the robot launching from standstill at 2–3.5 m/s: stall guard PASS at 700 and 1000. It only delayed the stall band, which grew back from ~1200 under CaT.
4. **Calf / hip / tilt CaT at p_max 0.02 (G2).** Calf margin −0.053 → −0.007 rad. It is also the prime suspect for the late stall band, so §11 drops it.
5. **Warm start from gait mirror 1999 at lr 1e-4.** Kept the mirror-symmetric trot: no yaw drift, symmetric turns.

Remaining weaknesses (fixed in §11):
- 10 cm blocks at 5.5 m/s (53° roll, 6.9 m off the line);
- 0.96 m drift on bumps;
- 5–18 % overshoot (progress paid to 1.05× the command, wide exp kernel);
- leg torque saturation 0.39;
- 3.4 s launch.

## 11. `highspeed_stride3_gait_sprint2` (trained 1500 it; ✅ `model_1400`: 5.66 m/s, 19.0 s, 23/23, no stall)

Warm start from gait_sprint `model_700`. Task `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint2-Dhav1w-Phase3`, experiment `mjlab/dhav1w_highspeed_stride3_gait_sprint2`, 1500 iterations, lr 1e-4. Plan: project doc `claude/sprint2-plan.md`; docstrings in `config/dhav1w/highspeed_stride3_gait_sprint2_{env,rl}_cfg.py`.

| | Change | Fixes (model_700) |
|---|---|---|
| A1 | `directional_progress` `cmd_cap_factor` 1.05 → 1.0 | overshoot 5–18 % |
| A2 | `overspeed` (−2.0, new in `rewards.py`): clamp(v − 1.02·cmd, 0, 1)² on commands ≥ 0.5 m/s | overshoot |
| A3 | `lateral_slip` (−0.5 × gate 3.0 → 3.5, new `lateral_velocity_error_l2`): (v_y − cmd_y)² | 0.96 m drift on bumps |
| A4 | action std cap 0.5 → 0.35, entropy 0.003 → 0.001 | training falls, checkpoint swings |
| B1 | **no CaT** (`cat` group dropped, stock velocity-estimator PPO); calf stop left to `calf_end_stop` −30 | stall band |
| B2 | step-start lane 15 → 25 %: 60 % U(2.0, 3.5), 40 % U(3.5, 6.0) (`step_range_hi`, `step_hi_frac`, new in `XTerraSprintVelocityCommandCfg`), 30 % turning | stall band, 3.4 s launch |
| C1 | motor strength ×U(0.9, 1.1) per joint per episode | sim-to-real, torque saturation |
| C2 | rolling friction U(0.005, 0.015) m, contact time constant U(0.02, 0.03) s per episode | grass / turf |
| C3 | dashes (and step starts) on the `obstacles` column (2–10 cm blocks), range U(3.5, 5.5) m/s | 38–53° roll on 10 cm blocks |

The speed exam already lowers the cap only above rel err 0.40, so no hysteresis change was needed. Unchanged: evaluator contact, Sprint reweighting, mirror actor, all other rewards and events.

### Result (checkpoints 100–1400; full tables in `docs/doc.md` §20)

| | S700 (donor) | sprint2 1400 |
|---|---|---|
| Proxy top / 100 m / 10 kg 100 m | 5.79 / 18.7 / 20.1 s | 5.66 / 19.0 / **19.6 s** |
| Stall guard (all checkpoints) | PASS (later sprint checkpoints FAIL) | **PASS at every checkpoint 100–1400** |
| Yaw at speed | 0.71 | **0.87** |
| Sweep 3.5 / 4 / 5 m/s | 4.03 / 4.59 / 5.39 | 3.58 / 4.37 / 5.35 |
| Flat 100 m steady / 10 cm bumps | 5.64 m/s / 26.6 s | 5.54 m/s / **25.8 s** |
| 10 cm blocks (seed 0) | finished, 53° roll, 37 % driven around | finished at 5.5 (40° / 41°, 0 % around); **fell at 4.0 m/s (pitch 56°)** |
| Leg saturation / joint margin | 0.39 / −0.007 | 0.32 / −0.062 |

**Worked:**
- B1, no CaT: the stall band is gone at every checkpoint.
- B2, step lane: launches from standstill hold.
- A4, lower std and entropy, with A3 lateral slip: yaw at speed up to 0.87.
- A1 + A2, progress cap and overspeed penalty: mid-range overshoot down.
- C1, motor-strength randomization: payload 100 m 19.6 s.
- C3, block dashes: the policy crosses blocks instead of driving around them.

**Failed or still weak:**
- 10 cm blocks are unreliable: 6 of 14 checkpoints fell at 5.5 m/s, and 1400 fell nose-down at 4.0 m/s.
- Peak speed −0.13 m/s.
- Overshoot remains at 5 m/s (+7–9 %).
- Calf margin back to −0.06 rad without CaT.
- Leg saturation back up to 0.32–0.38.

**Candidate:** `gait_sprint2/model_1400` (alternatives: `model_800` for blocks, S700 for speed).

Tool: `scripts/watch_eval_checkpoints.sh <remote run dir> <tag> [every] [start]`. It pulls every Nth checkpoint over SSH and runs the proxy, the stall guard and the three 100 m courses; `WATCH=1` keeps polling. Summary in `analysis/progress_<tag>.txt`.


## 12. Model soups (9 Nov: ❌ no gain, do not repeat as is)

**What:** `scripts/model_soup.py` (new) builds a uniform weight average of TorchScript `_jit.pt` state_dicts:

```
python scripts/model_soup.py out_jit.pt a_jit.pt b_jit.pt ...
```

Use `--weights` for a non-uniform average. Params and `deploy.yaml` are copied from the parent run.

**No training and no config change.** Evaluated with the proxy (`--vmax 5.5 --mc 8`), `stall_guard.py`, and the flat and blocks 100 m courses (seed 0).

| | S700 | S2-1400 | Soup A (Sprint 600/700/800) | Soup B (Sprint2 1200/1300/1400) | Soup C (S700 + S2-1400) |
|---|---|---|---|---|---|
| Proxy top / 100 m | 5.79 / 18.7 s | 5.66 / 19.0 s | 5.82 / 18.82 s | 5.65 / 18.98 s | 5.72 / 18.8 s |
| Flat steady / top | 5.64 / 5.79 | 5.54 / 5.65 | 5.62 / 5.83 | 5.54 / 5.64 | 5.61 / 5.71 |
| Gate / stall guard | 23/23 PASS | 23/23 PASS | 23/23 PASS | 23/23 PASS | 23/23 PASS |
| Sim score | 80.3 | 81.4 | 82.3 | 83.7 | 81.5 |
| Joint margin | −0.007 | −0.062 | **+0.019** | −0.057 | −0.021 |
| Hardware / leg sat | 0.17 / 0.39 | 0.20 / 0.32 | 0.32 / 0.32 | 0.20 / 0.35 | 0.15 / 0.44 |
| Yaw | 0.71 | 0.87 | 0.72 | 0.87 | 0.78 |
| t90 / dash lat dev | 3.42 s / 0.23 | 2.90 / 0.17 | 3.86 / 0.73 | 2.66 / 0.05 | 2.90 / 0.05 |
| 10 kg 100 m | 20.1 | 19.6 | 20.3 | 19.7 | 19.7 |
| Blocks (seed 0) | finished, 37% around | finished, 0% around | **FELL at 7.8 m (pitch 53°)** | finished 27.8 s, 52% around | **stuck at 49.8 m (pitch 50°)** |

**Result:**

- No soup beats S700 on the 100 m.
- A gains +0.03 m/s top and is the first model with a positive calf margin, but it fell on blocks.
- B is roughly a copy of 1400.
- C (averaging a parent with its fine-tuned child) is the worst.

**Why it failed:** the checkpoints are far apart in weight space. Max |w − soup| was 0.23–0.38 for A and B and 1.31 for C, so the average blends different gaits instead of smoothing one. Soumil's soup (6.07 / 5.48) averages late checkpoints from one long, slow run, which do lie in the same basin.

**Do not repeat:**

- soups across runs or across a warm-start boundary (soup C);
- soups of checkpoints 100 iterations apart from a run at lr 1e-4.

**If retried:**

1. Warm start from S700 with an unchanged reward and lr ≈ 3e-5 for about 500 iterations, saving every 50.
2. Build a greedy soup: add each checkpoint only if the proxy and blocks improve.

**Decision:** S700 stays the submission candidate. Set `deploy.yaml` `lin_vel_x: [-1.0, 5.5]`.


## 13. `highspeed_stride3_gait_sprint3` (Run 1 of the 9 Nov plan; trained 9–10 Nov: ✅ `model_1100` / `model_1500`, 6.0 m/s, 18.2–18.5 s, 23/23)

Warm start from gait_sprint2 `model_1400`. Task `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint3-Dhav1w-Phase3`, experiment `mjlab/dhav1w_highspeed_stride3_gait_sprint3`, 2000 iterations, lr 1e-4, std cap 0.35, entropy 0.001. Plan: project doc `claude/sprint3-plan.md` (Run 1 = G0–G2; hardware and grass, G3–G4, are Run 2). Docstrings: `config/dhav1w/highspeed_stride3_gait_sprint3_{env,rl}_cfg.py`.

| | Change | Why |
|---|---|---|
| G0a | **Std unfreeze on load** (`xterra_loco/mjlab/rl/std_unfreeze.py`, ported from Soumil `1edbb43`; hook in `XTerraOnPolicyRunner.load`, every task) | rsl_rl builds the Normal from `std_param.clamp(std_range)`: an entry above the cap has zero gradient. Smoke test: **all 16 dims of S700 were above 0.35**, so gait_sprint2 trained with every std pinned at 0.35. Entries above the cap → 0.9 × cap, Adam moments zeroed |
| G0b | **Eval-dash lane** (`XTerraSprint3VelocityCommand`): 15 % of at-rest episode starts on flat hold one straight U(5.5, 6.5) m/s command all episode | the evaluator's 100 m dash; metric `Metrics/twist/evaldash_v_sum / Metrics/twist/evaldash_cnt` = mean forward speed over the first 18 s, the checkpoint-selection signal |
| G0c | `deploy.yaml` `lin_vel_x` = trained envelope (`mjlab_writer.twist_envelope`, every task) | was the starting box ([-1, 4.6] for sprint2); now [-1, 6.5] here |
| G1a | `wheel_brake` −1e-3 → −3e-3 | front-wheel drag was nearly free (Soumil Run 4); costs speed and energy |
| G1b | speed exam `x_max` 6.0 → 6.5; full-launch step starts U(3.5, 6.0) → U(3.5, 6.5) | 6 m/s no longer the edge of training |
| G2a | `energy_eff_run` weight 0.25 → 1.5, `cot_scale` 0.8 → 0.5 | dash CoT 0.65; the bonus had ~0.14 gradient per unit CoT vs 2.0 per m/s of `sprint_speed`. Bounded and tracking-gated, divides by the commanded speed, so it is not earned by slowing down |

Verified (cloud CPU, mjlab 1.5.3): `tests/test_sprint3.py` 4 passed (std freeze shown and fixed on the mirror actor; twist envelope; cfg values: only `wheel_brake` and `energy_eff_run` differ from sprint2 among the rewards); `tests/test_stride3*.py` still pass; 3-iteration train from S700 (64 envs) runs, prints `[INFO] std unfreeze: 16 action dims`, writes `lin_vel_x: [-1.0, 6.5]`; a 32-env probe holds the eval-dash command straight through the 4.5 s resample and accumulates the metric only on eval-dash envs.

Run (cluster, `dhav`):

```bash
CUDA_VISIBLE_DEVICES=<n> python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint3-Dhav1w-Phase3 \
  --experiment_name mjlab/dhav1w_highspeed_stride3_gait_sprint3 --logger tensorboard --device cuda:0 --headless \
  --warm_start <gait_sprint2 run>/model_1400.pt 2>&1 | tee logs/console/gait_sprint3.log
```

Watch: `Metrics/twist/evaldash_v_sum / evaldash_cnt` (S2-1400 should start near ~5.4), `Episode_Reward/energy_eff_run`, `Episode_Reward/wheel_brake`, `Curriculum/speed_levels/speed_cap_x`. Stop if the dash metric is below 5.2 at iteration 300 or the stall guard fails on two checkpoints in a row. Accept: proxy top ≥ 5.8, flat steady ≥ 5.6, 100 m ≤ 18.7 s, dash CoT ≤ 0.57, 23/23, stall guard PASS, yaw at speed ≥ 0.8.


### Result (run `2026-11-09_23-38-15`, checkpoints 100–1900; full analysis `docs/doc.md` §23)

Proxy at `--vmax 6.0`, courses at a 6.0 command. Every checkpoint: 23/23, 8/8 MC worlds, stall guard PASS, 0 self-contacts.

| | S2-1400 (cmd 5.5) | **1100** | **1500** |
|---|---|---|---|
| Top / 100 m / avg | 5.66 / 19.0 s / 5.27 | **5.99 / 18.22 s / 5.49** | **6.00** / 18.48 s / 5.41 |
| Flat steady | 5.54 | **5.81** | 5.79 |
| Grass-like 100 m | – | 22.8 s | 23.0 s |
| CoT dash | 0.65 | 0.66 | 0.69 |
| t90 / leg sat / dash hf | 2.9 s / 0.32 / 0.09 | 3.5 s / 0.33 / 0.19 | 3.5 s / 0.26 / 0.12 |
| Yaw at speed / calf margin | 0.87 / −0.06 | **0.90** / −0.07 | 0.89 / −0.06 |

- **Worked:** speed and 100 m (at a 6.0 command), stability at every checkpoint, yaw; grass-like 100 m finished by every checkpoint (22.0–24.1 s).
- **Did not work:** CoT unchanged (0.63–0.70, the stronger energy bonus had no effect; CoT rose with iteration); jitter up; launch slower; 10 cm blocks 8/18 checkpoints fell or stuck; calf margin unchanged.
- **Std freeze confirmed:** all 16 std dims of S700/S2-1400 were above the 0.35 cap (Sprint2 trained fully pinned).
- 1500 holds exactly 6.00 m/s even at a 6.5 command: the reward ceiling (§14).

## 14. `highspeed_stride3_gait_sprint4` (one run, two phases; trained 10 Nov: ✅ phase A `model_300` 6.50 m/s, 17.1 s, 23/23; phase B over-corrected)

Warm start from gait_sprint3 `model_1500`. Task `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint4-Dhav1w-Phase3`, experiment `mjlab/dhav1w_highspeed_stride3_gait_sprint4`, 2500 iterations, lr 1e-4, std cap 0.35 (+ unfreeze), entropy 0.001. Plan and measurements: project doc `claude/sprint4-plan.md`; docstrings in `config/dhav1w/highspeed_stride3_gait_sprint4_{env,rl}_cfg.py`.

**Why** (measured on gait_sprint3 1500, 100 m dash at a 6.5 command): it holds exactly 6.00 m/s because `sprint_speed` pays nothing above `v_ceiling` 6.0; it strides at 5.1 Hz per wheel with ~35 ms stances; stance rim speed is pinned at 2.84–3.0 m/s by the loaded wheel's torque balance; the legs add a 2.3–2.5 m/s stroke and the wheels skid (brake) 0.5 m/s; calves at 85 % of no-load speed, thighs at 31 %; energy split wheels 36 % / calf 33 % / thigh 29 % (197 W of it negative: braking).

| Phase | | Change |
|---|---|---|
| A (it 0–) | A1 | `sprint_speed` `v_ceiling` 6.0 → 7.5; `directional_progress` max rate 7 → 8 |
| | A2 | speed exam `x_max` 6.5 → 7.5; eval dashes U(6.0, 7.5); dashes 4.5–7.5; full-launch step starts 3.5–7.0 |
| | A3 | `stance_stroke` `s_max` 3.0 → 4.5 m/s |
| | A4 | `wheel_brake` −3e-3 → −1e-2 |
| | A5 | new `touchdown_cycle` (−0.3, `rewards.touchdown_cycle_excess`): per touchdown, shortfall of the stride period below 1/4.2 Hz, speed-gated |
| B (ramp it 800–1200, held) | B1 | `calf_end_stop` wrapped in `rewards.adaptive_scaled` (always on, dual-ascent ×1–10, target 20 % of its phase-start rate); new `leg_saturation` (−1.0 × ramp × dual, `rewards.leg_torque_saturation`, cruise only, target 60 %) |
| | B2 | new `leg_action_rate_run` (−0.06) / `leg_smoothness_run` (−0.03): speed-gated leg action rate / smoothness, ramped in |
| | B3 | `scheduled_wheel_contact_softness` / `scheduled_motor_strength_scale`: rolling 0.005–0.025 m, contact time const 0.02–0.04 s, motor ×0.85–1.1 by the end of the ramp |

The schedule and the dual ascent are one curriculum term, `phase_b` = `curriculums.adaptive_penalty_weights` (logged as `Curriculum/phase_b/<term>_mult`, `<term>_rate`, `ramp`). Phase-B state lives on the env, so a `--resume` restarts it.

Verified (cloud CPU, mjlab 1.5.3): `tests/test_sprint4.py` 3 passed (stride-period cost, schedule + dual ascent, cfg values: only `sprint_speed`, `stance_stroke`, `wheel_brake`, `directional_progress`, `calf_end_stop` change and 4 terms are added); `tests/test_sprint3.py` still passes; a 24-env rollout of 1500 at ~6 m/s gives `touchdown_cycle_excess` ≈ 2.8 (−0.8/s weighted, ~14 % of `sprint_speed`) and `leg_saturation` ≈ 0.09, and the schedule reads ramp 0 / 0.5 / 1 at the start / mid-ramp / phase B; a 3-iteration train from S700 (64 envs) runs, unfreezes the std and writes `lin_vel_x: [-1.0, 7.5]`.

Run (cluster, `dhav`):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<n> python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint4-Dhav1w-Phase3 \
  --experiment_name mjlab/dhav1w_highspeed_stride3_gait_sprint4 --logger tensorboard --device cuda:0 --headless \
  --warm_start <gait_sprint3 run>/model_1500.pt 2>&1 | tee logs/console/gait_sprint4.log
```

Watch: `Metrics/twist/evaldash_v_sum / evaldash_cnt`, `Episode_Reward/touchdown_cycle`, `Episode_Reward/wheel_brake`, `Curriculum/phase_b/*`. Stop phase A if the dash metric is below 6.0 at iteration 400. Evaluate with `SPEED=7.0` in `watch_eval_checkpoints.sh`. Accept: proxy top ≥ 6.4 m/s, 100 m ≤ 17.6 s, 23/23, stall guard PASS, grass-like ≤ 22 s; phase B: calf margin ≥ 0, leg sat ≤ 0.2, dash hf ≤ 0.12, yaw ≥ 0.8.

### Result (checkpoints 100–1800; full analysis `docs/doc.md` §24–25)

Proxy at `--vmax 7.0`, courses at a 7.0 command. 8/8 MC worlds, stall guard PASS, 0 self-contacts at every checkpoint; 23/23 except 700 and 1000 (22/23: `payload_com_x+0.07`).

| | S3-1500 (cmd 6) | 200 | **300** | 400 | 600 | 1300 | 1400 | 1800 |
|---|---|---|---|---|---|---|---|---|
| Top / 100 m | 6.00 / 18.48 | 6.23 / 17.48 | **6.50 / 17.10** | 6.45 / 17.34 | 6.38 / 17.40 | 6.37 / 18.44 | 5.51 / 19.88 | 5.60 / 19.40 |
| Flat steady | 5.79 | 6.06 | **6.22** | 6.11 | 6.12 | 5.83 | 5.32 | 5.44 |
| Grass-like 100 m | 23.0 | 22.0 | **21.2** | 21.1 | 21.8 | 22.3 | 23.4 | – |
| Leg sat / dash hf | 0.26 / 0.12 | 0.40 / 0.11 | 0.36 / 0.10 | 0.40 / 0.11 | 0.40 / 0.12 | 0.23 / 0.09 | **0.17 / 0.07** | 0.20 / 0.08 |
| Yaw / calf margin | 0.89 / −0.06 | 0.83 / −0.07 | 0.86 / −0.07 | 0.82 / −0.07 | 0.83 / −0.07 | 0.76 / −0.07 | 0.72 / −0.07 | 0.74 / −0.07 |

- **Phase A worked:** +0.5 m/s top, −1.4 s over 100 m, grass-like −1.8 s. Below a 5 m/s command the sweep is unchanged: the gain is above 6 m/s, where the old `sprint_speed` paid nothing.
- **Phase B over-corrected:** leg saturation and jitter targets met, but −0.8 m/s, yaw down to 0.71–0.76, and the calf margin did not move (rear calves on their extension stop in push-off; the adaptive end-stop penalty cannot remove it).
- Still weak: launch (t90 3.3–5.2 s), 10 cm blocks (6/18 fell; `model_300` wedged nose-down at 59° pitch in a PC viewer run while finishing on the cluster), CoT ~0.70.
- **Candidate: `model_300`** (400 / 600 alternatives).


## 15. Evaluation tooling (9–10 Nov)

| File | Change |
|---|---|
| `scripts/watch_eval_checkpoints.sh` | `HOST=local` runs it on the cluster against the run dir (no scp); `WORKERS` (parallel proxy); `--label <tag>/model_<N>_jit` so results land in `analysis/leaderboard/<tag>__model_<N>_jit`; a 5th course, **grass-like 100 m** (3 cm bumps, friction 0.6, rolling 0.02 m, solref 0.035 s, motors ×0.9; `GRASS_ARGS` overrides) |
| `scripts/eval_course_dhav1w.py` | `--ground-friction`, `--ground-rolling`, `--ground-timeconst`, `--motor-scale` (grass-like worlds); `--cam-view DIST ELEV AZIM` (tracking camera for the viewer and videos; e.g. `2.5 -20 150` 3/4 front, `10 -25 90` broadcast side view) |
| `scripts/sim2sim_mujoco_dhav1w.py` | live speed log every 0.5 s (`v1s` 1 s average, `top1s` best 1 s average, distance); fix: `contact_probe` / `self_probe` were only defined with `--analyze` (crash without it) |

Cluster usage (CPU only, low priority, no GPU):

```bash
CUDA_VISIBLE_DEVICES="" HOST=local WATCH=1 INTERVAL=900 WORKERS=4 SPEED=7.0 nice -n 19 \
  scripts/watch_eval_checkpoints.sh <run dir> <tag>
```

## 16. Evaluation v3: velocity ladder, real-run scenarios, fall forensics (10 Nov)

The repo's `leaderboard_eval_dhav1w.py` was still v1 (the v2 fixes described in
the project doc were never committed). v3 rewrites it on the same harness
(xTerra's loader, observation builder, DC-motor clip and `deploy.yaml`, imported,
not edited) and brings the other eval scripts onto one shared rule set
(`scripts/_stability.py`).

| File | Change |
|---|---|
| `scripts/_stability.py` (new) | Shared rules: fall = \|roll\| or \|pitch\| >= 70 deg (hardware cutoff) or trunk contact; near-fall >= 45 deg (gate FAIL); episodes >= 30 deg logged. Gait from 1 kHz wheel contacts: strides (air >= 40 ms), bounces (10-40 ms), chatter (< 10 ms), flight, contact / air times, footfall order, diagonal correlation, gait label (trot / gallop / rolling ...). Wilson intervals. `fall_forensics`: place, speed, command, phase, which axis diverged and how fast, precursors compared with the rollout's own baseline (push, yaw command, unusual airborne wheel, flight, hard touchdown, joint past its stop and whether that is chronic, saturation, leg-terrain contact, self-contact). Trace CSV writer. |
| `scripts/leaderboard_eval_dhav1w.py` (v3) | **Velocity ladder** 0.5..vmax every 0.5 m/s (`--ladder-max/--ladder-step`) in a nominal world (gated) and a field world (grass + latency + noise + bias + weak motors), graded PASS / WARN / FAIL per speed (tracking, roll/pitch std and peaks, bounce, flight, side slip, yaw drift, joint stops, saturation, CoT). **Dashes**: nominal, 10 kg (centre and two COM corners), stick released at 100 m (braking from top speed), throttle slammed, driver yaw corrections, football field (grass, 2 cm bumps, sensor/actuator realism), sim-to-real on flat. **Gate**: pushes 250 N x 0.1 s applied once AT speed (0 / 0.5 / 0.9 vmax), yaw steps and slalom at 0.9 vmax (v1: 2.7 m/s), long rough strips (v1's `uneven:0.10` field is only +-8 m), curbs at 3..18 m, 90 blocks with heading hold, stand posture / drift; DNF, < 70 % terrain progress, an uncleared curb and near-falls now FAIL. **Stress** (not gated): full yaw at 0.9 vmax, 375 N, 40 ms latency, 15 kg, mu 0.3, 2x noise, 10 cm at 4 m/s. **Robustness**: 16 Monte-Carlo worlds and 12 randomised field dashes -> P(fall per attempt) with a 95 % interval. `World` adds latency, observation noise (training levels), IMU / encoder bias, Kp/Kd error, rolling resistance, contact softness. Self-collision checked every 2 ms; clearance fixed (MuJoCo returns 0 for some cylinder pairs). Outputs: `scorecard.md` (verdict first), `falls.md` / `falls.json`, `ladder.csv`, `run.log`, `traces/`, `ladder.png`, `falls.png`. Speed reference 7 m/s (was 4). Workers use `spawn`; files are UTF-8; `--strict` exits 1 on a gate failure. |
| `scripts/stall_guard.py` | Reads v3 results: cap = the policy's own dash top speed (was a fixed 4.5), ladder rungs, dash DNF, no stop after the stick is released, gate failures with reasons, every fall with its narrative; v1 folders still work. |
| `scripts/stride_diag_dhav1w.py` | `--vmax` defaults to `deploy.yaml`; uneven runs on long rough strips; yaw runs up to 0.9 vmax; contact gait counted from air runs (the old FFT `stride_hz` picked the 2nd harmonic: 9 Hz for 4.5 Hz strides, kept only as `contact_fft_peak_hz`); calf past-stop share; Sprint5 gait gate (diagonal correlation, bounce, roll std, max tilt, rear calf past stop, rear skid, swing lift; `--gate JSON`); fall forensics; `diag.md`; valid JSON (no NaN). |
| `scripts/eval_course_dhav1w.py` | Shared fall rule (70 deg roll/pitch, trunk contact, base < 12 cm; was total tilt > 60 deg); push 250 N x 0.1 s (was 150 N x 0.2 s); throttle ramp `--ramp 0.5`; `--seeds N` (success rate per speed); fall forensics printed live, `course_falls.md`, `traces/`; worst tilt, margin and near-falls per run. |
| `scripts/course_summary.py` | Seeds, worst tilt / margin, near-falls, fall narrative; `--brief`. |
| `scripts/watch_eval_checkpoints.sh` | `SPEED` 7.0 by default; proxy v3 with `MC`, `SERIES`, `QUICK`; stride_diag gait gate per checkpoint; `COURSE_SEEDS`; one `VERDICT` line per checkpoint (stability / stall / gait gate / ladder / series / readiness) plus the fall narratives in `analysis/progress_<tag>.txt`. |
| `scripts/mjlab/eval_speed_sweep.py` | default speeds up to 7.0. |
| `tests/test_leaderboard_eval_v3.py` (new) | 15 CPU tests (rules, gait, forensics, suite, scenes, worlds, driver, ladder summary, scoring, stall guard, gait gate) + an optional real rollout (`LB_TEST_POLICY=...`). |

### What v3 found on gait_sprint4 `model_300` (`--vmax 7.0`)

See `analysis/leaderboard/gait_sprint4__model_300_jit_v3/scorecard.md` and `analysis/stride_diag/gait_sprint4_300_v3/diag.md`.

- No falls in any rollout; the gate passes. Ladder: stable to 7.0, tracks to 7.0, reaches 6.46 m/s. Gait
  by speed: rolling (with contact chatter) to 3.0, trot 3.5-5.0 (landing bounce share 0.3-0.45), a
  one-wheel-at-a-time gallop from 5.5 (32 ms contacts, 185 ms air, 45 % of the time no wheel down, no
  bounce).
- **The "9 Hz bounce" at top speed is an FFT artefact**: the contact pulse train's 2nd harmonic. Air runs
  at 6.5-7 m/s are all 183-190 ms; there are no re-touches. Bounces exist, but at 3.5-5.5 m/s.
- **Self-collision with latency**: front and rear wheels on the same side touch when the action latency is
  >= 20 ms (0 ms: 7.3 cm clearance, 10 ms: 3.5 cm, 20 ms: contact, 30 ms: 2700 samples). It shows up in
  most randomised field dashes, so v3 says NOT READY for the real run.
- Rear calves past their real stop 12-23 % of the time from 5 m/s up; stand posture 0.19 rad rms from
  `default_joint_pos` (worst RL thigh -0.41 rad); yaw at 6.3 m/s reaches only ~0.22 of the commanded
  rate.

## 17. `highspeed_stride3_gait_sprint5` (one run; trained 11 Nov from gait_sprint4 `model_300`: ⚠️ faster (`model_1900` 6.68 m/s, 16.54 s) and posture fixed, but wheel self-collision WORSE; only `model_1200` passes 54/54; results docs/doc.md §27)

Plan: project doc `claude/sprint5-plan.md` (revised 11 Nov after eval v3). One run, the full change set
("variant A"); nothing existing is edited except the new terms appended to `mdp/rewards.py`, a new command
class in `mdp/commands.py` and the task registration.

| Group | Change |
|---|---|
| S1 | `wheel_clearance` (-30, always on): sum over wheel pairs of relu(2r + 6 cm - d) [m], wheel centres. Same-side wheels touched at >= 20 ms latency in eval v3. |
| S2 | Train with `--max_delay 6`: action delay U[0, 6] physics steps = 0-30 ms (constants: 5-20 ms). CLI only. |
| S3 | Training-only calf extension stop -0.86 -> -0.94 rad (`get_spec_training_calf_margin`, this task's scene only). `deploy.yaml` carries no joint ranges; proxy / sim2sim / xTerra load the real MJCF. |
| S4 | `calf_end_stop` -30 at a fixed weight (no dual ascent), margin 0.05 -> 0.02 rad from the training stop. |
| G1 | `trot_gait` +1.0 -> +2.5. |
| G2 | `touchdown_bounce` (-0.2 per re-touch 10-40 ms after lift-off, > 3.5 m/s). |
| G3 | `body_vz_run` (-2.0 x vz^2), `body_rollpitch_run` (-0.05 x \|w_xy\|^2), > 3.5 m/s. |
| G4 | `touchdown_cycle` `min_air` 0.02 -> 0.04 s. |
| G5 | `leg_saturation` -1.0 adaptive -> -0.3 fixed; `leg_torque_balance` (-2.0, std across legs of thigh / calf torque use, > 3.5 m/s). |
| G6 | `stride_regularity` (-0.1 per touchdown, \|T - T_mean\| / T_mean, > 4 m/s) + reset event. |
| G7 | `leg_action_rate_run` -0.06 -> -0.02, `leg_smoothness_run` -0.03 -> -0.01. |
| P1 | `stand_pose` (-2.0): leg offsets from `default_joint_pos` + 4 x tilt^2 at zero command. |
| P2 | `XTerraSprint5VelocityCommand`: 15 % of (non eval-) dash episodes release the stick at U(3, 8) s and stand; standing envs 15 -> 20 %. |
| Y1-Y3 | `lat_acc_max` 2.5 -> 3.5 m/s^2; dash straight share 0.3 -> 0.15; `track_yaw_run` (+1.0, safe-target yaw tracking > 4 m/s); `turn_outward_lean` (-1.0). |
| C2 | Rolling 0.005-0.02 m, contact tc 0.02-0.035 s, motor x0.88-1.1. |
| Schedule | `phase_b` starts at 0, ramps every new / changed penalty in over 300 iterations, no dual ascent; 2000 iterations, lr 1e-4, std cap 0.35, entropy 0.001. |
| Eval | proxy yaw-at-speed check now against the safe target min(cmd, 3.5 / v) (raw ratio still reported). |
| Tests | `tests/test_sprint5.py` (7): every new term, the cfg diff vs sprint4 (exact added / changed sets, observations and actions identical, calf -0.94 in training only, lanes, schedule). CPU smoke: 16 envs x 3 iterations with `--max_delay 6`, stop lane checked on a live env. |

Deferred from the plan (one run only): weakest-speed sampling (C1) and the B / C variants.

```bash
python scripts/mjlab/train.py \
    --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint5-Dhav1w-Phase3 \
    --experiment_name mjlab/dhav1w_highspeed_stride3_gait_sprint5 \
    --logger tensorboard --max_delay 6 \
    --warm_start <gait_sprint4 run>/model_300.pt
CUDA_VISIBLE_DEVICES="" HOST=local WATCH=1 INTERVAL=900 WORKERS=8 SPEED=7.0 nice -n 19 \
    scripts/watch_eval_checkpoints.sh <sprint5 run dir> gait_sprint5
```

### 17.1 Results (eval v3, `--vmax 7.0`, `model_100`..`model_1900`)

| | gait_sprint4 `model_300` | gait_sprint5 |
|---|---|---|
| Top / 100 m | 6.49 m/s / 17.14 s | `model_1900` **6.68 / 16.54 s**; `model_1800` 6.53 / 16.94; `model_1200` 6.23 / 17.74 |
| Gate | 54/54 | 54/54 only at `model_100` and `model_1200`; others 37-53/54, all failures self-contact (plus a 10 kg front-COM launch fall in 300-700) |
| Self-contact | none without latency; dash wheel gap 7.3 cm | **contacts without latency** (ladder 3.5-5.5, pushes, friction, yaw); dash gap 1.9-3.0 cm |
| Rear calf past the real stop | -0.076 rad, 22 % of the dash | -0.071 to -0.077 rad, 27-53 % |
| Stand posture | 0.19 rad | **0.08 rad** from `model_400` |
| Gait 4-7 m/s | trot to 5.0 (bounce 0.21-0.45), gallop from 5.5 | trot to 5.0-5.5 with no bounce at 4.5-5.5, gallop from 6.0; roll std higher at every speed |
| Yaw at 6.3 m/s | 0.22 | 0.13-0.28 (no change) |

What worked: `stand_pose` + stop lane (posture), speed (lighter phase B). What failed:
- the training-only calf stop (S3): the policy rests the calf on the -0.94 stop; with the real -0.86 stop the calves extend further than in training, the legs get longer and same-side wheels close in (hence nominal self-contacts that `wheel_clearance`, measured on the training geometry, never saw);
- yaw at speed (Y1-Y3) had no effect.

Decision: submission stays gait_sprint4 `model_300` (54/54, 7.3 cm wheel gap, 0.6 s faster than `model_1200`). Sprint6: warm start `model_1900`, real calf stop in training plus a calf target / angle penalty beyond -0.90, stronger `wheel_clearance` (-100) or CaT on wheel distance, yaw-at-speed weight x3 with more turning dashes.

Eval fix (11 Nov): ladder rungs faster than commanded now read `over` (were `under`), and the tracking warning names the first missed rung and whether it overspeeds.


## 18. `highspeed_stride3_gait_sprint6` (implemented 11 Nov, not trained yet: real calf stop + CaT, HOUND gait reward, speed-scheduled stance)

Plan: project doc `claude/sprint6-plan.md` (rev. 2). Two tasks (A and B) on one env / rl cfg pair; C is A with a different donor. Nothing existing changes behaviour: new terms appended to `mdp/rewards.py`, a new command class in `mdp/commands.py`, an off-by-default wheel-gap constraint in `mdp/observations.cat_constraint_delta`, new cfg files and the registrations.

| Group | Change |
|---|---|
| H1 | Real -0.86 rad calf stop back in training (`spec_fn` = `get_spec`); `calf_end_stop` margin 0.02 -> 0.05 rad (from the real stop). |
| H2 | CaT again (`cat` group + `CaTVelocityEstimatorPPO`), gait_sprint's config: calf stop 0.02 rad, hip tuck 0.25 rad, tilt 35 deg, p_max 0.02, no motor region / calf speed. |
| H3 | `calf_target_excess` (-2): calf PD targets past -0.90 rad, capped at 0.25 rad per joint (gait_sprint4 `model_300` at 6 m/s commands ~0.9 rad summed: targets ~-0.67 rad pressing on the stop). |
| H4 | CaT wheel gap (`use_wheel_gap`): wheel-centre distance predicted 30 ms ahead (`d + min(dd/dt, 0) x 0.03`) inside 2r + 3 cm; `wheel_clearance` -30 -> -60. |
| G1 | `diag_pair_state` (+1.2, HOUND: one diagonal pair down, the other up) and `diag_contact_mismatch` (-0.3); `trot_gait` 2.5 -> 1.0 (its kernel scores a 70 ms-stance gallop above a 35 ms trot). |
| G2 | `stance_duration` (-0.05 per stride): \|ln(T_stance / T*)\|, T* = clip(0.18 / (v_cmd - 3.0), 45, 120 ms). Off in variant B. |
| G3 | `base_motion_run` (-1.5 x (0.8 vz^2 + 0.2 (\|wx\| + \|wy\|)), HOUND) replaces `body_vz_run` and `body_rollpitch_run`. |
| G4 | `XTerraSprint6VelocityCommand`: 25 % of the (non-eval, non-stop) dash episodes cruise straight at 4-7 m/s; first command from the worst-ridden 0.5 m/s bins (30 % uniform floor), later ones within +-1 m/s of the body speed (adaptive command scheduling). Metric `Metrics/twist/cruise_badness_worst`. |
| G5 | `overspeed` -2 -> -8. |
| G6 | `touchdown_vz` (-0.02 per landing, HOUND contact velocity: wheel downward speed on the step before touchdown) + reset event. |
| Y | `track_yaw_run` +1 -> +2. |
| Schedule | New terms ramp in over iterations 0-300; sprint5's ramped terms are `always_on` (full from iteration 0). 2000 iterations, lr 1e-4, std cap 0.35, entropy 0.001. |
| Tests | `tests/test_sprint6.py` (14): every new term on synthetic contact schedules, CaT wheel gap with closing speed, the cfg diff vs sprint5 (exact added / removed / changed sets, actor / critic and actions identical, real calf stop, CaT group and PPO, cruise lane, schedule, variant B). Full suite 62 passed. CPU smoke: 32 envs x 3 iterations, `--max_delay 6`, warm start from gait_sprint4 `model_300` (loads, CaT active, checkpoints + JIT exported). Live check (4 envs, model_300, 6 m/s command, 5.56 m/s, new terms at full weight): stance -0.58 / s, base motion -0.48, touchdown -0.58, calf target -0.74, mismatch -0.12, diagonal state +0.27, CaT delta 0.011 per step. |

| Variant | Task | Donor | Question |
|---|---|---|---|
| A | `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint6-Dhav1w-Phase3` | sprint5 `model_1900` | submission track |
| B | `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint6NoStance-Dhav1w-Phase3` | sprint5 `model_1900` | does the stance schedule cost speed? |
| C | task A, run name `from_s4_300` | sprint4 `model_300` | is model_1900's calf / wheel-gap habit harder to unlearn? |

```bash
# A (GPU 1)
CUDA_VISIBLE_DEVICES=1 python scripts/mjlab/train.py \
    --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint6-Dhav1w-Phase3 \
    --experiment_name mjlab/dhav1w_highspeed_stride3_gait_sprint6 \
    --logger tensorboard --device cuda:0 --headless --max_delay 6 \
    --warm_start logs/him_rsl_rl/mjlab/dhav1w/highspeed_stride3_gait_sprint5/phase3/2026-11-11_11-08-49/model_1900.pt
# B (GPU 2)
CUDA_VISIBLE_DEVICES=2 python scripts/mjlab/train.py \
    --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint6NoStance-Dhav1w-Phase3 \
    --experiment_name mjlab/dhav1w_highspeed_stride3_gait_sprint6_nostance \
    --logger tensorboard --device cuda:0 --headless --max_delay 6 \
    --warm_start logs/him_rsl_rl/mjlab/dhav1w/highspeed_stride3_gait_sprint5/phase3/2026-11-11_11-08-49/model_1900.pt
# C (GPU 3)
CUDA_VISIBLE_DEVICES=3 python scripts/mjlab/train.py \
    --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint6-Dhav1w-Phase3 \
    --experiment_name mjlab/dhav1w_highspeed_stride3_gait_sprint6 --run_name from_s4_300 \
    --logger tensorboard --device cuda:0 --headless --max_delay 6 \
    --warm_start <gait_sprint4 run>/model_300.pt
```

Watch in TensorBoard: `Loss/cat_delta_mean` (stall if it stays > ~0.005 and the eval-dash speed falls), `Episode_Reward/diag_pair_state`, `stance_duration`, `Metrics/twist/evaldash_v_sum / evaldash_cnt` (kill if < 6.0 at iteration 400), `Metrics/twist/cruise_badness_worst`. Pick checkpoints by the eval v3 VERDICT line.

## 19. `highspeed_stride3_gait_sprint7` (trained 12 Nov from S6 `model_1999`: ❌ no gain on hardest stairs / obstacles / slope, 10-15 sprint-test failures vs 7, 0.4-1 s slower; submission stays S6 `model_1999`; results docs/doc.md §29)

Plan: project doc `claude/sprint7-plan.md` (variant A only). Evidence: doc.md §28 (sprint test: S6 1999 fails only on hardest stairs / obstacles / one steps run and leaves the strip on the hardest slope; training never had 15 cm risers or 18 cm blocks, capped the stairs command at 1 m/s and never dashed on stairs or slopes; across sprint6's checkpoints the trot faded as the calf margin was respected, corr -0.77).

| Group | Change |
|---|---|
| T1 | Terrain past the sprint test's hardest row: stairs risers 0.05-0.17 m (0.05-0.12), obstacles 0.02-0.20 m and 200 per tile (0.02-0.10, 150), both pyramid slopes 0-0.50 (0-0.466), random rough 0.005-0.12 m. |
| T2 | Full-stick lane: stairs and both slopes join `dash_terrains`; every hard column dashes at U(4.5, 7.0); the stairs command cap (1 m/s) is removed. New command term `twist_target` (`commands.TerrainTargetVelocityCommand`, read by NO observation): the stick with \|cmd_xy\| clipped to a per-column cap for the column under the robot. Every reward and the terrain curriculum read it instead of `twist`, except `overspeed`. Caps start stairs 1.5, obstacles 3.0, slopes 3.5, rough 4.0 m/s (max 4.0 / 5.5 / 6.5 / 6.5) and move by 0.25 m/s per 50 iterations (`curriculums.terrain_target_speed_caps`: up when <= 5 % of the episodes ending on that column fell and the robot keeps >= 80 % of the cap, down when > 15 % fell). |
| T3 | Terrain mix: flat 0.40 -> 0.25, obstacles 0.15 -> 0.20, stairs 0.10 -> 0.20 (rough 0.15, slopes 0.10 + 0.10). |
| T4 | `max_init_terrain_level` 0 -> 10. |
| T5 | `heading_slope` (-1.5, `rewards.heading_error_on_columns`): the `heading_hold` error while on a slope column (reads its reference, never updates it). |
| G1 | `diag_touchdown_sync` (+0.06 per touchdown): +1 when the diagonal partner touched down within 15 ms, -1 per same-side / lateral partner that did; replaces `diag_pair_state`. |
| G2 | `stance_duration` removed. |
| S1 | `sprint_speed` 2.0 -> 2.6, `track_lin_vel_x` 1.0 -> 1.3 (both read `twist_target`). |
| Kept | Everything from sprint6 (real calf stop, CaT on calf / hip tuck / tilt / wheel gap, calf target penalty, wheel clearance -60, cruise and stop lanes, overspeed -8). |
| Schedule | New reward terms ramp over iterations 0-300; every term the donor trained with is `always_on`. 2000 iterations, CaT PPO, lr 1e-4. |
| Tests | `tests/test_sprint7.py` (9: 6 parametrised cases + 3): touchdown synchrony on trot / gallop / pace / bound / pronk, heading on columns, the cap curriculum (up, down, clamp, window reset), the cfg diff vs sprint6 (only `overspeed` reads the stick, observations / actions identical, terrain ranges / mix, lane, curricula, play). Full suite 71 passed. CPU smoke: 32 envs x 3 iterations, warm start, `twist_target` and `target_caps` logged, deploy `lin_vel_x` [-1, 7.5]. Live check (24 envs, S6 `model_1999`, 6 m/s stick): the column under the robot equals `terrain_types` at spawn; target vx 6.0 / 4.0 / 3.5 / 3.5 / 3.0 / 1.5 on flat / rough / slopes / obstacles / stairs; flat `diag_touchdown_sync` +0.47 / s, `sprint_speed` +4.5 / s. |

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/mjlab/train.py \
    --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint7-Dhav1w-Phase3 \
    --experiment_name mjlab/dhav1w_highspeed_stride3_gait_sprint7 \
    --logger tensorboard --device cuda:0 --headless --max_delay 6 \
    --warm_start logs/him_rsl_rl/mjlab/dhav1w/highspeed_stride3_gait_sprint6/phase3/2026-11-11_23-00-56/model_1999.pt
```

Watch: `Curriculum/target_caps/cap/<column>` (stairs should climb from 1.5), `fall/<column>`, `Curriculum/terrain_levels/fall_frac/stairs`, `Loss/cat_delta_mean`, `Episode_Reward/diag_touchdown_sync`, eval-dash speed (kill < 6.0 at iteration 400). Not in this run: side-slope terrain (S6 1999 already passes it 3/3), variants B (default pose) and C (12-frame history).

### 19.1 Results (eval v3 every 200 iterations; 70-run sprint test on 400 / 600 / 1200 / 1400 / 1999)

| | S6 `model_1999` | Sprint7 |
|---|---|---|
| Gate / falls / series | 54/54, 0, 12/12 | 54/54, 0, 12/12 at every checkpoint |
| Top / 100 m (eval v3) | 6.36 / 17.6 s | best 6.45 / 17.7 s (1200-1400); 6.23 / 18.7 s at 1999 |
| Self-contact, 40 ms latency | 132 samples | `model_1400`: **none in any rollout** |
| Sprint-test failures / 70 | **7** | 11 / 11 / 13 / 15 / 10 |
| Hardest stairs / obstacles / slope | 0/3 / 0/3 / 0/3 | 0/3 / 0-1/3 / 0/3 (slope: falls at ~4 m for 400-1200) |
| Medium stairs / obstacles | 3/3 / 2/3 | 0/3 from 1200 / 0/3 at 1400, 1999 |
| Flat drift at 6 m/s (sprint test) | 6.2 m | **0.4-3.7 m** |
| Diag corr at 5 m/s | 0.04 | 0.37 at 200, ~0 after 1600 |

Training curricula: the stairs cap never left its 1.5 m/s floor (stairs fall share 0.23 -> 0.47; early speed / cap 1.2: no slowing down); slope and obstacle caps stayed at or near their floors (uphill pyramid 5.0).

What worked: heading terms (flat drift), `diag_touchdown_sync` (the trot returned early), self-contact (`model_1400`). What failed: the full-stick lane with per-column caps did not teach the robot to slow down or climb. Likely causes: no termination penalty (a fall costs nothing when the per-step total is negative), a blind robot first feels a 15-17 cm riser at the stick's speed with ~6 cm of swing lift, and a 1.5 m/s floor too fast for those risers.

Decision: submission stays S6 `model_1999`. If hard terrain stays a goal: fall penalty, stairs floor cap <= 0.8 m/s, a privileged swing-clearance target rising on stairs / obstacle columns, hard-terrain episodes starting right before the first riser.

## 20. Team branches on 13 Nov (documentation only: no code change on `rith-run`)

What Soumil, Arpit, Manit and Deva did and found, read from `git fetch origin` (commit messages, model cards, committed CSVs); details in docs/doc.md §30 and project doc `claude/team-status-13nov.md`.

| Who / branch | What | Found |
|---|---|---|
| Soumil, `soumil_old` | Phase3 Sprint / Course (terrain-capped targets, obstacles to 20 cm) / Turn / Robust; checkpoint soups. **Submitted the soup 13500 + 14799 + 17000** (12 Nov, `deploy.yaml` forward limit 5.0) | 100 m 18.25 s at cmd 5 (his harness); sprint test 14 / 67 failures at 5 m/s, 20 / 67 at 6; suite 20/22; stairs at full speed, 18 cm blocks and 25 deg slope fail; no heading hold |
| Arpit, `Arpit_MoE` | MoE actor study, then SprintTrot Xml / Wide / Barrier / Exam / Steady / Stable / StableRelax / Straight | caps stuck at 4.6-4.9 m/s; `model_12900` 100 m in 21.2 s; MoE gate not specialising; no results yet for the last three tasks; no submission |
| Manit, `manit` | final models `p8_4400`, `p8_4400_mirror`, `p10_400` with 70-run sprint CSVs | 8 / 11 / 12 failures (trunk contacts counted); flat 100 m 21.4-22.5 s; mirror and p10 clear the hardest slope 3/3 |
| Deva, `deva` | wheel feed-forward for VPIES (phases 1-2) | no results committed |

Ours for comparison: S6 `model_1999`, 7 / 70 sprint-test failures at a 6 m/s stick, 100 m 17.6 s (eval v3). Next: run every candidate through eval v3, the 70-run sprint test at one stick, and Soumil's `sim_gap_sweep.py` dash before choosing the team submission.


## 21. `highspeed_stride3_gait_sprint8` (implemented 13 Nov, not trained yet: speed as tracking in a 6.6 m/s envelope, per-second trot reward, launch, fall penalty; variant B = 12-frame actor)

Plan: project docs `claude/sprint8-plan.md`, `claude/20-day-plan.md`. Built on **sprint6** (not sprint7). Nothing existing changes behaviour: three terms appended to `mdp/rewards.py`, new cfg files, four registrations.

| Group | Change |
|---|---|
| E1 | Forward envelope 7.5 -> **6.6 m/s** everywhere: `dash_range` (4.5, 6.6), `evaldash_range` (6.0, 6.6), `cruise_range` (4.0, 6.6), `step_range_hi` (3.5, 6.6), speed exam `x_max` 6.6, `sprint_speed` `v_ceiling` 6.6, `directional_progress` rate 7.0; `deploy.yaml` `lin_vel_x` [-1, 6.6]. |
| E2 | `track_lin_vel_x` kernel -> `rewards.track_lin_vel_x_fixed_exp` (k 0.15, std 0.2-1.0, no band-adaptive widening). |
| E3 | `track_lin_vel_x` 1.0 -> 2.0, `sprint_speed` 2.0 -> 1.0, `overspeed` -8 -> -2. |
| G1 | `trot_gait`, `diag_pair_state`, `diag_contact_mismatch`, `stance_duration` removed; new `diag_touchdown_sync_rate` (+0.6; the touchdown-synchrony score x the stride period, so ~+2.4 / s on a perfect trot at any cadence). |
| G2 | `lin_vel_z` relax 0.9 -> 0.5, `ang_vel_xy` 0.8 -> 0.5, `flat_orientation` 0.5 -> 0.0; `base_motion_run` -1.5 -> -3.0. |
| G3 | `touchdown_rim_match` -1.5 -> -3.0, `wheel_brake` -0.01 -> -0.02. |
| L1 | `launch_accel` `a_ref` 2.0 -> 5.0 (it saturated at exactly the measured 2 m/s^2 launch), weight 1.0 -> 2.0. |
| L2 | New `launch_transient` (-0.5): \|cmd - v\| over the first 3 s of a dash start. |
| S1 | New `fall_penalty` (-1000 x dt = -20 per real termination, `go2_parity_rewards.is_terminated`). |
| S2 | `fell_over` 70 -> 55 deg. |
| S3 | `heading_hold` -0.5 -> -1.0. |
| X | `highspeed_stride3_gait_sprint8_rl_cfg.py`: explore stage std cap 0.5, entropy 0.003, lr 3e-4, 1500 it; polish stage std cap 0.25, entropy 5e-4, lr 1e-4, 500 it. |
| B | `...Sprint8Hist12...`: the same env with `actor.history_length` 12 (architecture change; `scripts/mjlab/extend_history.py --to 12` on S6 `model_1999.pt` gives an exact warm start). |
| Tests | `tests/test_sprint8.py` (9): the three terms on synthetic data (8 passed in a torch-only container), the cfg diff vs sprint6 (needs mjlab: run on the cluster). |

| Task | Donor | GPU |
|---|---|---|
| `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint8-Dhav1w-Phase3` (A) | S6 `model_1999.pt` | 1 |
| `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint8Hist12-Dhav1w-Phase3` (B) | S6 `model_1999_h12.pt` | 2 |
| `...Sprint8Polish...` / `...Sprint8Hist12Polish...` | best explore checkpoint | after |

```bash
python -m pytest tests/test_sprint8.py -q
python scripts/mjlab/extend_history.py logs/him_rsl_rl/mjlab/dhav1w/highspeed_stride3_gait_sprint6/phase3/2026-11-11_23-00-56/model_1999.pt --to 12
# A (GPU 1)
CUDA_VISIBLE_DEVICES=1 python scripts/mjlab/train.py \
    --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint8-Dhav1w-Phase3 \
    --experiment_name mjlab/dhav1w_highspeed_stride3_gait_sprint8 \
    --logger tensorboard --device cuda:0 --headless --max_delay 8 \
    --warm_start logs/him_rsl_rl/mjlab/dhav1w/highspeed_stride3_gait_sprint6/phase3/2026-11-11_23-00-56/model_1999.pt 2>&1 | tee logs/console/sprint8_A.log
# B (GPU 2)
CUDA_VISIBLE_DEVICES=2 python scripts/mjlab/train.py \
    --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint8Hist12-Dhav1w-Phase3 \
    --experiment_name mjlab/dhav1w_highspeed_stride3_gait_sprint8_hist12 \
    --logger tensorboard --device cuda:0 --headless --max_delay 8 \
    --warm_start logs/him_rsl_rl/mjlab/dhav1w/highspeed_stride3_gait_sprint6/phase3/2026-11-11_23-00-56/model_1999_h12.pt 2>&1 | tee logs/console/sprint8_B.log
# polish (from the best explore checkpoint, same flags, task ...Sprint8Polish... / ...Sprint8Hist12Polish...)
```

Watch: `Episode_Reward/diag_touchdown_sync_rate` (toward +2 / s), `Episode_Reward/fall_penalty` (near 0), `Episode_Termination/fell_over`, `Metrics/twist/evaldash_*` (kill if < 5.8 at iteration 400), `Loss/cat_delta_mean`, `Policy/std/dim_03/07/11/15`. Eval v3 with `--vmax 6.6` every 200 iterations; before trusting B, eval its `model_0_jit.pt` (must match S6 1999) and check `params/deploy.yaml` `history_size: 12`.

### 21.1 Results (14 Nov; eval v3 every 200 it on A and B, 1500 it each: ⚠️ trot recovered late (diag corr 0.44-0.52 at 5-6.5 m/s, roll sd 1.1-1.4 deg), but launch slower (t90 3.8 -> 5-7 s), calf margin -0.07, 100 m 18.0-20.5 s; nothing beats S6 `model_1999`; results docs/doc.md §31)

| | S6 1999 | A 1200 | A 1400 | B 1000 | B 1200 | B 1400 |
|---|---|---|---|---|---|---|
| Top / 100 m | 6.36 / 17.6 s | 6.24 / 18.0 | 6.13 / 19.1 | 6.44 / 18.5 | 6.24 / 19.2 | 5.96 / 20.5 |
| t90 nominal / 10 kg | 3.8 / 5.2 s | 3.9 / 6.0 | 5.1 / 15.5 | 5.4 / 8.7 | 5.6 / 10.0 | 6.9 / 14.4 |
| Diag corr at 5 / 6 / 6.5 cmd | .04 / .09 / .12 | .30 / .17 / .13 | .52 / .44 / .44 | .52 / .36 / .36 | .47 / .47 / .49 | .61 / .50 / .52 |
| Roll sd at 6 | 2.3 | 1.6 | 1.4 | 1.7 | 1.7 | 1.2 |
| Gate | 54 | 54 | 53 (payload −x stall) | 54 | 54 | 53 (pl10 rear DNF) |
| Calf margin | −0.015 | −0.071 | −0.072 | −0.070 | −0.072 | −0.070 |

Worked: the per-second trot reward (the ladder reads "trot" at every rung from ~1000 it; 12 frames hold it ~0.1 higher and earlier); tracking 4-5.5 within 10 %. Failed: `launch_accel` `a_ref` 2 -> 5 cut the pay of the existing 2 m/s^2 launch from 1.0 to 0.4 (launch slower, the whole 100 m loss); std 0.24 -> 0.43 under entropy 0.003 pressed the calf into its stop (−0.07 from iteration 200 on); the adaptive-KL schedule collapsed lr 3e-4 -> 1e-5..8e-5 within one iteration; late checkpoints lose payload robustness. Yaw at speed unchanged. Decision: no submission from this round; the trot reward, fixed kernel, envelope, fall penalty and 12 frames stay for sprint9; launch terms, std cap (0.35), entropy (0.001) and the lr schedule revert.

## 22. Path-forward discussion and documentation (14 Nov): documentation only, no code change

Documentation of the 14 Nov discussion: the hidden-check facts (as relayed by the contact in Soumil's 13 Nov doc), the teammate review, the choice of option 2 (stability and speed in parallel, stability owns the submission), the answer on editing actuator constants (not acceptable; the final evaluation uses official constants and the real robot's values are fixed), and the architecture preference (continue from the current models; 6 to 12 frames only if needed). Results and decisions: docs/doc.md §32. No code, config, checkpoint or `deploy.yaml` changed. Not committed.

## 23. `highspeed_stride3_gait_sprint9` + hidden-check stand-in (implemented 14 Nov, not trained yet): worst-case hidden check, envelope to 9 m/s, tracking 1-8 m/s, tall-pose variant

Plan: project doc `claude/sprint9-8ms-plan.md`; reasons: docs/doc.md §32-34. Built on sprint8 (12-frame variant B); donor sprint8 B `model_1200`. Every unanswered question is assumed at its worst. Nothing existing changes behaviour: three functions appended to `mdp/domain_randomization.py`, one to `mdp/terminations.py`, one (plus a helper) to `mdp/curriculums.py`; new cfg files; five registrations; two new scripts.

| Group | Change |
|---|---|
| W1 | `base_inertia` (trunk pseudo-inertia, about ±4 cm of whole-robot COM) -> new `domain_randomization.payload_whole_body_com`: a 0-15 kg box added to the trunk's pseudo-inertia matrix (exact mass / COM / inertia), placed so the **whole robot's** COM moves up to ±7 / ±7 / +14 cm. 30 % of payload envs sit at a corner of that box; 15 % carry nothing; the box ramps from half size over iterations 0-300; placement clipped to ±30 / ±25 / +55 cm around the COM. |
| W2 | Pushes 150-280 N x 0.1 s every 4-8 s at **any** speed (`push_relax_start` 0.5 -> 0). |
| W4 | Latency U[0, 8] physics steps = **0-40 ms on every actuator group, wheels included** (was legs 5-20 ms, wheels 0), set in the cfg (no `--max_delay` needed). CaT wheel-gap look-ahead 0.03 -> 0.04 s. |
| W5 | New `terminations.self_contact`: any self-contact (> 1 N on any of the 4 physics substeps; `self_contact` sensor history 0 -> 4) **ends the episode**, so `fall_penalty` charges it. |
| W6 | Beyond-envelope (full-stick) yaw share of dash segments 0.2 -> 0.3. |
| W7 | Start ramp 0.5 -> 0.2 s (slammed stick); `launch_accel` `a_ref` 5.0 -> 2.0, weight 2.0 -> 3.0; `launch_transient` -0.5 -> -2.0 (sprint8 results). |
| W8 | New `domain_randomization.motor_characterisation_scale`: stall torque x U(0.85, 1.1) **and no-load speed x U(0.9, 1.1)** per joint (xTerra 14 Nov: robust to its characterisation). |
| W9 | Full stick on uneven ground: `random_rough` / `obstacles` dashes go to the envelope top; reward-side command `twist_target` (`TerrainTargetVelocityCommand`, read by no observation) caps the PAID speed per column, starting rough 5.0 / obstacles 4.5 m/s, raised by `terrain_target_speed_caps` while the column stays clean (max 9.0). All rewards and `terrain_levels` read `twist_target` except `overspeed`. |
| W10 | kp 40 / kd 1.0 legs, wheel kd 0.5: asserted unchanged. |
| S1 | New `curriculums.speed_envelope_follow`: envelope top starts at 6.9 and becomes `v_top + 0.6` (EMA of the straight-dash speed near the top, past the launch window) every 50 iterations while the at-cap fall share is < 12 %, never lowered, max 9.0; moves dash, eval-dash, step-high, cruise and rough-dash tops and resizes the cruise bin table. |
| S2 | Speed exam `x_max` 6.6 -> 9.0, `sprint_speed` `v_ceiling` 6.6 -> 9.0, `directional_progress` rate 7.0 -> 9.5. `deploy.yaml` `lin_vel_x` [-1, 9.0] (set the submitted limit from the gate, see below). |
| T1 | Cruise lane (adaptive command scheduling, worst-tracked 0.5 m/s bins drawn most) 4.0-6.6 -> **1.0-envelope top**, share of dashes 0.25 -> 0.4. |
| T2 | `track_lin_vel_x` k 0.15 -> 0.12, std (0.2, 1.0) -> (0.15, 0.8). |
| T3 | `overspeed` -2 -> -4. |
| C | CaT calf-stop margin 0.02 -> 0.05 rad. |
| RL | Std cap 0.35, entropy 0.001, lr 1e-4 **fixed schedule** (sprint8's adaptive KL collapsed it to 1e-5), 3000 iterations; polish: std 0.25, entropy 5e-4, lr 5e-5, 600 iterations. |
| P | Tall variant: default pose FL/FR (0.5433, -1.20), RL/RR (0.7392, -1.1305): wheels at the same x, level, hip-to-axle 0.355 -> 0.389 m; `base_pose` `default_height` / nominal height 0.44049 -> 0.4749 (FK), spawn z 0.49. New `scripts/mjlab/shift_default_pose.py` moves a checkpoint to the new pose exactly (first-layer biases of actor, estimator and critic; output bias +beta; checked with the mirror on, max target difference ~1e-8). |

Tasks (`highspeed_stride3_gait_sprint9_{env,rl}_cfg.py`): `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint9-Dhav1w-Phase3` (12 frames), `...Sprint9Hist16...` (16 frames, `extend_history.py --to 16`), `...Sprint9Tall...` (tall pose, `shift_default_pose.py --to tall`), `...Sprint9Polish...`, `...Sprint9Hist16Polish...`.

New `scripts/hidden_gate_dhav1w.py`: worst-case stand-in for the hidden check on the eval v3 engine (imported, not edited). 14 cases, each on its own random worst-case world (friction 0.4-1.2, rolling, softness, motors x0.85-1.1, latency 0-40 ms, sensor noise / bias):

- slam 100 m;
- 10 cm rough and scattered blocks at the limit stick;
- grass 100 m;
- 10 / 15 kg whole-robot-COM corners;
- 250 N at the limit and at half the limit;
- full-yaw steps and slalom at the limit;
- mu 0.4 / 1.2;
- brake from the limit;
- stand with a payload and a push.

Each case runs with `--seeds` seeds. The tracking ladder covers 1, 2, ... up to the limit on a nominal and a worst world. `READY` only with zero failures; `--vmax a b c` picks the deploy limit.

Tests: `tests/test_sprint9.py` (13). The payload formula, pseudo-inertia additivity, and gate / training payload agreement; self-contact termination; the envelope curriculum; the exact pose shift; cfg asserts; the tall-pose FK. Smoke-tested on CPU: 16 envs, 3 iterations of each of Sprint9 / Tall / Hist16, warm starts load; the deploy.yaml checks out.

Restart fixes (14 Nov, after ~310 iterations: eval-dash speed 1.9-3.9 m/s, envelope stuck at 6.9; docs/doc.md §34.3):

- **Envelope measurement:** `speed_envelope_follow` counts flat-column dashes with payload <= 10 kg only.
- **Latency:** held for 1000 physics steps (5 s) instead of redrawn every 5 ms step (`delay_update_period` 1000).
- **Payload:** the shift box ramps 0.25 -> 1.0 over 1000 iterations (was 0.5 -> 1.0 over 300).

## 24. `highspeed_stride3_gait_sprint10` (implemented 15 Nov, not trained yet): heading against an off-centre payload, envelope on nominal robots, Gap and Spread variants

Results that motivated it: docs/doc.md §35.1. All changes build on Sprint9 (12 frames).

**Code changes:**

- `curriculums.speed_envelope_follow` gains `min_friction`: it uses the speed exam's `_nominal_exam_mask` to select light, grippy robots.
- New `config/dhav1w/highspeed_stride3_gait_sprint10_{env,rl}_cfg.py`, with three registered tasks.
- `scripts/mjlab/shift_default_pose.py` gains the `spread` pose.
- `tests/test_sprint10.py`: 3 tests.

**Sprint10 base:**

- Yaw disturbance ±4 N·m, zero share 0.2.
- `heading_hold` -2.5; heading-hold dashes 0.45.
- Payload corners 0.5; the COM box ramps 0.75 -> 1 over 300 iterations.
- The envelope is measured on robots with <= 2 kg and friction >= 0.5; margin 0.5.

**Gap variant:** CaT wheel gap 0.06 m, look-ahead 0.06 s; `self_collision` -10.

**Spread variant:** front wheels +2 cm, rear wheels -4 cm, same nominal height.

**RL:** 2000 iterations; lr 1e-4 fixed; std cap 0.35.

**Verified:** CPU smoke of each task from a warm start, including the spread `deploy.yaml` (`default_joint_pos` updated, nominal height 0.44049).

## 25. Speed probe `highspeed_stride3_gait_sprint10_speed` (implemented 15 Nov, not trained yet): one run to find the real top speed

Design and reasons: docs/doc.md §36.

**Code:**

- New `curriculums.speed_envelope_schedule`: the envelope top rises on a fixed schedule, paused on falls.
- New `config/dhav1w/highspeed_stride3_gait_sprint10_speed_{env,rl}_cfg.py`.
- One registered task.
- 2 tests in `tests/test_sprint10.py` (19 pass with test_sprint9).

**Changes vs Sprint9:**

- **Envelope:** 6.8 m/s, +0.2 every 100 iterations, up to 9.5.
- **Command lanes:** dash 0.55, eval dash 0.30, standing 0.10, step 0.15.
- **Pay:** `sprint_speed` 3 (ceiling 9.5); progress rate 10; `overspeed` -1.
- **Motors:** calf and new thigh speed reserve at 90 % of no-load.
- **Stroke and stride:** stroke cap 6 m/s; stride-frequency charge from 5 Hz.
- **Gait:** base height free at speed; trot reward 0.2; `energy_eff_run` 0.5.
- **World:**
  - terrain mostly flat;
  - payload 0-10 kg with the COM box x0.3;
  - latency 0-20 ms;
  - motors x0.95-1.05;
  - friction 0.6-1.2;
  - pushes 50-150 N;
  - yaw moment ±1 N·m.
- **RL:** std cap 0.4, entropy 0.002, lr 1e-4 fixed, 3000 iterations. `deploy.yaml` `lin_vel_x` [-1, 9.5].


## 26. Sprint9 results (15 Nov): documentation only, no code change

Full results, what worked and what failed: docs/doc.md §37.

**Hidden-check stand-in at 5.5 m/s, 3 seeds (42 rollouts):**

| model | failed | falls | self-contact | slam 100 m |
|---|---|---|---|---|
| sprint8 B `model_1200` (donor) | 18 | 5 | 15 | 19.2 s |
| **Sprint9 `model_2700`** | **7** | **0** | **2** | **18.3 s** |
| Sprint9 hist16 `model_2400` | 11 | 0 | 3 | 20.0 s |

At 6.0 m/s, Sprint9 `model_2700` fails 10 / 42, with 0 falls and a 17.8 s slam.

**Sprint9 `model_2999`, 10 seeds at 5.5 m/s:**

- 10/10: slam, brake, both pushes, turn, slalom, mu 0.4 / 1.2, stand.
- grass 7/10, rough 4/10, blocks 4/10: same-side wheel contacts, plus 2 trained slowdowns each on rough and blocks.
- payload 10 / 15 kg at a whole-robot COM corner: 0/20. The robot curves toward the load against the stick; 7 falls.

**Worked:**

- robustness (0 falls outside the payload corners);
- speed on the slam kept;
- held latency and self-contact termination;
- the exact warm-start tools.

**Failed:**

- the envelope stayed at 6.9 (measured on randomised robots), so there was no speed training above 6.9;
- heading under an off-centre payload;
- same-side wheel contacts on uneven ground;
- the first launch with everything at full strength (collapsed to 1.9-3.9 m/s);
- tall pose (stalled or went backwards);
- hist16 (slower, no gain).

**Follow-ups:**

- Sprint10 / Gap / Spread (§24);
- speed probe Sprint10Speed (§25);
- candidate for `final.pt` meanwhile: Sprint9 `model_2700` / `model_2999` at a 5.5 m/s limit.

## 27. Speed3 `highspeed_stride3_gait_sprint10_speed3` and the motor-usage tool (15 Nov)

Reasons and results: `docs/doc.md` §38.

- `scripts/motor_usage_dhav1w.py` (new): per-motor speed, torque, on-curve share and power (stance / swing, steady / launch) in the leaderboard harness; `--v`, `--payload`.
- `mdp/rewards.py`: new `airborne_share_excess` (EMA of the no-wheel-down share above `share_max`, speed-gated) and `stance_brake_power` (braking power of the grounded legs / `p_ref`).
- `config/dhav1w/highspeed_stride3_gait_sprint10_speed3_env_cfg.py` (new), built on the Speed probe env:

  | group | change |
  |---|---|
  | E | `speed_envelope_follow` (start 7.8, max 9.0, margin 0.5, every 100 iterations, fall gate 0.30, flat, ≤ 2 kg, mu ≥ 0.5) |
  | S | `airborne_share_excess` −3 (40 %), `stance_brake_power` −0.5 (100 W), `soft_landing` −0.004 |
  | P | payload 5-11 kg, `zero_frac` 0.30, COM box ×0.6, corners 0.3 |
  | L | `launch_accel` a_ref 3, weight 4 |
  | T | terrain 0.70 / 0.14 / 0.06 / 0.04 / 0.04 / 0.02 |

- `highspeed_stride3_gait_sprint10_speed_rl_cfg.py`: `dhav1w_highspeed_stride3_gait_sprint10_speed3_ppo_runner_cfg` (2000 iterations, same PPO as the probe).
- `__init__.py`: registers `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed3-Dhav1w-Phase3`.
- `tests/test_sprint10.py`: `test_speed3_cfg`.
- Speed2 was stopped at ~1130; its best checkpoint is `model_700`.

## 28. Speed2 `highspeed_stride3_gait_sprint10_speed2` (15 Nov, trained and stopped)

Reasons and results: `docs/doc.md` §38.1 and §38.4.

- `highspeed_stride3_gait_sprint10_speed_env_cfg.py`: `dhav1w_highspeed_stride3_gait_sprint10_speed_env_cfg(play, env_start, env_fall_max)` takes the envelope start and the at-cap fall gate as arguments. New `dhav1w_highspeed_stride3_gait_sprint10_speed2_env_cfg` (start 7.2, gate 0.30).
- `highspeed_stride3_gait_sprint10_speed_rl_cfg.py`: `dhav1w_highspeed_stride3_gait_sprint10_speed2_ppo_runner_cfg` (2500 iterations).
- `__init__.py`: registers `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed2-Dhav1w-Phase3`.
- `tests/test_sprint10.py`: `test_speed_probe_stage2`.
- Outcome:
  - warm-started from probe `model_1000`;
  - stopped at ~1130 after the envelope ran away (9.2 vs ~7.4 m/s reached);
  - best checkpoint `model_700`: 16.13 s slam, 7.38 m/s held at an 8 command;
  - the fixed-schedule envelope is retired in favour of `speed_envelope_follow` (§27).

## 29. Speed3b `highspeed_stride3_gait_sprint10_speed3b` (15 Nov): Speed3 with the probe's payload

- Why: Speed3's first 90 iterations:
  - at-cap speed of the nominal robots (`envelope_v_top`) fell 6.66 → 6.07;
  - `airborne_share_excess` and `stance_brake_power` grew (−0.08 → −0.22, −0.07 → −0.20).
- Suspect: the heavy payload (5-11 kg on 70 %, COM box ×0.6) makes the blind policy hedge on every robot.
- Speed3b keeps every Speed3 change except the payload: 0-10 kg, COM ×0.3, corners 0.2 (the probe's), with `zero_frac` 0.30.
- Run side by side with Speed3 to separate the payload from the stride terms.
- `dhav1w_highspeed_stride3_gait_sprint10_speed3_env_cfg(play, payload_mass, com_scale, corner_frac)` takes the payload profile as arguments.
- New: `..._speed3b_env_cfg`, `..._speed3b_ppo_runner_cfg`, task `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed3b-Dhav1w-Phase3`, `test_speed3b_cfg`.

## 30. Speed4 `highspeed_stride3_gait_sprint10_speed4` (15 Nov)

Reasons: `docs/doc.md` §39.

- `config/dhav1w/highspeed_stride3_gait_sprint10_speed4_env_cfg.py` (new): built on Speed3 with the payload profile 0-10 kg / COM ×0.6 / corners 0.3. Changes:
  - **Stride terms:** `airborne_share_excess` removed; `stance_brake_power` −0.25.
  - **Heading:** `heading_hold` −2.5.
  - **Terrain:** slopes and stairs popped from the generator, and from `twist.terrain_speed_caps` / `terrain_yaw_caps` and `terrain_levels.promote_ratio_by_terrain`; flat 0.55 / random rough 0.38 (noise 0.005-0.06) / obstacles 0.07; `twist_target.caps` rough (6.0, 9.0), obstacles (5.0, 9.0).
  - **Payload:** `severity_start` 0.5, ramp 800 iterations.
  - **Pushes:** 100-250 N, `push_relax` 0; yaw moment ±3.
- `highspeed_stride3_gait_sprint10_speed_rl_cfg.py`: `dhav1w_highspeed_stride3_gait_sprint10_speed4_ppo_runner_cfg` (2000 iterations).
- `__init__.py`: registers `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed4-Dhav1w-Phase3`.
- `tests/test_sprint10.py`: `test_speed4_cfg`.

## 31. Results and decisions, 15 Nov evening (documentation only, no code change)

Details: `docs/doc.md` §40.

- **Team decision:** remove slopes, stairs and obstacles above 13 cm from training and from what we score against. Speed4 already drops slopes and stairs; training obstacles are 2-10 cm.
- **Speed3 `model_300`:** 7.44 m/s held without payload, 6.15 m/s with 10 kg (vs `model_700` 7.36 / 5.83). Speed3 keeps running; the "stop Speed3" call in §39.1 is withdrawn.
- **Speed2 `model_700`, Manit test:** 22/70 falls. 7 of them are in scope (obstacles, steps, ridges d1), and uneven ground was 30/30. Drift of 25-78 m appears only at top speed on rough ground.
- What worked and what failed so far: `docs/doc.md` §40.5-40.6.

## 32. `speed_envelope_ratio`; Speed4 uses it (15 Nov)

Reasons: `docs/doc.md` §41.

- `mdp/curriculums.py`: new `speed_envelope_ratio`. The top rises by `step` every `period_steps` while the EMA of `v_x / cmd_x` over nominal at-cap dash samples is ≥ `ratio_up` and at-cap falls are < `fall_max`. It is never lowered. It logs `envelope_hi` / `envelope_ratio` / `envelope_v` / `envelope_cmd`.
- `highspeed_stride3_gait_sprint10_speed4_env_cfg.py` (E): `speed_envelope` → `speed_envelope_ratio` (start 7.8, max 9.5, step 0.2 every 100 iterations, `ratio_up` 0.80, band 0.5, fall gate 0.30, flat, ≤ 2 kg, mu ≥ 0.5); `speed_levels.x_max` 9.5.
- `tests/test_sprint10.py`: `test_speed4_cfg` checks the ratio envelope; new `test_envelope_ratio_rises_and_holds`.

## 33. Speed3 / Speed4 evaluation results (16 Nov, documentation only)

Details: `docs/doc.md` §42.

- **Speed3:** stopped after `model_800`. Best checkpoint `model_500`: 7.61 m/s held, 15.91 s slam, 6.08 m/s with 10 kg; Manit in-scope falls 6.
- **Speed4:** completed 2000 iterations; every checkpoint was evaluated.
  - The envelope reached 8.4.
  - No held-speed gain: best 7.66 at iteration 100.
  - The 10 kg speed regressed from 6.15 (it 200) to ~5.7 (it 400+).
  - Roll sd improved to 1.36. The best slam so far is 15.80 s (`model_1900`).
  - 9/10 slam at 1200, 1700 and 1800.
- **Candidates:** S3 500, S4 200, S4 1900. Full stand-in and Manit robustness tests are pending.
- What is good / bad so far: `docs/doc.md` §42.4-42.5.

## 34. Wheel absolute spin: `stride_diag` slip fix, `wheel_spin_speed`, stance speed budget (16 Nov)

Reasons, checks and the Manit in-scope table: `docs/doc.md` §43.

- **Bug:** slip / rim speed used the wheel joint speed. The wheel is carried by the calf, so its spin in the world is `wheel joint + thigh rate + calf rate + base rate about the axle`. A skid-free sweep of `w` rad/s read as `0.086 w` m/s of skid (MuJoCo check: 0.688 m/s at 8 rad/s; 0.000 after the fix).
- `scripts/stride_diag_dhav1w.py`:
  - the recorder also stores the wheel body's absolute spin about its axle, signed leg joint rates, and the axle's fore-aft offset and height from the hip (thigh joint) and from the knee;
  - `stance_long_slip_*`, `touchdown_slip_*`, `slip_full_mean` and `rear_stance_skid` now use the absolute spin; the old number is kept as `stance_long_slip_joint_signed`;
  - new per-wheel keys: `carry_stance`, `thigh_rate_stance`, `knee_rate_stance`, `hip_axle_h_stance`, `knee_axle_h_stance`, `thigh_term_stance`, `knee_term_stance`, `vx_stance`, `wheel_joint_speed_td` / `_lo`, `hip_x_td` / `_lo`;
  - new `gait.stance_budget` and a "Stance speed budget" table in `diag.md` (`vx = wheel motor + carry + stroke + slip`).
  - Old `analysis/stride_diag/*` folders keep the old skid definition.
- `xterra_loco/mjlab/tasks/velocity/mdp/rewards.py`:
  - new `wheel_spin_speed(asset, wheel_cfg, absolute=True)`;
  - `wheel_brake` and `touchdown_rim_match`: new `absolute_spin` parameter, default False. No existing task changes. Set it True in new env configs.
  - `wheel_brake` docstring corrected.
- `tests/test_sprint10.py`: `test_wheel_spin_speed_absolute`.
- Not run here: the reward path and its test (no torch / mjlab on the PC bridge). Run `python -m pytest tests/test_sprint10.py -q` on the cluster.
- Documentation: `docs/doc.md` §43 (speed-limit mechanics, the bug and which earlier conclusions it touches, commands to measure S3 500, Manit in-scope table for S2 700 / S3 500 / S4 200: S3 500 stays the candidate).

## 35. Speed5 `highspeed_stride3_gait_sprint10_speed5` and `stance_leg_height` (16 Nov, not trained)

Reasons and the S3 500 motor-usage reading: `docs/doc.md` §44.

- `mdp/rewards.py`: new `stance_leg_height(env, sensor_name, command_name, asset_cfg, site_cfg, h0, h1, s_min, v0, v1)`: hip-to-axle height (thigh link z − axle site z) of grounded legs whose hub sweeps back faster than `s_min`, `clip((h − h0) / (h1 − h0), 0, 1)`, summed / 2, clamped at 1, speed-gated.
- `config/dhav1w/highspeed_stride3_gait_sprint10_speed5_env_cfg.py` (new), built on Speed3's env:
  - **W:** `wheel_brake` and `touchdown_rim_match` get `absolute_spin=True` (weights unchanged, −0.02 and −3.0).
  - **H:** `stance_leg_height` +4.0, `h0` 0.32, `h1` 0.40, `s_min` 1.0, gate 3.5-4.0 on `twist_target`.
  - **E:** `speed_envelope` → `speed_envelope_ratio` (start 7.8, max 9.0, step 0.2 every 100 iterations, `ratio_up` 0.84, band 0.5, fall gate 0.30, flat, ≤ 2 kg, mu ≥ 0.5).
  - **S:** `airborne_share_excess` removed.
  - **T:** slopes and stairs popped (and their stick / yaw caps and promotion bars); flat 0.78 / random rough 0.14 / obstacles 0.08.
  - Unchanged: Speed3's payload, launch, pushes, latency, motors, friction, every other reward.
- `highspeed_stride3_gait_sprint10_speed_rl_cfg.py`: `dhav1w_highspeed_stride3_gait_sprint10_speed5_ppo_runner_cfg` (1500 iterations).
- `__init__.py`: registers `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed5-Dhav1w-Phase3`.
- `tests/test_sprint10.py`: `test_speed5_cfg`.
- **Not run here** (no torch / mjlab on the PC bridge): only syntax-checked. Run `python -m pytest tests/test_sprint10.py -q` on the cluster before training; `__init__.py` builds every config at import, so an error there breaks all tasks.
- Documentation: `docs/doc.md` §44 (S3 500 at an 8 command: wheels 85 % and on the curve, stance thigh at 60 % of no-load and power-limited, knee speed-limited in swing, 80 % of leg power in swing; with 10 kg the knee is the wall; the stance leg is inferred to be ≤ 0.35 m; corrected `stride_diag` command: use the run folder, `~/best/` has no `params/deploy.yaml`).

## 36. Speed5 results (16 Nov, documentation only, no code change)

Details: `docs/doc.md` §45.

- **Speed5 trained 1500 iterations** (run `2026-11-15_15-25-06`).
- **No speed gain:** 7.25-7.68 m/s held at 8.5 / 9 commands on every checkpoint, against the donor's 7.62. Best 100 m: 14.66 s (it 500, cmd 9), donor 14.78 s.
- **Steadier:** S5 1499 has roll sd 0.94 deg at 8 m/s (donor 2.85) and passes the gait gate.
- **Stance speed budget**, S3 500 → S5 1499, from `stride_diag`, closing to 0.01 m/s:
  - wheel motor 2.63 → 2.30, carry 1.17, stroke 4.22 → 4.38, slip −0.33 → −0.22;
  - hip-to-axle height 0.370 → 0.380 m;
  - **body pitch costs ~1 m/s in stance;**
  - **landing wheel speed 39.5 → 30.2 rad/s.**
- **Finding:** `touchdown_rim_match` with `absolute_spin` is symmetric and charges a rim faster than the ground, which is thrust, not skid. Fix for the next run: make it one-sided.
- **Wheel drain** per stance (−9.7 rad/s) matches rolling resistance (0.01 m × m g per stance) minus the motor's help over the 37 ms stance.
- **Envelope** stuck at 8.0: ratio 0.80-0.83 against the 0.84 gate. Not binding: the speed is the same at 8.5 and 9.
- **Console log:** `logs/console/speed5.log` does not show every reward term; read rewards from the TensorBoard events.

## 37. Speed6 `highspeed_stride3_gait_sprint10_speed6`: front stance (16 Nov, not trained)

Reasons: `docs/doc.md` §45-47.

- `mdp/rewards.py`:
  - `touchdown_rim_match`: new `one_sided` parameter (default False, so no existing task changes). With True it charges only `clamp(v_axle − rim, 0)`.
  - New `touchdown_ahead_of_hip(env, sensor_name, command_name, asset_cfg, site_cfg, wheel_ids, x_max, x_scale, max_excess, v0, v1)`: axle ahead of its hip along the heading at first contact, beyond `x_max`, corrected to the touchdown instant with `stroke × current_contact_time`.
  - New `stance_pitch_up(env, sensor_name, command_name, wheel_ids, max_rate, asset_cfg, v0, v1)`: `clamp(−w_y, 0)` of the base while any of `wheel_ids` is down.
- `config/dhav1w/highspeed_stride3_gait_sprint10_speed6_env_cfg.py` (new), built on Speed5:
  - `touchdown_rim_match` `one_sided=True`;
  - `front_touchdown_ahead` −5.0 (FL / FR thighs and axles, wheel ids 0 / 1, `x_max` 0.02, `x_scale` 0.05, gate 3.5-4.0 on `twist_target`);
  - `front_stance_pitch_up` −0.5;
  - `stance_leg_height` `h0` / `h1` 0.36 / 0.41;
  - envelope start 8.0, `ratio_up` 0.80.
- `highspeed_stride3_gait_sprint10_speed_rl_cfg.py`: `dhav1w_highspeed_stride3_gait_sprint10_speed6_ppo_runner_cfg` (1500 iterations).
- `__init__.py`: registers `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed6-Dhav1w-Phase3`.
- `tests/test_sprint10.py`: `test_speed6_cfg`, `test_touchdown_ahead_and_pitch_up_terms`.
- Not run here (no torch / mjlab on the PC bridge): syntax-checked only. Run `python -m pytest tests/test_sprint10.py -q` on the cluster before training.
- Documentation: `docs/doc.md` §46 (per-wheel budget, levers, 8.5+ and the leaderboard) and §47.

## 38. Speed6 results (16 Nov, documentation only, no code change)

Details: `docs/doc.md` §48.

- **Speed6 trained 1500 iterations** (run `2026-11-15_18-48-29`).
- **Best checkpoints:**
  - **S6 1000:** 100 m 14.60 s, 7.76 m/s held, best 1 s 7.81 m/s (proxy), field 6.63 m/s, series 12/12;
  - S6 1100: 14.58 s, 7.74.
  - S5 1499 was 15.04 s, 7.58 / 7.64, field 6.43.
- **Worked:** one-sided `touchdown_rim_match`. Front wheels land at 35.7 rad/s (S5: 22.4), rear at 39.7.
- **Partly worked:** front landing +5.8 → +4.1 cm ahead of the hip.
- **Did not work:**
  - front-stance pitch loss unchanged (−1.30 m/s);
  - `front_stance_pitch_up` too weak (−0.05);
  - leg height unchanged (0.38 m);
  - roll sd 0.94 → 1.22 deg (gait gate FAIL);
  - proxy gate FAIL 56/57: `terrain_curbs_v1` cleared 5 of 6 curbs at 1 m/s (stall, no fall). S5's blocks fall is gone.
- **Distance to 8.5:** 0.69 m/s on the leaderboard measure, about +0.1 m/s per run so far. Leg power has stayed at 820-890 W since Speed3. More speed needs a structural change (kp, default pose, gait); robustness (gate, yaw at speed, field world, calf stop) is where the points are now.

## 39. Robust7.7 `highspeed_stride3_gait_sprint10_robust`: lanes, feasible-speed pay, curbs, teacher anchor (16 Nov, not trained)

Reasons: `docs/doc.md` §49; project doc `claude/robust-at-7p7-plan.md`. Warm start Speed6 `model_1000`. No change to the network, actor observations, kp / kd, motor constants, action scales or `deploy.yaml` (byte-identical to Speed6's).

- `mdp/domain_randomization.py` (new section "Robust7.7"):
  - `lane_index(env, lane_fracs)`: fixed lane per env from a golden-ratio sequence, cached as `env._xt_lane` (every lane gets its share of every terrain column);
  - `lane_severity(env, n)`: `env._xt_lane_sev`, one value in [0, 1] per lane;
  - reset events on the envs of given lanes, ranges moved from the base range to `*_hard` by the lane severity: `lane_motor_characterisation`, `lane_ground_contact` (wheel friction axis 0, contact time constant, rolling), `lane_payload` (mass, share of the full COM box, corner and zero shares);
  - step events: `lane_push_impulse` (push band per lane), `lane_yaw_moment` (yaw-moment range per lane);
  - startup event `lane_actuator_latency`: replaces each actuator delay buffer's lag draw with `floor(U × (cap + 1))`, cap `max_lag` outside the lanes and up to `max_lag_hard` inside (needs the actuator `delay_max_lag` ≥ `max_lag_hard`).
- `mdp/commands.py`:
  - `XTerraRobustVelocityCommand(Cfg)` (Sprint6 command + turn lane: dash segments of `turn_lanes` that are not eval / heading / cruise get `±U(turn_min_frac, 1) × min(lat_acc_max / vx, dash_wz_max)` yaw, sign redrawn per resample); `upgrade_to_robust_command_cfg`;
  - `LaneTargetVelocityCommand(Cfg)`: the reward-side command also capped per lane (`lane_caps`), with per-lane clipped-step statistics. The stick is untouched.
- `mdp/curriculums.py`:
  - new `robust_lanes`: per lane and window, severity ±0.1 (up at fall share ≤ 8 %, down above 20 %) and lane cap ±0.25 (up at ratio ≥ 0.85 and falls ≤ 5 %, down above 15 %); logs `sev/`, `fall/`, `cap/`, `ratio/<lane>`;
  - `speed_envelope_ratio`: optional `lane_fracs` / `lanes` (default off: existing tasks unchanged) to measure the envelope on the speed lane only.
- `mdp/rewards.py`: new `lane_scaled` wrapper (`_linner`, `_lfracs`, `_llanes`, `_lscale`) and new `stall` (commanded ≥ `v_min`, speed along the command below `ratio` × command on a `tau_s` EMA, after `grace_s`).
- `mdp/observations.py`: new `anchor_mask` (speed lane, spawned on `flat`, stick ≥ `v_min`).
- `rl/anchor_ppo.py` (new): `_AnchorMixin`, `AnchoredCaTVelocityEstimatorPPO`. Teacher = copy of the actor at the first update (the warm-start policy), frozen, saved in checkpoints (`anchor_teacher_state_dict`, `anchor_teacher_sigma`) and restored on `--resume`. Before each PPO update, one pass of `beta × masked mean KL(student ‖ teacher at the teacher's std)` on the actor MLP with its own Adam at the PPO learning rate; `beta` 1.0 → 0.1 over 500 updates. Logs `anchor_kl`, `anchor_frac`, `anchor_beta`.
- `rl/config.py`: `AnchoredCaTVelocityEstimatorPpoCfg`.
- `config/dhav1w/highspeed_stride3_gait_sprint10_robust_env_cfg.py` (new), built on Speed6:
  - lanes speed / grass / payload / push / turn = 0.40 / 0.15 × 4;
  - lanes 1-4: motors torque ×0.85-1.10 / speed ×0.90-1.10, latency to 40 ms (actuator `delay_max_lag` 4 → 8; the speed lane keeps 0-20 ms), friction 0.5-1.2;
  - grass: friction 0.4-0.6, rolling 0.015-0.025, time constant 0.03-0.04; payload: 0-15 kg, full COM box, corners 0.5, yaw moment ±4 N·m; push: 150-300 N; turn: turn dashes and `track_yaw_run` ×3;
  - reward-side lane caps grass 6.0, payload 6.0, push 7.0 m/s (max 9.0);
  - terrain columns `curbs` / `curbs_inv` (box pyramid stairs, 1.0 m treads, 4-12 cm risers, 5 % each; flat 0.78 → 0.68), stick cap 2.0 m/s there; `stall` −2.0;
  - observation group `anchor`; curriculum `robust_lanes` (window 50 iterations); envelope on the speed lane;
  - play cfg: Speed6's commands and latency (no lanes).
- `config/dhav1w/highspeed_stride3_gait_sprint10_robust_rl_cfg.py` (new): Speed6's runner, 1500 iterations; main = anchored PPO, `noanchor` = plain CaT PPO (own experiment folder).
- `__init__.py`: registers `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust-Dhav1w-Phase3` and `...Sprint10RobustNoAnchor...`.
- `tests/test_sprint10_robust.py` (new): lane shares and spread, severity lerp and latency cap, `robust_lanes`, `stall`, `lane_scaled`, the anchor mixin (KL 0 → > 0 → pulled back, mask, teacher frozen, resume vs warm start), the cfg; `XT_SLOW=1` adds a 40-env CPU env (lanes get their worlds at severity 1, speed lane unchanged, latency caps 4 / 8).
- Checked in a cloud CPU container (mjlab 1.5.3, torch 2.13, rsl-rl 5.4.0): `pytest tests -q` 115 passed (2 skipped); `XT_SLOW=1` env test passed; `train.py` 1-3 iterations on 32-64 CPU envs for both tasks; warm start from a Speed6 checkpoint (strict) works; `--resume` restores the teacher (`anchor_kl` > 0 at the first resumed update); `deploy.yaml` identical to Speed6's.

## 40. Four questions on four GPUs: `scripts/four_questions.py` and two structural speed probes (16 Nov, not trained)

Reasons: `docs/doc.md` §50.

- `config/dhav1w/highspeed_stride3_gait_sprint10_structure_env_cfg.py` (new), each built on Speed6 with ONE change:
  - `..._speed6_knee70_env_cfg`: calf actuator kp / kd 40 / 1.0 → 70 / 2.0 (hip, thigh, wheels unchanged; `deploy.yaml` carries the new calf gains);
  - `..._speed6_tall_env_cfg`: Sprint9's `TALL_POSE` default, nominal height 0.4749 m, spawn 0.49 m, `stance_leg_height` 0.36-0.41 → 0.38-0.42 m (`deploy.yaml` carries the new default pose and nominal height).
- `config/dhav1w/highspeed_stride3_gait_sprint10_structure_rl_cfg.py` (new): Speed6's runner, 1000 iterations, own experiment folders.
- `__init__.py`: registers `...Sprint10Speed6Knee70...` and `...Sprint10Speed6Tall...`.
- `scripts/four_questions.py` (new):
  - `train --s6 <model_1000.pt>`: shifts S6 1000 to the tall pose (`shift_default_pose.py --to tall`), checks the GPUs are free, and starts tmux session `four` with q1 Robust (GPU 0), q2 RobustNoAnchor (1), q3 Knee70 (2), q4 Tall (3), all warm-started from S6 1000, plus a CPU window that evaluates the baseline (motor usage, proxy, stand-in);
  - `eval [--final]`: runs `motor_usage --v 8.5` on every 100th checkpoint of the four runs on the CPU, skipping finished ones; `--final` adds the proxy to each run's best checkpoint and the stand-in to Q1 / Q2's;
  - `report`: per-run tables and the four answers by fixed rules, written to `analysis/four_questions/report.md`.
- Checked in the cloud CPU container: both new tasks warm-start (Tall from a shifted checkpoint, max joint-target difference 9e-9) and train 1 iteration; the `deploy.yaml` diffs against Speed6 are only the calf gains (Knee70), or the default pose, spawn and nominal height (Tall); `train --dry-run`, `eval` (motor usage on four runs) and `report` (with proxy and stand-in results) run end to end on smoke checkpoints.

## 41. Four questions: results (16 Nov, documentation only, no code change)

Details: `docs/doc.md` §51.

- **Runs:** Q1-Q4 trained from S6 1000 (run folders `2026-11-16_02-48-15`; Q1 / Q2 to iteration 1400, Q3 / Q4 to 900). Evaluated with `scripts/four_questions.py`.
- **Held speed, mean over the checkpoints** (one dash each is noisy, ±0.1-0.2 m/s between neighbours):
  - Q1 Robust + anchor 7.71 (best 7.86 at 400, 100 m 14.28 s);
  - Q2 no anchor 7.51;
  - Q3 Knee70 7.57;
  - Q4 Tall 7.73 (its 300-900).
  - Baseline S6 1000: 7.76.
- **Answers:**
  - Q2: anchor needed (+0.20 m/s);
  - Q3: no (knee kp 70 is slower);
  - Q4: no (tall pose at the baseline, field −0.30);
  - Q1: speed kept and field speed +0.33 m/s (6.96), but stand-in failures unchanged at iteration 400 (9/42: blocks, payload10, payload15, rough) and proxy gate 55/57 (curbs, blocks 1.5).
- **Report script:** its Q2 / Q4 verdicts are wrong (best checkpoint = iteration 0 or a single high reading). Use the means in §51.3.
- **Found:** the training rough column tops out at 5 cm since the speed probe, while the stand-in's rough / blocks cases are 6-10 cm at 7.5 m/s.
- **Open:**
  - identical numbers for Q1 / Q2 `model_1400`;
  - lane severity curves;
  - failure reasons for curbs / blocks;
  - stand-in on Q1 1100 / 1300.

## 42. Robust7.7 (Q1) diagnosis and late-checkpoint stand-in (16 Nov, documentation only, no code change)

Details: `docs/doc.md` §52.

- **Q1 / Q2 `model_1400`:** different files (md5 differ); the identical numbers were a coincidence.
- **Lane curriculum never moved.**
  - `Curriculum/robust_lanes/sev/*` = 0.00 for all four lanes over the whole run; `cap/*` stayed at 6 / 6 / 7 m/s.
  - Cause: `curriculums.robust_lanes` raises a severity only at a lane fall share ≤ 8 %, and the base termination share of the Speed6 world is 25-40 % in every lane (the turn lane included).
  - So Q1 trained Speed6's ranges plus the severity-independent changes: curbs + `stall`, turn lane, lane speed caps, speed-lane envelope, anchor.
  - **Correction to §51 / CHANGES §41:** the +0.33 m/s field speed is not from a grass lane hardening. Its cause is unidentified.
- **`Loss/anchor_kl`:** spike 34.9 at ~iteration 190 (matches Q1 200's 7.20 m/s dip), then 2-9.
- **Proxy `falls.md`, Q1 400:** `terrain_blocks_v1.5` fails by a rear-leg hop (both rear wheels airborne 0.30 s), then a 726 N front-left touchdown, then nose-down trunk contact. `terrain_curbs_v1` still fails.
- **Stand-in (`--vmax 7.5 --seeds 3`):**
  - Q1 1100: 10/42 failed (payload10 3, payload15 3, rough 1, grass 1, mu04 1, push_mid 1; the last three are self-contacts).
  - **Q1 1300: 7/42 failed** (payload10 3, payload15 3, rough 1).
  - Blocks at 7.5 m/s now pass 3/3 (S6 1000 and Q1 400 failed them).
  - Payload at the full COM corner fails 6/6 on every policy (stalls, and rollovers at 71-74° roll).
- **Next (not implemented):**
  - severity / cap gate relative to the speed lane's fall share (or start at severity 0.5);
  - rough column up to 10 cm;
  - payload lane to the full corners;
  - warm start Q1 1300 after its proxy run.

## 43. Official results, Deva's scenario sweep adopted, eval comparison (17 Nov, documentation only, no code change)

- **Official leaderboard:**
  - 12 Nov, Soumil's model fell (peak ~6 m/s);
  - 16 Nov, Arpit's model did not fall, stable at 5.54 m/s.
- **`CLAUDE.md` §7 (local, untracked) added:** the history above, and Deva's `scripts/eval_scenario_dhav1w.sh` (branch `deva-split-arch`, commit `143ee7e`) as the pre-submission check. It covers how to bring the three files over, the run command, groups A-H, the deploy-limit rule and the pass rule. `scripts/_sweep_summary.py`, called at the end of the sweep, is not on the branch.
- **`docs/doc.md` §53:** Deva's sweep vs the leaderboard proxy / stand-in vs Manit's sprint test.
  - The main difference: Deva's tests every case at the policy's own `deploy.yaml` limits. Speed-line `deploy.yaml` files say 9 m/s / 1 rad/s.
  - Deva's is harder on payload (to 25 kg), friction (to 0.2) and PD gain error.
  - Ours is harder on combined worst-case worlds and grass.

## 44. Judge's answers in CLAUDE.md, Deva's sweep on `rith-run` with a 10 kg payload cap, `_sweep_summary.py` (17 Nov)

Reasons: `docs/doc.md` §54.

- **`CLAUDE.md` §1** (local, untracked): judge items 9 (payload cap 10 kg, as in the PDF) and 10 (no heading control in the hidden sim). §7 updated: payload 10 kg, the summary script, the line-hold driver caveat.
- **Brought from `deva-split-arch` (`143ee7e`):** `scripts/eval_scenario_dhav1w.sh`, `scripts/eval_scenario_dhav1w.py`, `scripts/_track_builder.py`.
- **`scripts/eval_scenario_dhav1w.sh`:** group C payload 10 / 15 / 20 / 25 kg → **10 kg only** (judge item 9). The full sweep is 93 runs at 3 seeds. No other condition changed.
- **`scripts/_sweep_summary.py` (new):**
  - per run, PASS = not fell, completed, no self collision; ERROR = no `metrics.json`;
  - writes `summary.md` / `summary.csv`; exit 1 unless all pass.
- **Listed, not changed** (team decision; `docs/doc.md` §54.3), conditions beyond the spec:
  - non-lateral pushes;
  - Kp / Kd ±20 % and torque ×0.8;
  - 20-30 ms latency;
  - mu 0.2 ice;
  - stacked worst cases;
  - Rith's stand-in `payload15`;
  - Manit's slopes / stairs.
- **More lenient than the hidden sim:** the line-hold driver on Deva's dashes.

## 45. Deva's sweep: heading hold off (17 Nov)

- **`scripts/eval_scenario_dhav1w.sh`:**
  - new `HEADING_HOLD` (env var, default `off`; `line` / `heading` restore Deva's driver);
  - all 7 `--heading-hold line|heading` uses now pass `"$HEADING_HOLD"`;
  - the header and the start-up print say which mode ran.
  - Reason: the judge says the hidden sim has no heading control (`docs/doc.md` §54.4).
- **`CLAUDE.md` §7** (local): the heading-hold note, and which files a teammate's submission folder needs.

## 46. Robust2 `highspeed_stride3_gait_sprint10_robust2` (17 Nov, not trained)

Reasons: `docs/doc.md` §52 and §55.

- **`mdp/curriculums.py` `robust_lanes`:** new `ref_lane` (default None = unchanged).
  - With it, every fall threshold is relative to that lane's fall share in the same window.
  - The reference lane's window counters are reset each period.
  - Logs `fall/<ref lane>`.
- **`config/dhav1w/highspeed_stride3_gait_sprint10_robust2_env_cfg.py` (new),** on Robust7.7:
  - `ref_lane` = speed lane, `sev_start` 0.3, margins +0.05 / +0.15 (severity) and +0.03 / +0.10 (caps);
  - random-rough noise 0.005-0.10 m with `scale_with_difficulty`;
  - payload lane hard end 5-10 kg (judge's 10 kg cap), corners 0.6.
- **`highspeed_stride3_gait_sprint10_robust_rl_cfg.py`:** `dhav1w_highspeed_stride3_gait_sprint10_robust2_ppo_runner_cfg` (anchored, experiment `..._robust2`, 1500 iterations).
- **`__init__.py`:** registers `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust2-Dhav1w-Phase3`.
- **`tests/test_sprint10_robust.py`:** `test_robust_lanes_relative_gate`, `test_robust2_cfg`.
- **Checked on CPU:**
  - tests 25 passed;
  - 2-iteration warm-started run;
  - `deploy.yaml` identical to Speed6's.

## 47. Deva's sweep: atomic track write; Arpit vs Q1 400 results (17 Nov)

- **`scripts/_track_builder.py` `write_track`:**
  - skips the write when the hash-named track file already holds the same MJCF;
  - otherwise writes a temp file and `os.replace`s it.
  - Fixes "ParseXML: empty file" crashes when parallel cases share a track (seen on Q1 400 `A/dash_flat_s0`). No eval condition changed.
- **Results** (`docs/doc.md` §56):
  - Arpit's submission: Deva 73/93 with 0 in-spec falls; proxy gate fails only our field / s2r worlds.
  - Q1 400 at 7.5 m/s: Deva 72/93 after the rerun of `dash_flat` (71/93 + the crashed case), with 6 in-spec falls (uneven, blocks, 10 cm step) and circling with sideways 10 kg; proxy gate fails curbs and blocks 1.5; much better field speed (6.92 vs 4.89) and stand-in (33/39 vs 16/39).
  - Not a submission candidate at 7.5 m/s as is.
  - Q1 400 at 7.0 / 6.5 m/s (groups A, C, E): 15/29 and 20/29. The falls move between obstacles instead of going away, and the sideways / corner 10 kg cases circle at every limit. Not a candidate at any limit tested.
- **Eval copies for lower limits** (cluster, not in git):
  - `~/eval_q1_400_v7.0` and `~/eval_q1_400_v6.5`: copies of `~/eval_q1_400_v7.5` with only `twist_command.lin_vel_x[1]` changed in `deploy.yaml` and `params/deploy.yaml`.
  - Results in `analysis/scenario_sweep_dhav1w/q1_400_v{7.0,6.5}`.
- **Procedure notes:**
  - tmux turns `.` in a session name into `_`, so `ev_q1_400_v7.0` is created as `ev_q1_400_v7_0`. A second `tmux new -s` with the same name fails with "duplicate session" and the eval does not start. Kill the old session and delete its output folder before relaunching.
  - Use `ev_..._v${VX/./_}` as the session name in loops.

## 48. Robust3, SpeedX, Robust4; results (17 Nov)

- **`mdp/rewards.py`:** new `line_drift`, the lateral distance [m] from the commanded straight line, clipped at `max_dist`.
  - The line restarts at every resample and whenever the command stops being straight.
  - It pays only on straight commands.
- **Robust3** (`highspeed_stride3_gait_sprint10_robust3_env_cfg.py`, task `...Robust3-Dhav1w-Phase3`, runner `..._robust3_ppo_runner_cfg`), built on Robust2:
  - curbs at the full stick inside the dashes (reward cap 3 → 9 m/s);
  - curbs 0.08 each, flat 0.62;
  - `heading_hold` `max_err` π;
  - `line_drift` −1 (×3 on the payload lane);
  - `launch_accel` 4.0 → 1.5.
- **SpeedX / SpeedXKd1 / SpeedXTall** (`highspeed_stride3_gait_sprint10_speedx_env_cfg.py`, `..._speedx_rl_cfg.py`):
  - Speed6 (or Speed6Tall) without `leg_saturation`, `energy_eff_run`, `front_touchdown_ahead`, `front_stance_pitch_up`;
  - thigh kd 0.5 (SpeedX, SpeedXTall) or 1.0 (Kd1);
  - no anchor, entropy 0.004.
- **Robust4** (`highspeed_stride3_gait_sprint10_robust4_env_cfg.py`, task `...Robust4-Dhav1w-Phase3`), built on Robust3:
  - payload lane at full severity from the start (5-10 kg, full COM box, 60 % corners, ±4 N·m yaw);
  - all-env payload 5-10 kg at 0.8 of the box;
  - `dash_straight_frac` 0.5;
  - `line_drift` −2.
  - Not trained.
- **Tests:** `tests/test_sprint10_robust3_speedx.py` (Robust3 / SpeedX / Robust4 configs, `line_drift`).
- **Results** (`docs/doc.md` §57):
  - Mean held speed at an 8.5 command: SpeedX 7.54, Kd1 7.67, Tall 7.59, Robust3 7.69 (S6 1000: 7.76). No speed lever worked; thigh kd 0.5 is worse.
  - Deva's sweep at 7.5 m/s: Robust3 400 78/93, 1499 75/93, 1200 72/93. B / D / F / G pass on all three.
  - C circles with a sideways or corner 10 kg payload on every checkpoint (lateral up to 47 m).
  - Robust3 1499 @ 7.5 has 1 in-spec fall (mixed s2), short wheel brushes and the 3 C cases. That is close to Arpit's officially passed profile at 2 m/s more.

## 49. Robust4 results, C diagnosis (18 Nov, documentation only, no code change)

Details: `docs/doc.md` §58.

- **Trained:** Robust4 (`...Robust4-Dhav1w-Phase3`), seeds 1 and 2, warm start Robust3 `model_1499`, 1500 iterations each.
- **Evaluated:** Deva's sweep at 7.5 m/s on checkpoints 300 / 600 / 900 / 1200 / 1499 of both seeds; C only at 5.5 / 6.5; C with the line-holding driver; TensorBoard lane curves; `timeseries.npz` of `m10_y+7`.
- **Cluster helpers (not in git):** `~/r4_sweep.sh` (writes a deploy copy at a given limit, ±0.5 rad/s, and runs the sweep), `~/r4_profile.py` (counts in-spec hard failures, C circling vs drift, brushes and beyond-spec failures; verdict against Arpit's profile).
- **What worked:**
  - nothing new in Robust4; Robust3 1499 stays the best robust checkpoint (1 in-spec fall at 7.5);
  - B / D / F / G pass almost everywhere;
  - the diagnosis located the C failure: a steady ~0.2 rad/s yaw-rate bias that starts with the gallop (vx > ~3.4 m/s) and is never corrected.
- **What failed:**
  - Robust4's best checkpoint (s2 1200) only ties Robust3 1499; E failures move between checkpoints, the 10 cm step fails on 7 of 10;
  - C fails on all 10 checkpoints, at 5.5 / 6.5 / 7.5 m/s, and also with the line-holding driver (Arpit passes all 7 with it);
  - lane severities rose to 0.9-1.0 while every lane's fall share doubled (payload 0.25 → 0.49) and no speed cap moved;
  - `line_drift` −2 and the full-severity payload lane did not reduce the yaw bias.
- **Decision:** no further Robust runs on the stride3 gallop. Backup candidate stays Robust3 1499 @ 7.5.

## 50. Robust5 E / Y / EY / EYS (18 Nov, not trained)

Reasons: `docs/doc.md` §58; project doc `claude/two-day-robust-plan.md`. Built on Robust3 (Robust4's changes dropped). Warm start Robust3 `model_1499`. Anchored runner, 1500 iterations, one experiment folder per variant (`..._robust5e`, `_robust5y`, `_robust5ey`, `_robust5eys`).

- **`mdp/rewards.py`:** new `yaw_rate_bias` (class term): `|EMA_0.5s(wz − wz_cmd)|` on straight commands, clipped at 1 rad/s; linear, so a 0.05 rad/s bias is still charged; a stride-scale yaw oscillation averages out.
- **`mdp/commands.py`:** `XTerraRobustVelocityCommandCfg.turn_lane_prob` (default `{}` = unchanged): per turn lane, the share of eligible dash segments that turn.
- **`config/dhav1w/highspeed_stride3_gait_sprint10_robust5_env_cfg.py` (new):**
  - E: terrain flat 0.62 → 0.50, obstacles / curbs / curbs_inv 0.08 → 0.12; curbs reward-side cap start 3 → 5 m/s;
  - Y: `yaw_rate_bias` −5.0; payload lane joins the turn lanes on 40 % of its dash segments; `track_yaw_run` ×3 on the payload lane too;
  - S: three leg-to-leg contact sensors (`leg_contact_rl` / `_rr` / `_fr`, all six leg pairs; mjlab allows one secondary subtree per sensor) and a termination on each (force > 1 N, as `self_contact`). The old `self_contact` sensor only matched legs against the trunk.
- **`highspeed_stride3_gait_sprint10_robust_rl_cfg.py`:** `dhav1w_highspeed_stride3_gait_sprint10_robust5{e,y,ey,eys}_ppo_runner_cfg`.
- **`__init__.py`:** registers `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust5{E,Y,EY,EYS}-Dhav1w-Phase3`.
- **`tests/test_sprint10_robust5.py` (new):** cfg diffs against Robust3 (only the intended rewards / terminations / terrain / commands change; actor observations and actions identical), `yaw_rate_bias` (0.2 rad/s bias → 0.2; turning / standing exempt; a ±0.3 rad/s stride oscillation stays < 0.05).
- **Checked (cloud CPU, mjlab 1.5.3):** new tests 2 passed; Robust / Robust3 tests 13 passed, 1 skipped; `train.py` 2 iterations on 48 CPU envs for E, Y, EY and EYS (no warm start).

## 51. HW / HWStrong / HWScratch: a hardware-safe gait (18 Nov, not trained)

Reasons: `docs/review_18nov.md`, `docs/judge_discord.md`, `docs/doc.md` §58. Robust5 results: no gain over Robust3 1000 (steering fix failed again; leg-contact termination did not remove brushes). Team decision: all new runs hardware-safe.

- **`mdp/rewards.py`:** new `no_wheel_down`: 1 while no wheel touches the ground and `|v_xy,cmd| >= 0.5`.
- **`config/dhav1w/highspeed_stride3_gait_sprint10_hw_env_cfg.py` (new),** built on Robust5 EYS:
  - F: `no_wheel_down` −2.0 (HWStrong −4.0); `wheel_air_dwell` `speed_relax` 1.0 → 0.5;
  - T: `diag_touchdown_sync_rate` 0.2 → 0.6;
  - M: training motor torque ×0.95-1.05 → ×0.85-0.95 (lanes' hard end ×0.85-1.10 → ×0.80-1.00); `motor_operating_region` −0.5 → −2.0;
  - C: `self_contact` and the three leg-to-leg terminations at force threshold 0 (any contact);
  - V: envelope start 8.0 → 6.5 (HWScratch 2.0), max 9.0 → 7.5; `deploy.yaml` `lin_vel_x` max 7.5.
- **`highspeed_stride3_gait_sprint10_robust_rl_cfg.py`:** `dhav1w_highspeed_stride3_gait_sprint10_hw{,_strong,_scratch}_ppo_runner_cfg` (plain CaT runner, no anchor).
- **`__init__.py`:** registers `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10{Hw,HwStrong,HwScratch}-Dhav1w-Phase3`.
- **`tests/test_sprint10_hw.py` (new):** cfg diffs against Robust5 EYS (only the four reward terms, motor ranges, termination thresholds and envelope change), `no_wheel_down`.
- **Checked (cloud CPU):** new tests + Robust5 tests 4 passed; `train.py` 2 iterations for Hw and HwScratch; `deploy.yaml` `lin_vel_x` [-1, 7.5].
- **Planned runs:** Hw and HWStrong from sprint8 B `model_1200` (12-frame trot), Hw from Robust3 `model_1000`, HWScratch from scratch.

## 52. Hardware-like ladder: joint derating, stop margin and torque p95 in Deva's eval (18 Nov)

- **`scripts/eval_scenario_dhav1w.py`** (all additions opt-in; every existing case is unchanged):
  - `--derate-margin M` / `--derate-kp-scale S` (default 0 = off, 0.3): within `M` rad of a joint limit (official XML `jnt_range`), that joint's kp is multiplied by `S` (judge 10 / 17 Nov: hardware derates a joint at its limit; not simulated in the official eval yet);
  - new metrics: `joint_margin_min_rad`, `calf_margin_min_rad` (closest approach to a joint limit, negative = past it), `leg_tau_p95_frac` / `thigh_tau_p95_frac` / `calf_tau_p95_frac` (95th percentile over the run of |torque| / stall torque, worst joint per step), `derate_frac` (share of steps with a derated joint).
- **`scripts/hw_ladder_dhav1w.sh` (new):** 100 m dashes at several stick limits (default 5.5 / 6.0 / 6.5 / 7.0) with motors ×0.85 / ×0.90, latency 20-40 ms, derating 0.05 rad / kp ×0.3, friction 0.5, 0 / 10 kg, flat / 6 cm uneven, N seeds; `--video` adds one 10 kg flat dash per limit.
- **`scripts/_hw_ladder_summary.py` (new):** per limit: falls, self-contact, not completed, calf margin min, leg / thigh / calf torque p95, derated time, 10 kg dash time, lateral drift; PASS = 0 falls, 0 self-contact, all completed, calf margin > 0, leg torque p95 < 0.90; reports the highest passing limit.
- **Checked (cloud CPU):** derating on (margin 0.9) gives `derate_frac` 1.0, off gives 0.0; metrics written; the ladder script ran 8 runs and the summary.

## 53. Robust5, dense sweep, all-candidate comparison, first hardware-like ladder (18 Nov, documentation only, no code change)

Details: `docs/doc.md` §59.

- **What was run (cluster):** held speed and dense Deva sweeps (every 100 iterations, 7.5 m/s, 3 seeds) of Robust3, Robust4 s1 / s2 and Robust5 E / Y / EY / EYS; Robust3 1000 confirmation (A + E at 10 seeds, full sweep at 7.7, held speed); `motor_usage` ladder of Robust3 1000 (3-7 m/s, 0 / 10 kg); Deva sweep on 10 kept checkpoints plus Arpit's submission; A + E at 10 seeds on Arpit; one hardware-like ladder test (Robust3 1000, 5.5 m/s, 1 seed).
- **Cluster helper scripts (not in git):** `~/r_sweep.sh`, `~/r4_profile.py`, `~/eval_all.sh`, `~/eval_models.txt`, `~/report_all.py`.
- **What worked:**
  - selection by evaluation: Robust3 1000 (never swept before) is the cleanest checkpoint: 81/93, 0 in-spec failures, 0 brushes at 7.5 and 7.7;
  - against Arpit at 10 seeds: 67/71 vs 52/71, brushes 1 vs 17, falls 3 vs 1 + 1 stuck: at least his level, 2 m/s faster;
  - speed kept in Robust5 EY / EYS (~7.75 mean held).
- **What failed:**
  - Robust5 Y: the yaw-bias penalty and payload steering did not change C (second failure);
  - Robust5 EYS: leg-to-leg termination did not remove brushes;
  - Robust3 1000's clean 3-seed result hides ~4 % terrain falls at 10 seeds;
  - first hardware-like ladder test: a fall with 10 kg on uneven ground at 5.5 m/s, calf past its stop (−0.088 rad), thigh / calf torque p95 at the (×0.85) limit;
  - `~/eval_all.sh` ran no ladders: `scripts/hw_ladder_dhav1w.sh` has no execute bit after `git pull` (Windows git), the error was hidden. Fix: `chmod +x scripts/hw_ladder_dhav1w.sh` (or call it with `bash`).
- **Also recorded:** teammates' branches (`Arpit_MoE` `ed241f3`, `deva-split-arch` `914c70f`), the judge's Discord rulings (`docs/judge_discord.md`), the outside review (`docs/review_18nov.md`).
- **Decision:** submission candidate Robust3 1000; deploy limit pending the full ladder; no more Robust runs on this gait.
- **Addendum (18 Nov, after the full ladder; `docs/doc.md` §59.10):** hardware-like ladder, 24 runs per limit: Robust3 1000 1 / 4 / 1 / 1 falls at 5.5 / 6.0 / 6.5 / 7.0 (all on 6 cm uneven, none on flat), 0-3 brushes ≤ 0.02 s; Arpit at 5.5: 4 falls, self-contact in 24 / 24 runs (0.3-1.8 s), 12 stuck. Decision: submit Robust3 1000 at a 7.5 limit.

## 54. Estimator probe: which estimator heads can the actor's inputs support? (20 Nov; results `docs/doc.md` §60)

Question (chat of 20 Nov; workflow `docs/research_workflow.md`): before a from-scratch run with a payload head and a 50-frame actor, measure without training a policy whether payload mass / whole-robot COM, wheel contact, wheel height and the ground plane can be recovered from the actor's inputs, and whether 50 frames beat 12. Velocity is the positive control (the estimator already works).

- **`mdp/observations.py`:** new label terms (read by no network): `payload_label` (mass and whole-robot COM shift from `env._xt_payload_kg` / `_xt_payload_shift`, written by `payload_whole_body_com`), `wheel_clearance_label` (rim height above the ground under each axle, from `foot_terrain_patch`), `terrain_plane_label` (least-squares ground plane from `terrain_scan` in the yaw frame: forward / left slope and RMS roughness).
- **`config/dhav1w/estimator_probe_env_cfg.py` (new):** the donor's play env plus: `probe_history` (the actor group with 50 frames, same terms / noise / scales), `probe_labels` (18 values: velocity 3, payload 4, contact 4, wheel height 4, plane 3); actor noise on as in training; payload 0-10 kg on every reset with the whole-robot COM box (±7 cm x / y, 0..+14 cm z; 15 % empty, 30 % corners), no other trunk-mass event; the donor's training wheel friction; Robust3's training terrain for both donors, every env on a random row; commands forward 0..vmax (half straight, vy ±0.3, wz ±0.5, 5 % standing, resampled 3-6 s); 20 s episodes. The actor group, actions, actuators and decimation are the donor's.
- **`config/dhav1w/__init__.py`:** registers `xTerra-Mjlab-Velocity-EstimatorProbeRobust3-Dhav1w-Phase3` (vmax 7.5) and `xTerra-Mjlab-Velocity-EstimatorProbeSprint8Hist12-Dhav1w-Phase3` (vmax 6.5). Not training tasks (the donor's rl_cfg is registered but unused).
- **`scripts/mjlab/estimator_probe_record.py` (new):** drives a donor `_jit.pt` on the `actor` group and saves every N steps the 50-frame `probe_history`, the labels, env id, episode step, command and terrain type / row (samples whose history is not all from the current episode are dropped).
- **`scripts/mjlab/estimator_probe_fit.py` (new):** regressors `ridge<h>` and `mlp<h>` (h*60 → 512 → 256 → 18; MSE on the continuous labels + BCE on contacts; early stopping on held-out envs) on the last h frames; scored on a separate recording (`--test`) or held-out envs. R2 / RMSE, contact accuracy and balanced accuracy, COM on loaded samples (≥ 2 kg), breakdown by speed (rolling / legged), terrain (flat / not) and time since reset. Writes `summary.md` and `results.json`.
- **`scripts/estimator_probe.sh` (new):** record train (seed 0, 1024 envs) + test (seed 1, 256 envs), 60 s each, then fit `ridge12,mlp12,mlp50` against the test recording.
- **`tests/test_estimator_probe.py` (new):** probe cfgs keep the donor's actor group (only noise on), `probe_history` = actor with 50 frames, payload / terrain / command settings; `terrain_plane_label` recovers a tilted plane under a yawed robot with missed rays; `wheel_clearance_label` (incl. a missed ray) and `payload_label`; term-major → frame-major reordering and a ridge recovering a linear label (R2 > 0.999); contact balanced accuracy.
- **Pass rule (set before the run):** keep a head if R2 > 0.7 (mass, COM x / y, COM z, wheel height, slope) or contact balanced accuracy > 0.9. The 2×2 plan (12 / 50 frames × payload head off / on) uses the result.
- **Checked (cloud CPU, mjlab 1.5.3):** the 5 new tests pass, plus the HW / Robust5 / Robust3 tests (8); both probe tasks build and record (zero policy); Robust3 1000 (`submission/final.pt`) recorded 32 envs × 23 s (6.7k samples, 5 falls, mean vx 2.6 m/s) and the fit ran end to end on it. That smoke test is far too small to decide anything (8 test envs, ~20 payloads); the positive control already reads vx R2 0.95.
- **Sizes:** samples within one episode share a payload, so the payload heads are judged on the number of test episodes (default run: 256 test envs × 60 s / 20 s ≈ 770), not on samples.
- **Donors:** Robust3 `model_1000` (= `submission/final.pt`). Sprint8 B `model_1200` is not on this PC and, per §59.9 of `docs/doc.md`, not on the cluster; find it before the trot probe (the probe task needs any 12-frame actor with the standard 60-dim frame).
- **Fix (after the first cluster run):** `scripts/estimator_probe.sh` exports `PYTHONPATH` to the repo root and `scripts/mjlab/estimator_probe_record.py` adds it to `sys.path` (as `train.py` does): `xterra_loco` is not installed in the cluster's `dhav` env.
- **Results (Robust3 1000, cluster, 20 Nov; `docs/doc.md` §60):** documentation only, no code change. Payload mass and whole-robot COM x / y recoverable from the actor's inputs (R2 0.94 / 0.96 / 0.99, already 0.89 / 0.94 / 0.98 from 12 frames, also while rolling and within ~1 s of a reset); COM z, sideways slope and roughness not (0.50 / 0.48 / 0.68); contact 0.91 and wheel height 0.90 pass; 50 frames add at most +0.05. The group C payload turn is therefore a gait (steering) problem, not a sensing one. Step 1 grid revised: payload head off / on × current rewards / minimum-stance trot with a linear yaw-bias penalty, 12-frame actors.

## 55. Run 1: payload head on Robust3 1000 (20 Nov, implemented, not trained)

Plan: chat of 20 Nov, after `docs/doc.md` §60 (the probe found the payload in the actor's inputs, yet Robust3 turns off the line under a 10 kg off-centre load). One GPU, one change.

```
Failure seen:       10 kg at y ±7 cm / corner: steady yaw ~0.2 rad/s, ends 40-65 m off the line (§58.3).
Mechanism (guess):  the gallop cannot steer under asymmetric load (§58.5), not missing information (§60.3).
Change (one):       the velocity estimator also predicts the payload (mass, COM x / y) in a separate
                    head; the estimate goes to the actor. Robust3 env and runner otherwise.
Prediction:         head R2 > 0.8 on mass / COM y; yaw bias unchanged (~0.2) with estimate, true AND zero.
Pass if:            |yaw rate| < 0.05 rad/s on y ±7 and corner with the policy's own estimate; Deva's sweep at
                    7.5 no worse than Robust3 1000 (+1 in-spec failure); held speed >= 7.3 m/s.
Kill if:            at it 300: held speed -0.3 m/s, or training falls above the Robust3 run's.
Decision:           estimate ~ true ~ zero -> gait problem confirmed, go to Run 2 (minimum-stance trot);
                    estimate and true better than zero -> keep the head; only true better -> improve the head.
```

- **`rl/payload_estimator.py` (new):** `PayloadEstimatorMLPModel` (subclass of `VelocityEstimatorMLPModel`): `estimator` = `VelocityPayloadEstimator` = the velocity MLP (`estimator.vel`, unchanged) + a separate payload MLP of the same widths (`estimator.payload`, 3 outputs) on the same input; estimate `[vx, vy, vz, mass/10, com_x/0.07, com_y/0.07]`, detached into the policy MLP (input 723 → 726: ARCHITECTURE CHANGE). Loss = velocity MSE (the parent's) + payload MSE, with the mirrored branch (COM y flips). Separate trunks: the payload loss never moves the velocity estimate (tested). Per-part MSE kept for logging. TorchScript export = the parent's (`model_<N>_jit.pt`, 720 in, 16 out; deploy.yaml unchanged).
- **`rl/payload_estimator_ppo.py` (new):** `AnchoredCaTPayloadEstimatorPPO` = Robust3's `AnchoredCaTVelocityEstimatorPPO` + `Loss/estimator_vel_mse` and `Loss/estimator_payload_mse` in the log.
- **`rl/config.py`:** `PayloadEstimatorModelCfg` (+ `payload_dim` 3), `AnchoredCaTPayloadEstimatorPpoCfg`.
- **`mdp/observations.py`:** `payload_estimator_label` (mass / 10 kg, whole-robot COM x / y / 7 cm; no COM z: §60).
- **`mdp/domain_randomization.py`:** `payload_per_env_table` (evaluation: env i carries a fixed payload from a table, placed by `payload_whole_body_com`).
- **`config/dhav1w/highspeed_stride3_gait_sprint10_robust3_payload_head_env_cfg.py` (new):** Robust3's env + the `payload` term in `estimator_target` (nothing else).
- **`config/dhav1w/highspeed_stride3_gait_sprint10_robust3_payload_head_rl_cfg.py` (new):** Robust3's runner cfg with the two classes above, 1000 iterations, own experiment (`mjlab/dhav1w_highspeed_stride3_gait_sprint10_robust3_payload_head`).
- **`config/dhav1w/__init__.py`:** registers `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust3PayloadHead-Dhav1w-Phase3`.
- **`scripts/mjlab/add_payload_head.py` (new):** converts a velocity-estimator checkpoint (e.g. `submission/final_weights.pt` = Robust3 1000): velocity weights → `estimator.vel`, fresh `estimator.payload` (seeded), policy's new input columns ZERO; checks through the real model classes (mirror on) that the actions match the donor (max difference 3.8e-6 on Robust3 1000; the converted JIT vs `submission/final.pt` 2.0e-6). Optimizer and anchor-teacher states dropped (the teacher becomes the loaded policy).
- **`scripts/mjlab/payload_steer_test.py` (new):** play env on an infinite plane, 10 kg per env (cases none / y+7 / y-7 / corner), straight command from standing (default 7.5 m/s, 20 s, no heading control); for a payload-head policy each case three ways per env: the policy's estimate, the TRUE payload, zero (swapped inside the actor's estimate). Reports settled yaw rate, lateral distance at the end, falls, and the head's estimate vs the truth. A plain velocity-estimator policy runs `estimate` only (baseline).
- **`tests/test_payload_head.py` (new, 7):** env = Robust3 + the label only; rl cfg = Robust3's but the two classes; label normalisation; model shapes / loss parts / mirror signs / target-width check; payload loss gives the velocity estimator no gradient; JIT export = model; converter keeps the actions, detects a nonzero new column, refuses a converted checkpoint.
- **Checked (cloud CPU, mjlab 1.5.3):** 20 tests pass (new + estimator probe + HW + Robust3 / SpeedX + Robust5); `train.py` 2 iterations on 48 CPU envs with `--warm_start` of the converted Robust3 1000 (loads strictly, `estimator_target` 6 wide, both MSEs logged, `model_<N>_jit.pt` exported); `payload_steer_test.py` on Robust3 1000 (10 s, 1 env each): none −0.004 rad/s and 0.2 m lateral, y+7 +0.145 rad/s and 34.5 m, corner +0.204 rad/s and 40.2 m: the group C turn reproduced in the training simulator.
- **Note:** `domain_randomization.py` and `rl/config.py` are CRLF in the working tree (Windows checkout); the additions keep CRLF.

## 56. Measured leg torque-speed curve in the MuJoCo evals (22 Nov)

Source: the judge's dyno curve (Discord 21 Nov; `docs/judge_discord.md`, figure `docs/figures/leg_actuator_torque_speed_p50.png`). Step 1 of the 22 Nov plan: evaluate Robust3 1000 under it (no training); a fine-tune on it (Step 2) only if Robust3 1000 is not stable at a 6.5 m/s limit.

- **`scripts/_actuator.py`:** `--leg-curve {linear,measured}` (default `linear`, unchanged). `measured`: hip / thigh / calf motoring limit = the P50 fit `min(38.71, 53.34 − 0.9759·ω − 0.04997·ω²)`, 0 from 24.3 rad/s (knee: torque ×2, speed ÷2); braking (torque against the motion) keeps the plateau (38.71 / 77.42 N·m: no braking data yet; the linear model also brakes at full torque); `--torque-scale` scales it. Wheels keep the linear DC law. `measured_leg_drive_limit()` is the curve itself. Every script that builds `ActuatorModel` gets the option (`eval_scenario_dhav1w.py`, `sim2sim_mujoco_dhav1w.py`, `eval_policy_dhav1w.py`); Deva's sweep passes it after `--`.
- **`scripts/hw_ladder_dhav1w.sh`:** `--leg-curve linear|measured` (default linear), written to `<out>/leg_curve.txt`; `_hw_ladder_summary.py` prints it.
- **`tests/test_measured_leg_curve.py` (new, 4):** plateau / corner 9.9 / zero 24.3, knee mapping, motoring vs braking limits and their sign, torque scale, wheel and the `linear` default unchanged.
- **Checked (cloud CPU):** 4 tests pass; one 100 m flat dash of Robust3 1000 at a 6.5 command (heading hold off), linear vs measured: completed both, 15.85 vs 14.84 s, held 6.98 vs 7.36 m/s (it runs above the 6.5 command, more so with the stronger legs), thigh torque p95 1.00 vs 0.97 of 40 N·m, calf margin −0.053 vs −0.064 rad. One run: no conclusion.
