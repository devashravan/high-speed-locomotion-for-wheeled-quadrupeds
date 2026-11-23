# Changes on `hw-clean`

The history of `rith-run` (stride3 -> sprint10 -> Robust3) is in
`docs/history/CHANGES_rith-run.md` and `docs/history/doc_rith-run.md`.

## 1. Clean start for the hardware-ready line (23 Nov 2026)

Branched from `rith-run` (`0dffd14`). Goal: a calm, no-flight gait that tracks
every speed up to the clean speed, with good stance and yaw (plan: project docs
`claude/safe-gait-plan-0-6p5.md`, `claude/gait-maths-23nov.md`).

**Kept**

- `submission/`: Robust3 `model_1000` (7.66 m/s official), the fallback. Checked:
  `final_weights.pt` loads strictly into the current `VelocityEstimatorMLPModel`
  and its export equals `final.pt` (max difference 0.0;
  `tests/test_hw_clean_ports.py::test_submission_matches_current_code`).
- Tasks: xTerra's starter `HighSpeed-Dhav1w-Phase1` and our
  `HighSpeedVelocityEstimator-Dhav1w-Phase1`.
- `rl/`: runner, logging, obs guard, mirror maps, velocity / payload estimator
  actors, CaT and anchored CaT PPO.
- `mdp/`: every term the Robust3 / Robust5 / HW configs used, the starter tasks'
  terms, and a toolbox of posture, stance, energy and tracking terms
  (209 of 277 definitions; `rewards.py` 4569 -> ~3300 lines).
- Evaluation: Deva's scenario sweep (`eval_scenario_dhav1w.*`, `_sweep_summary.py`),
  the hardware-like ladder (`hw_ladder_dhav1w.sh`), `eval_policy`, `sim2sim`,
  `motor_usage`, `stride_diag`, `export_final`, the measured leg curve.

**Removed** (all still on `rith-run`)

- 60 task configs of the speed line (`highspeed_*`, estimator probe, VPIES, `new_env_cfg`).
- `rl/vpies*.py`, `rl/symmetric_ppo.py` and their configs; legacy `xterra_loco/rl`, `xterra_loco/tasks`.
- 68 mdp definitions no kept config or toolbox term reaches; `terrains/stair_hills.py`.
- Secondary evals (leaderboard proxy kept as a helper; hidden gate, course,
  sprint_eval, four_questions, model soups, stall guard, watchers) and one-off
  checks (estimator probe, condim6, payload steer test).
- Tests of removed configs.

**Ported from teammates** (provenance in each module docstring)

| From | What | Where |
|---|---|---|
| Deva (`deva-split-arch`) | `speed_gate(gate_on="legs")`: gait terms gated on the legs' share of the command | `mdp/rewards.py` (backward compatible) |
| Deva | `wheel_contact_slip`, `wheel_stall`, `axle_under_hip`, `axle_track_width` | `mdp/hw_rewards.py` |
| Deva | torque-compensated, window-averaged wheel feed-forward | `rl/wheel_feedforward.py`; `wheel_ff={"compensated": True, ...}` on the velocity-estimator actor (training and TorchScript export) |
| Arpit (`Arpit_MoE`) | `leg_pair_clearance` (now also `axis="x"` for front-rear tyre clearance), `track_bias_avg`, `leg_torque_soft_limit`, `dc_torque_use`, `joint_speed_over_no_load` | `mdp/hw_rewards.py` |
| Arpit | `project_std` after every update (+ wheel / leg caps); mean-action exam envs with zero advantage | `rl/std_unfreeze.py`, `rl/velocity_estimator_ppo.py` (opt-in cfg fields), runner wiring |
| Arpit | `wilson_bounds`, `exam_env_mask` | `mdp/hw_curriculums.py` |
| Arpit | planar trajectory optimisation (CasADi) and the joint-reference generator | `scripts/analysis/sprint_feasibility_to.py`, `make_to_joint_reference.py` |
| Manit (`manit`) | `RampedReferenceCommand` (Phase 6b, rate-limited reward reference), `Phase6VelocityCommand` (per-cell caps, dash lane, jump-scaled settling) | `mdp/hw_commands.py` |
| Manit | `speed_grid_from_tracking`, `speed_grid_with_ceiling` (Phase 6 / 6b grid curriculum) | `mdp/hw_curriculums.py` |

**Docs**

- `docs/history/`: the rith-run log and changes, reviews, the resolved Robust3
  config (`robust3_env_resolved.yaml`, `robust3_terms.md`).
- `docs/research/`: team branches report (22 Nov), the research brief, gait maths (23 Nov).
- Gait maths scripts: `scripts/analysis/gait_math/`.

**Checked** (cloud CPU, mjlab 1.5.3, rsl-rl 5.4.0): every module imports; the two
tasks build; `pytest tests/`; a 2-iteration training run of both tasks; the
TorchScript export with the compensated feed-forward equals the training model.

## 2. Hardware-ready gait line: HwGait Roll / Trot / Skim (23 Nov 2026)

Fresh start toward 0-6.5 m/s with a calm gait (decisions: project doc
`claude/safe-gait-plan-0-6p5.md`). How to train and check: `docs/hw_gait.md`.

**Tasks** (`config/dhav1w/hw_gait_env_cfg.py`, `hw_gait_rl_cfg.py`, registered in `__init__.py`)

| Task | Flat ceiling | Flight allowed |
|---|---|---|
| `xTerra-Mjlab-Velocity-HwGaitRoll-Dhav1w-Phase1` | 3.2 m/s | none (rolling) |
| `xTerra-Mjlab-Velocity-HwGaitTrot-Dhav1w-Phase2` | 4.5 m/s | none |
| `xTerra-Mjlab-Velocity-HwGaitSkim-Dhav1w-Phase3` | 6.5 m/s | diagonal, <= 0.10 s, hop <= 1.5 cm, from 4.5-5.0 m/s |

Built flat on the velocity-estimator starter env, with proven settings copied
from Robust3: evaluator contact with self-collisions on, base-clearance
sensor, payload, pushes, contact softness, latency. Same network in all
stages (12-frame mirror velocity-estimator actor + compensated wheel
feed-forward; CaT PPO with `project_std`), so each stage warm-starts the last.
`deploy.yaml` now carries the stage's trained envelope (`mjlab_writer.twist_envelope`
reads `x_max_by_terrain`): Skim writes vx [-1, 6.5], vy +-0.5, wz +-1.5.

**New mdp**

- `hw_rewards.py`:
  - `robot_airborne_time`;
  - `flight_budget_excess` (airtime allowed by commanded speed band);
  - `body_rise_excess` (never above the default stance height; hop <= 1.5 cm above the ridden height, one EMA update per step);
  - `low_speed_airborne_wheels`.
  - All three excess terms ignore the first 0.5 s, when the robot drops from its spawn height.
- `hw_observations.py`: `hw_cat_delta` = `cat_constraint_delta` + flight budget + body rise.
- `hw_commands.py`:
  - `yaw_envelope`;
  - `HwVelocityCommand` (Phase 6 + yaw envelope with 15 % over-asked samples + lateral fade);
  - `HwReferenceCommand` (ramped reference on all axes, yaw clamped to the envelope).

**Team rule** (CLAUDE.md section 5): the default standing position is never raised.
Default joints untouched; pose command nominal only; `body_rise_excess` charges
any trunk height above the default stance.

**Eval:** `eval_scenario_dhav1w.py` adds a gait report to `metrics.json`:
- `gait_airborne_frac`, `gait_flight_{count,max_s,mean_s}` (no wheel touching, physics resolution, after settle);
- `gait_wheels_down_mean`, `gait_duty_{FL,FR,RL,RR}`;
- `gait_hop_max_m` (height above its 0.5 s rolling mean).

Robust3 1000 on a 40 m flat dash at 7.5 m/s: airborne 49 %, flights 85 / 109 ms
(mean / max), duty 12-13 %, hop 9 mm, height 0.482 m (4 cm above the default stance).

**Checked** (cloud CPU, mjlab 1.5.3):
- `pytest tests/`: 31 passed (new `tests/test_hw_gait_terms.py`).
- Each stage trains for 2 iterations (64 envs). Roll -> Trot -> Skim warm starts load strictly.
- Standing with zero action: flight budget, body rise and CaT are all 0 after the spawn drop.
- `deploy.yaml` limits are as above.
- The Skim JIT export runs in the MuJoCo scenario eval (untrained: rolls 0.72 m/s at a 1.0 command on the feed-forward alone).

**Not yet:**
- training on the measured motor curve;
- a trot joint reference;
- the payload head;
- Wilson-bounded grid exams.

Before stage 2, check the reward breakdown at iteration ~200 on the GPU run.

## 3. HwGait fixes after the first Roll launch (23 Nov 2026)

Audit: project doc `claude/hw-roll-audit-23nov.md`. All three tasks change; restart Roll from scratch.

- `axle_under_hip`: `NOMINAL_AXLE_X` was the axle x relative to the HIP (0.0056 / -0.0842) while the
  term measures from the BASE origin, so the default stance read 0.73 m of drift and the term pulled
  the wheels ~22 cm in under the body. Now `(0.2291, 0.2291, -0.3077, -0.3077)` (Deva's values; FK checked).
- `track_bias_yaw` / `track_bias_y` read `twist_ref` instead of the raw `twist`: an over-asked yaw
  (15 % of samples) was charged ~-2/step for turning only at the safe envelope rate.
- `body_rise_excess` no longer uses the terrain rays (a step or obstacle drop saturated it, in the reward
  and in CaT, on ~35 % of the terrain). Stand-tall part: mean hip-to-axle height of the grounded legs in
  the base frame above `default_height - wheel_radius` (0.3545 m). Hop part: during whole-robot flight,
  trunk world z above its take-off height, past 1.5 cm. New params `sensor_name`, `site_cfg`, `wheel_radius`.
  Tests updated (`tests/test_hw_gait_terms.py`).

## 4. Deva's 114-run scenario sweep back (23 Nov 2026)

`scripts/eval_scenario_dhav1w.sh` runs Deva's original 114 cases again by default: group C is
10 / 15 / 20 / 25 kg x 7 COM shifts (28 runs; the judge's in-spec cap is 10 kg, so
`SWEEP_PAYLOADS=10` gives the 93-run in-spec sweep). Heading hold stays off by default (judge,
16 Nov: no heading control in the hidden sim); `HEADING_HOLD=line` reproduces Deva's driver exactly
(line hold on dashes, heading hold on the braking runs, via `BRAKE_HOLD`). Our gait report in
`eval_scenario_dhav1w.py` is unchanged. Dry runs: 114 / 93 / 114 (line) runs.

`scripts/_sweep_summary.py` marks every run above the judge's 10 kg payload cap **OUT OF SPEC**
(a `spec` column in `summary.csv`, a tag on each row and group, and its own headline line). The
verdict and the exit code count in-spec runs only; out-of-spec results are a margin, never a requirement.

## 5. Judge-gate eval beside Deva's sweep (23 Nov 2026)

`scripts/eval_judge_dhav1w.sh <policy_jit.pt>` (47 runs, all in spec) + `scripts/_judge_report.py`:
every behaviour of the xTerra review meet (23 Nov PDF) as a numeric check, plus tracking, yaw,
stance and posture at every speed and 100 m field dashes.

- S stance: 10 s standing (creep, yaw drift, can stand), a 250 N kick while standing.
- X ladder: 0 -> max vx in 0.5 m/s steps x 4 s (vx error, yaw / vy drift on pure vx, height
  band and swing, roll / pitch, nosedive on every step up, foot force at rolling speeds, CoT),
  backward to min vx.
- Y yaw at 0 / 25 / 50 / 75 / 100 % of max vx inside min(max wz, 2.5 / vx); L vy at vx 0 and 1;
  F yaw at mu 1.2 / 1.5; K 250 N kicks at half speed.
- R 100 m dashes, no heading hold, flat / uneven 5 cm / uneven 10 cm, mu 0.4 / 0.8 / 1.2.
- Placement from forward kinematics of the logged joints on `dhav1w.xml` (base frame): hip
  abduction p95, front / rear axle vs hip, front axles ahead of the COM, track width mean and
  p5, front-rear tyre gap; plus cross-leg clearance, torque p95, calf margin, command-onset jerk.
- Output `judge_report.md` (verdict, table by judge item, tracking tables, placement per run,
  field dashes, every FAIL / WARN) and `judge_checks.csv`; exit 1 on any FAIL. Thresholds are
  ours (the judges named behaviours), listed next to each check; PROVISIONAL ones only WARN.
- Checked: dry run (47 runs from deploy limits); report on synthetic runs with the real model
  (FK reproduces axle-hip 0.0056 / -0.0842 m, track 0.3952 m, tyre gap 0.365 m; a hips-abducted,
  rear-tucked run fails exactly those checks); markdown tables aligned.

Judge report fixes after the first real run (Roll model_1999, 23 Nov):
- 100 m dashes are now graded on heading drift (no heading control in the hidden sim): FAIL
  above 2 m off the line at 100 m or 10 deg peak heading error (WARN 1 m / 5 deg). model_1999's
  uneven 5 cm dashes ended 2-29 m off the line with 14-25 deg and used to pass.
- Command-onset ratio: baseline floored at 10 rad/s^2, so a step from standing (baseline ~0)
  no longer reads 24x.
- Contact force: the p95 at rolling speeds is divided by the same p95 measured standing still
  (calibrates out sim contact spikes and the front-rear load split); m g / 4 only without a
  standing run. Both ratios are in the placement table.

## 6. Comparison videos by point (23 Nov 2026)

`scripts/record_compare_dhav1w.sh <label> <policy_jit.pt>`: 16 videos (MuJoCo eval, own deploy.yaml
top speed, no heading hold, all in spec) grouped by the six points of the Deva 2999 vs Roll 1999
comparison: p1 body height (standing, flat dash), p2 10 kg payload x+7 / y+-7 / corner, p3 leg use
(rolling at 2 m/s, half-speed turn), p4 placement (spin, max-speed turn at the safe wz), p5 heading
drift (uneven 5 cm x 2), p6 stepping (bars / step / blocks 10 cm, stacked worst case). Writes
`videos/compare/<label>/index.md` with one row per video (status, height, tilt, off line, heading,
calf margin, foot force, clearance).

