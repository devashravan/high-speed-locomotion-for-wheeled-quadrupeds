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
