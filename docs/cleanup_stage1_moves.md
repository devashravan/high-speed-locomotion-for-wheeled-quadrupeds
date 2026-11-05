# Branch cleanup, Stage 1: velocity-estimator RL config

Source: branch `soumil_old` (7b6ec48). Target: branch `soumil`, started from
`main` (0fff851). Layout follows CLAUDE.md sections 3 and 4.2 and main's VPIES
files (`rl/vpies.py`, `rl/vpies_ppo.py`, `rl/config.py`, `vpies_rl_cfg.py`,
`vpies_env_cfg.py`).

## Deleted

Nothing.

## Moved / copied (code verbatim; only names and wiring changed)

| What | From (`soumil_old`) | To (`soumil`) |
|---|---|---|
| model, export wrapper, `ACTOR_TERMS`, mirror maps, wheel feed-forward | `xterra_loco/mjlab/rl/estimator.py` | `xterra_loco/mjlab/rl/velocity_estimator.py` |
| `EstimatorMLPModel` | `rl/estimator.py` | `VelocityEstimatorMLPModel` in `rl/velocity_estimator.py` |
| `_ExportEstimatorModel` | `rl/estimator.py` | `_ExportVelocityEstimatorModel` in `rl/velocity_estimator.py` |
| `EstimatorPPO` | `rl/estimator.py` | `VelocityEstimatorPPO` in new `rl/velocity_estimator_ppo.py` |
| `EstimatorModelCfg` | `config/dhav1w/rl_cfg.py` | `VelocityEstimatorModelCfg` in `rl/config.py` |
| `EstimatorPpoAlgorithmCfg` | `config/dhav1w/rl_cfg.py` | `VelocityEstimatorPpoCfg` in `rl/config.py` |
| non-finite obs guard | `rl/obs_guard.py` | `rl/obs_guard.py` (unchanged) |
| `_check_estimator_layout`, `_terrain_state`, `_restore_terrain`, `_export_jit`, obs-guard wrap, no re-save after resume | inside `XTerraOnPolicyRunner` (`rl/runner.py`) | new `XTerraVelocityEstimatorRunner` in `rl/runner.py`; main's base runner untouched |
| `estimator_target` obs group | `config/dhav1w/phase2_env_cfg.py` | new `config/dhav1w/velocity_estimator_env_cfg.py` (Phase1 high-speed env + this group only) |
| actor/algorithm swap, `load_checkpoint` pattern | `dhav1w_phase2_ppo_runner_cfg` in `config/dhav1w/rl_cfg.py` | `dhav1w_velocity_estimator_ppo_runner_cfg` + `Dhav1wVelocityEstimatorRunner` in new `config/dhav1w/velocity_estimator_rl_cfg.py` |
| task registration | — | `xTerra-Mjlab-Velocity-HighSpeedVelocityEstimator-Dhav1w-Phase1` in `config/dhav1w/__init__.py` |

## Names kept on purpose (old checkpoints load into the new classes)

Attribute `estimator`, buffers `wheel_ff_alpha` / `mirror_*`, config fields
`estimator_hidden_dims`, `estimator_activation`, `estimator_target_group`,
`estimator_learning_rate`, `wheel_ff`, `mirror`, obs group `estimator_target`,
checkpoint key `estimator_optimizer_state_dict`, loss log key `estimator`.

## Not changed from main

`rl_cfg.py`, `env_cfgs.py`, `phase1_env_cfg.py`, `phase1_highspeed_env_cfg.py`,
`mdp/`, `terrains/`, VPIES files, `rl/logging.py`, `scripts/`, `deploy/`.
Main's base runner still stops the run if `deploy.yaml` cannot be written
(`soumil_old` only warned).

## Left for Stage 2 (still only on `soumil_old`)

`phase2_env_cfg.py`, `phase3_env_cfg.py`, our `mdp/` changes,
`terrains/stair_hills.py`, Phase2/Phase3 RL settings (entropy, std caps,
mirror, wheel feed-forward per stage), `train.py --resume_from`, sim2sim's
estimator rebuild, `export_policy_jit.py`, `mirror_policy.py`, `top_speed.py`,
test-suite and eval scripts, `runs/`, `reports/`, `research_notes/`,
`CHANGES.md`, `submission/` (its `agent.yaml` still names
`xterra_loco.mjlab.rl.estimator:EstimatorMLPModel`; `final.pt` is TorchScript
and needs no class).

## Verification

- Three tasks register (Phase1, VPIES, velocity estimator); Phase1's runner cfg
  unchanged (`load_checkpoint` `model_.*.pt`, `MLPModel`).
- Old vs new class on model_7299, model_7800 (mirror on) and model_3500:
  max |difference| 0.0 for the training forward and the TorchScript export;
  the new export of model_7299 equals `submission/final.pt` exactly.
