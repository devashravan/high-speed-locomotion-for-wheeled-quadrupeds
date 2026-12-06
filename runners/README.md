# Runners: policy architecture and inference

`submission/final.pt` is a **TorchScript** module. It carries its own
architecture and weights and loads with plain PyTorch, no repository code needed:

```python
import torch
policy = torch.jit.load("submission/final.pt", map_location="cpu").eval()
obs = torch.zeros(1, 360)          # 6-frame history, term-major (layout below and in submission/deploy.yaml)
action = policy(obs)               # (1, 16): legs = position targets, wheels = velocity targets
```

`python scripts/export_final.py --check submission/final.pt` prints `TorchScript loads. obs 360 -> action (1, 16)`.

## Where the architecture is defined

| part | file |
|---|---|
| actor: velocity estimator MLP (324 → 256 → 128 → 3) feeding the actor MLP (363 → 512 → 256 → 128 → 16), ELU, mirror-symmetric | `xterra_loco/mjlab/rl/estimator.py` |
| runner (training loop, checkpoint save, TorchScript export of every checkpoint as `model_<N>_jit.pt`) | `xterra_loco/mjlab/rl/runner.py` |
| PPO with the copy (behaviour-cloning) term used in the last stages, `TrackBCPPO` | `xterra_loco/mjlab/rl/joint_bc.py` |
| runner and algorithm settings of each task | `xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py` and the task config files next to it |
| raw training checkpoint of the same iteration (actor, critic, optimizer) | `submission/final_weights.pt` = `checkpoints/68_m38a/model_7595.pt` |

`submission/final.pt` is byte-identical to `model_7595_jit.pt`, the export the m38a training run wrote itself
(`checkpoints/68_m38a/model_7595_jit.pt`).

## Inference loop (50 Hz)

Each control step:

1. Read the command (vx, vy, ωz), gyro, projected gravity, the 16 joint positions (relative to default, wheels
   zeroed) and velocities, and append the last action and the pose command (fixed at nominal).
2. Push this 60-number frame into a 6-frame history.
3. Arrange it **term-major**: each term's 6 frames together, oldest first.
4. Call `policy(obs)`.
5. Send the 16 outputs:
   - legs: target = default + scale × action (hip 0.125, thigh / calf 0.25), tracked by the PD gains in `submission/deploy.yaml`;
   - wheels: speed target = 5.0 × action.

xTerra's driver `scripts/sim2sim_mujoco_dhav1w.py` implements exactly this from `submission/deploy.yaml`.

## Other architectures in this repository

`xterra_loco/mjlab/rl/arch/` holds the other actor architectures the team developed. **None of them is the submitted
policy**: `submission/final.pt` is the estimator + MLP actor above, and nothing outside `arch/` imports this folder.
Each subfolder is a self-contained package (its own runner, logger, deploy writer and velocity estimator; imports point
inside the subfolder), so these files can be imported and built on their own. Their task configs are not included, so
they are not registered as training tasks here. Details: `xterra_loco/mjlab/rl/arch/README.md`.

**`xterra_loco/mjlab/rl/arch/split_arch/`**

| architecture | file | in brief | PPO class (file) | runner class (`runner.py`) |
|---|---|---|---|---|
| VPIES | `vpies.py` | dual-timescale history encoders (short MLP, long causal Conv1d) and a velocity estimator in front of an MLP head; the VPIES design without its variational scaffold | `VpiesPPO` (`vpies_ppo.py`) | `XTerraVpiesRunner` |
| wheel feed-forward VPIES | `wheel_ff_vpies.py` | VPIES plus a skid-steer wheel speed target computed from the command; the head's wheel outputs are residuals on it | `VpiesPPO` (`vpies_ppo.py`) | `XTerraVpiesRunner` |
| split VPIES | `split_vpies.py` | separate leg and wheel heads, each with its own encoders and estimator; the forward command is split into the part the wheels can carry and the part the legs must add | `SplitVpiesPPO` (`split_vpies_ppo.py`) | `XTerraSplitVpiesRunner` |
| split head | `split_head.py` | lighter successor of split VPIES: no encoders, a leg estimator, a leg head and a wheel head on short flat histories | `SplitHeadPPO` (`split_head_ppo.py`); copy training toward a yaw-corrected teacher: `YawBcSplitHeadPPO` (`yaw_bc_ppo.py`, `yaw_teacher.py`) | `XTerraSplitHeadRunner` |

Shared: `velocity_estimator.py` / `velocity_estimator_ppo.py` (estimator actor, runner `XTerraVelocityEstimatorRunner`),
`config.py` (actor and PPO configs), `deploy_writer.py`, `logging.py`, `obs_guard.py`.

**`xterra_loco/mjlab/rl/arch/moe/`**

| architecture | file | in brief | PPO class (file) | runner class (`runner.py`) |
|---|---|---|---|---|
| mixture of experts | `moe.py` | the mean head is a gate plus N full-action experts (top-k routing, load-balancing loss); critic and action distribution are the stock ones | `MoePPO` (`moe_ppo.py`), then `MoeRoutePPO` (`moe_route_ppo.py`: speed-supervised gate, expert copy, mirror loss), `MoeStdSchedulePPO` (`moe_std_schedule_ppo.py`: staged noise caps and entropy), `MoeWheelMeanPPO` (`moe_wheel_mean_ppo.py`: penalty on wheel means beyond the executable range) | `XTerraMoeRunner` |
| MoE with a longer history | `history_widen.py` | function-preserving widening of a MoE checkpoint to a longer actor history | as above | `XTerraMoeHistoryRunner` |

Shared: that branch's own `vpies.py` / `vpies_ppo.py`, `velocity_estimator.py` / `velocity_estimator_ppo.py`,
`config.py`, `deploy_writer.py`, `logging.py`, `obs_guard.py`.

**`xterra_loco/mjlab/rl/arch/phase_models/`**

| model | file | in brief |
|---|---|---|
| phase 10 | `phase10_model.py` | the phase-8 actor made exactly left / right mirror-equivariant by averaging it with its mirror image |
| phase 16b | `phase16b_model.py` | the phase-10 mirror actor with a hard wheel-speed cap inside the policy |
| phase 16c | `phase16c_model.py` | wheel targets capped by the commanded speed, so the robot walks with its legs at low speed and rolls only to gain speed (`WalkPPO`) |
| phase 16d | `phase16d_model.py` | the phase-16c walking actor with a looser, direction-aware wheel cap |
| phase 16h | `phase16h_model.py` | an estimator + MLP actor with a mirror average and a wheel cap, trained with a teacher anchor (`AnchorPPO`) |
| phase 16j | `phase16j_model.py` | `DualAnchorPPO`: copy training toward two frozen teachers, each used only where it is good |

These build on `phase7b_model.py` (adaptive model with a gait-clock input; constants in `mdp_phase7b.py`),
`phase7_adaptive.py` (single-stage adaptive policy, `AdaptivePPO`), `teacher_student.py` (privileged teacher, blind
student) and `symmetry.py`, with that branch's own `estimator.py`.
