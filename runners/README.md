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
