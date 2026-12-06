# Tiger @7496 (6 Dec 2026): the submitted policy

m36b @6997 (`runs/m36b_6997/`) trained for another 500 PPO updates. The training targeted a payload at a corner or to
one side, combined with a side push toward the load. It is deployed with the wheel limit at 35 rad/s.
- Task: `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Tiger`.
- Launcher: `scripts/rl_ownfast/tiger_train.sh`.
- Plan: `plans/rl_ownfast/50_tiger.md`.
- Comparison with m36b: `submission/CHANGES.md`.

Files
- `model_7496_jit.pt`: TorchScript policy, 360 → 16 (the file to evaluate). Also `submission/final.pt`.
  md5 6b218cb006ca452971221401f9c10b8d
- `model_7496.pt`: training checkpoint, also `submission/final_weights.pt`. md5 6c7dc6edcd08eb2e98e1e39f78ef9c2b
- `params/`: from the training run.
  - `env.yaml` and `agent.yaml`, as written by the trainer.
  - `deploy.yaml`: m36b's deploy contract with the wheel limit set to 35 rad/s (`runs/m36b_6997/deploy_w35.yaml`). It
    is identical to `submission/deploy.yaml`, and every evaluation in this folder used it.
  - `deploy_written_by_training.yaml`: the contract as the trainer wrote it. It differs from `deploy.yaml` in three
    ways:
    - the training-config leg motor values: 40 / 80 N·m and 19.0 / 9.5 rad/s;
    - the wheel limit of 45;
    - the forward command range at the curriculum's 4.25 m/s.

    It is identical to m36b's own trainer-written file.

Team evaluator, `deploy.yaml` (in brackets: m36b at 35 rad/s):
- robustness battery 147 / 150 (143);
- pushes 23 / 23 (20);
- payload 21 / 21 (21);
- speed ladder 42 / 44 (40);
- flat 100 m 18.25 s (18.31), held 6.18 m/s;
- 25 field grounds 538.2 s (542.1).

Screened checkpoints, robustness battery:

| Checkpoint | Battery | Falls | Pushes lost |
|---|---|---|---|
| 7100 | 146 | 1 | 3 |
| 7200 | 145 | 1 | 2 |
| 7300 | 145 | 2 | 2 |
| 7400 | 143 | 2 | 3 |
| **7496** | **147** | **1** | **0** |
