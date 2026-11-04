# p3_s1d / model_4299 — submitted policy

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3` at `XT_STAGE=1`
(Phase2's estimator actor + Stage 1 of the Phase3 changes: CoT energy term,
directional-progress cap, sideways-only wheel slip, PS-envelope pushes and
payload COM, honest speed gate), warm-started from `runs/p2_run5/model_3500`
and trained 3500 -> 4299 over the `p3_s1`..`p3_s1d` resumes (the laptop
crashed between them; `--resume_from` continued the same run each time).

| File | What it is |
|---|---|
| `model_4299.pt` | rsl_rl checkpoint, iteration 4299 (actor 360+3 -> 512-256-128 -> 16, ELU, + velocity estimator 324 -> 256-128 -> 3) |
| `params/deploy.yaml` | obs/action/gain contract (xTerra's schema, nothing added) |
| `params/agent.yaml` | runner config (activation, model classes) |
| `params/env.yaml` | full env config it trained under |
| `test_suite/` | sim2sim suite: flat, turn, push, bumps, 10 cm step, stairs, drops, each with/without 10 kg |

`submission/final.pt` is the TorchScript export of this checkpoint
(`scripts/export_policy_jit.py runs/p3_s1d/model_4299.pt --submission`);
`submission/deploy.yaml` and `agent.yaml` are copies of `params/`.

## Measured (noise-free sim2sim, `test_suite/summary.md`)

- 3.0 m/s command: 2.95 m/s (2.92 with 10 kg), CoT 0.45 (0.35 with 10 kg);
  no overshoot at 2 m/s (2.01 / 2.10).
- Turns 0.5 rad/s at 2 m/s (0.44 with 10 kg).
- Survives a 250 N x 0.1 s side push at 2 m/s with and without 10 kg.
- 6 and 10 cm bump fields, a single 10 cm step (0.91 m/s; 0.69 m/s with
  10 kg), 10 and 30 cm drops: all passed, no falls.
- 8 / 10 cm stairs: does not fall but stalls at the first riser
  (0.1-0.2 m/s). A 2 m drop falls (by design, out of envelope).

## Use

```powershell
.\.venv\Scripts\python.exe scripts\sim2sim_mujoco_dhav1w.py -m xterra_loco\mjlab\assets\dhav1w\xmls\scene_flat.xml -p runs\p3_s1d\model_4299.pt --cmd-vel 3.0 0 0 --duration 15 --viewer
.\.venv\Scripts\python.exe scripts\test_suite_dhav1w.py -p runs\p3_s1d\model_4299.pt
```
