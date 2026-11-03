# p2_run5 / model_3500 — current best policy

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase2` (our task: xTerra's
`...-Phase1` recipe plus the velocity estimator and the reworked curricula),
trained with the code at commit `acb50e1` on branch `soumil`.

| File | What it is |
|---|---|
| `model_3500.pt` | rsl_rl checkpoint, iteration 3500 (actor 360+3 -> 512-256-128 -> 16, ELU, + velocity estimator 324 -> 256-128 -> 3) |
| `params/deploy.yaml` | obs/action/gain contract, including the `estimator` block |
| `params/agent.yaml` | runner config (activation, model classes) |
| `params/env.yaml` | full env config it trained under |
| `events.out.tfevents.*` | TensorBoard log of the run (iterations 900-3500) |
| `test_suite/default/` | sim2sim suite: flat, turn, push, bumps, stairs, drops, each with/without 10 kg |
| `test_suite/speed_sweep/` | same scenarios at 2 / 3 / 4 m/s commands |

Videos of the test runs are not in git (too large); regenerate them with
`scripts/test_suite_dhav1w.py -p runs/p2_run5/model_3500.pt`.

## Measured (noise-free sim2sim)

- Top speed ~3.55 m/s flat (3.64 m/s with 10 kg); 3.0 m/s tracked to ~4%.
- Turns ~0.5-0.6 rad/s at 2-4 m/s without payload; **does not turn at
  4 m/s with 10 kg**.
- Survives a 250 N x 0.1 s side push at 2-4 m/s, with and without 10 kg.
- Bumps up to 10 cm and drops up to 30 cm OK (30 cm at 4 m/s + 10 kg fell).
- **Cannot climb 8-10 cm steps; no sideways motion.**
- Overshoots low commands (2.0 -> ~2.3 m/s).

## Use

```powershell
.\.venv\Scripts\python.exe scripts\sim2sim_mujoco_dhav1w.py -m xterra_loco\mjlab\assets\dhav1w\xmls\scene_flat.xml -p runs\p2_run5\model_3500.pt --cmd-vel 3.0 0 0 --duration 15 --viewer
.\.venv\Scripts\python.exe scripts\mjlab\play.py xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase2 --checkpoint-file runs\p2_run5\model_3500.pt --num-envs 1 --viewer native
```

Not yet copied to `submission/`: the evaluator must be able to load the
custom estimator model (`xterra_loco/mjlab/rl/estimator.py`) first.
