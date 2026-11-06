# p3_s5b / model_9799 — sprint lane, 100 m in 22.4 s

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3` at `XT_STAGE=5` (sprint
version, commit a282371), run `2026-11-06_03-52-39_p3_s5bb` on the vitallab2
cluster, resumed from `p3_s4/model_8400`-era weights and trained to 9799
(2048 envs). Candidate to replace `submission/` (model_7299).

| File | What it is |
|---|---|
| `model_9799.pt` | rsl_rl checkpoint, iteration 9799 |
| `model_9799_jit.pt` | TorchScript export, 360 -> 16, mirror-checked |
| `final.pt` | byte-identical copy of the jit export, named for `submission/` |
| `deploy.yaml` | same as the submitted one except `lin_vel_x: [-1.0, 5.0]` |
| `agent.yaml` | runner cfg for `export_final.py --check` (mirror: true) |
| `params/` | agent / deploy / env yaml it trained under |

## Measured (noise-free sim2sim, flat `scene_flat.xml`)

| Command 5 m/s | model_9799 | model_7299 (submitted) |
|---|---|---|
| 100 m dash | 22.44 s, drift -0.2 m | 28.90 s, drift 56 m sideways |
| 100 m dash, 10 kg | 22.68 s | — |
| steady speed, 0 kg | 4.55-4.65 m/s (wheels ~37 rad/s, axles lift 1/3 of the time) | 3.5 m/s |
| 250 N side push at 5 m/s | ok, 3-9 m drift | — |

Test suite (`scripts/test_suite_dhav1w.py`): all PS-envelope scenarios pass
with 0 and 10 kg. Fails: 10 cm stairs with 10 kg, 2 m drop (all models),
10 kg obstacle course at the 60 cm drop (same as 7299/7800). Turning with
10 kg is weaker (0.44 vs 0.6 rad/s commanded).
