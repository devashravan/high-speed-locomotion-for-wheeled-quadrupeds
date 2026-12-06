# Other policy architectures

Architectures developed on other team branches, copied here so the code is in one place. **None of them is used by the
submitted policy**: `submission/final.pt`, its training (`train/stages/68_m38a.env`) and every stage in
`train/LINEAGE.md` run on `xterra_loco/mjlab/rl/` outside this folder, and nothing outside this folder imports it.

Each subfolder is a self-contained package: the architecture files plus every `rl/` module they import (including that
branch's own runner, logger, deploy writer and velocity estimator, which differ from the versions used by the
submitted policy), with imports pointed at the subfolder. File contents are the branch versions unchanged apart from
those import lines and two comments that credited a person. Task and environment configs of these branches are not
included, so the architectures can be imported and inspected but are not registered as training tasks here.

| subfolder | source (branch, commit) | architectures |
|---|---|---|
| `split_arch/` | `vel-est-split-arch`, 6fe3ef0 | VPIES actor (`vpies.py`, `vpies_ppo.py`), wheel feed-forward VPIES (`wheel_ff_vpies.py`), split VPIES (`split_vpies.py`, `split_vpies_ppo.py`), split leg / wheel head (`split_head.py`, `split_head_ppo.py`), yaw-teacher copy training on the split head (`yaw_bc_ppo.py`, `yaw_teacher.py`) |
| `moe/` | the MoE branch, 0d701e7 | mixture-of-experts actor (`moe.py`) and its PPO chain: `moe_ppo.py` -> `moe_route_ppo.py` -> `moe_std_schedule_ppo.py` -> `moe_wheel_mean_ppo.py`; longer-history variant (`history_widen.py`) |
| `phase_models/` | the phase-model branch, 0fece98 | the models after phase 8: `phase10_model.py`, `phase16b_model.py`, `phase16c_model.py`, `phase16d_model.py`, `phase16h_model.py`, `phase16j_model.py`, with the files they build on (`phase7b_model.py`, `phase7_adaptive.py`, `teacher_student.py`, `symmetry.py`, that branch's `estimator.py`, and the four phase-7b gait constants in `mdp_phase7b.py`) |

Supporting files per subfolder: `velocity_estimator.py`, `velocity_estimator_ppo.py`, `config.py` (actor and PPO
configs), `runner.py`, `logging.py`, `obs_guard.py`, `deploy_writer.py` (split_arch and moe); `estimator.py`,
`mdp_phase7b.py` (phase_models).
