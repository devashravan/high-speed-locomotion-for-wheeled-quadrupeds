# Code state of the ww1 run (4 Dec)

`files/` is the overlay copied onto the training machine's tree before ww1 was launched (own-fast `ww1.tar`):
`wheel_bc.py` (WheelTrackBCPPO), the Phase4-WheelW env / rl configs, and the `domain_randomization.py`,
`observations.py` and task `__init__.py` they were used with. The training tree of this repository now carries the
parts ww1 needs on top of the m36b tree (`wheel_bc.py`, `phase4_wheelw_*_cfg.py`, `wheel_joint_damping` /
`wheel_max_speed`, `wheel_obs_scale`, the Phase4-WheelW registration); the other changes in those three files are
own-fast's and were not used by any stage of this chain.

`tools/`: how the stage file was made from m22's (`make_stage.sh`), the wheel-view teacher wrapper (`wheelobs.py`) and
related checks. The run's own `env.yaml` / `agent.yaml` next to this folder are the authoritative configs.
