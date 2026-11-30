"""dhav1w split-head ladder, Phase 4a: the yaw drift fix.

Phase 4's env (:func:`.phase4_env_cfg_split_head.dhav1w_phase4_split_head_env_cfg`)
with the speed caps starting where the donor left them. Train with
:func:`.split_head_yaw_bc_rl_cfg.dhav1w_split_head_yaw_bc_ppo_runner_cfg`
(Phase 4's PPO plus behaviour cloning toward a yaw-corrected teacher),
warm-started from Phase 4 run 2026-11-30_15-51-57, ``model_1000.pt``.

Speed caps start at model_1000's (training, iterations 940-1000, the lowest in
that window): flat 4.8, uneven 4.4, blocks 4.2 m/s. Phase 4 started them at
model_2700's (5.6 / 4.8 / 3.4).
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .phase4_env_cfg_split_head import dhav1w_phase4_split_head_env_cfg

_START_CAPS = {"flat": 4.8, "uneven": 4.4, "blocks": 4.2}  # m/s, model_1000's


def dhav1w_phase4a_split_head_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase4_split_head_env_cfg(play=play)
    if play:
        return cfg

    speed = cfg.curriculum["speed_terrain_levels"]
    speed.params = {**speed.params, "start_cap_by_column": dict(_START_CAPS)}
    return cfg
