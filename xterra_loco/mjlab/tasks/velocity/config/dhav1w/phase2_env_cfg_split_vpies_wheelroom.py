"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "wheel room" (Exp A7): A6
(legwork) unchanged, with the curriculum starting where the A6 resumed run
stands. The stage's change is in the actor: train with
:func:`.split_vpies_wheelroom_rl_cfg.dhav1w_split_vpies_wheelroom_ppo_runner_cfg`
(wheel target soft limit 38 / 40 -> 40 / 42 rad/s, see its docstring),
warm-started from A6 run 2026-11-24_16-48-44_a6_legwork_resume ``model_1100.pt``.

Builds on :func:`.phase2_env_cfg_split_vpies_legwork.dhav1w_phase2_split_vpies_legwork_env_cfg`.
Rewards, terminations, events, commands and terrain are A6's.

Changes against A6
  1. Curriculum start caps at the resumed run's caps around model_1100
     (TensorBoard): flat 5.9, uneven 5.2, blocks 2.0, hurdles 2.5 m/s.

Watch (eval_policy wheel stats against model_1100): front wheel speed up
~2 rad/s from ~34.7 and front stance slip from -0.2 towards 0 without turning
positive; body speed at 5.8-6.6 m/s commands against ~5.83; mid-command
overspeed (model_1100: 4.74 at 4.5, 5.17 at 5.0); front wheel grounded
fraction (~0.16-0.24 at 5.8-6.0).
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .phase2_env_cfg_split_vpies_legwork import dhav1w_phase2_split_vpies_legwork_env_cfg

# ---- 1. curriculum starting point ----
_START_CAPS = {"flat": 5.9, "uneven": 5.2, "blocks": 2.0, "hurdles": 2.5}  # m/s


def dhav1w_phase2_split_vpies_wheelroom_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_legwork_env_cfg(play=play)

    # ================= 1. start where model_1100 is =================
    if not play:
        speed = cfg.curriculum["speed_terrain_levels"].params
        speed["start_cap_by_column"] = dict(_START_CAPS)

    return cfg
