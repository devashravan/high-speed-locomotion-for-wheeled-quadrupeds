"""E3: E2 + CPG-gated swing clearance.

Builds on :func:`.e2_cpg_critic_env_cfg.dhav1w_cpg_critic_env_cfg`. Adds
``cpg_swing_clearance`` = -w * sum_i (1 - C_i) * relu(z_des - z_i)^2, with z_i
the wheel's lowest point above the terrain under it. No existing reward weight
changes.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.assets.dhav1w import DHAV1W_WHEEL_RADIUS
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .e2_cpg_critic_env_cfg import CPG_COMMAND, dhav1w_cpg_critic_env_cfg

SWING_CLEARANCE_WEIGHT = -20.0
SWING_Z_DES = 0.06


def dhav1w_cpg_clearance_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_cpg_critic_env_cfg(play=play)
    cfg.rewards["cpg_swing_clearance"] = RewardTermCfg(
        func=xr.cpg_swing_clearance,
        weight=SWING_CLEARANCE_WEIGHT,
        params={
            "command_name": CPG_COMMAND,
            "height_sensor_name": "foot_terrain_patch",
            "z_des": SWING_Z_DES,
            "wheel_radius": DHAV1W_WHEEL_RADIUS,
        },
    )
    return cfg
