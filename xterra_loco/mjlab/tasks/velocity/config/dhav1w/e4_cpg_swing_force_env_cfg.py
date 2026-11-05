"""E4: E3 + CPG-gated unwanted swing contact.

Builds on :func:`.e3_cpg_clearance_env_cfg.dhav1w_cpg_clearance_env_cfg`.
Adds ``cpg_swing_contact_force`` = -w * sum_i (1 - C_i) * (|F_i| / F_ref)^2,
with F from ``wheels_ground_contact`` and F_ref the nominal weight per wheel.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .e2_cpg_critic_env_cfg import CPG_COMMAND
from .e3_cpg_clearance_env_cfg import dhav1w_cpg_clearance_env_cfg
from .new_env_cfg import _ROBOT_MASS_KG

SWING_FORCE_WEIGHT = -0.2


def dhav1w_cpg_swing_force_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_cpg_clearance_env_cfg(play=play)
    cfg.rewards["cpg_swing_contact_force"] = RewardTermCfg(
        func=xr.cpg_swing_contact_force,
        weight=SWING_FORCE_WEIGHT,
        params={
            "command_name": CPG_COMMAND,
            "sensor_name": "wheels_ground_contact",
            "mass_kg": _ROBOT_MASS_KG,
        },
    )
    return cfg
