"""E5 / E5s: E4 + CPG-gated stance slip of the TRUE contact patch.

Builds on :func:`.e4_cpg_swing_force_env_cfg.dhav1w_cpg_swing_force_env_cfg`.
Adds ``cpg_stance_patch_slip`` = -w * sum_i C_i * found_i * |v_patch,xy|^2
with v_patch = v_axle + omega_wheel x (-R z), i.e. the axle-site velocity plus
the wheel body's world angular velocity. The existing lateral ``wheel_slip``
term is left as it is.

E5s is E5 with the CPG gait scheduled from the commanded speed (drive below
3 m/s, trot above with the frequency rising up to 6 m/s) instead of Table I
sampling.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w import DHAV1W_WHEEL_RADIUS
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .e2_cpg_critic_env_cfg import CPG_COMMAND
from .e4_cpg_swing_force_env_cfg import dhav1w_cpg_swing_force_env_cfg
from .env_cfgs import AXLE_SITES

PATCH_SLIP_WEIGHT = -0.1
_LEGS = ("FL", "FR", "RL", "RR")


def dhav1w_cpg_patch_slip_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_cpg_swing_force_env_cfg(play=play)
    cfg.rewards["cpg_stance_patch_slip"] = RewardTermCfg(
        func=xr.cpg_stance_patch_slip,
        weight=PATCH_SLIP_WEIGHT,
        params={
            "command_name": CPG_COMMAND,
            "sensor_name": "wheels_ground_contact",
            "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
            "wheel_body_cfg": SceneEntityCfg(
                "robot", body_names=tuple(f"{leg}_wheel" for leg in _LEGS), preserve_order=True
            ),
            "wheel_radius": DHAV1W_WHEEL_RADIUS,
        },
    )
    return cfg


def dhav1w_cpg_scheduled_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_cpg_patch_slip_env_cfg(play=play)
    cfg.commands[CPG_COMMAND].gait_mode = "speed_scheduled"
    return cfg
