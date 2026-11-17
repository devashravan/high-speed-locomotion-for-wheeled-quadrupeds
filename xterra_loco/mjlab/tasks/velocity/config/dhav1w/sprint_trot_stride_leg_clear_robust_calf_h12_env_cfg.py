"""SprintTrotStrideLegClearRobustCalf: LegClearRobust with the calf taken off
its speed limit, so the stride can get faster past 5.6 m/s. Trained side by
side with LegClearRobust from model_35900: any difference comes from these two
terms.

Why (``torque_speed_probe.py`` on model_35900, flat, no payload, 6.5 m/s
command, 5.63 m/s reached; per leg, stance / swing medians):

- The calf is the binding joint. Front legs: the thigh sweeps 0.66 rad in a
  0.10 s stance while the knee flexes and re-extends 0.45 rad with ~0 net
  and braking power (-5 to -10 W), i.e. it holds the body height. Rear legs:
  the knee pushes (+0.33 rad, +40 W) and folds back 0.72 rad in a 0.12 s swing
  at 8.4 rad/s, 88 % of the 9.52 rad/s no-load speed. The thighs run 3.8-6.6
  rad/s of 19. The wheels already roll near their 3.44 m/s limit, so 6.5 m/s
  needs ~40 % more sweep: ~10-12 rad/s of calf on this gait.
- ``calf_speed_soft_limit``: calf speed above 85 % of no-load costs, from a
  4.2 -> 5.0 m/s command on. Work moves to the thighs (2x speed headroom);
  the calf also keeps DC-curve torque for landings and pushes.
- ``lin_vel_z``: relaxed by a further 0.3 (to 0.2 of its weight) from a 5.0
  -> 5.5 m/s command. With the knee held, a 0.24 m stroke on a ~0.42 m leg
  bobs the hip ~1.7 cm; the vertical-velocity penalty, not the height
  reward, is what pays the front knees to cancel it.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import KNEE_NO_LOAD_SPEED
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stride_leg_clear_robust_h12_env_cfg import dhav1w_sprint_trot_stride_leg_clear_robust_h12_env_cfg

CALF_SPEED_WEIGHT = -2.0
CALF_SPEED_SOFT = 0.85  # of KNEE_NO_LOAD_SPEED (9.52 rad/s)
CALF_SPEED_V = (4.2, 5.0)  # [m/s] commanded vx gate
LIN_VEL_Z_SPRINT_RELAX = 0.3  # on top of the 0.5 from 3.2 -> 4.2 m/s
LIN_VEL_Z_SPRINT_V = (5.0, 5.5)  # [m/s]


def dhav1w_sprint_trot_stride_leg_clear_robust_calf_h12_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """LegClearRobust + calf speed soft limit + vertical-velocity relax at sprint."""
    cfg = dhav1w_sprint_trot_stride_leg_clear_robust_h12_env_cfg(play=play)
    R = cfg.rewards
    R["calf_speed_soft_limit"] = RewardTermCfg(
        func=xr.calf_speed_soft_limit, weight=CALF_SPEED_WEIGHT,
        params={"no_load_speed": KNEE_NO_LOAD_SPEED, "soft_limit": CALF_SPEED_SOFT, "command_name": "twist",
                "v0": CALF_SPEED_V[0], "v1": CALF_SPEED_V[1],
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_calf_joint",))},
    )
    z = R["lin_vel_z"]
    if z.func is not xr.speed_relaxed:
        raise ValueError(f"lin_vel_z is expected to be speed_relaxed, got {z.func}")
    z.func = xr.speed_relaxed_two_stage
    z.params = {**z.params, "_v2": LIN_VEL_Z_SPRINT_V[0], "_v3": LIN_VEL_Z_SPRINT_V[1],
                "_relax2": LIN_VEL_Z_SPRINT_RELAX}
    return cfg
