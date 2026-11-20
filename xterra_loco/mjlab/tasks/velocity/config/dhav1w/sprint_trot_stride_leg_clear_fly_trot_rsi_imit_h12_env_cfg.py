"""SprintTrotStrideLegClearFlyTrotRsiImit: Rsi with the imitation reward given
DeepMimic's share of the sprint reward.

Why: on the Rsi run, 38600 and 39400 started ON the speed-capped flying trot
(flat, no randomisation, cmd 5.3-7.2 m/s) both leave it within ~1 s and settle
at their own 0.28 s stride: 39400 holds 5.6-5.7 m/s at a 6.2 command and ~5.1
at 6.9-7.2, with the joint pose kernel at 0.34 of its maximum (38600: 4.2-5.4,
0.24). The states that earn the speed pay are reached and then given up, so the
pull toward the gait is too weak: the pose reward pays at most 4 /s against
~7.6 /s of speed pay (directional_progress 4.7, sprint_speed 1.8, tracking),
and 0.34 x 4 = 1.4 /s in practice.

DeepMimic (Peng et al. 2018, Sec. 5, eq. 4-5): imitation 0.7 / task 0.3 of the
reward; within imitation, pose 0.65, joint velocity 0.1, end effectors 0.15,
centre of mass 0.1.

Changes vs Rsi (``sprint_trot_stride_leg_clear_fly_trot_rsi_h12_env_cfg``):

* ``sprint_joint_ref`` weight 4 -> 12: the full gait earns 12 /s, ~1.6x the
  speed pay, so imitation is ~0.6-0.7 of the sprint reward as in DeepMimic.
* New ``sprint_trunk_ref`` (:func:`mdp.sprint_trunk_ref_to`, weight 4, flat
  only): trunk height and pitch along the reference stride (``BASE`` rows 0-1),
  DeepMimic's root / centre-of-mass term. The reference trunk is 0.41-0.52 m
  high and 0-8.5 deg nose-UP; ``sprint_pitch`` keeps pulling toward the stride
  mean on all terrains. std 6 deg / 5 cm: on reference starts with 39400 the
  kernel is 0.62-1.0 at step 1 and falls to ~0.05 within 1 s at 3 deg / 3 cm,
  because the policy leans ~+4 deg nose-down against the reference's 2-7 deg
  nose-up: 6-10 deg off, where a 3 deg kernel has no slope left
  (exp(-(8/3)^2) = 0.001; at 6 deg, 0.17).
* New ``sprint_hip_ref`` (:func:`mdp.sprint_joint_level`, weight 4, std
  0.1 rad, same gate and terrains as ``sprint_joint_ref``): the hips at 0 as in
  the (planar) trajectory optimisation, completing the pose term over all 12
  leg joints. In the sim2sim flat dash every checkpoint since 35900 turns the
  REAR hips ~11 deg inward (39300: RL -10.9, RR +11.5 deg, front -0.3 / -0.4;
  38600 -10.7 / +9.0; 35900 -13.8 / +13.3), narrowing the rear track to
  0.12-0.13 m half-width (default 0.1975) while paying ``stance_width``
  (-0.4, floor 0.17 m) ~0.7 /s and ``joint_deviation_hip`` 0.04 /s for it.
  At 11 deg the kernel is 0.03 per rear hip, so straightening both earns
  ~1.9 /s.

Same gate (commanded vx 4.5 -> 5.5 m/s), RSI, speed pay and everything else as
Rsi. Rewards only: actor observations, actions, network and deploy contract
unchanged, so the Rsi run's checkpoints resume.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity import mdp

from . import to_rsi_reference as ref
from .sprint_trot_stride_leg_clear_fly_trot_rsi_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_h12_env_cfg,
)

JOINT_REF_WEIGHT = 12.0
TRUNK_REF_WEIGHT = 4.0
TRUNK_REF_STD_PITCH = math.radians(6.0)  # [rad]
TRUNK_REF_STD_HEIGHT = 0.05  # [m]
HIP_REF_WEIGHT = 4.0
HIP_REF_STD = 0.1  # [rad]


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_h12_env_cfg(play=play)
    R = cfg.rewards
    jr = R["sprint_joint_ref"]
    jr.weight = JOINT_REF_WEIGHT
    p = jr.params
    R["sprint_trunk_ref"] = RewardTermCfg(
        func=mdp.sprint_trunk_ref_to, weight=TRUNK_REF_WEIGHT,
        params={
            "sensor_name": p["sensor_name"], "site_cfg": p["site_cfg"], "command_name": p["command_name"],
            "v_grid": ref.V_GRID, "kg_grid": ref.KG_GRID, "base_ref": ref.BASE, "period_grid": ref.PERIOD,
            "std_pitch": TRUNK_REF_STD_PITCH, "std_height": TRUNK_REF_STD_HEIGHT,
            "v0": p["v0"], "v1": p["v1"], "terrains": ("flat",), "payload_event": p["payload_event"],
        },
    )
    R["sprint_hip_ref"] = RewardTermCfg(
        func=mdp.sprint_joint_level, weight=HIP_REF_WEIGHT,
        params={
            "command_name": p["command_name"], "target": 0.0, "std": HIP_REF_STD,
            "asset_cfg": SceneEntityCfg("robot", joint_names=tuple(f"{leg}_hip_joint" for leg in ("FL", "FR", "RL", "RR")),
                                        preserve_order=True),
            "v0": p["v0"], "v1": p["v1"], "terrains": p["terrains"],
        },
    )
    return cfg
