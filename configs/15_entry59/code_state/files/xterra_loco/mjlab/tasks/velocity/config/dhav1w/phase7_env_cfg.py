"""Long straight terrain runs with a training-only, measured action reference."""

from dataclasses import replace

from mjlab.managers import RewardTermCfg, SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import course_rewards, rewards
from xterra_loco.mjlab.terrains import BoxBarsTerrainCfg

from .phase6_env_cfg import dhav1w_phase6_env_cfg


def dhav1w_phase7_env_cfg(play=False, reference=True):
    cfg = dhav1w_phase6_env_cfg(play=play)
    terrain = cfg.scene.terrain.terrain_generator.sub_terrains
    terrain["obstacles"] = replace(terrain["obstacles"], proportion=.10)
    terrain["blocks_10cm"] = replace(terrain["blocks_10cm"], proportion=.05)
    terrain["low_risers"] = BoxBarsTerrainCfg(proportion=.10, bar_height_range=(.04, .10),
                                              bar_depth_range=(.18, .55), spacing_range=(2.5, 5.))
    if play:
        return cfg
    twist = cfg.commands["twist"]
    # Long straight requests on rough tiles as well as flat. Per-terrain caps
    # still apply after the request has been drawn; regular turn lanes remain.
    twist.dash_terrains = tuple(terrain)
    twist.dash_cap_band = 0.
    twist.dash_range = (5., 8.25)
    twist.terrain_speed_caps["low_risers"] = 4.5
    cfg.rewards["straight_course_error"] = RewardTermCfg(
        func=course_rewards.straight_course_error, weight=-.35, params=dict(command_name="twist"))
    cfg.rewards["directional_torque_use"] = RewardTermCfg(func=rewards.torque_reserve,
                                                         weight=-.025, params=dict(u0=.9))
    if reference:
        joint_names = tuple(f"{leg}_{part}_joint" for leg in ("FL", "FR", "RL", "RR")
                            for part in ("hip", "thigh", "calf", "wheel"))
        cfg.rewards["held_state_action"] = RewardTermCfg(
            func=course_rewards.held_state_action, weight=1.,
            params=dict(command_name="twist", decay_steps=9600,
                        asset_cfg=SceneEntityCfg("robot", joint_names=joint_names, preserve_order=True)))
    return cfg


def dhav1w_phase7_recovery_env_cfg(play=False):
    cfg = dhav1w_phase7_env_cfg(play=play, reference=False)
    if not play:
        cfg.rewards["push_settling"] = RewardTermCfg(func=course_rewards.push_settling, weight=1.,
                                                   params=dict(command_name="twist"))
    return cfg
