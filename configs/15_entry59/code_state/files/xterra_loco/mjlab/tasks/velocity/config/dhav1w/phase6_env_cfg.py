"""Phase 5 fine-tuning with a matched HELD stride and control experiment."""

from mjlab.managers import RewardTermCfg, SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import stride_rewards

from .phase5_env_cfg import dhav1w_phase5_env_cfg


def dhav1w_phase6_env_cfg(play: bool = False, reference: bool = False):
    cfg = dhav1w_phase5_env_cfg(play=play)
    if play:
        return cfg
    twist = cfg.commands["twist"]
    # Follow the existing forward cap. At cap 6 the dash samples 5.1–6 m/s.
    twist.dash_cap_band = 0.15
    twist.sprint_range = (5.0, 7.0)
    cfg.rewards.pop("soup_reference")
    cfg.rewards["cylinder_clearance"] = RewardTermCfg(
        func=stride_rewards.cylinder_clearance, weight=-0.5,
    )
    if reference:
        cfg.rewards["held_stride"] = RewardTermCfg(
            func=stride_rewards.held_stride,
            weight=0.5,
            params=dict(
                command_name="twist",
                sensor_name="wheels_ground_contact",
                site_cfg=SceneEntityCfg("robot", site_names=("FL_axle", "FR_axle", "RL_axle", "RR_axle"),
                                        preserve_order=True),
                decay_steps=2400,
            ),
        )
    return cfg
