"""SprintTrotStraight with seven reward terms removed: four that never fire,
one duplicate, and the two per-step / averaged left-right terms that the
mirror loss of the SprintTrotLean rl cfg replaces.

Evidence: per-term reward rate (weight x value, per second) of the mean policy
at constant straight commands on the flat column (``reward_slope_probe.py``,
model_27198, 256 envs, cmd 1.5 / 3 / 4 / 5 / 5.5 / 6 m/s) and the training
averages of the SprintTrotStraight run (all terrains, 25699-27198):

    term                    flat probe, all speeds     training average
    riser_push              0.000                      -0.00001
    pair_double_lift        0.000                      -0.0017
    wheel_overspeed         0.000                      -0.00006   (limit 44 rad/s; wheels peak at 42.5)
    base_height             -0.001 .. -0.004           -0.005     (the pose command's ranges are all 0)
    track_avg_lin_vel_xy    1 s mean of what track_lin_vel_x / _fine / directional_progress pay per step
    stance_symmetry         -0.30 / -1.33 / -0.48 / -0.01 / -0.01 / -0.01   (the largest cost at 3 m/s:
                            it charges the per-step left/right difference, which a trot has by construction)
    hip_symmetry_avg        -0.055 (training)

Left/right symmetry is trained through the mirror loss instead
(``moe_route_rl_cfg.py``). ``track_bias_yaw`` / ``track_bias_y`` stay: they
measure the offset this stage has to remove.

Only reward terms change (no observation, action or network change), so a
SprintTrotStraight checkpoint resumes onto it.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_straight_env_cfg import dhav1w_sprint_trot_straight_env_cfg

REMOVED_REWARDS = (
    "riser_push", "pair_double_lift", "wheel_overspeed", "base_height",
    "track_avg_lin_vel_xy", "stance_symmetry", "hip_symmetry_avg",
)


def dhav1w_sprint_trot_lean_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """SprintTrotStraight minus REMOVED_REWARDS."""
    cfg = dhav1w_sprint_trot_straight_env_cfg(play=play)
    for name in REMOVED_REWARDS:
        del cfg.rewards[name]
    return cfg
