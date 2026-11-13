"""SprintTrotStableRelax with the persistent yaw-rate and lateral tracking
offset charged (``track_bias_avg``).

Why (model_25699, the last SprintTrotStableRelax checkpoint): on a straight
command it turns and side-slips at a steady rate, in the training env (mjlab,
flat, no pushes, mean policy, 256 envs) and in sim2sim alike:

    cmd vx [m/s]          3.0      4.0      5.0
    wz mean [rad/s]     +0.106   +0.066   +0.028     model_21999: -0.004 / +0.020 / -0.003
    vy mean [m/s]       -0.078   -0.140   -0.173     model_21999: +0.000 / -0.002 / +0.001

so a 3 m/s run turns 76 deg in 12 s and the rough / steps courses at 3 m/s
leave the strip (on-course 0.18-0.20 vs 0.91 at 21999). The per-step terms
barely see a constant offset of that size (see :func:`.rewards.track_bias_avg`).

``track_bias_yaw`` / ``track_bias_y`` (-3 each): the 1 s mean of
``wz - cmd_wz`` beyond 0.01 rad/s and of ``vy - cmd_vy`` beyond 0.02 m/s,
from 1 s after each resample. At 25699's offsets they cost 0.29 /s (yaw, 3 m/s)
and 0.46 /s (lateral, 5 m/s), against ~10 /s of positive reward; the per-stride
yaw and sway of the trot average out over the 1 s window.

Only reward terms change (no observation, action or network change), so a
SprintTrotStableRelax checkpoint resumes onto it.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stable_relax_env_cfg import dhav1w_sprint_trot_stable_relax_env_cfg

BIAS_YAW_WEIGHT, BIAS_YAW_DEAD_ZONE = -3.0, 0.01  # [rad/s]
BIAS_Y_WEIGHT, BIAS_Y_DEAD_ZONE = -3.0, 0.02  # [m/s]
BIAS_TAU_S, BIAS_WARMUP_S = 1.0, 1.0  # [s]


def dhav1w_sprint_trot_straight_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """SprintTrotStableRelax + persistent yaw-rate / lateral offset penalties."""
    cfg = dhav1w_sprint_trot_stable_relax_env_cfg(play=play)
    for name, axis, weight, dead_zone in (
        ("track_bias_yaw", "yaw", BIAS_YAW_WEIGHT, BIAS_YAW_DEAD_ZONE),
        ("track_bias_y", "y", BIAS_Y_WEIGHT, BIAS_Y_DEAD_ZONE),
    ):
        cfg.rewards[name] = RewardTermCfg(
            func=xr.track_bias_avg, weight=weight,
            params={"command_name": "twist", "axis": axis, "tau_s": BIAS_TAU_S,
                    "dead_zone": dead_zone, "warmup_s": BIAS_WARMUP_S},
        )
    return cfg
