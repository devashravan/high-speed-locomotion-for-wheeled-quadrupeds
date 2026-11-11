"""SprintTrotWide with speed loss charged: a barrier on the forward speed error,
headroom paid only at speed, the trot no longer charged as asymmetry, and a
floor under the speed cap.

Why (SprintTrotWide run ``m3bestv2conts6_sprinttrotwidexml``, resumed at
model_15800): the speed cap held 4.7 m/s up to iteration 16619, then slid to
3.7 by 17050 while ``Train/mean_reward`` barely moved (92.1 -> 87.8): slowing
down cost almost nothing. Training env at cap 4.6, commands above 4.2 m/s
(model_16200): ``flight_penalty`` -1.74, ``stance_symmetry`` -1.10,
``stance_width`` -0.67 /s against ~1.5 /s from all forward tracking terms;
low-speed commands earned as much in total. In sim2sim model_16200 reaches
4.92 m/s at a 5.5 command (model_16400: 4.80) with CoT 0.57 at 4.4 m/s.

1. ``track_lin_vel_x_barrier`` (-0.1): relaxed-log-barrier cost on the forward
   error, zero at exact tracking, steeper below the command (delta 0.15) than
   above (0.2), commands from 2-3 m/s up, sprint lane exempt. Falling 1 m/s
   behind now costs ~2.2 /s, more than the penalties it saves.
2. ``stance_wheel_headroom`` x ``clip(v_x / cmd_x, 0, 1)^2``: it paid slow
   wheels under a fast command, i.e. for lagging (0.058 -> 0.086 while the cap
   fell).
3. ``stance_symmetry`` faded out between 3.2 and 4.2 m/s commanded: per step a
   trot puts the left and right leg of each pair half a stride apart, so above
   the gate the term charged the gait itself.
4. ``flight_penalty`` -2.0 -> -1.0 (back to SprintTrot's weight).
5. ``speed_levels``: ``max_drop_below_best`` 0.2 m/s, so the cap stays within
   0.2 of the best it reached (4.5 from 4.7).

Only env terms change (no observation, action or network change), so a
SprintTrotWide checkpoint resumes onto it.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_env_cfg import SPEED_V0, SPEED_V1
from .sprint_trot_wide_env_cfg import dhav1w_sprint_trot_wide_env_cfg

BARRIER_WEIGHT = -0.1
BARRIER_MARGIN = 0.3  # [m/s] band inside which the cost is the log barrier
BARRIER_DELTA_UNDER = 0.15  # [m/s] behind the command: steeper
BARRIER_DELTA_OVER = 0.2  # [m/s] ahead of the command
BARRIER_V0, BARRIER_V1 = 2.0, 3.0  # [m/s] commanded |vx| gate
HEADROOM_SPEED_RATIO_POWER = 2.0
FLIGHT_WEIGHT = -1.0
MAX_DROP_BELOW_BEST = 0.2  # [m/s]


def dhav1w_sprint_trot_barrier_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """SprintTrotWide + speed-error barrier, speed-gated headroom, symmetry faded, cap floor."""
    cfg = dhav1w_sprint_trot_wide_env_cfg(play=play)
    R = cfg.rewards
    R["track_lin_vel_x_barrier"] = RewardTermCfg(
        func=xr.track_lin_vel_x_barrier, weight=BARRIER_WEIGHT,
        params={
            "command_name": "twist", "margin": BARRIER_MARGIN,
            "delta_under": BARRIER_DELTA_UNDER, "delta_over": BARRIER_DELTA_OVER,
            "v0": BARRIER_V0, "v1": BARRIER_V1,
        },
    )
    R["stance_wheel_headroom"].params["speed_ratio_power"] = HEADROOM_SPEED_RATIO_POWER
    R["stance_symmetry"].params.update(fade_v0=SPEED_V0, fade_v1=SPEED_V1)
    R["flight_penalty"].weight = FLIGHT_WEIGHT
    if "speed_levels" in cfg.curriculum:  # play configs drop the curricula
        cfg.curriculum["speed_levels"].params["max_drop_below_best"] = MAX_DROP_BELOW_BEST
    return cfg
