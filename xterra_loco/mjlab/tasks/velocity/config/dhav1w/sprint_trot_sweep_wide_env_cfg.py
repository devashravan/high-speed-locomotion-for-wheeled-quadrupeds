"""SprintTrotSweep with the stance-width penalty doubled (-0.2 -> -0.4).

``stance_width`` charges ``sum over wheels of max(0, 0.17 - |y_axle|) / 0.05``
(axle distance from the body's centre line, base frame), i.e. 0.04 /s per cm
per wheel at -0.2. Evidence (sim2sim, flat, mean policy, wheel-centre track
from the joint angles, 4-10 s of each run):

    rear track [cm]     3 m/s   5 m/s   5.5 m/s   6 m/s
    model_25699         27.2    23.2    22.0      21.1
    model_30197         24.7    21.0    17.9      15.8   (min 14.3; rear hips
                                                         -17.7 / +16.9 deg)

The default stance is 39.5 cm. model_30197 paid ~1.2 /s for its width at
6 m/s (front 21.5 cm, rear 15.8 cm) against 3-6 /s of progress and speed
rewards, and its smallest wheel-to-wheel gap fell to 8.9 cm (25699: 13.4).
The hips run at ~20 % of their torque, so holding the legs out costs little
actuator capacity: the narrowing is the reward trade, not a hardware limit.
Doubling the price moves that trade; the threshold (0.17 m) and the linear
shape are unchanged.

Only a reward weight changes (no observation, action or network change), so a
SprintTrotLean checkpoint resumes onto it.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_sweep_env_cfg import dhav1w_sprint_trot_sweep_env_cfg

STANCE_WIDTH_WEIGHT = -0.4  # was -0.2


def dhav1w_sprint_trot_sweep_wide_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """SprintTrotSweep with ``stance_width`` at STANCE_WIDTH_WEIGHT."""
    cfg = dhav1w_sprint_trot_sweep_env_cfg(play=play)
    cfg.rewards["stance_width"].weight = STANCE_WIDTH_WEIGHT
    return cfg
