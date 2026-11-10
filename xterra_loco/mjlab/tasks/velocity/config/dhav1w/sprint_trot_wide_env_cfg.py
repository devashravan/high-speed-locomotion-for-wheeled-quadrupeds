"""SprintTrot with a wide, symmetric stance, a per-step trot reward, gallop and
bound patterns charged, and stance wheels paid for keeping driving torque.

Why (sprint-trot run ``m3bestv2conts6_sprinttrotxml``, model_15800, against
model_12900 in sim2sim and in the training env):

- Gait unchanged after 3000 iterations: above 4.2 m/s three or four wheels are
  up 72 % of the time (71 % at 12900); ``trot_gait`` paid 0.13-0.18 /s against
  ``flight_penalty`` -0.88 to -1.02 /s and ``directional_progress`` 3.1-3.7 /s.
  Its kernel (std 0.05) pays only an almost exact trot, so a bounding policy
  gets no gradient towards one.
- Narrow, lopsided stance: 17-21 cm wheel track (default 39.5 cm), hips
  9-22 deg inward, left legs ~8 deg more than right; FR carries the least load.
  ``joint_deviation_hip`` charged it ~0.1 /s.
- Thrust: the stance wheels turn at 33-35 rad/s at every speed from 4 to
  5.5 m/s, so 3.1-3.5 of 14 N m is left to drive them; ~35-44 N of thrust in
  total, and the top speed stalls at 4.6 m/s (cmd 5.0 -> 4.63, 5.5 -> 4.60).

1. Gait: ``trot_gait`` replaced by ``diagonal_swing`` (+1.0, per step a
   diagonal pair is up, speed-gated); ``non_diagonal_lift`` (-1.0, two wheels
   up that are not a diagonal pair: bound, gallop, pace; every speed);
   ``flight_penalty`` -1.0 -> -2.0.
2. Stance: ``stance_width`` (-0.2, per wheel closer than 15 cm to the centre
   line, every speed) and the existing ``stance_symmetry`` (-0.2, straight
   commands) switched on.
3. Thrust: ``stance_wheel_headroom`` (+1.0, speed-gated: stance wheels turning
   slowly relative to their calf while gripping, so the motor has torque to
   push) and ``stance_retraction`` 0.5 -> 1.0 (the leg's backward sweep).
4. Roll and pitch rate: ``ang_vel_xy`` -0.05 -> -0.2 (not faded at speed).

Only env terms change (no observation, action or network change), so a
sprint-trot checkpoint resumes onto it.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import AXLE_SITES, LEG_ORDER
from .sprint_env_cfg import SPEED_V0, SPEED_V1
from .sprint_trot_env_cfg import dhav1w_sprint_trot_env_cfg

REMOVED = ("trot_gait",)
DIAGONAL_SWING_WEIGHT = 1.0
NON_DIAGONAL_WEIGHT = -1.0
FLIGHT_WEIGHT = -2.0
STANCE_WIDTH_WEIGHT = -0.2
MIN_HALF_WIDTH = 0.15  # [m] axle from the centre line; default stance 0.1975
STANCE_SYMMETRY_WEIGHT = -0.2
HEADROOM_WEIGHT = 1.0
STANCE_RETRACTION_WEIGHT = 1.0
ANG_VEL_XY_WEIGHT = -0.2


def dhav1w_sprint_trot_wide_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """SprintTrot with a wide symmetric stance, per-step trot, gallop charged, thrust paid."""
    cfg = dhav1w_sprint_trot_env_cfg(play=play)
    R = cfg.rewards
    for name in REMOVED:
        R.pop(name)
    contact = {"sensor_name": "wheels_ground_contact"}
    speed = {"command_name": "twist", "v0": SPEED_V0, "v1": SPEED_V1}
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)

    R["diagonal_swing"] = RewardTermCfg(
        func=xr.diagonal_swing, weight=DIAGONAL_SWING_WEIGHT, params={**contact, **speed},
    )
    R["non_diagonal_lift"] = RewardTermCfg(
        func=xr.non_diagonal_lift, weight=NON_DIAGONAL_WEIGHT, params=dict(contact),
    )
    R["flight_penalty"].weight = FLIGHT_WEIGHT

    R["stance_width"] = RewardTermCfg(
        func=xr.stance_width, weight=STANCE_WIDTH_WEIGHT,
        params={"site_cfg": axles, "min_half_width": MIN_HALF_WIDTH},
    )
    R["stance_symmetry"] = RewardTermCfg(
        func=xr.stance_symmetry, weight=STANCE_SYMMETRY_WEIGHT, params={"command_name": "twist"},
    )

    R["stance_wheel_headroom"] = RewardTermCfg(
        func=xr.stance_wheel_headroom, weight=HEADROOM_WEIGHT,
        params={
            **contact, **speed,
            "site_cfg": axles,
            "wheel_cfg": SceneEntityCfg(
                "robot", joint_names=tuple(f"{leg}_wheel_joint" for leg in LEG_ORDER),
                preserve_order=True,
            ),
            "body_cfg": SceneEntityCfg(
                "robot", body_names=tuple(f"{leg}_wheel" for leg in LEG_ORDER), preserve_order=True,
            ),
        },
    )
    R["stance_retraction"].weight = STANCE_RETRACTION_WEIGHT
    R["ang_vel_xy"].weight = ANG_VEL_XY_WEIGHT
    return cfg
