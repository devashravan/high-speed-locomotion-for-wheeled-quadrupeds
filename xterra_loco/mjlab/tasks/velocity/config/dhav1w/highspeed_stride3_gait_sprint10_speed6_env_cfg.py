"""dhav1w ``highspeed_stride3_gait_sprint10_speed6`` env: fix the front stance.
Warm start from Speed5 ``model_1499`` (7.6 m/s held, roll sd 0.94 deg at 8 m/s,
gait gate PASS).

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed6-Dhav1w-Phase3``
(12-frame actor, ``highspeed_stride3_gait_sprint10_speed_rl_cfg.py``). Builds on
:func:`.highspeed_stride3_gait_sprint10_speed5_env_cfg.dhav1w_highspeed_stride3_gait_sprint10_speed5_env_cfg`.
Motor constants, kp / kd, action scales, joint limits, default pose,
observations, the 90 % motor speed reserve and the deploy contract are untouched.

Why (repo ``docs/doc.md`` sections 45-46, per-wheel stance budget at 8 m/s):

* front stances lose 1.35-1.7 m/s of leg sweep to a nose-up body rotation
  (rear: 0.4-0.5). The front wheels land 5.8-7.5 cm ahead of their hips (rear:
  2-3 cm behind), so their normal force pitches the body up and turns the
  front leg forward against its own sweep (front thigh 13 rad/s, ~13 N.m left).
  Speed5 moved the front touchdown back 1.7 cm and gained 0.34 m/s on front
  stances.
* Speed5's symmetric absolute-spin ``touchdown_rim_match`` charged a front rim
  faster than the ground (thrust, not skid): the policy landed its front
  wheels at 22 rad/s instead of 39 and lost 0.67 m/s of wheel speed per front
  stance.
* the stance leg is 0.37-0.39 m; the height reward's 0.32-0.40 ramp was
  already ~70 % paid, so its gradient was weak.
* the envelope froze at 8.0 (ratio 0.80-0.83 under the 0.84 gate); commands
  above 8 were never trained.

F. FRONT STANCE
F1. ``touchdown_rim_match``: ``one_sided`` True (charge only a rim slower than
    the ground). Weight unchanged (-3.0), absolute spin kept.
F2. ``front_touchdown_ahead`` (new, -5.0): front axle ahead of its hip at
    touchdown beyond +2 cm, per 5 cm (:func:`rewards.touchdown_ahead_of_hip`,
    corrected to the touchdown instant).
F3. ``front_stance_pitch_up`` (new, -0.5): nose-up base pitch rate while a
    front wheel is down (:func:`rewards.stance_pitch_up`).
H. LEG HEIGHT
H1. ``stance_leg_height`` ramp 0.32-0.40 -> 0.36-0.41 m (calf-stop length
    0.428 m; the CaT calf margin stays).
E. ENVELOPE
E1. ``speed_envelope_ratio``: start 8.0 (where Speed5 ended), ``ratio_up``
    0.84 -> 0.80 (Speed4's value, which stepped to 8.4), max 9.0.
Not added on purpose: a rear-sweep term. The rear thigh has speed to spare,
but body speed is common to all legs: a faster rear sweep alone would only
trade against the rear wheel's speed (doc section 46.2 point 5).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .highspeed_stride3_gait_sprint10_speed5_env_cfg import dhav1w_highspeed_stride3_gait_sprint10_speed5_env_cfg

# F
_FRONT = ("FL", "FR")
_FRONT_WHEEL_IDS = (0, 1)                # contact-sensor columns FL, FR, RL, RR
_FRONT_X_MAX, _FRONT_X_SCALE = 0.02, 0.05
_FRONT_AHEAD_WEIGHT = -5.0
_PITCH_UP_WEIGHT = -0.5
# H
_LEG_H0, _LEG_H1 = 0.36, 0.41
# E
_ENV_START, _ENV_RATIO_UP = 8.0, 0.80


def dhav1w_highspeed_stride3_gait_sprint10_speed6_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_highspeed_stride3_gait_sprint10_speed5_env_cfg(play=play)
    R = cfg.rewards

    # ================= F1: one-sided touchdown rim match =================
    rim = R["touchdown_rim_match"]
    assert rim.params.get("absolute_spin") is True, rim.params
    rim.params = {**rim.params, "one_sided": True}

    # ================= F2 / F3: front landing and front-stance pitch =================
    R["front_touchdown_ahead"] = RewardTermCfg(
        func=xr.touchdown_ahead_of_hip, weight=_FRONT_AHEAD_WEIGHT,
        params={"sensor_name": "wheels_ground_contact", "command_name": "twist_target",
                "asset_cfg": SceneEntityCfg("robot", body_names=tuple(f"{l}_thigh_link" for l in _FRONT),
                                            preserve_order=True),
                "site_cfg": SceneEntityCfg("robot", site_names=tuple(f"{l}_axle" for l in _FRONT),
                                           preserve_order=True),
                "wheel_ids": _FRONT_WHEEL_IDS, "x_max": _FRONT_X_MAX, "x_scale": _FRONT_X_SCALE,
                "v0": 3.5, "v1": 4.0})
    R["front_stance_pitch_up"] = RewardTermCfg(
        func=xr.stance_pitch_up, weight=_PITCH_UP_WEIGHT,
        params={"sensor_name": "wheels_ground_contact", "command_name": "twist_target",
                "wheel_ids": _FRONT_WHEEL_IDS, "v0": 3.5, "v1": 4.0})

    # ================= H1: leg height ramp =================
    h = R["stance_leg_height"]
    assert (h.params["h0"], h.params["h1"]) == (0.32, 0.40), h.params
    h.params = {**h.params, "h0": _LEG_H0, "h1": _LEG_H1}

    if play:
        return cfg

    # ================= E1: envelope =================
    env = cfg.curriculum["speed_envelope"]
    assert env.params["ratio_up"] == 0.84, env.params
    env.params = {**env.params, "start_hi": _ENV_START, "ratio_up": _ENV_RATIO_UP}
    return cfg
