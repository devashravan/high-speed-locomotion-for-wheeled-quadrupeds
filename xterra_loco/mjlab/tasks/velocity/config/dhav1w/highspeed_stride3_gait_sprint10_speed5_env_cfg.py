"""dhav1w ``highspeed_stride3_gait_sprint10_speed5`` env: more speed per radian of
thigh. Warm start from Speed3 ``model_500`` (7.61 m/s held at an 8 command,
100 m slam 15.91 s, 6.08 m/s with 10 kg).

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed5-Dhav1w-Phase3``
(12-frame actor, ``highspeed_stride3_gait_sprint10_speed_rl_cfg.py``). Builds on
:func:`.highspeed_stride3_gait_sprint10_speed3_env_cfg.dhav1w_highspeed_stride3_gait_sprint10_speed3_env_cfg`
(Speed3's world and payload, the one that produced ``model_500``). Motor
constants, kp / kd, action scales, joint limits, observations, the 90 % motor
speed reserve and the deploy contract are untouched.

Why (repo ``docs/doc.md`` sections 43-44):

* stance speed without slip is ``v = R w_wheel + (h + R) w_thigh + (h_knee + R) w_calf``
  (``h``: hip-to-axle height). Speed3 ``model_500`` at 7.59 m/s already sweeps
  its stance thigh at 60 % of no-load (11.4 rad/s, p95 72 %) on its power
  limit (stance P+ p95 195 W). 7.59 m/s from 11.4 rad/s leaves a lever of at
  most ~0.44 m, i.e. a stance leg at or under the default 0.354 m. The leg
  reaches 0.42 m inside the calf margin: the same thigh rate on a 0.40-0.42 m
  leg is +0.5-0.8 m/s.
* ``wheel_brake`` (-0.02) and ``touchdown_rim_match`` (-3.0) measured the rim
  with the wheel JOINT speed, so they charged a skid-free leg sweep of ``w``
  rad/s as ``0.086 w`` m/s of skid (``wheel_brake``: about a third of the
  ``sprint_speed`` pay at 7.6 m/s by the weights).
* Speed3's envelope froze at 7.8 m/s (no command above it was ever trained);
  Speed4's ratio rule at 0.80 held the stick ~0.8 m/s above the robot.
* ``airborne_share_excess`` never flattened the stride and cost speed; slopes
  and stairs are out of scope (team decision, section 40.1).

W. WHEEL SPIN MEASURED IN THE WORLD
W1. ``wheel_brake`` and ``touchdown_rim_match``: ``absolute_spin`` True
    (:func:`rewards.wheel_spin_speed`). Only real skid is charged; a landing
    with the leg already retracting at ground speed now costs 0.
H. THE LEVER: A TALLER STANCE LEG
H1. ``stance_leg_height`` (new, +4.0): hip-to-axle height of the grounded,
    back-sweeping legs, 0 at 0.32 m to full at 0.40 m (default stance 0.354,
    calf-stop length 0.428). Inert if the stance is already that tall.
E. ENVELOPE BY RATIO, TIGHTER
E1. :func:`curriculums.speed_envelope_ratio`: start 7.8, +0.2 every 100
    iterations while the nominal at-cap robots reach >= 84 % of their command
    (Speed3 read ~0.85 at its 7.8 top), max 9.0, fall gate 0.30.
S. STRIDE PENALTY OFF
S1. ``airborne_share_excess`` removed (as in Speed4). ``stance_brake_power``
    and ``soft_landing`` stay at Speed3's values.
T. TERRAIN IN SCOPE
T1. Slopes and stairs removed: flat 0.78, random rough 0.14, obstacles 0.08.
Kept from Speed3: payload 5-11 kg on 70 % (COM box x 0.6, corners 0.3),
launch, pushes, latency, motor and friction ranges, every other reward.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import AXLE_SITES, LEG_ORDER
from .highspeed_stride3_gait_sprint4_env_cfg import _STEPS_PER_IT
from .highspeed_stride3_gait_sprint10_speed3_env_cfg import dhav1w_highspeed_stride3_gait_sprint10_speed3_env_cfg

# W
_SPIN_TERMS = ("wheel_brake", "touchdown_rim_match")
# H
_THIGH_BODIES = tuple(f"{leg}_thigh_link" for leg in LEG_ORDER)
_LEG_H0, _LEG_H1 = 0.32, 0.40           # [m] hip-to-axle height: no pay / full pay
_LEG_S_MIN = 1.0                        # [m/s] only legs sweeping their hub back faster than this
_LEG_HEIGHT_WEIGHT = 4.0
# E
_ENV_START, _ENV_MAX, _ENV_STEP, _ENV_PERIOD_IT = 7.8, 9.0, 0.2, 100
_ENV_RATIO_UP, _ENV_BAND, _ENV_FALL_MAX = 0.84, 0.5, 0.30
# T
_TERRAIN = {"flat": 0.78, "random_rough": 0.14, "obstacles": 0.08}


def dhav1w_highspeed_stride3_gait_sprint10_speed5_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_highspeed_stride3_gait_sprint10_speed3_env_cfg(play=play)
    R = cfg.rewards

    # ================= W: wheel spin in the world =================
    for name in _SPIN_TERMS:
        R[name].params = {**R[name].params, "absolute_spin": True}

    # ================= H: stance leg height =================
    R["stance_leg_height"] = RewardTermCfg(
        func=xr.stance_leg_height, weight=_LEG_HEIGHT_WEIGHT,
        params={"sensor_name": "wheels_ground_contact", "command_name": "twist_target",
                "asset_cfg": SceneEntityCfg("robot", body_names=_THIGH_BODIES, preserve_order=True),
                "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
                "h0": _LEG_H0, "h1": _LEG_H1, "s_min": _LEG_S_MIN, "v0": 3.5, "v1": 4.0})

    # ================= S: stride penalty off =================
    R.pop("airborne_share_excess")

    # ================= T: terrain =================
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None:
        for name in ("hf_pyramid_slope", "hf_pyramid_slope_inv", "stairs"):
            gen.sub_terrains.pop(name)
        assert set(_TERRAIN) == set(gen.sub_terrains), sorted(gen.sub_terrains)
        for name, p in _TERRAIN.items():
            gen.sub_terrains[name].proportion = p
    twist = cfg.commands["twist"]             # per-column stick caps named the removed columns
    for attr in ("terrain_speed_caps", "terrain_yaw_caps"):
        caps = getattr(twist, attr, None)
        if caps:
            setattr(twist, attr, {k: v for k, v in caps.items() if k in _TERRAIN})
    if "terrain_levels" in cfg.curriculum:
        tl = cfg.curriculum["terrain_levels"].params
        tl["promote_ratio_by_terrain"] = {k: v for k, v in tl.get("promote_ratio_by_terrain", {}).items()
                                          if k in _TERRAIN}

    if play:
        return cfg

    # ================= E: envelope by ratio =================
    cfg.curriculum.pop("speed_envelope")
    cfg.curriculum["speed_envelope"] = CurriculumTermCfg(
        func=xc.speed_envelope_ratio,
        params={"command_name": "twist", "start_hi": _ENV_START, "max_hi": _ENV_MAX, "step": _ENV_STEP,
                "ratio_up": _ENV_RATIO_UP, "band": _ENV_BAND,
                "period_steps": _ENV_PERIOD_IT * _STEPS_PER_IT, "fall_max": _ENV_FALL_MAX,
                "rough_columns": ("random_rough", "obstacles"), "columns": ("flat",),
                "max_payload_kg": 2.0, "min_friction": 0.5})
    sl = cfg.curriculum["speed_levels"]
    sl.params = {**sl.params, "x_max": _ENV_MAX}
    return cfg
