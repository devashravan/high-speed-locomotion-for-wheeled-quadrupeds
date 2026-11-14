"""dhav1w ``highspeed_stride3_gait_sprint10_speed3`` env: stride + payload stage
after the speed probe. Warm start from Speed2 ``model_700`` (the best Speed2
checkpoint: 100 m slam 16.13 s, holds 7.38 m/s at an 8 command, 10/10 clean).

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed3-Dhav1w-Phase3``
(12-frame actor, ``highspeed_stride3_gait_sprint10_speed_rl_cfg.py``). Builds on
:func:`.highspeed_stride3_gait_sprint10_speed_env_cfg.dhav1w_highspeed_stride3_gait_sprint10_speed_env_cfg`.
Motor constants, kp / kd, action scales, joint limits, observations, the 90 %
motor speed reserve and the deploy contract are untouched.

Why (repo ``docs/doc.md`` section 38; ``scripts/motor_usage_dhav1w.py`` on
Speed2 ``model_700``):

* Speed2's envelope ran away: the fixed schedule only paused on at-cap falls,
  so it climbed to 9.2 m/s while the robot held ~7.4; from iteration 800 the
  policy got slower (model_1100: 6.75 m/s held at an 8 command, slope falls at
  5 m).
* the gait is a bouncing run: each wheel down 12 % of the time, no wheel down
  62 %. The thigh hits peak torque in swing (p95 100 %) and peak power in
  stance (p95 194 W); wheels at 85 % of no-load, on their curve 100 %.
* with 10 kg the speed stops at 5.8 m/s whatever the command: the knee catches
  every landing (calf stance torque p95 100 %, -71 to -104 W braking) and the
  wheels are not even at their limit. The probe trained 0-10 kg at 0.3 of the
  whole-robot COM box, so it never learned to run loaded.

E. ENVELOPE FOLLOWS THE MEASURED SPEED
E1. :func:`curriculums.speed_envelope_follow` replaces the schedule: the top is
    ``v_top + 0.5`` (EMA of the at-cap dash speed of robots with <= 2 kg and
    wheel friction >= 0.5, flat column), never lowered, start 7.8, max 9.0,
    checked every 100 iterations, paused above 30 % at-cap falls.
S. STRIDE: LONGER CONTACT, LESS FLIGHT, SOFTER LANDINGS
S1. ``airborne_share_excess`` (new, -3.0): EMA (0.5 s) of the no-wheel-down
    share above 0.40, gated on the command from 3.5 to 4.0 m/s.
S2. ``stance_brake_power`` (new, -0.5): braking power of the grounded legs per
    100 W (the landing cost).
S3. ``soft_landing`` -0.002 -> -0.004 (touchdown peak force, capped 300 N).
P. PAYLOAD IN THE FAST EPISODES
P1. Payload 5-11 kg on 70 % of the robots (``zero_frac`` 0.15 -> 0.30), the
    whole-robot COM box x 0.6 (+-4.2 / +-4.2 / +8.4 cm), corners 0.3.
L. LAUNCH
L1. ``launch_accel`` a_ref 2 -> 3 m/s^2 (tip-back limit ~7.7), weight 3 -> 4.
T. TERRAIN KEPT IN THE MIX (Speed2 lost the slopes)
T1. flat 0.70, rough 0.14, obstacles 0.06, slopes 0.04 + 0.04, stairs 0.02.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .highspeed_stride3_gait_sprint4_env_cfg import _STEPS_PER_IT
from .highspeed_stride3_gait_sprint10_speed_env_cfg import dhav1w_highspeed_stride3_gait_sprint10_speed_env_cfg

# E
_ENV_START, _ENV_MAX, _ENV_MARGIN, _ENV_PERIOD_IT, _ENV_FALL_MAX = 7.8, 9.0, 0.5, 100, 0.30
_ENV_NOMINAL_KG, _ENV_MIN_MU = 2.0, 0.5
# S
_AIR_SHARE_MAX, _AIR_WEIGHT = 0.40, -3.0
_BRAKE_P_REF, _BRAKE_WEIGHT = 100.0, -0.5
_SOFT_LANDING_WEIGHT = -0.004
# P
_PAYLOAD_MASS = (5.0, 11.0)
_PAYLOAD_ZERO_FRAC = 0.30
_COM_SCALE = 0.6                       # of the whole-robot box (+-7 / +-7 / +14 cm)
_PAYLOAD_CORNER_FRAC = 0.3
# L
_LAUNCH_A_REF, _LAUNCH_WEIGHT = 3.0, 4.0
# T
_TERRAIN = {"flat": 0.70, "random_rough": 0.14, "obstacles": 0.06, "hf_pyramid_slope": 0.04,
            "hf_pyramid_slope_inv": 0.04, "stairs": 0.02}


def dhav1w_highspeed_stride3_gait_sprint10_speed3_env_cfg(
        play: bool = False, payload_mass: tuple[float, float] = _PAYLOAD_MASS, com_scale: float = _COM_SCALE,
        corner_frac: float = _PAYLOAD_CORNER_FRAC) -> ManagerBasedRlEnvCfg:
    """``payload_mass`` / ``com_scale`` / ``corner_frac``: the payload profile (Speed3b: the probe's)."""
    cfg = dhav1w_highspeed_stride3_gait_sprint10_speed_env_cfg(play=play)
    R = cfg.rewards

    def set_weight(name: str, old: float, new: float) -> None:
        assert R[name].weight == old, (name, R[name].weight)
        R[name].weight = new

    # ================= S: stride =================
    R["airborne_share_excess"] = RewardTermCfg(
        func=xr.airborne_share_excess, weight=_AIR_WEIGHT,
        params={"sensor_name": "wheels_ground_contact", "command_name": "twist_target",
                "share_max": _AIR_SHARE_MAX, "tau_s": 0.5, "v0": 3.5, "v1": 4.0})
    R["stance_brake_power"] = RewardTermCfg(
        func=xr.stance_brake_power, weight=_BRAKE_WEIGHT,
        params={"sensor_name": "wheels_ground_contact", "p_ref": _BRAKE_P_REF,
                "asset_cfg": R["stance_leg_power"].params["asset_cfg"]})
    set_weight("soft_landing", -0.002, _SOFT_LANDING_WEIGHT)

    # ================= L: launch =================
    la = R["launch_accel"]
    assert la.params["a_ref"] == 2.0, la.params
    la.params = {**la.params, "a_ref": _LAUNCH_A_REF}
    set_weight("launch_accel", 3.0, _LAUNCH_WEIGHT)

    # ================= T: terrain =================
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None:
        assert set(_TERRAIN) == set(gen.sub_terrains), sorted(gen.sub_terrains)
        for name, p in _TERRAIN.items():
            gen.sub_terrains[name].proportion = p

    if play:
        return cfg

    # ================= P: payload =================
    pl = cfg.events["payload"]
    k = com_scale / 0.3                   # the parent already scaled the box by 0.3
    pl.params = {**pl.params, "mass_range": tuple(payload_mass), "zero_frac": _PAYLOAD_ZERO_FRAC,
                 "shift_x": tuple(k * v for v in pl.params["shift_x"]),
                 "shift_y": tuple(k * v for v in pl.params["shift_y"]),
                 "shift_z": tuple(k * v for v in pl.params["shift_z"]),
                 "corner_frac": corner_frac}

    # ================= E: envelope follows the measured speed =================
    cfg.curriculum.pop("speed_envelope")
    cfg.curriculum["speed_envelope"] = CurriculumTermCfg(
        func=xc.speed_envelope_follow,
        params={"command_name": "twist", "start_hi": _ENV_START, "max_hi": _ENV_MAX, "margin": _ENV_MARGIN,
                "period_steps": _ENV_PERIOD_IT * _STEPS_PER_IT, "fall_max": _ENV_FALL_MAX,
                "rough_columns": ("random_rough", "obstacles"), "columns": ("flat",),
                "max_payload_kg": _ENV_NOMINAL_KG, "min_friction": _ENV_MIN_MU})
    sl = cfg.curriculum["speed_levels"]
    sl.params = {**sl.params, "x_max": _ENV_MAX}
    return cfg


# Speed3b (15 Nov): the same stride / launch / envelope / terrain changes with
# the probe's payload (0-10 kg, COM box x 0.3, corners 0.2; zero_frac 0.30).
# Speed3's first 90 iterations: at-cap speed of the nominal robots 6.66 -> 6.07
# and the landing penalties growing. Run side by side to tell the heavy
# payload (5-11 kg on 70 %, COM x 0.6) apart from the stride terms.
def dhav1w_highspeed_stride3_gait_sprint10_speed3b_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return dhav1w_highspeed_stride3_gait_sprint10_speed3_env_cfg(
        play=play, payload_mass=(0.0, 10.0), com_scale=0.3, corner_frac=0.2)
