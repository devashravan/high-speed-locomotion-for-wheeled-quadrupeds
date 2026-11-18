"""dhav1w ``highspeed_stride3_gait_sprint10_hw`` envs (HW / HWStrong / HWScratch):
a HARDWARE-SAFE gait. Built on Robust5 EYS (terrain at speed, yaw bias under
load, leg-to-leg contact termination; ``highspeed_stride3_gait_sprint10_robust5_env_cfg.py``).
Reasons: repo ``docs/doc.md`` section 58, ``docs/review_18nov.md``,
``docs/judge_discord.md``: the real 100 m is 60 % of the score; the judge
fails any fall or self-collision and derates joints that hit their limits on
hardware; the stride3 gallop (no wheel down ~60 % of the time, 37 ms stances,
thigh on its torque-speed limit 46 % of the time at 7 m/s) cannot be trained
to steer against an off-centre payload.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Hw{,Strong,Scratch}-Dhav1w-Phase3``
(plain CaT runner, no teacher anchor: the anchor would pull back to the donor's gait).
Donors (``--warm_start``, same network): sprint8 B ``model_1200`` (12-frame
trot, gate 54/54) or Robust3 ``model_1000``; HWScratch trains from scratch.
Motor constants in ``deploy.yaml``, kp / kd, action scales, joint limits, actor
observations and the network are untouched.

F. FLIGHT. New ``no_wheel_down`` (-2.0; HWStrong -4.0): commanded to move
   and no wheel on the ground. ``wheel_air_dwell`` speed relaxation 1.0 ->
   0.5 (it was fully off above 3.5 m/s).
T. TROT. ``diag_touchdown_sync_rate`` 0.2 -> 0.6 (sprint8's value, the only
   term that brought the diagonal trot back, doc section 31.2).
M. MOTOR MARGIN. Training motors weaker than the real ones (judge item 2):
   torque x0.95-1.05 -> x0.85-0.95 on every env (robustness lanes
   x0.85-1.10 -> x0.80-1.00), so the deployed robot keeps ~10 % torque
   headroom. ``motor_operating_region`` -0.5 -> -2.0.
C. SELF-CONTACT. ``self_contact`` and the three leg-to-leg terminations end
   the episode on ANY contact (force threshold 1 N -> 0): the judge fails a
   submission on one self-collision, however light.
V. SPEED CAP. Envelope start 8.0 -> 6.5 (HWScratch 2.0), max 9.0 -> 7.5; the
   deploy forward limit follows the envelope max (7.5). Field attempts are
   meant for 5-7 m/s.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .highspeed_stride3_gait_sprint10_robust5_env_cfg import dhav1w_highspeed_stride3_gait_sprint10_robust5eys_env_cfg

# F
_NO_WHEEL_DOWN = -2.0
_NO_WHEEL_DOWN_STRONG = -4.0
_AIR_DWELL_RELAX_OLD, _AIR_DWELL_RELAX = 1.0, 0.5
# T
_SYNC_OLD, _SYNC = 0.2, 0.6
# M
_MOTOR_OLD, _MOTOR = (0.95, 1.05), (0.85, 0.95)
_LANE_MOTOR_HARD_OLD, _LANE_MOTOR_HARD = (0.85, 1.10), (0.80, 1.00)
_MOR_OLD, _MOR = -0.5, -2.0
# C
_CONTACT_TERMS = ("self_contact", "leg_contact_rl", "leg_contact_rr", "leg_contact_fr")
# V
_ENV_START, _ENV_START_SCRATCH, _ENV_MAX = 6.5, 2.0, 7.5


def _hw_env_cfg(play: bool, no_wheel_down: float, env_start: float) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_highspeed_stride3_gait_sprint10_robust5eys_env_cfg(play=play)
    if play:
        return cfg
    R, E = cfg.rewards, cfg.events

    # ================= F: flight =================
    assert "no_wheel_down" not in R
    R["no_wheel_down"] = RewardTermCfg(func=xr.no_wheel_down, weight=no_wheel_down,
                                       params={"sensor_name": "wheels_ground_contact",
                                               "command_name": "twist", "v_min": 0.5})
    ad = R["wheel_air_dwell"]
    assert ad.params["speed_relax"] == _AIR_DWELL_RELAX_OLD, ad.params
    ad.params = {**ad.params, "speed_relax": _AIR_DWELL_RELAX}

    # ================= T: trot =================
    sy = R["diag_touchdown_sync_rate"]
    assert sy.weight == _SYNC_OLD, sy.weight
    sy.weight = _SYNC

    # ================= M: motor margin =================
    ms = E["motor_strength"]
    assert tuple(ms.params["torque_range"]) == _MOTOR_OLD, ms.params
    ms.params = {**ms.params, "torque_range": _MOTOR}
    lm = E["lane_motor"]
    assert tuple(lm.params["torque_range"]) == _MOTOR_OLD, lm.params
    assert tuple(lm.params["torque_range_hard"]) == _LANE_MOTOR_HARD_OLD, lm.params
    lm.params = {**lm.params, "torque_range": _MOTOR, "torque_range_hard": _LANE_MOTOR_HARD}
    mor = R["motor_operating_region"]
    assert mor.weight == _MOR_OLD, mor.weight
    mor.weight = _MOR

    # ================= C: any self-contact ends the episode =================
    for name in _CONTACT_TERMS:
        t = cfg.terminations[name]
        t.params = {**t.params, "force_threshold": 0.0}

    # ================= V: speed cap =================
    env_ = cfg.curriculum["speed_envelope"]
    env_.params = {**env_.params, "start_hi": env_start, "max_hi": _ENV_MAX}
    sl = cfg.curriculum["speed_levels"]
    sl.params = {**sl.params, "x_max": _ENV_MAX}
    return cfg


def dhav1w_highspeed_stride3_gait_sprint10_hw_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _hw_env_cfg(play, _NO_WHEEL_DOWN, _ENV_START)


def dhav1w_highspeed_stride3_gait_sprint10_hw_strong_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _hw_env_cfg(play, _NO_WHEEL_DOWN_STRONG, _ENV_START)


def dhav1w_highspeed_stride3_gait_sprint10_hw_scratch_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _hw_env_cfg(play, _NO_WHEEL_DOWN, _ENV_START_SCRATCH)
