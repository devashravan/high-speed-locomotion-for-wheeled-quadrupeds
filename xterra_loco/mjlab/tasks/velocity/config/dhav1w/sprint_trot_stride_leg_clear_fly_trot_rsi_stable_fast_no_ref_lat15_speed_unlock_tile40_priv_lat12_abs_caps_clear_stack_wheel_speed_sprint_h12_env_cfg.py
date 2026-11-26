"""...Tile40PrivLat12AbsCapsClearStackWheelSpeedSprint: the ClearStackWheelSpeed env (M.25 speed stage) with speed
paid near the top and the effort penalties halved there (stage M.31, MOE_IMPLEMENTATION_REPORT.md). Resumes
csw_speed ``model_8800`` (queue name ``csw_sprint``): 87/93, 19.34 s, the best checkpoint of the line so far.

Why (M.30): the robot accelerates at 4.0 m/s^2, settles within 1.2 s, and then holds ~0.7 m/s short of the cap
(6.27 m/s), a steady shortfall the 2 s exam settle already isolates. The motors are not the limit: on xTerra's
measured curve the thighs use 40 % of their 24.3 rad/s and sit on their torque limit 12 % of the dash. The policy
is not paid enough to push harder:

* The split-VPIES ladder on this robot (phase2_split_vpies_progress.md, A9) measured at 6 m/s that +0.1 m/s earned
  ~0.07/s of tracking against ~1.23/s of effort penalties; a wider stroke window alone did not lengthen the stroke.
  A10 broke 6 m/s (A8b held 5.91, A10 ``model_200`` 6.09 at a 6.0 command, 6.18 at ``model_599``) with two changes:
  speed paid above 5 m/s capped at the command, and six effort penalties halved on sprint commands only, every guard
  kept whole.
* Shin et al. 2023 (HOUND, 6.5 m/s, arXiv 2312.17507): the actuator limit is enforced by clipping torque to the motor
  region, with small effort penalties under a dominant tracking reward, whose weight rises with speed because
  growing penalties made the policy abandon tracking at high speed. This env already clips the legs on the measured
  curve, so a penalty on the same limit (``leg_torque_soft_limit``) duplicates the clip at sprint speed.

Changes (everything else is ClearStackWheelSpeed's; the network is unchanged, so ``model_8800`` resumes strictly):

* ``sprint_top_speed`` (+``TOP_WEIGHT``, :func:`.rewards.sprint_speed`): ``min(vx, cmd) - 5`` clamped to [0, 2] on
  forward commands >= 5 m/s, A10's term. Each 0.1 m/s above 5 earns +0.2/s on top of ``sprint_speed`` (+1, from
  3 m/s), and overshooting the command earns nothing.
* Effort penalties x``RELAX`` (0.5) as the command goes ``RELAX_V0`` 4.5 -> ``RELAX_V1`` 5.5 m/s (A10's gate): our
  matches of A10's six are ``swing_negative_work``, ``joint_torque_rate``, ``soft_landing``,
  ``ground_reaction_force_moving`` and ``leg_torque_soft_limit`` (the torque reserve, A10's
  ``joint_velocity_reserve``; HOUND: the clip sets the limit). A10's ``joint_torques`` has no counterpart here.
  ``swing_negative_work`` is relaxed, not raised: A8b found the remaining thigh braking is the leg reversing in the
  air, and pricing it harder buys a shorter stroke.
* ``front_thigh_back_stop`` (``STOP_WEIGHT`` per rad, :func:`.rewards.joint_past_default`): front thighs more than
  25 deg back of their default (62.2 deg), the ladder's A8-A10 stop. A10's sprint pay carried the front wheel further
  back under the belly (thigh peak 57.5 -> 60.9 deg, same-side wheel gap 11.8 -> 10.6 cm), and that same-side wheel
  pair is where almost all our self-collisions are. csw_speed_8800 peaks at 49 deg, so the stop costs nothing today.
  Weight: 3 deg past the stop costs what +0.25 m/s of top speed earns (0.05 rad x 10 = 0.5/s = 2 x 0.25), so the
  stroke cannot be bought with the wheel gap.

Kept whole (guards and the judge's rules): ``calf_over_no_load`` -15 (the knee at 12.15 rad/s is back-driven on
landings; not tripled as in the drive stages, whose restrictions cut the leg push, M.30), ``calf_limit_overrun``,
``joint_pos_limits``, ``self_collision``, the clearance barriers, every wheel rule, attitude terms and the action-rate
terms (already relaxed at sprint speed by the Speed stage). No curriculum change: the exam already scores settled
tracking 2 s after each command, ``track_lin_vel_x_transient`` charges the time to reach a command, and
``min_accel_frac`` blocks a cap raise bought by slower acceleration (M.30).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_h12_env_cfg,
)

TOP_WEIGHT = 2.0
TOP_V = (5.0, 7.0)  # [m/s] pay from, clamp at
RELAX, RELAX_V0, RELAX_V1 = 0.5, 4.5, 5.5
EFFORT_TERMS = (
    "swing_negative_work", "joint_torque_rate", "soft_landing", "ground_reaction_force_moving", "leg_torque_soft_limit",
)
STOP_OFFSET = 0.4363  # [rad] 25 deg
STOP_WEIGHT = -10.0


def apply_sprint(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """A10's sprint pay and effort relax, plus the ladder's front thigh stop (also usable on other Speed envs)."""
    R = cfg.rewards
    assert "sprint_top_speed" not in R and "front_thigh_back_stop" not in R
    R["sprint_top_speed"] = RewardTermCfg(
        func=xr.sprint_speed, weight=TOP_WEIGHT,
        params={"command_name": "twist", "cmd_min": TOP_V[0], "v_floor": TOP_V[0], "v_ceiling": TOP_V[1],
                "cap_at_command": True},
    )
    for name in EFFORT_TERMS:
        t = R[name]
        assert t.weight < 0 and "_inner" not in t.params, name
        R[name] = RewardTermCfg(
            func=xr.speed_relaxed, weight=t.weight,
            params={"_inner": f"{t.func.__module__}.{t.func.__name__}", "_cmd": "twist", "_v0": RELAX_V0,
                    "_v1": RELAX_V1, "_relax": RELAX, **t.params},
        )
    R["front_thigh_back_stop"] = RewardTermCfg(
        func=xr.joint_past_default, weight=STOP_WEIGHT,
        params={"offset": STOP_OFFSET,
                "asset_cfg": SceneEntityCfg("robot", joint_names=("FL_thigh_joint", "FR_thigh_joint"),
                                            preserve_order=True)},
    )
    return cfg


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_sprint(
        dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_h12_env_cfg(play=play)
    )
