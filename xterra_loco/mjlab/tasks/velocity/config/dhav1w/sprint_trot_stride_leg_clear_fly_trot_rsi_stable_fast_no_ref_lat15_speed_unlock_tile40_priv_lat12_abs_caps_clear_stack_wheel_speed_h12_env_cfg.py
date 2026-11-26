"""...Tile40PrivLat12AbsCapsClearStackWheelSpeed: the ClearStackWheel env (M.25 base) with a thigh-driven,
longer stride. The SPEED stage of M.25.

Why. On this robot the push reaches the ground only through the wheel: force = (wheel motor torque - the wheel's
own damping and friction) / 0.086 m, ~8 N per wheel at 38 rad/s, ~40 N at 30, ~80 N at 20. The legs make it count
by sweeping the axle back in stance, so the stance wheel turns slower and keeps torque (``stance_retraction``,
``stance_wheel_headroom``). The base keeps the wheels out of their top band; the rest of the speed has to come
from the stroke. Evidence for how:

* phase2_split_vpies_progress.md: every stage that capped the swing or the knee (A: calf-speed CaT, duty floor;
  A5: flight caps and a -2 knee stop) cut the stroke and lost speed; A6 (5.34 -> 5.72 m/s) came from a
  thigh-driven stance stroke, the front axle landing ahead of the hip (-3 -> +6 cm) and a cost on the legs'
  braking work in swing.
* The comparison's 7.8 m/s policy: front thigh through 60 degrees at 13 rad/s, 2.4x our positive thigh work (ours
  mostly brakes: +7 / -18 J/m), front landing 23 cm ahead of the hip, 28 % longer stride at a lower cadence.
* REPORT_stage_analysis.md 7.4-7.5: our thighs use ~0.31 of their speed range; the stance knee extension also
  sweeps the axle back (0.15-0.21 m per rad, against 0.33-0.37 for the thigh) and holds the body up. A more bent
  knee shortens the thigh's lever (0.330 m/rad at -1.59 rad vs 0.366 at -1.36).

Changes (the first version's ``calf_envelope`` cap on the knee at speed is dropped: it charged the stance knee
extension, the push this stage wants):

* ``front_touchdown_reach`` (+``REACH_WEIGHT``, :func:`.rewards.touchdown_reach`): front axle ahead of its hip at
  touchdown, paid 0 at the hip to 1 at ``REACH_MAX`` 12 cm (half the 7.8 m/s policy's 23 cm, twice A6's 6 cm)
  and no more beyond: rith-run's S3 landed 7.5 cm ahead and the front wheel's load pitched it nose-up. Commanded
  4 -> 5 m/s on.
* ``swing_negative_work`` (``SWING_WORK_WEIGHT`` per W, A6's): braking power of the thighs and calves of legs
  whose wheel is in the air.
* ``touchdown_rim_match`` -0.05 -> ``RIM_MATCH_WEIGHT`` -0.5: a wheel landing with its rim moving forward over
  the ground brakes the robot (and is back-driven past 45 rad/s, 38 of clear_6800's 93 runs). Touchdown-only:
  charging the whole stance cost a teammate's run ~0.5 m/s.
* ``stance_wheel_headroom`` 2 -> ``HEADROOM_WEIGHT`` 3: a slower stance wheel that keeps torque to push.
* Clearance guard (Gap's :func:`apply_clearance`, gain 1): the longer stroke sweeps the front wheel further back
  past the rear leg, so the wheel-pair and wheel-calf barriers come with it.
* Kept from the first version: ``action_rate`` / ``smoothness`` a further 30 % lighter from 5 to 6 m/s, and
  Robust's ``axis_zero_command`` in place of ``zero_command_speed`` (straight running without heading hold).

All new weights are PROVISIONAL. Everything else is ClearStackWheel's; the network is unchanged, so model_6800
resumes strictly.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_h12_env_cfg import apply_clearance
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_h12_env_cfg import apply_clear_stack_wheel
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_robust_h12_env_cfg import AXIS_ZERO_COMMAND_WEIGHT

_FRONT = ("FL", "FR")
REACH_WEIGHT = 3.0  # per touchdown at full reach; x 0.02 s x ~5 touchdowns / s / leg
REACH_MAX = 0.12  # [m] full pay ahead of the hip
REACH_V0, REACH_V1 = 4.0, 5.0  # [m/s] commanded vx gate
SWING_WORK_WEIGHT = -0.002  # per W of swing braking power (A6)
RIM_MATCH_WEIGHT = -0.5  # was -0.05
HEADROOM_WEIGHT = 3.0  # was 2
SPRINT_RELAX = 0.3  # further relax of action_rate / smoothness from SPRINT_V0 to SPRINT_V1
SPRINT_V0, SPRINT_V1 = 5.0, 6.0


def apply_speed(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """The stride (:func:`apply_stride`), the axis-gated standstill and the clearance guard (also used by
    GapSpeed)."""
    cfg = apply_stride(cfg)
    R = cfg.rewards
    assert "zero_command_speed" in R and "axis_zero_command" not in R
    R.pop("zero_command_speed")
    R["axis_zero_command"] = RewardTermCfg(
        func=xr.axis_gated_zero_command, weight=AXIS_ZERO_COMMAND_WEIGHT, params={"command_name": "twist"},
    )
    return apply_clearance(cfg)


def apply_stride(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """The stride terms alone: front reach, swing braking work, touchdown rim match, stance wheel headroom and the
    sprint-speed smoothness relax (also the ``only_stride`` stage)."""
    R = cfg.rewards
    assert "front_touchdown_reach" not in R and "swing_negative_work" not in R
    R["front_touchdown_reach"] = RewardTermCfg(
        func=xr.touchdown_reach, weight=REACH_WEIGHT,
        params={
            "sensor_name": "wheels_ground_contact", "command_name": "twist",
            "asset_cfg": SceneEntityCfg("robot", body_names=tuple(f"{l}_thigh_link" for l in _FRONT), preserve_order=True),
            "site_cfg": SceneEntityCfg("robot", site_names=tuple(f"{l}_axle" for l in _FRONT), preserve_order=True),
            "wheel_ids": (0, 1), "x_lo": 0.0, "x_hi": REACH_MAX, "v0": REACH_V0, "v1": REACH_V1,
        },
    )
    R["swing_negative_work"] = RewardTermCfg(
        func=xr.swing_negative_work, weight=SWING_WORK_WEIGHT,
        params={
            "sensor_name": "wheels_ground_contact",
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=tuple(f"{l}_{j}_joint" for l in ("FL", "FR", "RL", "RR") for j in ("thigh", "calf")),
                preserve_order=True,
            ),
        },
    )
    assert R["touchdown_rim_match"].weight == -0.05 and R["stance_wheel_headroom"].weight == 2.0
    R["touchdown_rim_match"].weight = RIM_MATCH_WEIGHT
    R["stance_wheel_headroom"].weight = HEADROOM_WEIGHT
    for name in ("action_rate", "smoothness"):
        t = R[name]
        assert t.func is xr.speed_relaxed, name
        R[name] = RewardTermCfg(
            func=xr.speed_relaxed_two_stage, weight=t.weight,
            params={**t.params, "_v2": SPRINT_V0, "_v3": SPRINT_V1, "_relax2": SPRINT_RELAX},
        )
    return cfg


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_speed(apply_clear_stack_wheel(dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg(play=play), play))
