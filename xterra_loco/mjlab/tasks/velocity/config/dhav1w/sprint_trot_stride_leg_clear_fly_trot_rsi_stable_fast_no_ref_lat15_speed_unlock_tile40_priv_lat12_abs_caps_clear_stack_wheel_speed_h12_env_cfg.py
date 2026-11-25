"""...Tile40PrivLat12AbsCapsClearStackWheelSpeed: the ClearStackWheel env (M.25 base) with the legs paid to
carry the speed the wheels no longer may. The SPEED stage of M.25.

Why (REPORT_stage_analysis.md 7, 9, 15; Findings_and_suggestions.md ranks 3 and 7): every checkpoint holds
5.0-5.5 m/s on the flat, of which the wheel rim gives 3.22-3.30 and the legs the rest; with the base's wheel
headroom the rim drops to ~3.1-3.2 m/s, so the legs must give more. The knees are the bottleneck: calf speed
p95 is 0.65-0.71 of its zero-torque speed (12.15 rad/s), so the calf has little torque left at speed, while
the thighs run at ~0.31 of theirs and 55-70 % of their torque (p99): headroom the gait does not use.

* **Torque sharing** (rank 3, Shin et al. 2023): new ``calf_envelope`` (:func:`.rewards.leg_torque_soft_limit`
  on the calves): their use of the measured torque-speed curve above ``CALF_SOFT_AT_SPEED`` 0.75, from a
  commanded 4.5 to 5.5 m/s on (0.97 below, i.e. off). A stride that leans on the knees at speed costs; one
  that sweeps with the thighs does not. The all-leg 0.90 -> 0.97 limit is unchanged.
* **Smoothness at sprint speed** (rank 7): ``action_rate`` and ``smoothness`` keep their 50 % relax from
  3.2-4.2 m/s and lose another ``SPRINT_RELAX`` 30 % from 5 to 6 m/s (together ~0.6 per step in the stage
  runs, the largest costs on a fast stride). Standstill and low speed keep their full damping.
* **Straight running** (from the Robust stage): ``zero_command_speed`` is replaced by Robust's
  ``axis_zero_command`` (:func:`.rewards.axis_gated_zero_command`, -2): vy and yaw rate charged whenever their
  commands are zero, also while running forward. The hardware dash runs without the sweep's heading hold
  (final heading error 0.7-47.9 degrees in 100 m, 4.8). Robust's own speed edge over Clear (stage mean 19.45
  vs 19.86 s) is shared by WheelMean and Success, so it is mostly Clear's caution, not this term: it is here
  for the drift, and only Robust's reward change is taken (its denser payload and pushes are the
  GapSpeedRobust stage).

Everything else is ClearStackWheel's; the network is unchanged, so model_6800 resumes strictly.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_h12_env_cfg import TERRAIN_PROPORTIONS, apply_clear_stack_wheel
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_robust_h12_env_cfg import AXIS_ZERO_COMMAND_WEIGHT

CALF_SOFT_AT_SPEED = 0.75  # calf torque-curve use charged above this at speed
CALF_SOFT_BELOW = 0.97  # ... and above this below CALF_V0 (effectively off)
CALF_V0, CALF_V1 = 4.5, 5.5  # [m/s] commanded vx over which the limit tightens
CALF_ENVELOPE_WEIGHT = -6.0  # PROVISIONAL
SPRINT_RELAX = 0.3  # further relax of action_rate / smoothness from SPRINT_V0 to SPRINT_V1
SPRINT_V0, SPRINT_V1 = 5.0, 6.0


def apply_speed(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """Calf envelope, sprint-speed smoothness relax and the axis-gated standstill (also used by GapSpeed)."""
    R = cfg.rewards
    assert "calf_envelope" not in R
    R["calf_envelope"] = RewardTermCfg(
        func=xr.leg_torque_soft_limit, weight=CALF_ENVELOPE_WEIGHT,
        params={
            "soft_limit": CALF_SOFT_BELOW, "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_calf_joint",)),
            "command_name": "twist", "relax_soft_limit": CALF_SOFT_AT_SPEED, "relax_v0": CALF_V0, "relax_v1": CALF_V1,
            "relax_terrains": tuple(TERRAIN_PROPORTIONS),
        },
    )
    for name in ("action_rate", "smoothness"):
        t = R[name]
        assert t.func is xr.speed_relaxed, name
        R[name] = RewardTermCfg(
            func=xr.speed_relaxed_two_stage, weight=t.weight,
            params={**t.params, "_v2": SPRINT_V0, "_v3": SPRINT_V1, "_relax2": SPRINT_RELAX},
        )
    assert "zero_command_speed" in R and "axis_zero_command" not in R
    R.pop("zero_command_speed")
    R["axis_zero_command"] = RewardTermCfg(
        func=xr.axis_gated_zero_command, weight=AXIS_ZERO_COMMAND_WEIGHT, params={"command_name": "twist"},
    )
    return cfg


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_speed(apply_clear_stack_wheel(dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg(play=play), play))
