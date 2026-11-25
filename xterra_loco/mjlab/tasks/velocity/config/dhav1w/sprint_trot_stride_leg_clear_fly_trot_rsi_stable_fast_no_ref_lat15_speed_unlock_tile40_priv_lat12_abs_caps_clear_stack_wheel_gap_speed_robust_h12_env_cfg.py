"""...Tile40PrivLat12AbsCapsClearStackWheelGapSpeedRobust: GapSpeed with the Robust stage's denser
disturbances everywhere. A QUEUED experiment of M.25, after the three parallel stages.

The Robust stage (M.22) changed two things: the axis-gated standstill (already in Speed and GapSpeed) and the
disturbance frequency, payload-free share 0.25 -> 0.10 and push cooldown 5-10 -> 3-6 s. It had the most
self-collision runs of all stages (stage mean 20.8, REPORT_stage_analysis.md 4.4): a payload compresses the
stance, which brings the same-side wheels closer. This stage asks whether the clearance barrier and the stack
curriculum let the fleet take the denser disturbances (Robust: fewest falls, 3.5) without those collisions.
In stack episodes the shorter cooldown is cut again by the stack (3-6 s -> 1.2-2.4 s at full intensity).
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_robust_h12_env_cfg import PAYLOAD_ZERO_FRAC, PUSH_COOLDOWN_S


def apply_robust_events(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """Robust's payload-free share and push cooldown (its reward change is already in the Speed stage)."""
    ev = cfg.events
    if "payload" in ev:  # the play configs drop the disturbance events
        assert ev["payload"].params["zero_frac"] == 0.25 and tuple(ev["push_force"].params["cooldown_s"]) == (5.0, 10.0)
        ev["payload"].params["zero_frac"] = PAYLOAD_ZERO_FRAC
        ev["push_force"].params["cooldown_s"] = PUSH_COOLDOWN_S
    return cfg


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_robust_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_robust_events(dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_h12_env_cfg(play=play))
