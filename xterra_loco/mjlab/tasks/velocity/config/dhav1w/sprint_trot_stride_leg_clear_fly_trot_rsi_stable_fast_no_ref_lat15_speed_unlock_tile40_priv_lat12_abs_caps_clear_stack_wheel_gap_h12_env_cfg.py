"""...Tile40PrivLat12AbsCapsClearStackWheelGap: the ClearStackWheel env (M.25 base) plus the wheel-cylinder
clearance barrier, weighted up on the obstacle columns. The CLEARANCE stage of M.25.

* ``leg_pair_clearance_xz`` is replaced by ClearGap's ``wheel_pair_clearance`` (M.24,
  :func:`apply_clear_gap`): the signed gap between the same-side wheel collision cylinders (FL-RL, FR-RR, the
  pairs in almost every sweep self-contact, REPORT_stage_analysis.md 6.6) as a barrier from 5 cm, -5 per
  second at the touch. Checked against MuJoCo's own geom distance (tests/test_clear_gap.py).
* The barrier is multiplied by ``OBSTACLE_GAIN`` on every column but ``flat`` (:func:`.rewards.terrain_scaled`,
  by spawn column): the self-contacts start at the first obstacle of a field at 3.3-4.7 m/s (6.4), in the
  basic E cases (bars, blocks, step, mixed, uneven) as well as the stacked ones. On the flat dash the wheels
  stay ~0.27 m apart radially, so the speed cost there is the base's.

Everything else is ClearStackWheel's; the network is unchanged, so model_6800 resumes strictly.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_gap_h12_env_cfg import apply_clear_gap
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_h12_env_cfg import TERRAIN_PROPORTIONS, apply_clear_stack_wheel
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg,
)

OBSTACLE_GAIN = 2.0  # barrier multiplier on every column but flat
_GAINS = {name: OBSTACLE_GAIN for name in TERRAIN_PROPORTIONS if name != "flat"}


def apply_gap(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """ClearGap's barrier, terrain-scaled (also used by the GapSpeed stage)."""
    cfg = apply_clear_gap(cfg)
    t = cfg.rewards["wheel_pair_clearance"]
    cfg.rewards["wheel_pair_clearance"] = RewardTermCfg(
        func=xr.terrain_scaled, weight=t.weight,
        params={"_inner": f"{xr.wheel_pair_clearance.__module__}.wheel_pair_clearance", "_gains": dict(_GAINS), **t.params},
    )
    return cfg


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_gap(apply_clear_stack_wheel(dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg(play=play), play))
