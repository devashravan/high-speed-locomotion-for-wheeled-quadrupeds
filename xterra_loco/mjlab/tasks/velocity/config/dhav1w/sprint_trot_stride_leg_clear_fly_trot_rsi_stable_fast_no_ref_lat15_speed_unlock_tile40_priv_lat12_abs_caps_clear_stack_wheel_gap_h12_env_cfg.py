"""...Tile40PrivLat12AbsCapsClearStackWheelGap: the ClearStackWheel env (M.25 base) plus the leg-pair clearance
barriers, weighted up on the obstacle columns. The CLEARANCE stage of M.25.

:func:`apply_clearance` (also the Speed stage's guard for its longer stroke):

* ``leg_pair_clearance_xz`` is replaced by ClearGap's ``wheel_pair_clearance`` (M.24, :func:`apply_clear_gap`): the
  signed gap between the same-side wheel collision cylinders (FL-RL, FR-RR, the pairs in almost every sweep
  self-contact, REPORT_stage_analysis.md 6.6) as a barrier from 5 cm, -5 per second at the touch. Checked against
  MuJoCo's own geom distance (tests/test_clear_gap.py).
* New ``wheel_calf_clearance`` (:func:`.rewards.wheel_calf_clearance`): the front wheel cylinder against the rear
  lower calf cylinder of the same side (FL-RL_calf3, FR-RR_calf3, the next most frequent pair), from
  ``CALF_SAFE_GAP`` 4 cm, same weight. Checked against MuJoCo too (tests/test_m25_stages.py).

Here both are multiplied by ``OBSTACLE_GAIN`` on every column but ``flat`` (:func:`.rewards.terrain_scaled`, by
spawn column): the self-contacts start at the first obstacle of a field at 3.3-4.7 m/s (6.4), in the basic E
cases (bars, blocks, step, mixed, uneven) as well as the stacked ones.

Everything else is ClearStackWheel's; the network is unchanged, so model_6800 resumes strictly.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_gap_h12_env_cfg import (
    WHEEL_GAP_WEIGHT,
    WHEEL_HALF_WIDTH,
    WHEEL_RADIUS,
    apply_clear_gap,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_h12_env_cfg import TERRAIN_PROPORTIONS, apply_clear_stack_wheel
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg,
)

CALF_PAIRS = (("FL_wheel", "RL_calf_collision3"), ("FR_wheel", "RR_calf_collision3"))
CALF_SAFE_GAP = 0.04  # [m]
CALF_GAP_WEIGHT = WHEEL_GAP_WEIGHT  # -5
OBSTACLE_GAIN = 2.0  # barrier multiplier on every column but flat
_GAINS = {name: OBSTACLE_GAIN for name in TERRAIN_PROPORTIONS if name != "flat"}


def obstacle_gains(cfg: ManagerBasedRlEnvCfg) -> dict[str, float]:
    """``OBSTACLE_GAIN`` on every column of ``cfg``'s terrain but flat (Clear alone has no ``bars``)."""
    return {n: g for n, g in _GAINS.items() if n in cfg.scene.terrain.terrain_generator.sub_terrains}
CLEARANCE_TERMS = ("wheel_pair_clearance", "wheel_calf_clearance")


def apply_clearance(cfg: ManagerBasedRlEnvCfg, gains: dict[str, float] | None = None) -> ManagerBasedRlEnvCfg:
    """Wheel-pair and wheel-calf barriers, scaled per column by ``gains`` (None = 1 everywhere). A config that
    already has them keeps its own (the GapSpeed stage applies Gap's first, then Speed's guard)."""
    R = cfg.rewards
    if all(t in R for t in CLEARANCE_TERMS):
        return cfg
    cfg = apply_clear_gap(cfg)
    R["wheel_calf_clearance"] = RewardTermCfg(
        func=xr.wheel_calf_clearance, weight=CALF_GAP_WEIGHT,
        params={"pairs": CALF_PAIRS, "wheel_radius": WHEEL_RADIUS, "wheel_half_len": WHEEL_HALF_WIDTH,
                "safe_gap": CALF_SAFE_GAP},
    )
    if gains:
        for name in CLEARANCE_TERMS:
            t = R[name]
            R[name] = RewardTermCfg(
                func=xr.terrain_scaled, weight=t.weight,
                params={"_inner": f"{t.func.__module__}.{t.func.__name__}", "_gains": dict(gains), **t.params},
            )
    return cfg


def apply_gap(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """Both barriers, x``OBSTACLE_GAIN`` off the flat column (also used by the GapSpeed stage)."""
    return apply_clearance(cfg, obstacle_gains(cfg))


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_gap(apply_clear_stack_wheel(dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg(play=play), play))
