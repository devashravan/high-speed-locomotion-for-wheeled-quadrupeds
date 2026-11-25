"""...Tile40PrivLat12AbsCapsClearGap: the AbsCapsClear env with the same-side wheel clearance term replaced by a
geometric barrier on the wheel cylinders.

Stage M.24 (MOE_IMPLEMENTATION_REPORT.md; rank 1 of Findings_and_suggestions.md). Resumes ``model_6800`` of the
Clear run (85/93, 5 self-collision runs, 19.36 s flat dash: the best-balanced checkpoint of stages 1-4, M.23).

Why (REPORT_stage_analysis.md, 6.6 and 11):

* In almost every sweep run with a self-collision, the colliding pair is the same-side front and rear WHEEL (FL-RL,
  FR-RR, wheel collision cylinder on wheel collision cylinder). Contacts are brief (median 0.015 s for clear_6800)
  and start mostly in the first 10 m of an obstacle field at 3.3-4.7 m/s. In ``stack_bars`` the first contact at the
  first bar (x ~ 3.9 m) comes ~2 s before the fall.
* The Clear termination already ends an episode at the touch, but nothing warns before it. ``leg_pair_clearance_xz``
  (-2, axle gap in the base x-z plane under 0.19 m, scale 0.03) starts only 1.8 cm before two coplanar wheels touch
  (2 x 0.086 m = 0.172 m) and pays at most ``2 x (0.018 / 0.03)^2 = 0.72`` per second at the touch. It averaged
  -3.4e-4 per step in the Clear run. It also ignores the lateral offset of the two wheels: with the hips abducting up
  to +-0.84 rad, a pair with the wheels side by side is charged, and a pair overlapping in y is charged only by its
  x-z gap.

Change, and nothing else:

* ``leg_pair_clearance_xz`` removed. New ``wheel_pair_clearance`` (:func:`.rewards.wheel_pair_clearance`) on the
  same pairs: the signed gap between the two wheel collision cylinders (radius 0.086 m, half-width 0.027 m, from
  ``dhav1w.xml``), with each axis taken from its wheel body's y axis, as a barrier
  ``(relu(SAFE_GAP - gap) / SAFE_GAP)^2``. It is 0 beyond 5 cm, 0.25 at 2.5 cm and 1 at the touch. Weight
  ``WHEEL_GAP_WEIGHT`` -5 costs 5 per second at the touch, about the speed reward's ~4 per second, and 1.25 per second
  at 2.5 cm.
* In normal stance the same-side wheels are ~0.27 m apart radially, so the barrier binds only near a clash. The
  weight is PROVISIONAL: check ``Episode_Reward/wheel_pair_clearance`` against the Clear run's
  ``Episode_Termination/self_collision`` (0.6-0.7 per iteration) in the first few hundred iterations, and the flat dash
  in the sweep. Raise it if the terminations don't fall; lower it if the dash slows.

The self-collision termination, ``self_collision`` (-20), ``leg_pair_clearance`` (left-right), the Ceil ceilings,
rewards, observations, commands, events, curricula and the deploy contract are Clear's. The network is unchanged, so
a Clear checkpoint resumes strictly.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import LEG_ORDER
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_acs_short_stance_h12_env_cfg import (
    XZ_PAIRS,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg,
)

WHEEL_BODIES = tuple(f"{leg}_wheel" for leg in LEG_ORDER)  # FL, FR, RL, RR
WHEEL_PAIRS = XZ_PAIRS  # FL-RL, FR-RR
WHEEL_RADIUS = 0.086  # [m] wheel collision cylinder (dhav1w.xml)
WHEEL_HALF_WIDTH = 0.027  # [m]
SAFE_GAP = 0.05  # [m] the barrier starts here
MIN_GAP = -0.02  # [m] the gap is clamped here (penetration), so the barrier is at most (0.07 / 0.05)^2 ~ 2
WHEEL_GAP_WEIGHT = -5.0  # PROVISIONAL, see the module docstring


def apply_clear_gap(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """Replace ``leg_pair_clearance_xz`` with the wheel-cylinder barrier (also usable by a combined stage)."""
    R = cfg.rewards
    assert "self_collision" in cfg.terminations, "builds on the Clear env (self-collision termination)"
    assert "leg_pair_clearance_xz" in R and "wheel_pair_clearance" not in R
    R.pop("leg_pair_clearance_xz")
    R["wheel_pair_clearance"] = RewardTermCfg(
        func=xr.wheel_pair_clearance, weight=WHEEL_GAP_WEIGHT,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODIES, preserve_order=True),
            "pairs": WHEEL_PAIRS, "radius": WHEEL_RADIUS, "half_len": WHEEL_HALF_WIDTH,
            "safe_gap": SAFE_GAP, "min_gap": MIN_GAP,
        },
    )
    return cfg


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_gap_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_clear_gap(
        dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg(
            play=play
        )
    )
