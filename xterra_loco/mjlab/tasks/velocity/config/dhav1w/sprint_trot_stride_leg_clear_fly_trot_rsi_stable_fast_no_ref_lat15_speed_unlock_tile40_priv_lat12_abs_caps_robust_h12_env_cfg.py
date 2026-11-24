"""...Tile40PrivLat12AbsCapsRobust: the AbsCapsCeil env (AbsCapsSettle with the per-terrain cap ceilings +0.5) with more stacked disturbances and a per-axis standstill penalty.

Stage 4 of the report's plan (MOE_IMPLEMENTATION_REPORT.md, M.22).

* **Stacked disturbances (report 8.2, frequency only).** Every single factor of the judge's stack (payload, pushes,
  friction, latency, noise) passes alone in the 4400 sweep (C 28/28, D 23/23, F 10/10, G 11/11) and ``stack_flat``
  passes 3/3, but ``stack_uneven`` and ``stack_bars`` fail (falls by roll / pitch above 70 degrees, 5 of 6): the
  failures need the terrain together with the load and the pushes. The Settle env draws each factor independently,
  so the combination is rare: 25 % of the episodes have no payload, and a push comes every 5-10 s. Here the share
  without payload falls 0.25 -> ``PAYLOAD_ZERO_FRAC`` and the push cooldown 5-10 s -> ``PUSH_COOLDOWN_S``, so loaded
  episodes meet pushes (up to 300 N, level-scaled) on obstacles about twice as often. The RANGES (payload 10-15 kg
  with the whole-robot COM shift, 200-300 N, friction 0.25-1.5, latency, noise) are the parent's: the report asks for
  physically plausible ranges, and no one-factor-out diagnosis of the stacked failures exists yet
  (``scripts/stack_ablation.sh`` runs it; a local single-seed run of ``stack_uneven`` passed where the server run fell,
  so the factor behind the failures is not known). This stage tests only whether meeting the combination more often
  helps.
* **Axis-gated standstill (report 9.3).** ``zero_command_speed`` (charges ``||v_xy||`` whenever the LINEAR command is
  zero) is replaced by :func:`xterra_loco.mjlab.tasks.velocity.mdp.rewards.axis_gated_zero_command`: vx only while the
  commanded vx is zero, vy only while vy is, yaw rate only while yaw is, wheel rim speed only while the whole twist is
  zero; each beyond a 0.03 m/s (rad/s) dead zone taken from the commanded-zero axes of the 4400 sweep (mean |v|
  0.006-0.040 m/s, mean |wz| 0.008-0.058 rad/s). Same weight (-2).

Observations, actor, commands, terminations, curricula and the deploy contract are the parent's.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_h12_env_cfg import (
    ZERO_COMMAND_SPEED_WEIGHT,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_ceil_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_ceil_h12_env_cfg,
)

PAYLOAD_ZERO_FRAC = 0.10  # was 0.25 (share of episodes without payload)
PUSH_COOLDOWN_S = (3.0, 6.0)  # was (5.0, 10.0)
AXIS_ZERO_COMMAND_WEIGHT = ZERO_COMMAND_SPEED_WEIGHT  # -2, the weight of the term it replaces


def apply_robust(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """More stacked disturbances and the per-axis standstill penalty (also used by the combined stage)."""
    ev = cfg.events
    if "payload" in ev:  # the play configs drop the disturbance events
        assert ev["payload"].params["zero_frac"] == 0.25 and tuple(ev["push_force"].params["cooldown_s"]) == (5.0, 10.0)
        ev["payload"].params["zero_frac"] = PAYLOAD_ZERO_FRAC
        ev["push_force"].params["cooldown_s"] = PUSH_COOLDOWN_S
    R = cfg.rewards
    assert "zero_command_speed" in R and "axis_zero_command" not in R
    R.pop("zero_command_speed")
    R["axis_zero_command"] = RewardTermCfg(
        func=xr.axis_gated_zero_command, weight=AXIS_ZERO_COMMAND_WEIGHT, params={"command_name": "twist"},
    )
    return cfg


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_robust_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_robust(
        dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_ceil_h12_env_cfg(
            play=play
        )
    )
