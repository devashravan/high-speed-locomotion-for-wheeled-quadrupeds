"""...Tile40PrivLat12AbsCapsSuccess: the AbsCapsCeil env (AbsCapsSettle with the per-terrain cap ceilings +0.5) with collision-aware speed-cap exams and a bounded fleet cap.

Stage 3 of the report's plan (MOE_IMPLEMENTATION_REPORT.md, M.22). Evidence from the Settle run (TensorBoard,
iterations 3200 -> 7000): the fleet cap reached 6.1 m/s at iteration ~4500 and stayed, while the at-cap absolute
error rose 0.2 -> 0.71 m/s; blocks (3.3 m/s) and obstacles (4.25) kept 12.7 % / 14.0 % training fall fractions;
and the sweeps lost terrain cases to SELF-COLLISIONS (9 / 16 runs for 4400 / 5400), which no cap exam saw
because a self-contact does not end an episode in this env.

Changes (curricula only; rewards, events, commands, observations, terminations and the contract are the parent's):

* ``terrain_speed_caps`` and ``speed_levels`` get ``fail_on_self_collision``: an exam episode that touched
  itself (episode sum of the ``self_collision`` reward term) counts as a fall. A terrain cap only rises on
  collision-free route completion (its one-sided 95 % Wilson bound on the failure share must be under 0.10,
  ``fall_conf_z`` 1.645, as before) and falls when collisions pile up, and the fleet cap exam is collision-free
  as well.
* ``speed_levels.raise_ceiling`` = ``FLEET_CAP_RAISE_CEILING`` (6.5): model_4400's fleet cap is 6.1 m/s; the exam still
  decides every raise (at-cap error under ``max(0.35, 0.10 x cap)`` and collision-free, so none while the error is
  0.71 m/s), but a raise stops at 6.5 while the terrain caps catch up (6.5 is also the ``cap_full`` of the tracking
  weights). A cap already above it is kept. The curriculum's own ceiling ``x_max`` 7.5 and the other bars are unchanged.

Not done here (listed in M.22): sampling extra episodes at the current cap and the adjacent speed bin while a
window is undecided, and per-terrain x per-speed-bin success tables.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_ceil_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_ceil_h12_env_cfg,
)

FLEET_CAP_RAISE_CEILING = 6.5  # [m/s] the fleet cap may be raised up to this (model_4400's cap is 6.1)


def apply_success(cfg: ManagerBasedRlEnvCfg, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Make the cap exams collision-aware and freeze the fleet cap (also used by the combined stage)."""
    if play:  # play configs drop the curricula
        return cfg
    assert "self_collision" in cfg.rewards, "the exams read the self_collision reward's episode sum"
    caps = cfg.curriculum["terrain_speed_caps"]
    caps.params = {**caps.params, "fail_on_self_collision": True}
    speed = cfg.curriculum["speed_levels"]
    speed.params = {**speed.params, "fail_on_self_collision": True, "raise_ceiling": FLEET_CAP_RAISE_CEILING}
    return cfg


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_success_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_success(
        dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_ceil_h12_env_cfg(
            play=play
        ),
        play,
    )
