"""...Tile40PrivLat12AbsCapsCeil: the AbsCapsSettle env with every per-terrain command-cap ceiling raised by 0.5 m/s.

The per-terrain caps (``terrain_speed_caps``) rise by one step while a column's exam passes (tracking error under the
promotion bar and the one-sided Wilson bound on the failure share under 0.10) and are clamped to the column's ceiling.
In the Settle run (iterations 3200 -> 6126) uneven stood at 5.43 m/s of its 5.5 ceiling and drop at its 5.0 ceiling
(training falls 2.6 % and 9.0 %), so a column that keeps meeting the criteria had nowhere to go. Each ceiling is raised
by ``CEILING_STEP`` = 0.5 m/s; starts, floor, step and every promotion / demotion bar are unchanged, so a cap only
moves up where the exam still passes:

    column         ceiling (was -> now)
    random_rough   5.5 -> 6.0
    obstacles      5.5 -> 6.0
    uneven         5.5 -> 6.0
    blocks         5.0 -> 5.5
    drop           5.0 -> 5.5

Used as the parent of the Clear, Success, Robust and All stages (the WheelMean stage, already training, keeps the
Settle ceilings). Rewards, observations, commands, events, terminations, the fleet speed exam and the deploy
contract are the Settle env's. The fleet cap's own ceiling (``x_max`` 7.5) is not touched.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_h12_env_cfg,
)

CEILING_STEP = 0.5  # [m/s] added to every per-terrain ceiling


def apply_ceil(cfg: ManagerBasedRlEnvCfg, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Raise the per-terrain cap ceilings by ``CEILING_STEP`` (also used by the stages built on this env)."""
    if play:  # play configs drop the curricula
        return cfg
    caps = cfg.curriculum["terrain_speed_caps"]
    raised = {name: (start, ceil + CEILING_STEP) for name, (start, ceil) in caps.params["caps"].items()}
    caps.params = {**caps.params, "caps": raised}
    return cfg


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_ceil_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_ceil(
        dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_h12_env_cfg(
            play=play
        ),
        play,
    )
