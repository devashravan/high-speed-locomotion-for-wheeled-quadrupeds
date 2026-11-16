"""SprintTrotStrideLegClearFloor: SprintTrotStrideLegClear with the speed cap
allowed to fall 0.4 m/s below the best cap reached (was 0.2).

Why (LegClear run 2026-11-16_18-54-10, resumed from model_35500): the cap fell
6.2 -> 6.0 m/s, the floor (best 6.2 - 0.2), by iteration 36300 and stayed
there while the at-cap error kept rising (0.72 m/s at 35900, 1.03 at 37500;
relative 0.128 -> 0.186) above the cut bar (0.14 x cap = 0.84). The exam
asked for a cut it could not make. The custom eval of model_36700 tops out
below 5 m/s. With the floor at best - 0.4 (5.8 m/s from best 6.2) the cap can
follow the error down; it rises again on the usual raise bar (at-cap error
< 0.10 x cap). Resume from model_35900 (lowest at-cap error of the run, rear
legs already apart).
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_h12_env_cfg import dhav1w_sprint_trot_stride_leg_clear_h12_env_cfg

MAX_DROP_BELOW_BEST = 0.4  # [m/s], was 0.2


def dhav1w_sprint_trot_stride_leg_clear_floor_h12_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """SprintTrotStrideLegClear + speed-cap floor at best - 0.4 m/s."""
    cfg = dhav1w_sprint_trot_stride_leg_clear_h12_env_cfg(play=play)
    if play:  # play configs drop the curricula
        return cfg
    sl = cfg.curriculum["speed_levels"]
    sl.params = {**sl.params, "max_drop_below_best": MAX_DROP_BELOW_BEST}
    return cfg
