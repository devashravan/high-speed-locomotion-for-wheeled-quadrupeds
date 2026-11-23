"""SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat1LowCaps:
Tile40PrivLat1 with the per-terrain speed caps starting low.

Why (2026-11-24): the Tile40PrivLat1 scratch run began its hard-terrain caps at
3.0 (blocks, drop), 4.0 (obstacles) and 4.5 (random_rough, uneven) while the
fleet cap started at 0.5 m/s. A command is cut to the lower of the two, and the
cap exam only counts steps commanded above ``terrain_cap_band_frac`` (0.75) of
the column's cap, so for 1300 iterations no command reached any band:
``Metrics/twist/tcap_cnt`` stayed 0 and every ``terrain_speed_caps/fall_frac``,
``fall_lo``, ``fall_hi`` and ``rel_err`` was NaN. The caps could not move until
the fleet cap passed ~2.3 m/s, and then the first exam would judge a column at
a speed it had never been asked for.

Now every column starts at ``TCAP_START`` (2.0 m/s, just under the fleet cap
the run had at iteration 1200), so each exam runs from the first window and
each column earns its cap from its own tracking and falls. ``TCAP_FLOOR`` is
1.0 (was 2.0) so a column that cannot hold 2.0 can step back down instead of
being pinned at the old floor. Ceilings, step, the promote / demote bars and
everything else are Tile40PrivLat1's.

Resuming from a Tile40PrivLat1 checkpoint: the checkpoint carries the old
caps, so the curriculum runs with ``clamp_to_start`` (see
:func:`.curriculums.terrain_speed_caps_from_tracking`): the caps are pulled to
``TCAP_START`` once and kept from then on. The network and the deploy contract
are unchanged, so the checkpoint loads.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat1_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat1_h12_env_cfg,
)

TCAP_START = 2.0  # [m/s] every hard column (was 3.0 blocks / drop, 4.0 obstacles, 4.5 rough / uneven)
TCAP_FLOOR = 1.0  # [m/s] (was 2.0)


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat1_low_caps_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat1_h12_env_cfg(play=play)
    twist = cfg.commands["twist"]
    twist.terrain_speed_caps = {name: TCAP_START for name in twist.terrain_speed_caps}
    if play:  # play configs drop the curricula
        return cfg
    caps = cfg.curriculum["terrain_speed_caps"]
    caps.params = {
        **caps.params,
        "caps": {name: (TCAP_START, ceil) for name, (_start, ceil) in caps.params["caps"].items()},
        "floor": TCAP_FLOOR,
        "clamp_to_start": True,
    }
    return cfg
