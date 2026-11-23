"""SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat1:
SpeedUnlockTile40Priv with lateral commands up to +-1 m/s, the ceiling growing
with the terrain row.

Why (2026-11-24): the lateral command range was +-0.6 m/s for the whole fleet;
the user asked for +-1 m/s. A sidestep on the hardest rows is the riskiest
command there is, so the ceiling follows each env's own terrain row
(``LATERAL_CAP_BY_ROW``: 0.5 m/s on row 0 -> 1.0 m/s on the last row, linear;
``XTerraVelocityCommandCfg.lateral_cap_by_row``). Every lane that draws a
lateral command (uniform sample, turning sprints, at-cap, axis-only sidesteps,
probes) uses that ceiling. Play and eval (no curriculum) use the full +-1 m/s.

``ranges.lin_vel_y`` becomes +-``LATERAL_MAX``, so ``deploy.yaml`` records
+-1 m/s. Yaw, the forward speed curriculum, rewards, actor, critic and the deploy
contract are SpeedUnlockTile40Priv's; the network is unchanged, so a
Tile40Priv checkpoint resumes here.
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_h12_env_cfg,
)

LATERAL_MAX = 1.0  # [m/s] (was 0.6)
LATERAL_CAP_BY_ROW = (0.5, LATERAL_MAX)  # [m/s] on row 0, on the last row


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat1_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_h12_env_cfg(play=play)
    twist = cfg.commands["twist"]
    twist.ranges = dataclasses.replace(twist.ranges, lin_vel_y=(-LATERAL_MAX, LATERAL_MAX))
    twist.lateral_cap_by_row = LATERAL_CAP_BY_ROW
    return cfg
