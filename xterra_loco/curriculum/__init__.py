"""Tracking-gated speed curriculum (pure torch, no mjlab import).

The mjlab-facing wrappers live in ``xterra_loco/mjlab/tasks/velocity/mdp``;
this package holds the logic so it can be unit-tested on CPU.
"""

from .tracking import (
    ATCAP_ERR_KEY,
    ATCAP_STEPS_KEY,
    ATCAP_YAW_KEY,
    CMD_DIST_KEY,
    PROGRESS_KEY,
    accumulate_progress,
    command_cap,
    percmd_std,
    speed_from_tracking,
    tag_command_cap,
    tag_episode_start,
    terrain_levels_progress,
)
from .yaw import yaw_from_tracking

__all__ = [
    "ATCAP_ERR_KEY",
    "ATCAP_STEPS_KEY",
    "ATCAP_YAW_KEY",
    "CMD_DIST_KEY",
    "PROGRESS_KEY",
    "accumulate_progress",
    "command_cap",
    "percmd_std",
    "speed_from_tracking",
    "tag_command_cap",
    "tag_episode_start",
    "terrain_levels_progress",
    "yaw_from_tracking",
]
