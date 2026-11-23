"""SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40:
SpeedUnlock with falls graded where they happen, 40 m tiles and 20 s episodes.

Why (2026-11-23): the curriculum grid is 20 rows (difficulty, along world x)
by one column per sub-terrain (along y) of 24 m tiles, and every robot spawns
at its tile centre facing a random heading. A straight run from rest
(2.5 m/s^2) leaves the tile after ~2.4 s at 5 m/s, so a sprinting robot spends
~12 % of a 30 s episode on the tile it is graded for and no episode stays on
it. Along x it reaches the same sub-terrain one row up or down, along y another
sub-terrain at the same row; yet every curriculum charged the fall to the spawn
tile: ``terrain_levels`` demoted the spawn level, ``terrain_speed_caps``
counted it against the spawn column's cap, and the flat speed exam failed on a
stumble after running onto random_rough. The flat column already logged 5-7 %
falls. No tile size or episode length fixes the attribution (60 m tiles and
10 s episodes still keep no 6 m/s run on its tile), so:

Grading (``fall_at_location`` on every curriculum in
``LOCATED_FALL_CURRICULA``; the robot's base position at reset is where the
episode ended): a fall demotes only on the env's own column at or below its
level, counts for a column's cap only on that column, and fails the flat exam
only on flat ground. Tracking-ratio promotion / demotion is unchanged.
``Curriculum/terrain_levels/offtile_frac``, ``offtile_fall_frac`` and
``fall_at/<name>`` show how often it happens.

More of each episode on the graded terrain (straight 5 m/s run: 12 % -> 27 %):
tiles 24 -> ``TILE_SIZE`` m, episodes 30 -> ``EPISODE_LENGTH_S`` s. Terrain
density is kept per square metre: obstacle and block counts scale with the
tile area, and the Perlin ``scale`` (noise periods per tile) with its side, so
the uneven bumps keep their width. random_rough is per-cell and the drop
pedestal is one 3 m platform at the spawn, so both are unchanged.

Rewards, commands, actuators, actor observations and the deploy contract are
SpeedUnlock's; the network is unchanged, so SpeedUnlock checkpoints resume.

Other tasks: call :func:`apply_tile40` (or :func:`scale_terrain_tiles` /
:func:`grade_falls_at_location` alone) on their cfg. Both raise instead of
silently skipping: on a sub-terrain type with no density rule, on a
spawn-tile-only curriculum (``terrain_levels_vel``), or when no curriculum
supports the grading.
"""

import copy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.terrains import (
    BoxFlatTerrainCfg,
    HfDiscreteObstaclesTerrainCfg,
    HfPerlinNoiseTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
)

from xterra_loco.mjlab.terrains import (
    BoxScatteredBlocksTerrainCfg,
    BoxStairHillsTerrainCfg,
    HfDropPlatformTerrainCfg,
)

from xterra_loco.mjlab.tasks.velocity.mdp import curriculums
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_h12_env_cfg,
)

TILE_SIZE = 40.0  # [m] (was 24)
EPISODE_LENGTH_S = 20.0  # [s] (was 30)

# Curricula that grade falls and support ``fall_at_location`` (matched by
# function, so the term name in ``cfg.curriculum`` does not matter).
LOCATED_FALL_CURRICULA = (
    curriculums.terrain_levels_tracking,
    curriculums.speed_from_tracking,
    curriculums.terrain_speed_caps_from_tracking,
    curriculums.terrain_band_speed_caps_from_tracking,
)
# Curricula that grade falls on the spawn tile and cannot do otherwise.
_SPAWN_TILE_ONLY_CURRICULA = ("terrain_levels_vel", "speed_from_terrain_level")

# Sub-terrains whose layout does not depend on the tile size, or that fill
# whatever tile they get: random_rough is per heightfield cell, the drop is one
# platform at the spawn, stair hills add rings until the tile is full, a pyramid
# keeps its slope (its peak grows with the tile: at 40 m a 0.4 slope tops out
# ~7.6 m instead of ~4.4 m).
_SIZE_FREE_SUB_TERRAINS = (
    BoxFlatTerrainCfg,
    HfRandomUniformTerrainCfg,
    HfDropPlatformTerrainCfg,
    BoxStairHillsTerrainCfg,
    HfPyramidSlopedTerrainCfg,
)


def scale_terrain_tiles(cfg: ManagerBasedRlEnvCfg, size: float) -> None:
    """Tiles of ``size`` m with the per-square-metre density of the current ones.

    Per-tile counts (obstacles, blocks) scale with the area, the Perlin
    ``scale`` (noise periods per tile) with the side. Raises on a sub-terrain
    type it does not know, rather than silently changing its density.
    """
    if cfg.scene.terrain is None or cfg.scene.terrain.terrain_generator is None:
        return
    gen = copy.deepcopy(cfg.scene.terrain.terrain_generator)  # never mutate a shared cfg
    assert gen.size[0] == gen.size[1], gen.size
    side = size / float(gen.size[0])
    area = side * side
    gen.size = (size, size)
    for name, sub in gen.sub_terrains.items():
        if isinstance(sub, HfDiscreteObstaclesTerrainCfg):
            sub.num_obstacles = round(sub.num_obstacles * area)
        elif isinstance(sub, BoxScatteredBlocksTerrainCfg):
            lo, hi = sub.count_range
            sub.count_range = (round(lo * area), round(hi * area))
        elif isinstance(sub, HfPerlinNoiseTerrainCfg):
            sub.scale = sub.scale * side
        elif not isinstance(sub, _SIZE_FREE_SUB_TERRAINS):
            raise TypeError(
                f"scale_terrain_tiles: sub-terrain {name!r} ({type(sub).__name__}) has no "
                "density rule; add one before resizing its tiles"
            )
        sub.size = (size, size)
    cfg.scene.terrain.terrain_generator = gen


def grade_falls_at_location(cfg: ManagerBasedRlEnvCfg) -> list[str]:
    """Turn on ``fall_at_location`` on every curriculum term that supports it.

    Returns the term names it set. Raises if the task grades falls with a
    curriculum that can only charge the spawn tile, or has none that supports it.
    """
    if not cfg.curriculum:
        raise ValueError("grade_falls_at_location: the task has no curriculum")
    blocked = [n for n, t in cfg.curriculum.items() if t.func.__name__ in _SPAWN_TILE_ONLY_CURRICULA]
    if blocked:
        raise ValueError(
            f"grade_falls_at_location: {blocked} only grade the spawn tile; "
            "switch them to the *_tracking curricula first"
        )
    names = [n for n, t in cfg.curriculum.items() if t.func in LOCATED_FALL_CURRICULA]
    if not names:
        raise ValueError("grade_falls_at_location: no curriculum term supports fall_at_location")
    for n in names:
        cfg.curriculum[n].params["fall_at_location"] = True
    return names


def apply_tile40(
    cfg: ManagerBasedRlEnvCfg,
    play: bool = False,
    tile_size: float = TILE_SIZE,
    episode_length_s: float = EPISODE_LENGTH_S,
) -> ManagerBasedRlEnvCfg:
    """Location-graded falls, ``tile_size`` m tiles and ``episode_length_s`` s
    episodes on any task's cfg (the play episode length is left alone)."""
    scale_terrain_tiles(cfg, tile_size)
    if not play:
        cfg.episode_length_s = episode_length_s
    if cfg.curriculum:  # play cfgs drop the curriculum
        grade_falls_at_location(cfg)
    return cfg


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_h12_env_cfg(play=play)
    return apply_tile40(cfg, play=play)
