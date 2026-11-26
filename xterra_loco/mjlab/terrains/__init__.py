from xterra_loco.mjlab.terrains.drop_terrain import (
    HfDropPlatformTerrainCfg,
    HfDropTerrainCfg,
)

from xterra_loco.mjlab.terrains.heightfield_terrains import HfBumpsTerrainCfg
from xterra_loco.mjlab.terrains.obstacle_terrains import (
    BoxHurdleRingsTerrainCfg,
    BoxPotholeDeckTerrainCfg,
    BoxScatteredBlocksTerrainCfg,
)
from xterra_loco.mjlab.terrains.stair_hills import BoxStairHillsTerrainCfg

__all__ = [
    "BoxHurdleRingsTerrainCfg",
    "BoxPotholeDeckTerrainCfg",
    "BoxScatteredBlocksTerrainCfg",
    "HfBumpsTerrainCfg",
    "BoxStairHillsTerrainCfg",
    "HfDropPlatformTerrainCfg",
    "HfDropTerrainCfg",
]
