from xterra_loco.mjlab.terrains.drop_terrain import (
    HfDropPlatformTerrainCfg,
    HfDropTerrainCfg,
)

from xterra_loco.mjlab.terrains.bar_terrains import BoxBarRingsTerrainCfg
from xterra_loco.mjlab.terrains.obstacle_terrains import BoxScatteredBlocksTerrainCfg
from xterra_loco.mjlab.terrains.pothole_terrains import HfPerlinPotholeTerrainCfg
from xterra_loco.mjlab.terrains.stair_hills import BoxStairHillsTerrainCfg

__all__ = [
    "BoxBarRingsTerrainCfg",
    "BoxScatteredBlocksTerrainCfg",
    "HfPerlinPotholeTerrainCfg",
    "BoxStairHillsTerrainCfg",
    "HfDropPlatformTerrainCfg",
    "HfDropTerrainCfg",
]
