"""Custom terrain generators (mirrors ``mjlab/terrains/``).

``HfDropTerrainCfg`` / ``HfDropPlatformTerrainCfg``: the drop column of xTerra's
starter task. The other tasks use mjlab's built-in sub-terrains.
"""

from xterra_loco.mjlab.terrains.drop_terrain import (
    HfDropPlatformTerrainCfg,
    HfDropTerrainCfg,
)

__all__ = ["HfDropPlatformTerrainCfg", "HfDropTerrainCfg"]
