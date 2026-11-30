"""Phase15 tile: scattered sharp blocks (the scenario sweep's ``blocks``), built from boxes.

The sweep's ``blocks_10cm`` track (``scripts/_track_builder.py``) is random boxes 0.3-0.6 m on a
side, 50-100 % of 10 cm tall, anywhere across the lane: usually ONE wheel meets a vertical face.
p14_1500 fell there (8.5 kN on one front wheel, yaw 2.5 rad/s, nose-dive). Our ``obstacles`` tile
is a heightfield with 20 cm cells, so its 10 cm blocks have ~27 deg ramps, never a vertical face.

Boxes on a flat floor, like the sweep and like ``curb_terrain``: the faces are truly vertical and a
box-wheel pair makes a handful of contacts (no heightfield contact overflow on the GPU).
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.primitive_terrains import make_plane
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput


def block_boxes(cfg: "BoxBlocksTerrainCfg", difficulty: float,
                rng: np.random.Generator) -> list[tuple[float, float, float, float, float]]:
    """Blocks as (cx, cy, sx, sy, h) in tile-centred metres, none on the spawn platform."""
    d = float(np.clip(difficulty, 0.0, 1.0))
    h_max = float(cfg.height_range[0] + d * (cfg.height_range[1] - cfg.height_range[0]))
    half = 0.5 * np.asarray(cfg.size, dtype=float) - cfg.border
    mean_side = 0.5 * sum(cfg.block_size)
    n = int(cfg.density * (2 * half[0]) * (2 * half[1]) / mean_side ** 2)
    plat = 0.5 * cfg.platform_width
    out = []
    for _ in range(n):
        sx, sy = rng.uniform(*cfg.block_size, size=2)
        cx = rng.uniform(-half[0] + 0.5 * sx, half[0] - 0.5 * sx)
        cy = rng.uniform(-half[1] + 0.5 * sy, half[1] - 0.5 * sy)
        if abs(cx) < plat + 0.5 * sx and abs(cy) < plat + 0.5 * sy:
            continue                              # keep the spawn platform clear
        out.append((cx, cy, sx, sy, h_max * rng.uniform(*cfg.height_frac)))
    return out


@dataclass(kw_only=True)
class BoxBlocksTerrainCfg(SubTerrainCfg):
    height_range: tuple[float, float] = (0.05, 0.12)
    """Tallest block at difficulty 0 -> 1 [m]; each block is ``height_frac`` of it (sweep: 0.5-1)."""
    height_frac: tuple[float, float] = (0.5, 1.0)
    block_size: tuple[float, float] = (0.30, 0.60)
    density: float = 0.12
    """Fraction of the tile covered (sweep lane: 0.30). Lower here: a 24 m tile at 0.30 is ~850 boxes."""
    platform_width: float = 1.5
    border: float = 0.5

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        body = spec.body("terrain")
        floor = make_plane(body, self.size, 0.0, center_zero=False)
        geoms = [TerrainGeometry(geom=floor[0], color=(0.5, 0.5, 0.5, 1.0))]
        cx0, cy0 = 0.5 * self.size[0], 0.5 * self.size[1]
        for cx, cy, sx, sy, h in block_boxes(self, difficulty, rng):
            g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.5 * sx, 0.5 * sy, 0.5 * h),
                              pos=(cx0 + cx, cy0 + cy, 0.5 * h))
            geoms.append(TerrainGeometry(geom=g, color=(0.42, 0.40, 0.45, 1.0)))
        return TerrainOutput(origin=np.array([cx0, cy0, 0.0]), geometries=geoms)
