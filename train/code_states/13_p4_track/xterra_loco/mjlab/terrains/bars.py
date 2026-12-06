"""Thin bars ("hurdles") over a whole tile, for blind stepping over something taller than the wheel.

The evaluator course's hurdle section is four bars 12 cm high and 5 cm deep, 2 m apart (18 cm in
its HARD variant). A 0.086 m wheel cannot roll over a 12 cm bar: the leg has to lift it, and the
hind wheel then has to follow while the front one is already back on the ground. The obstacles
column's boxes are 0.3-1.0 m wide, so nothing in training was ever a bar, and Run 3's late
checkpoints stall with their rear wheels against the second hurdle (analysis/s5j).

This tile is a flat slab with concentric thin square rings (exact box faces, as in
``stair_hills.py``) spaced ``spacing_range`` apart, so a robot meets a bar every 1.5-2.5 m
whichever way it drives. The curriculum difficulty sets the height, ``bar_height_range[0]`` at 0
to ``bar_height_range[1]`` at 1; the bar depth is drawn once per tile from ``bar_depth_range``.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import (
    SubTerrainCfg,
    TerrainGeometry,
    TerrainOutput,
)

from xterra_loco.mjlab.terrains.stair_hills import BoxStairHillsTerrainCfg

_SLAB = 1.0  # ground slab thickness below z = 0 (no tunnelling)
_GROUND_RGBA = (0.45, 0.45, 0.45, 1.0)
_BAR_RGBA = (0.80, 0.55, 0.20, 1.0)


def bar_height(difficulty: float, bar_height_range: tuple[float, float]) -> float:
    """Bar height [m] for a curriculum difficulty in [0, 1] (linear between the range ends)."""
    d = float(np.clip(difficulty, 0.0, 1.0))
    return bar_height_range[0] + d * (bar_height_range[1] - bar_height_range[0])


@dataclass(kw_only=True)
class BoxBarsTerrainCfg(SubTerrainCfg):
    """Concentric thin bars around a flat spawn platform."""

    bar_height_range: tuple[float, float] = (0.04, 0.15)
    """Bar height at difficulty 0 and 1, in metres (course 0.12, HARD 0.18)."""
    bar_depth_range: tuple[float, float] = (0.05, 0.10)
    """Bar depth (along the direction of travel), drawn once per tile, in metres."""
    spacing_range: tuple[float, float] = (1.5, 2.5)
    """Flat ground between two bars, drawn per gap, in metres (the course's bars are 2 m apart)."""
    platform_width: float = 3.0
    """Side of the flat square spawn platform at the tile centre, in metres."""
    edge_margin: float = 0.5
    """Flat ground kept along the tile edge, in metres."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        sx, sy = self.size
        cx, cy = 0.5 * sx, 0.5 * sy
        geometries: list[TerrainGeometry] = []

        ground = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.5 * sx, 0.5 * sy, 0.5 * _SLAB),
            pos=(cx, cy, -0.5 * _SLAB),
        )
        geometries.append(TerrainGeometry(geom=ground, color=_GROUND_RGBA))

        h = bar_height(difficulty, self.bar_height_range)
        depth = float(rng.uniform(*self.bar_depth_range))
        r = 0.5 * self.platform_width
        r_max = 0.5 * min(sx, sy) - self.edge_margin
        while r + depth <= r_max:
            BoxStairHillsTerrainCfg._add_ring(body, geometries, cx, cy, r, r + depth, h, _BAR_RGBA)
            r += depth + float(rng.uniform(*self.spacing_range))

        return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geometries)
