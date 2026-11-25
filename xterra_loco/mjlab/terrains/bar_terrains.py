"""Bars sub-terrain: thin full-width bars to cross, as in the scenario sweep's ``bars`` track.

The sweep (``scripts/_track_builder.py`` on hw-clean) lays bars ``bar_depth`` 0.05 m along the track,
``height`` 0.10 m tall, across the whole 4 m strip, every ``spacing`` 2 m. Its ``bars_10cm`` and
``stack_bars`` cases are where the policies first touch themselves (REPORT_stage_analysis.md 6.4: first
self-contact at the first bar, x ~ 3.9 m, 3.3-3.9 m/s) and every checkpoint fails ``stack_bars``. No
training sub-terrain had a bar: the closest, ``obstacles`` and ``blocks``, are 0.3-1.2 m wide boxes
with flat ground between them, which a wheel can drive around.

``BoxBarRingsTerrainCfg``
    Concentric square rings of bars around a clear spawn square. The robot's yaw is random at reset and
    its commands are in the body frame, so a set of parallel bars would be met head-on by some envs and
    driven along by others; a ring is crossed whatever the heading, square-on on its sides and at up to
    45 degrees near its corners. Height, depth and gap move with difficulty; each ring draws its own
    height in ``[0.7 h, h]`` and its gap is jittered, so the rhythm of the wheels cannot be memorised.

        top view (one tile)
        +-------------------------+
        | +---------------------+ |
        | | +-----------------+ | |
        | | |   +---------+   | | |
        | | |   |  spawn  |   | | |
        | | |   +---------+   | | |
        | | +-----------------+ | |
        | +---------------------+ |
        +-------------------------+

Box geometry, like ``obstacle_terrains.py``: exact vertical faces and a base slab at z = 0 continuous
with the neighbouring tiles.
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

from xterra_loco.mjlab.terrains.obstacle_terrains import _GROUND, _OBSTACLE, _box, _lerp, _slab


@dataclass(kw_only=True)
class BoxBarRingsTerrainCfg(SubTerrainCfg):
    """Concentric square rings of thin bars around a clear spawn square."""

    height_range: tuple[float, float] = (0.03, 0.15)
    """Bar height at difficulty 0 and 1 [m]; each ring uniformly in [0.7 h, h]."""
    depth_range: tuple[float, float] = (0.05, 0.20)
    """Bar size along the direction of travel [m], drawn per ring (the sweep's bars are 0.05 m)."""
    spacing_range: tuple[float, float] = (3.0, 1.5)
    """Flat ground between two rings at difficulty 0 and 1 [m] (the sweep's is 2.0 m); each gap is
    jittered by +-``spacing_jitter``."""
    spacing_jitter: float = 0.25
    """Relative jitter of each gap."""
    platform_size: float = 3.0
    """Side of the clear square at the centre the robot spawns on [m]; must contain the reset pose range."""
    edge_margin: float = 0.5
    """No ring closer than this to the tile edge [m]."""
    horizontal_scale: float = 0.2
    """Unused; accepted so this reads like the heightfield configs beside it."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        cx, cy = sx / 2.0, sy / 2.0
        h_lvl = _lerp(self.height_range, difficulty)
        gap_lvl = _lerp(self.spacing_range, difficulty)
        r_max = min(sx, sy) / 2.0 - float(self.edge_margin)
        geoms = [TerrainGeometry(geom=_slab(body, sx, sy), color=_GROUND)]
        # Inner face of the next ring, measured from the centre (half side of the square it encloses).
        r = float(self.platform_size) / 2.0 + gap_lvl * float(rng.uniform(1.0 - self.spacing_jitter, 1.0 + self.spacing_jitter))
        while True:
            d = float(rng.uniform(*self.depth_range))
            if r + d > r_max:
                break
            h = h_lvl * float(rng.uniform(0.7, 1.0))
            # Four bars: the two along x span the whole ring, the two along y fit between them.
            outer = r + d
            for sgn in (-1.0, 1.0):
                geoms.append(TerrainGeometry(geom=_box(body, cx, cy + sgn * (r + d / 2.0), outer, d / 2.0, h), color=_OBSTACLE))
                geoms.append(TerrainGeometry(geom=_box(body, cx + sgn * (r + d / 2.0), cy, d / 2.0, r, h), color=_OBSTACLE))
            r = outer + gap_lvl * float(rng.uniform(1.0 - self.spacing_jitter, 1.0 + self.spacing_jitter))
        return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geoms)
