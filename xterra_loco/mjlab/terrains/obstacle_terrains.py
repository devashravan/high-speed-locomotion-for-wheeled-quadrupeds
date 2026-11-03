"""Stepping sub-terrains: obstacles a blind wheeled robot must lift its legs for.

The wheel radius is 0.086 m, so anything much taller than ~8 cm cannot be
rolled over. mjlab ships no terrain that forces that without either letting
the robot drive around it (scattered obstacles, overlapping into impassable
clusters) or blocking only one heading. These two fill the gap. Box geometry,
like ``drop_terrain.py``: obstacle faces are exactly vertical, and every tile
has a full-tile base slab at z = 0 so it is continuous with its neighbours.

``BoxCurbRingsTerrainCfg``
    Concentric square rings of curbs around a clear spawn platform. Every
    heading crosses every ring, so going around is impossible. Most rings are
    thin curbs (step over); some are wide (step up onto, roll, step down).
    The first ring is lower, so the first thing met is never the hardest.

        top view                       side view (one ring)
        +-------------------+
        | +---------------+ |              thin            wide
        | | +-----------+ | |             _||_          __|‾‾‾‾|__
        | | |  spawn    | | |
        | | +-----------+ | |
        | +---------------+ |
        +-------------------+

``BoxScatteredBlocksTerrainCfg``
    Separate blocks and small platforms, never closer than ``min_gap`` to each
    other or to the spawn platform, so no impassable cluster can form and the
    start is always clear. Count and height grow with difficulty.

Both ramp obstacle height ``height_range[0] -> height_range[1]`` with the
terrain curriculum's difficulty, so row 0 is a few centimetres.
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

_THICK = 1.0  # base slab thickness; prevents tunnelling through a thin plate
_GROUND = (0.50, 0.50, 0.55, 1.0)
_OBSTACLE = (0.70, 0.55, 0.35, 1.0)


def _lerp(lo_hi: tuple[float, float], t: float) -> float:
    return float(lo_hi[0]) + float(t) * (float(lo_hi[1]) - float(lo_hi[0]))


def _slab(body, sx, sy):
    return body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(sx / 2.0, sy / 2.0, _THICK / 2.0),
        pos=(sx / 2.0, sy / 2.0, -_THICK / 2.0),
    )


def _box(body, cx, cy, hx, hy, h):
    return body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX, size=(hx, hy, h / 2.0), pos=(cx, cy, h / 2.0)
    )


@dataclass(kw_only=True)
class BoxCurbRingsTerrainCfg(SubTerrainCfg):
    """Concentric square curb rings around a clear spawn platform."""

    height_range: tuple[float, float] = (0.02, 0.12)
    """Curb height at difficulty 0 and 1 [m]."""
    first_ring_scale: float = 0.5
    """The innermost ring is this fraction of the level's height."""
    ring_height_jitter: float = 0.2
    """Other rings: height uniformly in [(1 - jitter) h, h]."""
    platform_size: float = 3.0
    """Side of the clear square at the centre the robot spawns on [m]; must
    contain the reset pose range (mjlab default +-0.5 m)."""
    gap_range: tuple[float, float] = (1.2, 2.0)
    """Flat ground between successive rings [m], uniformly per ring. 1.2 m is
    longer than the robot, so it is always fully down between two curbs."""
    curb_width_range: tuple[float, float] = (0.06, 0.12)
    """Thin curb (step over) thickness [m]."""
    wide_ring_prob: float = 0.3
    """Probability a ring is a wide step (step up, roll, step down) instead."""
    wide_width_range: tuple[float, float] = (0.5, 0.8)
    """Wide ring width [m]."""
    edge_margin: float = 0.5
    """Keep rings this far from the tile edge [m]."""
    horizontal_scale: float = 0.2
    """Unused; accepted so this reads like the heightfield configs beside it."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        cx, cy = sx / 2.0, sy / 2.0
        h_lvl = _lerp(self.height_range, difficulty)
        limit = min(sx, sy) / 2.0 - float(self.edge_margin)
        geoms = [TerrainGeometry(geom=_slab(body, sx, sy), color=_GROUND)]

        inner = float(self.platform_size) / 2.0  # inner half-size of the next ring
        k = 0
        while True:
            if k > 0:  # flat ground between this ring and the previous one
                inner += float(rng.uniform(*self.gap_range))
            wide = bool(rng.uniform() < float(self.wide_ring_prob))
            w = float(rng.uniform(*(self.wide_width_range if wide else self.curb_width_range)))
            if inner + w > limit:
                break
            if k == 0:
                h = h_lvl * float(self.first_ring_scale)
            else:
                h = h_lvl * float(rng.uniform(1.0 - float(self.ring_height_jitter), 1.0))
            outer = inner + w
            hw = w / 2.0
            mid = inner + hw  # centre line of the strip
            # +y / -y strips span the full outer width; +x / -x strips fill between.
            for sgn in (1.0, -1.0):
                g = _box(body, cx, cy + sgn * mid, outer, hw, h)
                geoms.append(TerrainGeometry(geom=g, color=_OBSTACLE))
                g = _box(body, cx + sgn * mid, cy, hw, inner, h)
                geoms.append(TerrainGeometry(geom=g, color=_OBSTACLE))
            inner = outer
            k += 1
        return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geoms)


@dataclass(kw_only=True)
class BoxScatteredBlocksTerrainCfg(SubTerrainCfg):
    """Separated blocks / small platforms on flat ground, clear spawn platform."""

    height_range: tuple[float, float] = (0.02, 0.12)
    """Block height at difficulty 0 and 1 [m]; each block uniformly in
    [0.6 h, h] around the level's h."""
    count_range: tuple[int, int] = (8, 40)
    """Number of blocks at difficulty 0 and 1 (fewer if they do not fit)."""
    size_range: tuple[float, float] = (0.4, 1.2)
    """Block side length [m], x and y drawn independently."""
    min_gap: float = 1.0
    """Minimum flat ground between any two blocks, and between a block and the
    spawn platform [m]: no impassable clusters, no blocked start."""
    platform_size: float = 3.0
    """Side of the clear square at the centre the robot spawns on [m]."""
    edge_margin: float = 0.5
    max_tries: int = 2000
    horizontal_scale: float = 0.2
    """Unused; accepted so this reads like the heightfield configs beside it."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        cx, cy = sx / 2.0, sy / 2.0
        h_lvl = _lerp(self.height_range, difficulty)
        n_target = int(round(_lerp(self.count_range, difficulty)))
        gap = float(self.min_gap)
        half_p = float(self.platform_size) / 2.0
        m = float(self.edge_margin)
        geoms = [TerrainGeometry(geom=_slab(body, sx, sy), color=_GROUND)]
        placed: list[tuple[float, float, float, float]] = []  # (x, y, hx, hy)
        tries = 0
        while len(placed) < n_target and tries < int(self.max_tries):
            tries += 1
            hx, hy = (float(v) / 2.0 for v in rng.uniform(*self.size_range, size=2))
            x = float(rng.uniform(m + hx, sx - m - hx))
            y = float(rng.uniform(m + hy, sy - m - hy))
            # keep the spawn platform (plus gap) clear
            if abs(x - cx) < half_p + hx + gap and abs(y - cy) < half_p + hy + gap:
                continue
            if any(abs(x - px) < hx + qx + gap and abs(y - py) < hy + qy + gap
                   for px, py, qx, qy in placed):
                continue
            placed.append((x, y, hx, hy))
            h = h_lvl * float(rng.uniform(0.6, 1.0))
            geoms.append(TerrainGeometry(geom=_box(body, x, y, hx, hy, h), color=_OBSTACLE))
        return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geoms)
