"""Repeated short staircases ("stair hills") over a whole tile, for blind stepping.

mjlab's stair primitives build ONE pyramid per tile: every step on the way to
the centre platform and nothing else, so a robot crosses them in a second and
then drives on flat ground for the rest of the episode. This tile is covered
in small up-and-down staircases instead, so a robot on it keeps meeting risers
whichever way it drives.

Seen from above the tile is a set of concentric square rings around the spawn
platform. Along any line out of the centre (side view, N = 3 shown):

          landing
           ____                ____
        __|    |__          __|    |__
     __|          |__    __|          |__
  __|                |__|                |__ ...
  spawn   up   top   down  gap   up ...

    platform | N-1 treads up | landing | N-1 treads down | gap | next hill ...

Each hill climbs N risers of height h onto a landing and comes back down, so
the tile never accumulates height and its edge is flush with the neighbouring
tiles at z = 0. The difficulty (terrain-curriculum row) sets both knobs:

    N = 1 + round(3 * d)            1 -> 4 steps per staircase
    h = h_min + d * (h_max - h_min)  1 -> 11 cm per step (default range)

so the easiest row is a single 1 cm curb up and down, the hardest a 4-step,
11 cm staircase (44 cm landing). The tread depth is drawn per tile from
``tread_range`` for variety.

Boxes, not a heightfield: a heightfield interpolates between grid samples, so
a riser becomes a ramp one cell wide; a wheel then rolls up it instead of
meeting a face. Box risers are exact vertical faces, which is the contact a
blind policy has to learn to answer by lifting the leg.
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

_SLAB = 1.0  # ground slab thickness below z = 0 (no tunnelling)
_GROUND_RGBA = (0.45, 0.45, 0.45, 1.0)


def stair_hill_layout(
    difficulty: float,
    step_height_range: tuple[float, float],
    max_steps: int,
) -> tuple[int, float]:
    """(steps per staircase, riser height) for a curriculum difficulty in [0, 1]."""
    d = float(np.clip(difficulty, 0.0, 1.0))
    n = 1 + int(round((max_steps - 1) * d))
    h = step_height_range[0] + d * (step_height_range[1] - step_height_range[0])
    return n, h


def _ring_rgba(level: int, n: int) -> tuple[float, float, float, float]:
    t = level / max(n, 1)
    return (0.85 - 0.35 * t, 0.35 + 0.15 * t, 0.30, 1.0)


@dataclass(kw_only=True)
class BoxStairHillsTerrainCfg(SubTerrainCfg):
    """Concentric up-and-down staircases around a flat spawn platform."""

    step_height_range: tuple[float, float] = (0.01, 0.11)
    """Riser height at difficulty 0 and 1, in metres."""
    max_steps: int = 4
    """Risers per staircase at difficulty 1 (1 at difficulty 0)."""
    tread_range: tuple[float, float] = (0.30, 0.40)
    """Tread depth, in metres: ``tread_range[1]`` at difficulty 0 down to
    ``tread_range[0]`` at difficulty 1, times a per-tile jitter of +-10 %.
    Short treads put a hind wheel on a riser while a front wheel swings, so
    they come last."""
    landing_width: float = 1.2
    """Depth of the top landing of each hill, in metres."""
    gap_width: float = 1.5
    """Flat ground between two hills, in metres."""
    platform_width: float = 3.0
    """Side of the flat square spawn platform at the tile centre, in metres."""
    edge_margin: float = 0.5
    """Flat ground kept along the tile edge, in metres."""
    max_radius: float | None = None
    """Half-side, in metres, of the square the hills fill around the tile
    centre; flat ground beyond it. None fills the tile. On large tiles a robot
    covers a fraction of the tile per episode, and every riser is a box geom."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        sx, sy = self.size
        cx, cy = 0.5 * sx, 0.5 * sy
        geometries: list[TerrainGeometry] = []

        # Ground slab, top flush at z = 0 over the whole tile.
        ground = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.5 * sx, 0.5 * sy, 0.5 * _SLAB),
            pos=(cx, cy, -0.5 * _SLAB),
        )
        geometries.append(TerrainGeometry(geom=ground, color=_GROUND_RGBA))

        n, h = stair_hill_layout(difficulty, self.step_height_range, self.max_steps)
        lo, hi = self.tread_range
        tread = float((hi - (hi - lo) * np.clip(difficulty, 0.0, 1.0)) * rng.uniform(0.9, 1.1))

        # One hill as (ring width, step level) from its inner edge outward.
        hill = [(tread, k) for k in range(1, n)]
        hill.append((self.landing_width, n))
        hill += [(tread, k) for k in range(n - 1, 0, -1)]
        hill_width = sum(w for w, _ in hill)

        r = 0.5 * self.platform_width
        r_max = 0.5 * min(sx, sy) - self.edge_margin
        if self.max_radius is not None:
            r_max = min(r_max, float(self.max_radius))
        while r + hill_width <= r_max:
            for width, level in hill:
                self._add_ring(body, geometries, cx, cy, r, r + width, level * h,
                               _ring_rgba(level, n))
                r += width
            r += self.gap_width

        return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geometries)

    @staticmethod
    def _add_ring(body, geometries, cx, cy, b, a, height, rgba) -> None:
        """Square annulus between half-sizes b < a, from z = 0 up to ``height``."""
        hz = 0.5 * height
        # Top/bottom bars span the full outer width; left/right fill between them.
        for dy in (-1.0, 1.0):
            g = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(a, 0.5 * (a - b), hz),
                pos=(cx, cy + dy * 0.5 * (a + b), hz),
            )
            geometries.append(TerrainGeometry(geom=g, color=rgba))
        for dx in (-1.0, 1.0):
            g = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(0.5 * (a - b), b, hz),
                pos=(cx + dx * 0.5 * (a + b), cy, hz),
            )
            geometries.append(TerrainGeometry(geom=g, color=rgba))
