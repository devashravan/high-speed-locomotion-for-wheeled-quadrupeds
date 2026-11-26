"""Stepping sub-terrain: obstacles a blind wheeled robot must lift its legs for.

The wheel radius is 0.086 m, so anything much taller than ~8 cm cannot be
rolled over. mjlab's scattered-obstacle terrains let obstacles overlap into
impassable clusters or sit on the spawn point. Box geometry, like
``drop_terrain.py``: obstacle faces are exactly vertical, and every tile has a
full-tile base slab at z = 0 so it is continuous with its neighbours.

``BoxScatteredBlocksTerrainCfg``
    Separate blocks and small platforms, never closer than ``min_gap`` to each
    other or to the spawn platform, so no impassable cluster can form and the
    start is always clear. Count and height grow with difficulty, so row 0 is
    a few centimetres.

        top view (one tile)
        +-----------------------+
        |  []      [__]     []  |
        |      +---------+      |
        | [__] |  spawn  |  []  |
        |      +---------+      |
        |   []     [__]   [__]  |
        +-----------------------+

``BoxHurdleRingsTerrainCfg``
    Concentric square rings of low bars (hurdles) around the spawn platform,
    one every ``spacing_range`` metres. A robot driving out of the centre in
    ANY direction crosses one per ring, so the encounter rate is guaranteed
    at ~4 box geoms per ring, where scattered blocks are missed by most
    paths. Height grows with difficulty.

        top view (one tile)
        +-----------------------+
        |  +-----------------+  |
        |  |  +-----------+  |  |
        |  |  |   spawn   |  |  |
        |  |  +-----------+  |  |
        |  +-----------------+  |
        +-----------------------+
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
    """Side of the clear square at the centre the robot spawns on [m]; must
    contain the reset pose range (mjlab default +-0.5 m)."""
    edge_margin: float = 0.5
    """Keep blocks this far from the tile edge [m]."""
    max_tries: int = 2000
    """Placement attempts before giving up on reaching the target count."""
    max_radius: float | None = None
    """Half-side of the square around the tile centre that blocks are placed
    in [m]; flat ground beyond it. None uses the whole tile. On large tiles a
    robot covers a fraction of the tile per episode, and every block is a box
    geom, so ``count_range`` counts blocks inside this square."""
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
        # Placement square: the tile minus its edge margin, cut to max_radius.
        x_lo, x_hi, y_lo, y_hi = m, sx - m, m, sy - m
        if self.max_radius is not None:
            r = float(self.max_radius)
            x_lo, x_hi = max(x_lo, cx - r), min(x_hi, cx + r)
            y_lo, y_hi = max(y_lo, cy - r), min(y_hi, cy + r)
        geoms = [TerrainGeometry(geom=_slab(body, sx, sy), color=_GROUND)]
        placed: list[tuple[float, float, float, float]] = []  # (x, y, hx, hy)
        tries = 0
        while len(placed) < n_target and tries < int(self.max_tries):
            tries += 1
            hx, hy = (float(v) / 2.0 for v in rng.uniform(*self.size_range, size=2))
            x = float(rng.uniform(x_lo + hx, x_hi - hx))
            y = float(rng.uniform(y_lo + hy, y_hi - hy))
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


@dataclass(kw_only=True)
class BoxHurdleRingsTerrainCfg(SubTerrainCfg):
    """Concentric square rings of hurdles around a clear spawn platform."""

    height_range: tuple[float, float] = (0.04, 0.12)
    """Hurdle height at difficulty 0 and 1 [m]; each ring uniformly in
    [0.8 h, h] around the level's h."""
    bar_depth: float = 0.10
    """Hurdle size along the direction of travel [m]."""
    spacing_range: tuple[float, float] = (1.8, 2.4)
    """Distance between consecutive rings [m], drawn per ring so the spacing
    cannot be learned as a fixed step count."""
    platform_size: float = 3.0
    """Side of the clear square at the centre the robot spawns on [m]; must
    contain the reset pose range (mjlab default +-0.5 m)."""
    edge_margin: float = 0.5
    """Keep hurdles this far from the tile edge [m]."""
    max_radius: float | None = None
    """Half-side of the outermost ring [m]; flat ground beyond it. None uses
    the whole tile."""
    horizontal_scale: float = 0.2
    """Unused; accepted so this reads like the heightfield configs beside it."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        cx, cy = sx / 2.0, sy / 2.0
        h_lvl = _lerp(self.height_range, difficulty)
        d = float(self.bar_depth)
        r_max = min(sx, sy) / 2.0 - float(self.edge_margin) - d
        if self.max_radius is not None:
            r_max = min(r_max, float(self.max_radius) - d)
        geoms = [TerrainGeometry(geom=_slab(body, sx, sy), color=_GROUND)]
        r = float(self.platform_size) / 2.0
        while True:
            r += float(rng.uniform(*self.spacing_range))  # inner half-side of this ring
            if r > r_max:
                break
            h = h_lvl * float(rng.uniform(0.8, 1.0))
            # Front/back bars span the full outer width; left/right fill between.
            for sgn in (-1.0, 1.0):
                geoms.append(TerrainGeometry(
                    geom=_box(body, cx, cy + sgn * (r + d / 2.0), r + d, d / 2.0, h), color=_OBSTACLE))
                geoms.append(TerrainGeometry(
                    geom=_box(body, cx + sgn * (r + d / 2.0), cy, d / 2.0, r, h), color=_OBSTACLE))
        return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geoms)


@dataclass(kw_only=True)
class BoxPotholeDeckTerrainCfg(SubTerrainCfg):
    """A raised deck with potholes in it: the pits a wheel drops into on a
    worn pitch, with exactly vertical edges.

    MuJoCo cannot cut a hole in a box, so the ground of the whole tile is a
    deck ``h`` tall (the robot spawns on it) and the potholes are gaps in the
    deck down to the base slab at z = 0, as in the scenario eval's uneven track
    (``scripts/_track_builder.py``, ``_pothole_deck``). A heightfield would
    turn every edge into a ramp one 0.2 m cell wide.

        side view                       top view (field part)
        z = h  ====   =====   =====      +--------------------+
                  |_|     |___|          | ==  ===  =   ===  |
        z = 0                            |  =  spawn   ==    |
                                         +--------------------+

    Inside a square of half-side ``max_radius`` around the spawn platform the
    deck is laid in strips ``strip_width`` wide (along y); each pothole is a
    gap ``strip_width`` x 1 or 2 strips across and ``hole_len_range`` long
    along x, so a robot driving along x meets 0.25-1.0 m gaps and one driving
    along y meets 0.5-1.0 m gaps. Solid runs of a strip are one box, so the
    geom count is ``strips + 1.5 x holes`` (about 150-180 at the defaults).
    Outside the square the deck is four plain boxes. The tile edge is a step
    down of ``h`` to the neighbouring tile (50 m away on 100 m tiles).

    ``h`` (pothole depth) grows with difficulty; the hole count is fixed so
    the encounter rate does not change by row.
    """

    depth_range: tuple[float, float] = (0.02, 0.10)
    """Pothole depth = deck height at difficulty 0 and 1 [m]."""
    hole_len_range: tuple[float, float] = (0.25, 1.0)
    """Pothole length along x [m]."""
    strip_width: float = 0.5
    """Deck strip width along y [m]; a pothole is 1 or 2 strips wide."""
    hole_fraction: float = 0.10
    """Share of the field area (outside the spawn platform) that is pothole."""
    min_gap: float = 0.6
    """Minimum solid deck between two potholes in the same strip [m]."""
    platform_size: float = 3.0
    """Side of the solid square at the centre the robot spawns on [m]."""
    max_radius: float = 10.0
    """Half-side of the pothole field around the tile centre [m]."""
    edge_margin: float = 0.5
    max_tries: int = 4000
    horizontal_scale: float = 0.2
    """Unused; accepted so this reads like the heightfield configs beside it."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        cx, cy = sx / 2.0, sy / 2.0
        h = _lerp(self.depth_range, difficulty)
        r = min(float(self.max_radius), sx / 2.0 - float(self.edge_margin), sy / 2.0 - float(self.edge_margin))
        w = float(self.strip_width)
        n_strips = int(2.0 * r / w)
        r = n_strips * w / 2.0  # field half-side, a whole number of strips
        x0, x1, y0 = cx - r, cx + r, cy - r
        half_p = float(self.platform_size) / 2.0
        geoms = [TerrainGeometry(geom=_slab(body, sx, sy), color=_GROUND)]

        def deck(xa, xb, ya, yb):
            if xb - xa > 1e-6 and yb - ya > 1e-6:
                geoms.append(TerrainGeometry(
                    geom=_box(body, (xa + xb) / 2.0, (ya + yb) / 2.0, (xb - xa) / 2.0, (yb - ya) / 2.0, h),
                    color=_GROUND))

        # Deck outside the field: the bands above/below it, then left/right.
        deck(0.0, sx, 0.0, y0)
        deck(0.0, sx, cy + r, sy)
        deck(0.0, x0, y0, cy + r)
        deck(x1, sx, y0, cy + r)

        # Holes: (x_start, x_end, first strip, n strips), never on the platform
        # and never closer than min_gap to another hole in the same strip.
        field_area = (2.0 * r) ** 2 - float(self.platform_size) ** 2
        mean_area = 0.5 * sum(self.hole_len_range) * 1.5 * w
        n_target = int(round(float(self.hole_fraction) * field_area / mean_area))
        gap = float(self.min_gap)
        holes: list[list[tuple[float, float]]] = [[] for _ in range(n_strips)]
        placed, tries = 0, 0
        while placed < n_target and tries < int(self.max_tries):
            tries += 1
            span = 1 + int(rng.random() < 0.5)
            j = int(rng.integers(0, n_strips - span + 1))
            length = float(rng.uniform(*self.hole_len_range))
            xa = float(rng.uniform(x0 + gap, x1 - gap - length))
            xb = xa + length
            ya, yb = y0 + j * w, y0 + (j + span) * w
            if xa < cx + half_p + gap and xb > cx - half_p - gap and ya < cy + half_p + gap and yb > cy - half_p - gap:
                continue
            if any(xa < hb + gap and xb > ha - gap for k in range(j, j + span) for ha, hb in holes[k]):
                continue
            for k in range(j, j + span):
                holes[k].append((xa, xb))
            placed += 1

        # Each strip: solid runs between its holes, one box each.
        for k in range(n_strips):
            ya, yb = y0 + k * w, y0 + (k + 1) * w
            xa = x0
            for ha, hb in sorted(holes[k]):
                deck(xa, ha, ya, yb)
                xa = hb
            deck(xa, x1, ya, yb)
        return TerrainOutput(origin=np.array([cx, cy, h]), geometries=geoms)
