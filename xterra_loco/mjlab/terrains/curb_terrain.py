"""Phase14 tile: full-width curbs / decks (the scenario sweep's ``step``), built from boxes.

The sweep's ``step_10cm`` track is a row of raised decks across the whole lane:
step up a sharp 10 cm edge, run on the deck, step down, repeat. Our ``steps`` tile
is a field of small blocks, which a robot can steer between; this tile has no way
around: flat-topped decks across x, ``height_range`` tall by difficulty, deck and
gap lengths random, a flat spawn platform at the centre.

Boxes on a flat floor, not a heightfield: the edges are truly vertical (like the
sweep's track, which is boxes too), and a box-wheel pair makes a handful of contacts.
A fine heightfield (5 cm cells, the first version) overflowed MuJoCo's 50-contact
limit per hfield pair under a wheel and dropped contacts.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.primitive_terrains import make_plane
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput


def curb_decks(cfg: "HfCurbTerrainCfg", difficulty: float, rng: np.random.Generator) -> list[tuple[float, float, float]]:
    """Decks as (x_start, x_end, height) in tile-centred x [m], outward from the spawn platform."""
    d = float(np.clip(difficulty, 0.0, 1.0))
    top = float(cfg.height_range[0] + d * (cfg.height_range[1] - cfg.height_range[0]))
    half_plat = 0.5 * cfg.platform_width
    edge = 0.5 * cfg.size[0] - cfg.border
    decks = []
    for sign in (1.0, -1.0):
        pos = half_plat + rng.uniform(*cfg.gap_range) * 0.5
        while pos < edge:
            w = rng.uniform(*cfg.deck_range)
            lo, hi = pos, min(pos + w, edge)
            if hi - lo >= 0.3:
                a, b = sorted((sign * lo, sign * hi))
                decks.append((a, b, top * rng.uniform(0.8, 1.0)))
            pos = hi + rng.uniform(*cfg.gap_range)
    return decks


def curb_heights(cfg: "HfCurbTerrainCfg", difficulty: float, rng: np.random.Generator,
                 cell: float = 0.05) -> np.ndarray:
    """The decks rasterized to a height map [m], shape (nx, ny), x = first axis (for checks / plots)."""
    nx, ny = int(cfg.size[0] / cell), int(cfg.size[1] / cell)
    x = (np.arange(nx) + 0.5) * cell - 0.5 * cfg.size[0]
    h = np.zeros((nx, ny))
    for a, b, top in curb_decks(cfg, difficulty, rng):
        h[(x >= a) & (x < b), :] = top
    return h


@dataclass(kw_only=True)
class HfCurbTerrainCfg(SubTerrainCfg):
    height_range: tuple[float, float] = (0.04, 0.12)
    """Deck height at difficulty 0 -> 1 [m]."""
    deck_range: tuple[float, float] = (0.8, 2.0)
    gap_range: tuple[float, float] = (0.8, 2.0)
    platform_width: float = 1.5
    border: float = 0.5

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        body = spec.body("terrain")
        floor = make_plane(body, self.size, 0.0, center_zero=False)
        geoms = [TerrainGeometry(geom=floor[0], color=(0.5, 0.5, 0.5, 1.0))]
        cx, cy = 0.5 * self.size[0], 0.5 * self.size[1]
        for a, b, top in curb_decks(self, difficulty, rng):
            g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                              size=(0.5 * (b - a), 0.5 * self.size[1], 0.5 * top),
                              pos=(cx + 0.5 * (a + b), cy, 0.5 * top))
            geoms.append(TerrainGeometry(geom=g, color=(0.45, 0.42, 0.38, 1.0)))
        return TerrainOutput(origin=np.array([cx, cy, 0.0]), geometries=geoms)
