"""Uneven ground with potholes, as in the scenario sweep's ``uneven`` track.

The sweep's ``uneven`` segment (``scripts/_track_builder.py`` on hw-clean) is bumps on a raised deck
with potholes cut into it: ``pothole_depth`` defaults to the bump height (6-8 cm in the E and H cases),
each pothole 0.25-0.50 m along the track and 0.40-1.00 m across, its floor at 50-100 % of the depth,
in rows 2-3 lanes wide with ~1 m of solid deck between rows; the deck is entered and left over a ramp.
The training ``uneven`` column (mjlab ``HfPerlinNoiseTerrainCfg``) has the bumps but no hole, and
``stack_uneven`` fails for every checkpoint (REPORT_stage_analysis.md 4.6).

``HfPerlinPotholeTerrainCfg``
    mjlab's Perlin heightfield (same noise, same parameters) on a deck ``depth`` tall, with rectangular
    pits carved into it. The depth, the share of the area in pits and the bump height move with
    difficulty, so row 0 has neither holes nor bumps. Each pit is oriented along x or y at random (the
    robot's heading is random), sized and floored as in the sweep. The deck slopes down to z = 0 over
    ``ramp`` metres at the tile edges, so the tile meets its neighbours without a kerb, and the spawn
    square is kept free of pits.

A heightfield cannot hold a vertical wall: a pit edge is a slope one grid cell wide. At the default
``resolution`` 0.1 m a 6 cm pit wall is a 0.1 m slope (about 30 degrees) against the wheel's 0.172 m
diameter, so the wheel still drops in and has to climb out; at the 0.2 m of the other heightfield
columns a 0.25 m pit would be a V one cell wide. ``horizontal_scale`` keeps its meaning (feature size of
the noise: set it equal to ``resolution`` for the same bumps per metre as a 0.2 / 0.2 column).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.heightfield_terrains import (
    _MIN_HFIELD_HEIGHT,
    HfPerlinNoiseTerrainCfg,
    _fractal_perlin_noise_2d,
    color_by_height,
)
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput


@dataclass(kw_only=True)
class HfPerlinPotholeTerrainCfg(HfPerlinNoiseTerrainCfg):
    """Perlin bumps on a deck with rectangular potholes."""

    horizontal_scale: float = 0.1
    resolution: float = 0.1
    pothole_depth_range: tuple[float, float] = (0.0, 0.12)
    """Deck height above the tile edge (= the deepest pit) at difficulty 0 and 1 [m]."""
    pothole_floor_frac: tuple[float, float] = (0.5, 1.0)
    """Each pit's depth as a fraction of the deck height (its floor sits that far below the deck)."""
    pothole_len: tuple[float, float] = (0.25, 0.50)
    """Pit size along its short side [m]."""
    pothole_width: tuple[float, float] = (0.40, 1.00)
    """Pit size along its long side [m]."""
    pothole_area_frac: tuple[float, float] = (0.0, 0.10)
    """Drawn pit area as a share of the tile at difficulty 0 and 1. Pits snap outward to whole grid cells,
    so the carved share is about 1.5x this at ``resolution`` 0.1 (0.15 at difficulty 1; the sweep's rows
    of 2-3 pits every ~1.4 m on a 4 m strip cover ~0.12)."""
    ramp: float = 1.2
    """Width of the slope from the deck down to z = 0 at the tile edges [m]."""
    platform_size: float = 3.0
    """Side of the pit-free square the robot spawns on [m]."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        res = float(self.resolution)
        nx, ny = int(self.size[0] / res), int(self.size[1] / res)
        bump = self.height_range[0] + difficulty * (self.height_range[1] - self.height_range[0])
        depth = self.pothole_depth_range[0] + difficulty * (self.pothole_depth_range[1] - self.pothole_depth_range[0])

        noise = _fractal_perlin_noise_2d(
            nx, ny, rng, octaves=self.octaves, persistence=self.persistence,
            lacunarity=self.lacunarity, scale=self.scale * (res / self.horizontal_scale),
        )
        lo, hi = noise.min(), noise.max()
        bumps = (noise - lo) / (hi - lo if hi > lo else 1.0) * bump  # [m], in [0, bump]

        # Deck height with a linear ramp to 0 at the tile edges.
        x = (np.arange(nx) + 0.5) * res
        y = (np.arange(ny) + 0.5) * res
        edge = np.minimum.outer(np.minimum(x, self.size[0] - x), np.minimum(y, self.size[1] - y))
        deck = depth * np.clip(edge / max(float(self.ramp), 1e-6), 0.0, 1.0)
        z = deck + bumps

        # Pits: rectangles on the flat part of the deck (not on the ramp, not on the spawn square).
        cx, cy, half_p = self.size[0] / 2.0, self.size[1] / 2.0, float(self.platform_size) / 2.0
        area_frac = self.pothole_area_frac[0] + difficulty * (self.pothole_area_frac[1] - self.pothole_area_frac[0])
        target = area_frac * self.size[0] * self.size[1]
        carved, tries = 0.0, 0
        while depth > 0.0 and carved < target and tries < 20000:
            tries += 1
            a, b = float(rng.uniform(*self.pothole_len)), float(rng.uniform(*self.pothole_width))
            hx, hy = (a / 2.0, b / 2.0) if rng.random() < 0.5 else (b / 2.0, a / 2.0)
            px = float(rng.uniform(self.ramp + hx, self.size[0] - self.ramp - hx))
            py = float(rng.uniform(self.ramp + hy, self.size[1] - self.ramp - hy))
            if abs(px - cx) < half_p + hx and abs(py - cy) < half_p + hy:
                continue
            i0, i1 = int((px - hx) / res), int(np.ceil((px + hx) / res))
            j0, j1 = int((py - hy) / res), int(np.ceil((py + hy) / res))
            floor = depth * (1.0 - float(rng.uniform(*self.pothole_floor_frac)))
            z[i0:i1, j0:j1] = floor  # no bump inside a pit: its cap would bridge the hole
            carved += 4.0 * hx * hy

        top = max(float(z.max()), _MIN_HFIELD_HEIGHT)
        normalized = (z / top).astype(np.float32)
        base_thickness = max(top * self.base_thickness_ratio, _MIN_HFIELD_HEIGHT)
        uid = uuid.uuid4().hex
        field = spec.add_hfield(
            name=f"hfield_{uid}",
            size=[self.size[0] / 2, self.size[1] / 2, top, base_thickness],
            nrow=normalized.shape[0], ncol=normalized.shape[1],
            userdata=normalized.flatten().tolist(),
        )
        material = color_by_height(spec, normalized, uid, normalized * top)
        geom = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name,
            pos=[self.size[0] / 2, self.size[1] / 2, 0], material=material,
        )
        # Spawn over the pit-free square at its highest point, so no wheel starts inside a bump.
        sq = z[int((cx - half_p) / res):int((cx + half_p) / res), int((cy - half_p) / res):int((cy + half_p) / res)]
        origin = np.array([cx, cy, float(sq.max())])
        return TerrainOutput(origin=origin, geometries=[TerrainGeometry(geom=geom, hfield=field)])
