"""Bumps and potholes over a whole tile: a randomised version of the evaluator's "uneven" ground.

The evaluator's uneven strip is half-buried spheres (bumps) on a deck with rectangular gaps in it (potholes
0.25-0.50 m long, 0.40-1.00 m wide, as deep as the bumps are tall). The random-noise tile has no round crowns and no
flat-bottomed pits a wheel can drop into, and the discrete-obstacle tile has neither. This tile has both, in every
direction, around a flat spawn platform. The curriculum difficulty sets one size ``h`` from ``height_range``: crowns
rise U(0.35, 1) x h above the ground and potholes go U(0.5, 1) x h below it.

A heightfield, as in ``phase4_arm8_env_cfg._LoadedUnevenCfg``: at 10 cm cells a 10 cm pothole wall is a 45 degree
face, not a vertical one (finer cells overflow MuJoCo's contacts-per-pair limit on the wheels, 24 Nov). Vertical
kerbs are trained on the bars and steps tiles (box geometry).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput


def tile_heights(size, cell: float, h: float, rng: np.random.Generator, bump_spacing: float, pothole_density: float,
                 platform_width: float, pothole_len=(0.25, 0.50), pothole_width=(0.40, 1.00)) -> np.ndarray:
    """Surface height [m] on a (ny, nx) grid, 0 = the ground level: crowns above, potholes below, flat platform."""
    sx, sy = float(size[0]), float(size[1])
    x = np.linspace(0.0, sx, round(sx / cell) + 1)
    y = np.linspace(0.0, sy, round(sy / cell) + 1)
    heights = np.zeros((y.size, x.size))
    holes = np.zeros_like(heights, dtype=bool)
    for _ in range(int(pothole_density * sx * sy)):
        a, b = rng.uniform(*pothole_len), rng.uniform(*pothole_width)
        lx, ly = (a, b) if rng.random() < 0.5 else (b, a)                 # either way round: any travel direction
        x0, y0 = rng.uniform(0.0, sx - lx), rng.uniform(0.0, sy - ly)
        hole = ((x >= x0) & (x <= x0 + lx))[None, :] & ((y >= y0) & (y <= y0 + ly))[:, None]
        holes |= hole
        heights[hole] = -h * rng.uniform(0.5, 1.0)
    for cx in np.arange(0.5 * bump_spacing, sx, bump_spacing):
        for cy in np.arange(0.5 * bump_spacing, sy, bump_spacing):
            bx, by = np.array([cx, cy]) + rng.uniform(-0.3, 0.3, size=2) * bump_spacing
            radius = 0.28 * rng.uniform(0.8, 1.4)
            rise = h * rng.uniform(0.35, 1.0)
            crown_radius = np.sqrt(max(radius ** 2 - (radius - rise) ** 2, 0.0))
            xi = slice(*x.searchsorted([bx - crown_radius, bx + crown_radius]))
            yi = slice(*y.searchsorted([by - crown_radius, by + crown_radius]))
            if xi.start == xi.stop or yi.start == yi.stop:
                continue
            dist_sq = (x[xi] - bx)[None, :] ** 2 + (y[yi] - by)[:, None] ** 2
            crown = np.sqrt(np.maximum(radius ** 2 - dist_sq, 0.0)) - (radius - rise)
            if not (holes[yi, xi] & (crown > 0)).any():
                np.maximum(heights[yi, xi], crown, out=heights[yi, xi])
    half = 0.5 * platform_width
    flat = (np.abs(x - 0.5 * sx) <= half)[None, :] & (np.abs(y - 0.5 * sy) <= half)[:, None]
    heights[flat] = 0.0
    return heights


@dataclass(kw_only=True)
class HfBumpsPotholesTerrainCfg(SubTerrainCfg):
    """Round bumps and rectangular potholes around a flat spawn platform."""

    height_range: tuple[float, float] = (0.02, 0.10)
    """Bump height and pothole depth scale at difficulty 0 and 1, in metres."""
    cell: float = 0.10
    """Heightfield cell, in metres."""
    bump_spacing: float = 0.8
    """Mean distance between bump centres, in metres."""
    pothole_density: float = 0.12
    """Potholes per square metre."""
    platform_width: float = 3.0
    """Side of the flat square spawn platform at the tile centre, in metres."""

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        body = spec.body("terrain")
        sx, sy = self.size
        d = float(np.clip(difficulty, 0.0, 1.0))
        h = self.height_range[0] + d * (self.height_range[1] - self.height_range[0])
        heights = tile_heights(self.size, self.cell, h, rng, self.bump_spacing, self.pothole_density,
                               self.platform_width)
        low = float(heights.min())
        span = max(float(heights.max()) - low, 1e-4)
        field = spec.add_hfield(name=f"bumps_potholes_{uuid.uuid4().hex}", size=(sx / 2, sy / 2, span, 0.15),
                                nrow=heights.shape[0], ncol=heights.shape[1],
                                userdata=((heights - low) / span).astype(np.float32).ravel().tolist())
        geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name, pos=(sx / 2, sy / 2, low))
        return TerrainOutput(origin=np.array([sx / 2, sy / 2, 0.0]), geometries=[TerrainGeometry(geom=geom, hfield=field)])
