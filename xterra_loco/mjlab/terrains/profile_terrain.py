"""Phase8 heightfield tiles: side slopes and transverse ridges (speed bumps).

Two shapes the earlier grids did not have, both flush with z = 0 at the tile
edge so neighbouring tiles join without a cliff:

``side_slope``  a triangle wave ACROSS y (constant along x): driving along x the
                robot stays on a cross slope (one side low for the whole run),
                driving along y it climbs and descends. The slope goes
                ``slope_range[0] -> [1]`` (tan) with difficulty; the spawn point
                sits on a zero crossing, i.e. on the slope itself.
``ridges``      half-sine bumps across the driving direction x at irregular
                spacing, ``ridge_height_range`` high: washboard / speed bumps /
                rails. A flat spawn platform is kept at the centre.

Both take optional uniform roughness on top (``noise_range``, by difficulty).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

_MIN_HEIGHT = 1e-3


def _lerp(rng: tuple[float, float], d: float) -> float:
    return float(rng[0] + d * (rng[1] - rng[0]))


def profile_heights(cfg: "HfProfileTerrainCfg", difficulty: float, rng: np.random.Generator) -> np.ndarray:
    """Heights [m], shape (nx, ny), x = first axis."""
    d = float(np.clip(difficulty, 0.0, 1.0))
    hs = float(cfg.horizontal_scale)
    nx, ny = int(cfg.size[0] / hs), int(cfg.size[1] / hs)
    x = (np.arange(nx) + 0.5) * hs - 0.5 * cfg.size[0]
    y = (np.arange(ny) + 0.5) * hs - 0.5 * cfg.size[1]
    h = np.zeros((nx, ny))
    if cfg.kind == "side_slope":
        slope = _lerp(cfg.slope_range, d)
        n_waves = max(1, int(round(cfg.size[1] / cfg.wavelength)))
        lam = cfg.size[1] / n_waves
        amp = slope * lam / 4.0
        # triangle wave, zero at y = 0 and at the tile edges (n_waves whole periods)
        tri = (2.0 / np.pi) * np.arcsin(np.sin(2.0 * np.pi * y / lam))
        h += amp * tri[None, :]
    elif cfg.kind == "ridges":
        height = _lerp(cfg.ridge_height_range, d)
        pos = -0.5 * cfg.size[0] + 0.5
        half_plat = 0.5 * cfg.platform_width
        while pos < 0.5 * cfg.size[0] - 0.5:
            w = rng.uniform(*cfg.ridge_width_range)
            if abs(pos + 0.5 * w) > half_plat + 0.5 * w:
                u = (x - pos) / w
                bump = np.where((u >= 0.0) & (u <= 1.0), np.sin(np.pi * np.clip(u, 0.0, 1.0)), 0.0)
                h += height * rng.uniform(0.6, 1.0) * bump[:, None]
            pos += w + rng.uniform(*cfg.ridge_gap_range)
    else:
        raise ValueError(f"unknown profile kind {cfg.kind!r}")
    noise = _lerp(cfg.noise_range, d)
    if noise > 0.0:
        rough = rng.uniform(-0.5 * noise, 0.5 * noise, size=(nx, ny))
        plat = (np.abs(x)[:, None] <= 0.5 * cfg.platform_width) & (np.abs(y)[None, :] <= 0.5 * cfg.platform_width)
        h += np.where(plat, 0.0, rough)
    # flush edge ring
    edge = max(1, int(round(0.4 / hs)))
    ramp = np.ones((nx, ny))
    for k in range(edge):
        f = k / edge
        ramp[k, :] = np.minimum(ramp[k, :], f)
        ramp[-1 - k, :] = np.minimum(ramp[-1 - k, :], f)
        ramp[:, k] = np.minimum(ramp[:, k], f)
        ramp[:, -1 - k] = np.minimum(ramp[:, -1 - k], f)
    return h * ramp


@dataclass(kw_only=True)
class HfProfileTerrainCfg(SubTerrainCfg):
    kind: Literal["side_slope", "ridges"] = "ridges"
    slope_range: tuple[float, float] = (0.0, 0.25)
    wavelength: float = 8.0
    ridge_height_range: tuple[float, float] = (0.02, 0.10)
    ridge_width_range: tuple[float, float] = (0.4, 0.8)
    ridge_gap_range: tuple[float, float] = (0.8, 2.5)
    noise_range: tuple[float, float] = (0.0, 0.0)
    platform_width: float = 3.0
    horizontal_scale: float = 0.2
    vertical_scale: float = 0.005
    base_thickness_ratio: float = 1.0

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        body = spec.body("terrain")
        h = profile_heights(self, difficulty, rng)
        h = np.round(h / self.vertical_scale) * self.vertical_scale
        lo, hi = float(h.min()), float(h.max())
        span = max(hi - lo, _MIN_HEIGHT)
        normalized = (h - lo) / span
        base = max(span * self.base_thickness_ratio, _MIN_HEIGHT)
        uid = uuid.uuid4().hex
        field = spec.add_hfield(
            name=f"hfield_{uid}",
            size=[self.size[0] / 2, self.size[1] / 2, span, base],
            # MuJoCo hfield data is row-major with rows along y: data[y, x] = h[x, y]
            nrow=h.shape[1], ncol=h.shape[0],
            userdata=normalized.T.flatten().astype(np.float32).tolist(),
        )
        geom = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name,
            pos=[self.size[0] / 2, self.size[1] / 2, lo],
            rgba=(0.42, 0.45, 0.40, 1.0),
        )
        centre = h[h.shape[0] // 2 - 1: h.shape[0] // 2 + 1, h.shape[1] // 2 - 1: h.shape[1] // 2 + 1]
        origin = np.array([self.size[0] / 2, self.size[1] / 2, float(centre.max())])
        return TerrainOutput(origin=origin, geometries=[TerrainGeometry(geom=geom, hfield=field)])
