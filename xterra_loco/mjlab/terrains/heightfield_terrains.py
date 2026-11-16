"""Heightfield sub-terrains (mirrors ``mjlab/terrains/heightfield_terrains.py``).

``HfBumpsTerrainCfg``
    Uneven ground at the robot's scale: mjlab's random-uniform heightfield,
    heights drawn every ``downsampled_scale`` metres and interpolated onto the
    ``horizontal_scale`` grid, so every wheel stands at its own height. The
    amplitude grows with difficulty from ``min_difficulty`` x ``noise_range``
    (the stock config at difficulty 0 builds a zero-height heightfield, which
    MuJoCo refuses to compile).

    Why not Perlin: ``HfPerlinNoiseTerrainCfg`` at ``scale`` 10 on a 100 m
    tile makes swells ~8 m long; at 15 cm peak-to-trough the two wheels of a
    pair differ by < 1 cm (p95), i.e. flat ground to the robot. At 0.4 m
    points and 0-10 cm they differ by 2.5 cm median, 7 cm p95.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains import HfRandomUniformTerrainCfg
from mjlab.terrains.terrain_generator import TerrainOutput


@dataclass(kw_only=True)
class HfBumpsTerrainCfg(HfRandomUniformTerrainCfg):
    """Random-uniform bumps whose amplitude follows difficulty, never zero."""

    scale_with_difficulty: bool = True
    min_difficulty: float = 0.1
    """Amplitude fraction at difficulty 0 (row 0); difficulty d maps to
    ``min_difficulty + (1 - min_difficulty) * d``."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        d = float(np.clip(difficulty, 0.0, 1.0))
        return super().function(self.min_difficulty + (1.0 - self.min_difficulty) * d, spec, rng)
