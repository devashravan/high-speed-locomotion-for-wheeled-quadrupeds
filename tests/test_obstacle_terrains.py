"""Geometry tests for the stepping sub-terrains (xterra_loco/mjlab/terrains/obstacle_terrains.py).

Needs mujoco + mjlab (skipped otherwise). CPU only, no simulation.

    pytest tests/test_obstacle_terrains.py -q
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mjlab")

from xterra_loco.mjlab.terrains import BoxCurbRingsTerrainCfg, BoxScatteredBlocksTerrainCfg  # noqa: E402

TILE = 24.0


def _build(cfg, difficulty, seed=0):
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    out = cfg.function(difficulty, spec, np.random.default_rng(seed))
    spec.compile()  # must be a valid MuJoCo model
    boxes = []
    for g in out.geometries[1:]:  # [0] is the base slab
        (x, y, z), (hx, hy, hz) = np.asarray(g.geom.pos), np.asarray(g.geom.size)
        boxes.append((x, y, hx, hy, 2 * hz))  # centre, half-extents, height
    return out, boxes


def _clear_of_platform(boxes, half):
    c = TILE / 2
    return all(abs(x - c) >= half + hx - 1e-9 or abs(y - c) >= half + hy - 1e-9
               for x, y, hx, hy, _ in boxes)


@pytest.mark.parametrize("difficulty", [0.0, 0.5, 1.0])
def test_rings_geometry(difficulty):
    cfg = BoxCurbRingsTerrainCfg(size=(TILE, TILE), proportion=1.0)
    out, boxes = _build(cfg, difficulty)
    assert np.allclose(out.origin, [TILE / 2, TILE / 2, 0.0])
    assert len(boxes) % 4 == 0 and len(boxes) >= 16  # 4 strips per ring, several rings
    assert _clear_of_platform(boxes, cfg.platform_size / 2)
    h_lvl = cfg.height_range[0] + difficulty * (cfg.height_range[1] - cfg.height_range[0])
    heights = [h for *_, h in boxes]
    assert max(heights) <= h_lvl + 1e-9
    assert all(abs(h - h_lvl * cfg.first_ring_scale) < 1e-9 for h in heights[:4])  # first ring lower
    # rings: inner/outer half-sizes from the +y strip of each ring
    c = TILE / 2
    rings = [(y - c - hy, y - c + hy) for x, y, hx, hy, _ in boxes[0::4]]
    assert abs(rings[0][0] - cfg.platform_size / 2) < 1e-9
    for (_, o1), (i2, _) in zip(rings, rings[1:]):
        assert cfg.gap_range[0] - 1e-9 <= i2 - o1 <= cfg.gap_range[1] + 1e-9
    assert rings[-1][1] <= TILE / 2 - cfg.edge_margin + 1e-9


def test_every_heading_crosses_the_rings():
    """A ray from the centre in any direction hits every ring (no way around)."""
    cfg = BoxCurbRingsTerrainCfg(size=(TILE, TILE), proportion=1.0)
    _, boxes = _build(cfg, 1.0)
    n_rings = len(boxes) // 4
    c = TILE / 2
    for ang in np.linspace(0, 2 * np.pi, 72, endpoint=False):
        d = np.array([np.cos(ang), np.sin(ang)])
        hits = set()
        # square rings: along a diagonal the outer ring is up to sqrt(2) * TILE/2 away
        for r in np.arange(0.0, TILE / 2 * np.sqrt(2), 0.01):
            px, py = c + r * d
            for k, (x, y, hx, hy, _) in enumerate(boxes):
                if abs(px - x) <= hx and abs(py - y) <= hy:
                    hits.add(k // 4)
        assert hits == set(range(n_rings)), (ang, hits)


@pytest.mark.parametrize("difficulty,seed", [(0.0, 0), (0.5, 1), (1.0, 2), (1.0, 3)])
def test_blocks_geometry(difficulty, seed):
    cfg = BoxScatteredBlocksTerrainCfg(size=(TILE, TILE), proportion=1.0)
    _, boxes = _build(cfg, difficulty, seed)
    assert len(boxes) > 0
    assert _clear_of_platform(boxes, cfg.platform_size / 2 + cfg.min_gap)
    for (x1, y1, a1, b1, _), (x2, y2, a2, b2, _) in itertools.combinations(boxes, 2):
        # separated by >= min_gap along x or along y
        assert abs(x1 - x2) >= a1 + a2 + cfg.min_gap - 1e-9 or abs(y1 - y2) >= b1 + b2 + cfg.min_gap - 1e-9
    h_lvl = cfg.height_range[0] + difficulty * (cfg.height_range[1] - cfg.height_range[0])
    assert all(0.6 * h_lvl - 1e-9 <= h <= h_lvl + 1e-9 for *_, h in boxes)
    m = cfg.edge_margin
    assert all(m - 1e-9 <= x - hx and x + hx <= TILE - m + 1e-9 for x, _, hx, _, _ in boxes)


def test_blocks_count_grows_with_difficulty():
    cfg = BoxScatteredBlocksTerrainCfg(size=(TILE, TILE), proportion=1.0)
    n0 = len(_build(cfg, 0.0)[1])
    n1 = len(_build(cfg, 1.0)[1])
    assert n1 > n0
