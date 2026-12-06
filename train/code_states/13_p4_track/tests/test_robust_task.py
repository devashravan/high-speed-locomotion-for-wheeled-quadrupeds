"""Run 4 (Phase3-Robust, docs/run4_robust_design.md): staircases of up
to 12 risers (the suite's stairs are 64 consecutive 10 cm risers, training had 4), a bars column
(the course's 12 cm x 5 cm hurdles; nothing in training was a bar), a dash lane that holds a
5-6 m/s command from the standing start and logs its first 18 s, a 3x brake penalty on dragged
wheels, no bound reward, and a resume that keeps every env's terrain level across a column-count
change."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

from xterra_loco.mjlab.rl.runner import resample_terrain_types
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_robust_env_cfg import dhav1w_phase3_robust_env_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_turn_env_cfg import dhav1w_phase3_turn_env_cfg
from xterra_loco.mjlab.terrains import BoxBarsTerrainCfg, BoxStairHillsTerrainCfg
from xterra_loco.mjlab.terrains.bars import bar_height
from xterra_loco.mjlab.terrains.stair_hills import stair_hill_layout

REPO = Path(__file__).resolve().parents[1]


def _build(cfg, difficulty, seed=0):
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    cfg.size = (24.0, 24.0)
    out = cfg.function(difficulty, spec, np.random.default_rng(seed))
    geoms = [g.geom for g in out.geometries]
    return out, geoms


# ---------------------------------------------------------------- bars terrain
def test_bars_terrain_is_thin_rings_at_the_difficulty_height():
    cfg = BoxBarsTerrainCfg(proportion=0.1)
    for d, h in ((0.0, 0.04), (1.0, 0.15), (0.5, 0.095)):
        out, geoms = _build(cfg, d)
        bars = [g for g in geoms[1:]]              # [0] is the ground slab
        assert len(bars) >= 4 and len(bars) % 4 == 0  # four boxes per square ring
        heights = {round(2 * float(g.size[2]), 4) for g in bars}
        assert heights == {round(h, 4)}, (d, heights)
        assert all(abs(float(g.pos[2]) - 0.5 * h) < 1e-9 for g in bars)
    assert abs(bar_height(2.0, (0.04, 0.15)) - 0.15) < 1e-12   # clipped to [0, 1]


def test_bars_depth_spacing_and_platform_follow_the_cfg():
    cfg = BoxBarsTerrainCfg(proportion=0.1, bar_depth_range=(0.05, 0.10), spacing_range=(1.5, 2.5),
                            platform_width=3.0, edge_margin=0.5)
    out, geoms = _build(cfg, 1.0, seed=3)
    cx, cy = 12.0, 12.0
    # The +y bar of each ring: pos y = cy + (a + b) / 2, half-width (a - b) / 2 = depth / 2.
    ys = sorted((float(g.pos[1]) - cy, 2 * float(g.size[1])) for g in geoms[1:]
                if float(g.pos[1]) > cy + 0.1 and abs(float(g.pos[0]) - cx) < 1e-6)
    depths = {round(d, 6) for _, d in ys}
    assert len(depths) == 1 and 0.05 <= depths.pop() <= 0.10      # one depth per tile
    inner = [y - 0.5 * d for y, d in ys]
    assert inner[0] >= 1.5 - 1e-9                                    # outside the spawn platform
    gaps = np.diff([y + 0.5 * d for y, d in ys]) - ys[0][1]
    assert np.all(gaps >= 1.5 - 1e-6) and np.all(gaps <= 2.5 + 1e-6)
    assert max(y + 0.5 * d for y, d in ys) <= 12.0 - 0.5 + 1e-9     # inside the edge margin
    assert len(ys) >= 4                                              # several bars per 24 m tile


# ---------------------------------------------------------------- stairs
def test_stair_layout_reaches_twelve_risers_on_the_exam_rows():
    assert stair_hill_layout(1.0, (0.05, 0.12), 12) == (12, 0.12)
    n13, h13 = stair_hill_layout(13 / 19, (0.05, 0.12), 12)        # first exam row
    assert n13 == 9 and abs(h13 - 0.0979) < 1e-3
    assert stair_hill_layout(0.0, (0.05, 0.12), 12) == (1, 0.05)


def test_twelve_riser_hill_fits_a_24_m_tile():
    cfg = BoxStairHillsTerrainCfg(proportion=0.2, step_height_range=(0.05, 0.12), max_steps=12,
                                  tread_range=(0.2, 0.4))
    out, geoms = _build(cfg, 1.0, seed=1)
    levels = sorted({round(2 * float(g.size[2]), 4) for g in geoms[1:]})
    assert len(levels) == 12 and abs(levels[-1] - 12 * 0.12) < 1e-6   # 12 distinct riser heights


# ---------------------------------------------------------------- env cfg
def test_robust_env_cfg():
    cfg = dhav1w_phase3_robust_env_cfg(stage=5)
    turn = dhav1w_phase3_turn_env_cfg(stage=5)
    gen = cfg.scene.terrain.terrain_generator
    assert isinstance(gen.sub_terrains["bars"], BoxBarsTerrainCfg)
    assert gen.sub_terrains["stairs"].max_steps == 12
    assert abs(sum(s.proportion for s in gen.sub_terrains.values()) - 1.0) < 1e-9
    assert list(gen.sub_terrains) == list(turn.scene.terrain.terrain_generator.sub_terrains) + ["bars"]
    tw = cfg.commands["twist"]
    assert tw.rel_dash_envs == 0.25 and tw.dash_range == (5.0, 6.0) and tw.dash_terrains == ("flat",)
    assert tw.dash_window_s == 18.0
    assert tw.sprint_turn_frac == 0.20 and tw.turn_accel_budget == 1.0
    assert "bars" in tw.sprint_terrains and tw.terrain_target_caps["bars"] == 1.5
    caps = cfg.curriculum["terrain_target_caps"].params
    assert caps["caps"]["bars"] == (1.5, 3.0) and caps["exam_min_row"]["bars"] == 10
    assert cfg.rewards["wheel_brake"].weight == -3e-3
    assert "bound_gait" not in cfg.rewards
    assert set(turn.rewards) - set(cfg.rewards) == {"bound_gait"}
    for name in cfg.rewards:
        if name != "wheel_brake":
            assert cfg.rewards[name].weight == turn.rewards[name].weight, name
    # Deploy contract: the same observation groups, terms and actions as Turn / Course.
    for g in ("actor", "critic", "estimator_target"):
        assert list(cfg.observations[g].terms) == list(turn.observations[g].terms), g
    assert list(cfg.actions) == list(turn.actions)
    # Turn's pieces are kept.
    assert cfg.events["push_force"].params["lateral_frac"] == 0.5
    assert cfg.rewards["sprint_speed"].params["yaw_std"] == 0.25


def test_robust_play_cfg_has_no_lanes_pushes_or_curriculum():
    cfg = dhav1w_phase3_robust_env_cfg(play=True, stage=5)
    tw = cfg.commands["twist"]
    assert tw.rel_dash_envs == 0.0 and tw.rel_sprint_envs == 0.0
    assert "push_force" not in cfg.events and not cfg.curriculum
    assert isinstance(cfg.scene.terrain.terrain_generator.sub_terrains["bars"], BoxBarsTerrainCfg)


# ---------------------------------------------------------------- runner: resume across a column change
def test_resample_terrain_types_follows_the_proportions_and_is_reproducible():
    props = [0.30, 0.175, 0.025, 0.025, 0.175, 0.20, 0.10]
    t = resample_terrain_types(20000, props)
    assert t.dtype == torch.long and t.shape == (20000,) and int(t.max()) == 6
    share = torch.bincount(t, minlength=7).float() / 20000
    assert torch.allclose(share, torch.tensor(props), atol=0.012), share
    assert torch.equal(t, resample_terrain_types(20000, props))
    assert not torch.equal(t, resample_terrain_types(20000, props, seed=1))


def test_restore_terrain_keeps_levels_when_a_column_is_added():
    from types import SimpleNamespace

    from xterra_loco.mjlab.rl.runner import XTerraOnPolicyRunner

    n, rows, cols = 64, 20, 7
    origins = torch.arange(rows * cols * 3, dtype=torch.float).view(rows, cols, 3)
    terrain = SimpleNamespace(
        terrain_origins=origins,
        terrain_levels=torch.zeros(n, dtype=torch.long),
        terrain_types=torch.zeros(n, dtype=torch.long),
        env_origins=torch.zeros(n, 3),
    )
    subs = {k: SimpleNamespace(proportion=p) for k, p in
            zip("abcdefg", [0.30, 0.175, 0.025, 0.025, 0.175, 0.20, 0.10])}
    uenv = SimpleNamespace(
        scene=SimpleNamespace(terrain=terrain), num_envs=n, device="cpu",
        cfg=SimpleNamespace(curriculum={"terrain_levels": object()}, scene=SimpleNamespace(
            terrain=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains=subs)))),
    )
    runner = object.__new__(XTerraOnPolicyRunner)
    runner.env = uenv
    levels = torch.randint(0, rows, (n,))
    old_types = torch.randint(0, 6, (n,))
    runner._restore_terrain({"terrain_levels": levels.clone(), "terrain_types": old_types,
                             "num_cols": 6})
    assert torch.equal(terrain.terrain_levels, levels)              # levels kept
    assert int(terrain.terrain_types.max()) <= 6 and (terrain.terrain_types == 6).any()
    assert torch.equal(terrain.env_origins, origins[terrain.terrain_levels, terrain.terrain_types])


# ---------------------------------------------------------------- registration
def test_robust_task_registered_at_stage5():
    code = (
        "import xterra_loco.mjlab.tasks.velocity.config.dhav1w\n"
        "from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg\n"
        "t = 'xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Robust'\n"
        "assert t in list_tasks()\n"
        "c = load_env_cfg(t)\n"
        "assert c.commands['twist'].rel_dash_envs == 0.25 and 'bars' in c.scene.terrain.terrain_generator.sub_terrains\n"
        "assert c.rewards['wheel_brake'].weight == -3e-3 and 'bound_gait' not in c.rewards\n"
        "r = load_rl_cfg(t)\n"
        "assert r.algorithm.entropy_coef == 0.001 and r.actor.distribution_cfg['std_range'][1] == 0.4\n"
        "print('ROBUST_OK')\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "XT_STAGE"}
    env.update(PYTHONUTF8="1", PYTHONPATH=str(REPO))
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True,
                         text=True, encoding="utf-8", errors="replace", timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "ROBUST_OK" in out.stdout
