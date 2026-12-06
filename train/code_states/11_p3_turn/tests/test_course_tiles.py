"""Run 2 (Phase3-Course fix): the target cap follows the tile UNDER the robot, not the tile it
spawned on. Run 1 keyed the cap on ``terrain_types`` (spawn column): with 24 m tiles a 5 m/s
sprinter covers ~150 m in a 30 s episode, so a flat-spawned robot was paid for 5 m/s across
stair and block tiles, and a stairs-spawned one stayed capped on flat ground. ``TileExam``
holds the per-tile sums the cap curriculum reads; a robot off the grid or with a non-finite
state lands in a discard slot, so one diverged env cannot turn a column's statistics into NaN
(Run 1's progress ratio was NaN in 960 of 1000 logged points)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.mdp import commands as xc

COLS = ("flat", "random_rough", "stairs")      # 2 rows x 3 cols of 24 m tiles
R, C, S = 2, len(COLS), 24.0                  # x in [-24, 24), y in [-36, 36)


def _term(pos_xy, spawn_cols, cmd, caps=None):
    n = len(pos_xy)
    term = object.__new__(xc.XTerraVelocityCommand)
    pos = torch.zeros(n, 3)
    pos[:, :2] = torch.tensor(pos_xy, dtype=torch.float)
    term.robot = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=pos))
    term.vel_command_b = torch.tensor(cmd, dtype=torch.float)
    gen = SimpleNamespace(curriculum=True, size=(S, S), sub_terrains={c: None for c in COLS})
    term._env = SimpleNamespace(
        device="cpu", num_envs=n,
        scene=SimpleNamespace(terrain=SimpleNamespace(
            terrain_types=torch.tensor(spawn_cols), terrain_origins=torch.zeros(R, C, 3))),
        cfg=SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(terrain_generator=gen))),
    )
    term.cfg = SimpleNamespace(terrain_target_caps=caps or {})
    return term


def test_current_tiles_maps_world_xy_to_row_col():
    pts = [(-23.0, -35.0), (1.0, 13.0), (0.0, 0.0), (30.0, 0.0), (float("nan"), 0.0), (-5.0, 40.0)]
    term = _term(pts, [0] * len(pts), [[0.0, 0.0, 0.0]] * len(pts))
    row, col = term.current_tiles()
    assert row.tolist() == [0, 1, 1, -1, -1, -1]
    assert col.tolist() == [0, 2, 1, -1, -1, -1]


def test_target_follows_the_tile_under_the_robot_not_the_spawn_tile():
    # spawned flat, now on a stairs tile | spawned stairs, now on flat | off the grid (border)
    pts = [(-10.0, 30.0), (-10.0, -30.0), (-10.0, 50.0)]
    term = _term(pts, [0, 2, 2], [[5.0, 0.0, 0.2]] * 3, caps={"stairs": 1.0})
    tgt = term.target_command
    assert torch.allclose(tgt[0], torch.tensor([1.0, 0.0, 0.2]))
    assert torch.equal(tgt[1], term.vel_command_b[1])
    assert torch.equal(tgt[2], term.vel_command_b[2])
    assert term.target_capped.tolist() == [True, False, False]


def test_no_caps_means_no_cap_and_nothing_capped():
    term = _term([(0.0, 30.0)], [2], [[5.0, 0.0, 0.0]])
    assert torch.equal(term.target_command, term.vel_command_b)
    assert term.target_capped.tolist() == [False]


def test_tile_exam_discards_off_grid_and_non_finite_robots():
    ex = xc.TileExam(R, C, device="cpu")
    row = torch.tensor([0, 1, -1, 1])
    col = torch.tensor([2, 2, -1, 2])
    capped = torch.tensor([True, True, True, True])
    v_par = torch.tensor([0.5, 3.0, float("nan"), float("nan")])
    cap = torch.tensor([1.0, 1.0, 1.0, 1.0])
    ex.add_steps(row, col, capped, v_par, cap)
    ex.add_falls(torch.tensor([1, -1]), torch.tensor([2, -1]), torch.tensor([True, True]))
    s = ex.column_sums([0, 0, 0])
    assert torch.isfinite(s).all()
    steps, n_capped, vpar, capsum, falls = s[2].tolist()
    assert steps == 3.0                       # robot 3 (row -1) discarded, robot 4 still exposed
    assert n_capped == 2.0                    # robot 4's NaN velocity keeps it out of tracking
    assert math.isclose(vpar, 0.5 + 1.0)      # over-speed clipped at the cap (3.0 -> 1.0)
    assert capsum == 2.0 and falls == 1.0
    assert s[0].tolist() == [0.0] * 5


def test_tile_exam_rows_and_reset():
    ex = xc.TileExam(R, C, device="cpu")
    ex.add_steps(torch.tensor([0, 1]), torch.tensor([2, 2]), torch.tensor([False, False]),
                 torch.zeros(2), torch.full((2,), float("inf")))
    assert ex.column_sums([0, 0, 1])[2, 0] == 1.0      # row 0 below the exam row
    assert ex.column_sums([0, 0, 0])[2, 0] == 2.0
    ex.reset_columns([2])
    assert ex.column_sums([0, 0, 0]).abs().sum() == 0.0
