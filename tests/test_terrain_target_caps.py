"""Rising terrain target caps, Run 2 rule. Every statistic is per TILE UNDER THE ROBOT (the
twist term's ``TileExam``), not per spawn column, and only on the column's exam rows
(``exam_min_row``: the evaluator's 10 cm stairs are row 17 of 20, its 10-20 cm blocks start at
row 9). A column's fall hazard is falls per ``episode_steps`` of exposure on its tiles; its
progress is mean along-target speed / cap over the steps where the target was capped. Raise by
``step`` when hazard <= flat's + ``promote_margin`` and progress >= the bar; lower when hazard >
flat's + ``demote_margin``. A column is judged only once it has ``min_exposure_episodes`` of
exposure (and ``min_capped_episodes`` of capped steps); until then its window keeps
accumulating and never blocks the other columns (Run 1 waited for ALL columns)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.mdp import commands as xc
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import terrain_target_caps_from_falls

COLS = ("flat", "stairs", "obstacles")
CAPS = {"stairs": (1.0, 3.0), "obstacles": (1.5, 3.0)}
EP = 100
L = torch.long


def _setup(n_envs: int = 3):
    term = SimpleNamespace(
        cfg=SimpleNamespace(terrain_target_caps={}),
        _tgt_table=torch.ones(3),
        tile_exam=xc.TileExam(2, len(COLS), device="cpu"),
        tiles=(torch.zeros(n_envs, dtype=L), torch.zeros(n_envs, dtype=L)),
    )
    term.current_tiles = lambda: term.tiles
    env = SimpleNamespace(
        num_envs=n_envs, common_step_counter=1000,
        cfg=SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(
            terrain_generator=SimpleNamespace(sub_terrains={c: None for c in COLS})))),
        command_manager=SimpleNamespace(get_term=lambda name: term),
        termination_manager=SimpleNamespace(terminated=torch.zeros(n_envs, dtype=torch.bool)),
    )
    return env, term


def _feed(term, name, steps, falls=0, progress=1.0, row=1, cap=1.0):
    c = COLS.index(name)
    capped = name != "flat"
    n = int(steps)
    term.tile_exam.add_steps(
        torch.full((n,), row, dtype=L), torch.full((n,), c, dtype=L),
        torch.full((n,), capped), torch.full((n,), progress * cap),
        torch.full((n,), cap if capped else float("inf")))
    if falls:
        term.tile_exam.add_falls(torch.full((falls,), row, dtype=L), torch.full((falls,), c, dtype=L),
                                 torch.ones(falls, dtype=torch.bool))


def _call(env, ids=None, **kw):
    args = dict(command_name="twist", caps=CAPS, step=0.25, ref_terrain="flat",
                promote_margin=0.10, demote_margin=0.25, min_progress=0.8,
                min_exposure_episodes=10.0, min_capped_episodes=2.0, episode_steps=EP,
                cooldown_steps=0)
    args.update(kw)
    if ids is None:
        ids = torch.zeros(0, dtype=L)
    env.common_step_counter += 1000
    return terrain_target_caps_from_falls(env, ids, **args)


def _window(term, falls=None, progress=None, steps=None):
    falls, progress, steps = falls or {}, progress or {}, steps or {}
    for name in COLS:
        _feed(term, name, steps.get(name, 1000), falls.get(name, 1), progress.get(name, 0.9))


def test_starts_at_the_low_cap_and_writes_the_cmd_cfg():
    env, term = _setup()
    _call(env)
    assert term.cfg.terrain_target_caps == {"stairs": 1.0, "obstacles": 1.5}
    assert term._tgt_table is None
    assert env._xt_speed_tcap == {"stairs": 1.0, "obstacles": 1.5}


def test_rises_when_safe_and_keeping_up_and_stops_at_the_high_cap():
    env, term = _setup()
    for _ in range(20):
        _window(term, falls={"obstacles": 2})          # hazards 0.1 / 0.1 / 0.2 vs flat 0.1
        out = _call(env)
    assert term.cfg.terrain_target_caps == {"stairs": 3.0, "obstacles": 3.0}
    assert float(out["cap/stairs"]) == 3.0
    assert math.isclose(float(out["hazard/obstacles"]), 0.2, rel_tol=1e-6)
    assert math.isclose(float(out["hazard_ref"]), 0.1, rel_tol=1e-6)


def test_no_rise_without_progress():
    env, term = _setup()
    _window(term, progress={"stairs": 0.5})
    _call(env)
    assert term.cfg.terrain_target_caps == {"stairs": 1.0, "obstacles": 1.75}


def test_drops_when_falling_more_than_flat_never_below_the_low_cap():
    env, term = _setup()
    env._xt_speed_tcap = {"stairs": 2.0, "obstacles": 1.5}
    _window(term, falls={"stairs": 4, "obstacles": 4})  # 0.4 > 0.1 + 0.25
    _call(env)
    assert term.cfg.terrain_target_caps == {"stairs": 1.75, "obstacles": 1.5}


def test_a_column_short_of_exposure_waits_without_blocking_and_keeps_its_window():
    env, term = _setup()
    _window(term, steps={"obstacles": 500})
    out = _call(env)
    assert term.cfg.terrain_target_caps == {"stairs": 1.25, "obstacles": 1.5}
    assert math.isclose(float(out["exposure/obstacles"]), 5.0)   # 500 steps kept, in episodes
    _feed(term, "obstacles", 500, falls=0, progress=0.9)
    _feed(term, "flat", 1000, falls=1)
    _call(env)
    assert term.cfg.terrain_target_caps["obstacles"] == 1.75


def test_only_exam_rows_count():
    env, term = _setup()
    _feed(term, "flat", 1000, falls=1)
    _feed(term, "stairs", 5000, falls=50, progress=0.9, row=0)   # easy rows: ignored
    _feed(term, "stairs", 1000, falls=1, progress=0.9, row=1)
    _call(env, exam_min_row={"stairs": 1})
    assert term.cfg.terrain_target_caps["stairs"] == 1.25


def test_falls_are_charged_to_the_tile_under_the_robot_and_nan_robots_are_dropped():
    env, term = _setup(n_envs=3)
    term.tiles = (torch.tensor([1, -1, 1]), torch.tensor([1, -1, 1]))   # stairs, diverged, stairs
    env.termination_manager.terminated = torch.tensor([True, True, False])
    _call(env, torch.arange(3))
    s = term.tile_exam.column_sums([0, 0, 0])
    assert torch.isfinite(term.tile_exam.sums).all()
    assert s[COLS.index("stairs"), 4] == 1.0 and s[:, 4].sum() == 1.0


def test_progress_and_hazard_stay_finite_with_a_diverged_robot():
    """Run 1: one NaN state poisoned the whole column's progress (NaN in 960 / 1000 points)."""
    env, term = _setup()
    term.tile_exam.add_steps(torch.tensor([1]), torch.tensor([1]), torch.tensor([True]),
                             torch.tensor([float("nan")]), torch.tensor([1.0]))
    _window(term)
    out = _call(env)
    for k, v in out.items():
        assert math.isfinite(float(v)), k
    assert term.cfg.terrain_target_caps["stairs"] == 1.25


def test_waits_for_the_cooldown():
    env, term = _setup()
    env._xt_speed_tcap_last = env.common_step_counter   # next call is 1000 steps later
    _window(term)
    _call(env, cooldown_steps=1500)
    assert term.cfg.terrain_target_caps["stairs"] == 1.0
    _call(env, cooldown_steps=1500)
    assert term.cfg.terrain_target_caps["stairs"] == 1.25


def test_restored_state_is_applied():
    env, term = _setup()
    env._xt_speed_tcap = {"stairs": 2.25, "obstacles": 2.0}
    _call(env)
    assert term.cfg.terrain_target_caps == {"stairs": 2.25, "obstacles": 2.0}


def test_before_the_first_step_there_is_no_exam_and_nothing_breaks():
    env, term = _setup()
    term.tile_exam = None
    out = _call(env, torch.arange(3))
    assert term.cfg.terrain_target_caps == {"stairs": 1.0, "obstacles": 1.5}
    assert "cap/stairs" in out


def test_accepts_a_slice_and_always_returns_every_key():
    env, term = _setup()
    out = _call(env, slice(None))
    want = {f"{k}/{n}" for k in ("cap", "hazard", "progress", "exposure") for n in CAPS} | {"hazard_ref"}
    assert want <= set(out)


def test_a_column_with_no_exposure_is_skipped_even_with_no_minimum():
    env, term = _setup()
    _feed(term, "flat", 1000, falls=1)
    out = _call(env, min_exposure_episodes=0.0, min_capped_episodes=0.0)
    assert term.cfg.terrain_target_caps == {"stairs": 1.0, "obstacles": 1.5}
    assert math.isnan(float(out["hazard/stairs"]))
