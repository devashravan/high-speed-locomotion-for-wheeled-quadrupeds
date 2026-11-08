"""Rising terrain target caps (Run 1, option b): each capped column's target speed starts low
and rises by ``step`` while that column falls no more often than flat running (within
``promote_margin``) AND the robots cover >= ``min_progress`` of the target displacement; it
drops when the column falls more than ``demote_margin`` above flat. State lives in
``_xt_speed_*`` attributes, which the runner already checkpoints."""
from __future__ import annotations

from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import terrain_target_caps_from_falls

COLS = ("flat", "stairs", "obstacles")
CAPS = {"stairs": (1.0, 3.0), "obstacles": (1.5, 3.5)}


def _env(n_per_col: int = 300):
    n = n_per_col * len(COLS)
    types = torch.arange(len(COLS)).repeat_interleave(n_per_col)
    twist = SimpleNamespace(
        cfg=SimpleNamespace(terrain_target_caps={}),
        metrics={"expected_net_dx": torch.full((n,), 10.0), "expected_net_dy": torch.zeros(n)},
        _tgt_table=torch.ones(3),
    )
    pos = torch.zeros(n, 3)
    env = SimpleNamespace(
        num_envs=n, common_step_counter=1000,
        cfg=SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(
            terrain_generator=SimpleNamespace(sub_terrains={c: None for c in COLS})))),
        command_manager=SimpleNamespace(get_term=lambda name: twist),
        termination_manager=SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool)),
    )
    robot = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=pos))
    env.scene = SimpleNamespace(terrain=SimpleNamespace(terrain_types=types),
                                env_origins=torch.zeros(n, 3), __getitem__=None)
    env.scene = _Scene(env.scene, robot)
    return env, twist, types, pos


class _Scene(SimpleNamespace):
    def __init__(self, base, robot):
        super().__init__(**vars(base))
        self._robot = robot

    def __getitem__(self, name):
        assert name == "robot"
        return self._robot


def _episode(env, types, pos, fall: dict, progress: dict):
    """All envs end an episode: per-column fall fraction and progress ratio."""
    term = torch.zeros(env.num_envs, dtype=torch.bool)
    for i, c in enumerate(COLS):
        ids = (types == i).nonzero().flatten()
        k = int(round(fall.get(c, 0.0) * ids.numel()))
        term[ids[:k]] = True
        pos[ids, 0] = 10.0 * progress.get(c, 1.0)
    env.termination_manager.terminated = term
    return torch.arange(env.num_envs)


def _call(env, ids, **kw):
    args = dict(command_name="twist", caps=CAPS, step=0.25, ref_terrain="flat",
                promote_margin=0.05, demote_margin=0.15, min_progress=0.8,
                min_expected_m=2.0, min_episodes=200, cooldown_steps=0)
    args.update(kw)
    return terrain_target_caps_from_falls(env, ids, **args)


def test_starts_at_the_low_cap_and_writes_the_cmd_cfg():
    env, twist, types, pos = _env()
    _call(env, torch.zeros(0, dtype=torch.long))
    assert twist.cfg.terrain_target_caps == {"stairs": 1.0, "obstacles": 1.5}
    assert twist._tgt_table is None                       # cached table invalidated
    assert env._xt_speed_tcap == {"stairs": 1.0, "obstacles": 1.5}


def test_rises_when_safe_and_progressing_and_stops_at_the_high_cap():
    env, twist, types, pos = _env()
    for _ in range(20):
        env.common_step_counter += 1000
        out = _call(env, _episode(env, types, pos, {"flat": 0.10, "stairs": 0.12}, {}))
    assert twist.cfg.terrain_target_caps["stairs"] == 3.0
    assert twist.cfg.terrain_target_caps["obstacles"] == 3.5
    assert float(out["cap/stairs"]) == 3.0


def test_no_rise_without_progress():
    env, twist, types, pos = _env()
    env.common_step_counter += 1000
    _call(env, _episode(env, types, pos, {"flat": 0.1}, {"stairs": 0.5}))
    assert twist.cfg.terrain_target_caps["stairs"] == 1.0          # slow crawl earns nothing
    assert twist.cfg.terrain_target_caps["obstacles"] == 1.75


def test_drops_when_falling_more_than_flat_never_below_the_low_cap():
    env, twist, types, pos = _env()
    env._xt_speed_tcap = {"stairs": 2.0, "obstacles": 1.5}
    env.common_step_counter += 1000
    _call(env, _episode(env, types, pos, {"flat": 0.10, "stairs": 0.40, "obstacles": 0.40}, {}))
    assert twist.cfg.terrain_target_caps == {"stairs": 1.75, "obstacles": 1.5}


def test_waits_for_enough_episodes_and_the_cooldown():
    env, twist, types, pos = _env(n_per_col=100)
    env.common_step_counter += 1000
    _call(env, _episode(env, types, pos, {"flat": 0.1}, {}))       # 100 < 200 episodes: no move
    assert twist.cfg.terrain_target_caps["stairs"] == 1.0
    _call(env, _episode(env, types, pos, {"flat": 0.1}, {}), cooldown_steps=10_000)
    assert twist.cfg.terrain_target_caps["stairs"] == 1.0          # enough episodes, cooldown holds
    env.common_step_counter += 20_000
    _call(env, _episode(env, types, pos, {"flat": 0.1}, {}), cooldown_steps=10_000)
    assert twist.cfg.terrain_target_caps["stairs"] == 1.25


def test_restored_state_is_applied():
    env, twist, types, pos = _env()
    env._xt_speed_tcap = {"stairs": 2.25, "obstacles": 2.0}       # what _restore_curriculum sets
    _call(env, torch.zeros(0, dtype=torch.long))
    assert twist.cfg.terrain_target_caps == {"stairs": 2.25, "obstacles": 2.0}


def test_per_terrain_progress_bar():
    """Stairs climbs reach 0.45-0.85 of a 1 m/s command on the evaluator (suite_s11800), so
    the stairs bar is lower (the terrain curriculum already uses 0.5 there)."""
    env, twist, types, pos = _env()
    env.common_step_counter += 1000
    _call(env, _episode(env, types, pos, {"flat": 0.1}, {"stairs": 0.65, "obstacles": 0.65}),
          min_progress_by_terrain={"stairs": 0.6})
    assert twist.cfg.terrain_target_caps == {"stairs": 1.25, "obstacles": 1.5}


def test_accepts_a_slice_and_always_returns_every_key():
    env, twist, types, pos = _env()
    env.termination_manager.terminated = torch.zeros(env.num_envs, dtype=torch.bool)
    out = _call(env, slice(None))
    assert {"cap/stairs", "cap/obstacles", "fall/stairs", "progress/stairs", "fall_ref"} <= set(out)
