"""Unit tests for the tracking speed curriculum (xterra_loco/curriculum).

CPU only, no simulator: a fake env reproduces the parts of mjlab 1.5.3 the
curriculum reads (reset order: curriculum -> reward/command reset).

    pytest tests/test_speed_curriculum.py -q
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from xterra_loco.curriculum import (
    CMD_DIST_KEY,
    PROGRESS_KEY,
    accumulate_progress,
    command_cap,
    percmd_std,
    speed_from_tracking,
    tag_command_cap,
    tag_episode_start,
    terrain_levels_progress,
)

L = 10  # episode length in steps (and default check interval)
DT = 0.02
W = 1.0
TERM = "track_lin_vel_x"


class _RM:
    def __init__(self, n):
        self._episode_sums = {TERM: torch.zeros(n)}
        self._scale_by_dt = True
        self._cfgs = {
            TERM: SimpleNamespace(weight=W, params={}),
            "directional_progress": SimpleNamespace(weight=1.0, params={"max_progress_rate": 3.0}),
        }

    def get_term_cfg(self, name):
        if name not in self._cfgs:
            raise ValueError(name)
        return self._cfgs[name]


class _Terrain:
    def __init__(self, n):
        self.terrain_levels = torch.zeros(n, dtype=torch.long)
        self.calls = []

    def update_env_origins(self, env_ids, up, down):
        self.calls.append((env_ids, up.clone(), down.clone()))
        self.terrain_levels[env_ids] += up.long() - down.long()


def _env(n=8):
    term = SimpleNamespace(
        cfg=SimpleNamespace(ranges=SimpleNamespace(lin_vel_x=(-0.5, 0.5))),
        metrics={PROGRESS_KEY: torch.zeros(n), CMD_DIST_KEY: torch.zeros(n)},
    )
    env = SimpleNamespace(
        num_envs=n,
        device="cpu",
        common_step_counter=0,
        max_episode_length=L,
        step_dt=DT,
        episode_length_buf=torch.zeros(n, dtype=torch.long),
        reset_terminated=torch.zeros(n, dtype=torch.bool),
        reward_manager=_RM(n),
        scene=SimpleNamespace(terrain=_Terrain(n)),
    )
    env.command_manager = SimpleNamespace(get_term=lambda name: term)
    return env


PARAMS = dict(min_episodes=4, cap_init=0.5, cap_step=0.25, cap_max=4.0)


def _start(env, ids):
    """What the command term does after the curriculum on reset."""
    cap = env.command_manager.get_term("twist").cfg.ranges.lin_vel_x[1]
    tag_episode_start(env, ids, torch.ones(len(ids), dtype=torch.bool), torch.full((len(ids),), cap), cap)
    tag_command_cap(env, ids, cap)


def _sim(env, steps, score_fn, fall_fn=None, params=PARAMS, shuffle=None, log=None):
    """Step loop with mjlab's ordering; score_fn(env) -> per-env per-step score."""
    out = None
    if env.common_step_counter == 0 and getattr(env, "_xt_ep_version", None) is None:
        ids = torch.arange(env.num_envs)
        out = speed_from_tracking(env, ids, "twist", **params)
        _start(env, ids)
    for _ in range(steps):
        env.common_step_counter += 1
        env.episode_length_buf += 1
        env.reward_manager._episode_sums[TERM] += score_fn(env) * W * DT
        fell = fall_fn(env) if fall_fn else torch.zeros(env.num_envs, dtype=torch.bool)
        done = fell | (env.episode_length_buf >= L)
        env.reset_terminated = fell
        ids = done.nonzero().flatten()
        if ids.numel() == 0:
            continue
        if shuffle is not None:
            ids = ids[torch.randperm(ids.numel(), generator=shuffle)]
        before = env.__dict__.get("_xt_speed_cap")
        out = speed_from_tracking(env, ids, "twist", **params)
        if log is not None and out["cap"] != before:
            log.append((env.common_step_counter, out["cap"], out["last_track"]))
        env.reward_manager._episode_sums[TERM][ids] = 0.0
        env.episode_length_buf[ids] = 0
        _start(env, ids)
    return out


# ------------------------------------------------------------ progress ----
def test_progress_counts_only_motion_along_the_command():
    m = {PROGRESS_KEY: torch.zeros(4), CMD_DIST_KEY: torch.zeros(4)}
    cmd = torch.tensor([[1.0, 0.0]] * 4)
    v = torch.tensor([[0.0, 1.0], [-1.0, 0.0], [3.0, 0.0], [0.5, 0.0]])  # drift, reverse, overspeed, half
    accumulate_progress(m, v, cmd, 1.0)
    assert m[PROGRESS_KEY].tolist() == [0.0, 0.0, 1.0, 0.5]
    assert m[CMD_DIST_KEY].tolist() == [1.0, 1.0, 1.0, 1.0]


def test_progress_ignores_standing_commands():
    m = {PROGRESS_KEY: torch.zeros(1), CMD_DIST_KEY: torch.zeros(1)}
    accumulate_progress(m, torch.tensor([[1.0, 0.0]]), torch.tensor([[0.05, 0.0]]), 1.0)
    assert m[PROGRESS_KEY].item() == 0.0 and m[CMD_DIST_KEY].item() == 0.0


# ------------------------------------------------------------- terrain ----
def test_terrain_promotion_is_command_relative():
    env = _env(5)
    env.common_step_counter = 5
    t = env.command_manager.get_term("twist")
    t.metrics[CMD_DIST_KEY][:] = torch.tensor([10.0, 10.0, 10.0, 0.5, 10.0])
    t.metrics[PROGRESS_KEY][:] = torch.tensor([9.0, 9.0, 1.0, 0.0, 6.0])
    env.reset_terminated = torch.tensor([False, True, False, True, False])
    ids = torch.arange(5)
    terrain_levels_progress(env, ids, "twist")
    _, up, down = env.scene.terrain.calls[-1]
    # good / fell / sideways-drift-like low progress / standing+fell / in between
    assert up.tolist() == [True, False, False, False, False]
    assert down.tolist() == [False, True, True, False, False]


def test_terrain_frozen_on_first_reset():
    env = _env(2)
    t = env.command_manager.get_term("twist")
    t.metrics[CMD_DIST_KEY][:] = 10.0
    t.metrics[PROGRESS_KEY][:] = 10.0
    terrain_levels_progress(env, torch.arange(2), "twist")
    _, up, down = env.scene.terrain.calls[-1]
    assert not up.any() and not down.any()


# ------------------------------------------------------------- speed cap --
def test_cap_changes_only_at_check_boundaries_and_is_fleet_wide():
    env = _env(8)
    log = []
    _sim(env, 200, lambda e: torch.full((e.num_envs,), 0.95), log=log)
    assert log, "a perfect tracker must be promoted"
    for step, cap, _ in log:
        assert step % L == 0
    caps = [c for _, c, _ in log]
    assert caps == sorted(caps) and caps[0] == 0.75
    assert env.command_manager.get_term("twist").cfg.ranges.lin_vel_x == (-min(caps[-1], 1.0), caps[-1])


def test_no_change_before_first_bucket_matures():
    env = _env(8)
    out = _sim(env, 2 * L - 1, lambda e: torch.full((e.num_envs,), 0.95))
    assert out["cap"] == 0.5 and out["eligible_episodes"] == 0.0


def test_pool_accumulates_across_checks_and_counts_only_mature_buckets():
    env = _env(8)
    p = dict(PARAMS, min_episodes=10_000)
    sc = lambda e: torch.full((e.num_envs,), 0.95)  # noqa: E731
    out = _sim(env, L, sc, params=p)
    assert out["eligible_episodes"] == 0.0  # bucket 0 ended but not mature
    out = _sim(env, L, sc, params=p)
    assert out["eligible_episodes"] == 8.0  # bucket 0 mature
    assert out["pending_episodes"] == 8.0  # bucket 1 ended, not mature
    out = _sim(env, L, sc, params=p)
    assert out["eligible_episodes"] == 16.0  # kept across checks
    assert out["cap"] == 0.5


def test_pool_never_mixes_caps():
    """Ability 1.0 m/s: 0.9 at or below it, 0.5 above. Every decision must see
    exactly one of the two scores, never a blend of two caps."""
    env = _env(16)
    log = []
    sc = lambda e: torch.where(e._xt_ep_cap <= 1.0 + 1e-6, 0.9, 0.5)  # noqa: E731
    _sim(env, 600, sc, log=log)
    assert len(log) >= 4
    for _, _, track in log:
        assert track == pytest.approx(0.9) or track == pytest.approx(0.5)
    assert max(c for _, c, _ in log) == 1.25  # 1.25 fails and is lowered back


def test_falls_block_promotion_and_low_tracking_demotes():
    env = _env(8)
    falls = lambda e: e.episode_length_buf == 3  # noqa: E731
    out = _sim(env, 120, lambda e: torch.full((e.num_envs,), 0.95), fall_fn=falls)
    assert out["cap"] == 0.5 and out["last_fall_rate"] == 1.0
    env = _env(8)
    _sim(env, 0, lambda e: torch.zeros(e.num_envs))
    env._xt_speed_cap = 2.0
    out = _sim(env, 120, lambda e: torch.full((e.num_envs,), 0.3))
    assert out["cap"] < 2.0


def test_result_independent_of_reset_order():
    def run(shuffle):
        torch.manual_seed(0)
        env = _env(16)
        g = torch.Generator().manual_seed(1) if shuffle else None
        fall_g = torch.Generator().manual_seed(2)
        falls = lambda e: torch.rand(e.num_envs, generator=fall_g) < 0.004  # noqa: E731
        log = []
        _sim(env, 400, lambda e: torch.full((e.num_envs,), 0.85), fall_fn=falls, shuffle=g, log=log)
        return log

    assert run(False) == run(True)


def test_resume_excludes_pre_resume_episodes():
    env = _env(8)
    sc = lambda e: torch.full((e.num_envs,), 0.95)  # noqa: E731
    _sim(env, 100, sc)
    saved = {k: v for k, v in vars(env).items() if k.startswith("_xt_speed")}
    counter = env.common_step_counter
    assert saved["_xt_speed_cap"] > 0.5

    fresh = _env(8)
    _sim(fresh, 0, sc)  # construction reset at counter 0 (tags version 0, step 0)
    for k, v in saved.items():
        setattr(fresh, k, v)
    fresh.common_step_counter = counter
    out = _sim(fresh, L, sc)  # first resets after the resume
    assert fresh._xt_ep_valid_from == counter + L  # construction-reset episodes excluded
    assert out["cap"] == saved["_xt_speed_cap"]
    out = _sim(fresh, 100, sc)
    assert out["cap"] > saved["_xt_speed_cap"]


def test_progress_rate_only_rises():
    env = _env(8)
    _sim(env, 0, lambda e: torch.zeros(e.num_envs))
    none = torch.zeros(0, dtype=torch.long)
    env._xt_speed_cap = 3.5
    out = speed_from_tracking(env, none, "twist", **PARAMS)
    assert out["max_progress_rate"] == 3.5
    env._xt_speed_cap = 3.0
    out = speed_from_tracking(env, none, "twist", **PARAMS)
    assert out["max_progress_rate"] == 3.5
    assert env.reward_manager.get_term_cfg("directional_progress").params["max_progress_rate"] == 3.5


def test_unknown_param_rejected():
    with pytest.raises(TypeError):
        speed_from_tracking(_env(2), torch.arange(2), "twist", nonsense=1)


# ------------------------------------------------------ reward width ----
def test_percmd_std_matches_scalar_clamp():
    mag = torch.linspace(0.0, 5.0, 51)
    for smax in (0.2, 0.4, 1.2):
        ref = torch.clamp(0.4 * mag, 0.1, smax)
        got = percmd_std(mag, 0.4, 0.1, torch.full_like(mag, smax))
        assert torch.allclose(ref, got)


def test_running_command_keeps_its_width_after_a_cap_change():
    env = _env(4)
    _sim(env, 0, lambda e: torch.zeros(e.num_envs))
    assert command_cap(env).tolist() == [0.5] * 4
    env.command_manager.get_term("twist").cfg.ranges.lin_vel_x = (-1.0, 2.0)  # cap raised
    assert command_cap(env).tolist() == [0.5] * 4  # running commands unchanged
    tag_command_cap(env, torch.tensor([1]), 2.0)  # env 1 resamples
    assert command_cap(env).tolist() == [0.5, 2.0, 0.5, 0.5]


def test_base_task_width_reproduced_at_cap_one():
    mag = torch.linspace(0.0, 1.0, 11)
    ref = torch.clamp(0.4 * mag, 0.1, 0.4)
    assert torch.allclose(percmd_std(mag, 0.4, 0.1, 0.4 * torch.ones_like(mag)), ref)


# --------------------------------------------- episodes spanning a change --
def _pool_one(env, i, start, version, score, length=L):
    """Finish env i's episode (started at ``start`` under ``version``) now."""
    env._xt_ep_start_step[i] = start
    env._xt_ep_version[i] = version
    env._xt_ep_at_cap[i] = True
    env.episode_length_buf[i] = length
    env.reward_manager._episode_sums[TERM][i] = score * W * DT * length
    env.reset_terminated = torch.zeros(env.num_envs, dtype=torch.bool)
    before = env._xt_ep_ring[:, 0].sum().item()
    speed_from_tracking(env, torch.tensor([i]), "twist", **PARAMS)
    return env._xt_ep_ring[:, 0].sum().item() - before


def test_episode_started_under_old_cap_is_not_pooled():
    env = _env(4)
    _sim(env, 0, lambda e: torch.zeros(e.num_envs))
    env.common_step_counter = 3  # off-boundary so no check runs
    assert _pool_one(env, 0, start=1, version=0, score=0.9) == 1.0  # current version
    env._xt_speed_version = 1  # cap changed after env 1 started
    env._xt_ep_ring_version = 1
    env._xt_ep_ring.zero_()
    env.common_step_counter = 4
    assert _pool_one(env, 1, start=2, version=0, score=0.1) == 0.0
    assert _pool_one(env, 2, start=4, version=1, score=0.9) == 1.0


def test_episode_started_before_resume_is_not_pooled():
    env = _env(4)
    _sim(env, 0, lambda e: torch.zeros(e.num_envs))
    env.common_step_counter = 50 * L + 3  # counter jump = resume
    speed_from_tracking(env, torch.zeros(0, dtype=torch.long), "twist", **PARAMS)
    assert env._xt_ep_valid_from == 50 * L + 3
    env.common_step_counter += 1
    assert _pool_one(env, 0, start=0, version=0, score=0.9) == 0.0
    assert _pool_one(env, 1, start=50 * L + 3, version=0, score=0.9) == 1.0


def test_staggered_episodes_still_never_mix_caps():
    env = _env(16)
    _sim(env, 0, lambda e: torch.zeros(e.num_envs))
    env.episode_length_buf = torch.arange(16) % L  # desynchronised episode ends
    log = []
    sc = lambda e: torch.where(e._xt_ep_cap <= 1.0 + 1e-6, 0.9, 0.5)  # noqa: E731
    _sim(env, 800, sc, log=log)
    assert len(log) >= 4
    for _, _, track in log:
        assert track == pytest.approx(0.9) or track == pytest.approx(0.5)


def test_width_matches_base_task_for_every_cap_up_to_one():
    """Both terms, x and the |cmd_xy| average (lateral up to 1 m/s at any cap)."""
    g = torch.Generator().manual_seed(0)
    n = 2000
    for cap in (0.5, 0.75, 1.0):
        cx = torch.empty(n).uniform_(-cap, cap, generator=g)
        cy = torch.empty(n).uniform_(-1.0, 1.0, generator=g)
        env = SimpleNamespace(_xt_cmd_cap=torch.full((n,), cap))
        for mag, ratio in ((cx.abs(), 0.4), (torch.hypot(cx, cy), 0.27)):
            ref = torch.clamp(0.4 * mag, 0.1, ratio)  # base task: std_max 0.4 / 0.27
            got = percmd_std(mag, 0.4, 0.1, ratio * command_cap(env, 1.0))
            assert torch.equal(ref, got), (cap, ratio)
    env = SimpleNamespace(_xt_cmd_cap=torch.tensor([3.0]))
    assert command_cap(env, 1.0).item() == 3.0  # above 1 m/s the width grows


# ----------------------------------------- V2: flat-only + absolute error --
from xterra_loco.curriculum import ATCAP_ERR_KEY, ATCAP_STEPS_KEY  # noqa: E402


def _env_v2(n=16, flat_frac=0.5):
    env = _env(n)
    t = env.scene.terrain
    k = int(n * flat_frac)
    t.terrain_types = torch.tensor([0] * k + [1] * (n - k))  # column 0 = flat, 1 = drop
    t.cfg = SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains={"flat": 0, "drop": 0}))
    m = env.command_manager.get_term("twist").metrics
    m[ATCAP_ERR_KEY] = torch.zeros(n)
    m[ATCAP_STEPS_KEY] = torch.zeros(n)
    return env


def _sim_err(env, steps, score_fn, err_per_step, params, fall_fn=None):
    """_sim plus a per-step at-cap |cmd - v| accumulator, as the command term does."""
    m = env.command_manager.get_term("twist").metrics

    def score(e):
        m[ATCAP_ERR_KEY] += err_per_step(e)
        m[ATCAP_STEPS_KEY] += 1.0
        return score_fn(e)

    # reset the error accumulators when an episode restarts (command-term reset)
    orig = tag_episode_start

    def tag(e, ids, *a, **k):
        m[ATCAP_ERR_KEY][ids] = 0.0
        m[ATCAP_STEPS_KEY][ids] = 0.0
        orig(e, ids, *a, **k)

    import sys
    mod = sys.modules[__name__]
    mod.tag_episode_start, saved = tag, mod.tag_episode_start
    try:
        return _sim(env, steps, score, fall_fn=fall_fn, params=params)
    finally:
        mod.tag_episode_start = saved


V2 = dict(PARAMS, exam_terrains=("flat",), max_abs_err_up=0.35)


def test_episode_column_is_tagged_at_start():
    env = _env_v2(4)
    _sim(env, 0, lambda e: torch.zeros(e.num_envs))
    assert env._xt_ep_col.tolist() == [0, 0, 1, 1]
    env.scene.terrain.terrain_types[:] = 1  # columns change later ...
    assert env._xt_ep_col.tolist() == [0, 0, 1, 1]  # ... the tag does not


def test_only_flat_column_episodes_count():
    env = _env_v2(16, flat_frac=0.5)
    falls_on_drop = lambda e: (e.scene.terrain.terrain_types == 1) & (e.episode_length_buf == 3)  # noqa: E731
    out = _sim_err(env, 120, lambda e: torch.full((e.num_envs,), 0.95),
                   lambda e: torch.full((e.num_envs,), 0.1), V2, fall_fn=falls_on_drop)
    assert out["last_fall_rate"] == 0.0  # drop-column falls never reach the decision
    assert out["cap"] > 0.5


def test_all_columns_count_without_exam_filter():
    env = _env_v2(16, flat_frac=0.5)
    falls_on_drop = lambda e: (e.scene.terrain.terrain_types == 1) & (e.episode_length_buf == 3)  # noqa: E731
    out = _sim_err(env, 120, lambda e: torch.full((e.num_envs,), 0.95),
                   lambda e: torch.full((e.num_envs,), 0.1), PARAMS, fall_fn=falls_on_drop)
    assert out["last_fall_rate"] > 0.05 and out["cap"] == 0.5  # original rule: drop falls block


def test_abs_error_blocks_raise_when_too_large():
    env = _env_v2(16, flat_frac=1.0)
    out = _sim_err(env, 120, lambda e: torch.full((e.num_envs,), 0.95),
                   lambda e: torch.full((e.num_envs,), 0.5), V2)
    assert out["last_track"] > 0.8 and abs(out["last_abs_err"] - 0.5) < 1e-5
    assert out["cap"] == 0.5  # good relative score, but 0.5 m/s off -> no raise
    env = _env_v2(16, flat_frac=1.0)
    out = _sim_err(env, 120, lambda e: torch.full((e.num_envs,), 0.95),
                   lambda e: torch.full((e.num_envs,), 0.2), V2)
    assert out["cap"] > 0.5 and abs(out["last_abs_err"] - 0.2) < 1e-5


def test_abs_error_check_needs_a_measurement():
    env = _env_v2(16, flat_frac=1.0)  # error metrics exist but never accumulate
    out = _sim(env, 120, lambda e: torch.full((e.num_envs,), 0.95), params=V2)
    assert out["cap"] == 0.5 and out["last_abs_err"] == -1.0


def test_per_column_terrain_stats():
    env = _env_v2(4, flat_frac=0.5)  # columns [0, 0, 1, 1] = flat, drop
    env.common_step_counter = 5
    t = env.command_manager.get_term("twist")
    t.metrics[CMD_DIST_KEY][:] = 10.0
    t.metrics[PROGRESS_KEY][:] = torch.tensor([9.0, 9.0, 2.0, 2.0])
    env.reset_terminated = torch.tensor([False, False, True, False])
    out = terrain_levels_progress(env, torch.tensor([0, 2, 3]), "twist", per_column=True)
    assert abs(float(out["fall/flat"]) - 0.0) < 1e-6 and abs(float(out["fall/drop"]) - 0.5) < 1e-6
    assert abs(float(out["progress/flat"]) - 0.9) < 1e-6 and abs(float(out["progress/drop"]) - 0.2) < 1e-6
    assert "level/flat" in out and "level/drop" in out
    out = terrain_levels_progress(env, torch.tensor([0]), "twist", per_column=True)
    assert "fall/drop" not in out  # nothing ended in that column: no placeholder logged
    out = terrain_levels_progress(env, torch.tensor([0]), "twist")
    assert not any(k.startswith(("fall/", "level/", "progress/")) for k in out)  # default: unchanged
