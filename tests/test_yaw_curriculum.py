"""Unit tests for the V2-Yaw additions (CPU only, no simulator).

* speed curriculum: one-time ``cap_override`` and the heading-hold gate
  ``max_hold_yaw_up`` (both opt-in; defaults are covered by
  tests/test_speed_curriculum.py, which must keep passing unchanged);
* ``yaw_from_tracking``: raises the yaw cap only when left, right, in-place
  AND heading-hold each pass on their own.

    pytest tests/test_yaw_curriculum.py -q
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

import test_speed_curriculum as tsc
from xterra_loco.curriculum import ATCAP_STEPS_KEY, ATCAP_YAW_KEY, speed_from_tracking, yaw_from_tracking
from xterra_loco.curriculum.yaw import _KEYS

V2 = tsc.V2


# ---------------------------------------------------------- speed: override --
def test_cap_override_applies_once_and_not_again_after_resume():
    env = tsc._env_v2(8, flat_frac=1.0)
    env._xt_speed_cap = 3.25  # as restored from a checkpoint
    env._xt_speed_version = 7
    env._xt_speed_next_check = tsc.L
    env._xt_speed_cap_hwm = 3.25
    env._xt_speed_changes = 11
    for k in ("last_track", "last_fall_rate", "last_n"):
        setattr(env, f"_xt_speed_{k}", 0.0)
    params = dict(V2, cap_override=3.0, cap_max=4.0)
    out = speed_from_tracking(env, torch.arange(8), "twist", **params)
    assert out["cap"] == 3.0 and env._xt_speed_version == 8 and env._xt_speed_override_done
    assert env.command_manager.get_term("twist").cfg.ranges.lin_vel_x[1] == 3.0
    env._xt_speed_cap = 3.25  # e.g. the curriculum raised it later in this task
    out = speed_from_tracking(env, torch.arange(8), "twist", **params)
    assert out["cap"] == 3.25  # the override never fires twice in one lineage


def test_cap_override_absent_keeps_old_behaviour():
    env = tsc._env_v2(8, flat_frac=1.0)
    out = speed_from_tracking(env, torch.arange(8), "twist", **V2)
    assert out["cap"] == 0.5 and not hasattr(env, "_xt_speed_override_done")


# ------------------------------------------------------- speed: hold gate ---
def _sim_yaw(env, steps, yaw_per_step, params):
    """_sim_err plus the |yaw rate| accumulator over the same at-cap steps."""
    m = env.command_manager.get_term("twist").metrics
    m[ATCAP_YAW_KEY] = torch.zeros(env.num_envs)

    def err(e):
        m[ATCAP_YAW_KEY] += yaw_per_step(e)
        return torch.full((e.num_envs,), 0.1)

    orig = tsc.tag_episode_start

    def tag(e, ids, *a, **k):
        m[ATCAP_YAW_KEY][ids] = 0.0
        orig(e, ids, *a, **k)

    mod = sys.modules[tsc.__name__]
    mod.tag_episode_start, saved = tag, mod.tag_episode_start
    try:
        return tsc._sim_err(env, steps, lambda e: torch.full((e.num_envs,), 0.95), err, params)
    finally:
        mod.tag_episode_start = saved


def test_hold_gate_blocks_raise_while_drifting():
    p = dict(V2, max_hold_yaw_up=0.05)
    env = tsc._env_v2(16, flat_frac=1.0)
    out = _sim_yaw(env, 120, lambda e: torch.full((e.num_envs,), 0.07), p)
    assert out["cap"] == 0.5 and abs(out["last_hold_yaw"] - 0.07) < 1e-5
    env = tsc._env_v2(16, flat_frac=1.0)
    out = _sim_yaw(env, 120, lambda e: torch.full((e.num_envs,), 0.02), p)
    assert out["cap"] > 0.5 and abs(out["last_hold_yaw"] - 0.02) < 1e-5


def test_hold_gate_needs_a_measurement():
    env = tsc._env_v2(16, flat_frac=1.0)  # no yaw accumulator at all
    out = tsc._sim_err(env, 120, lambda e: torch.full((e.num_envs,), 0.95),
                       lambda e: torch.full((e.num_envs,), 0.1), dict(V2, max_hold_yaw_up=0.05))
    assert out["cap"] == 0.5


# ------------------------------------------------------------ yaw cap -------
def _yaw_env(n=4, L=10):
    term = SimpleNamespace(
        cfg=SimpleNamespace(ranges=SimpleNamespace(ang_vel_z=(-1.0, 1.0))),
        metrics={k: torch.zeros(n) for k in _KEYS},
    )
    env = SimpleNamespace(num_envs=n, device="cpu", common_step_counter=0, max_episode_length=L)
    env.command_manager = SimpleNamespace(get_term=lambda name: term)
    return env, term


def _run_yaw(env, term, steps, per_step, params):
    """Every env ends an episode every L steps; per_step fills the metric sums."""
    ids = torch.arange(env.num_envs)
    out = yaw_from_tracking(env, ids, "twist", **params)
    for i in range(steps):
        env.common_step_counter += 1
        for k, v in per_step.items():
            term.metrics[k] += v
        if env.common_step_counter % env.max_episode_length == 0:
            out = yaw_from_tracking(env, ids, "twist", **params)
            for k in _KEYS:
                term.metrics[k][ids] = 0.0
    return out


def _stats(l_err, r_err, p_err, hold_abs):
    return {"yaw_l_err": l_err, "yaw_l_mag": 1.0, "yaw_l_cnt": 1.0,
            "yaw_r_err": r_err, "yaw_r_mag": 1.0, "yaw_r_cnt": 1.0,
            "yaw_p_err": p_err, "yaw_p_mag": 1.0, "yaw_p_cnt": 1.0,
            "yaw_hold_abs": hold_abs, "yaw_hold_sgn": -hold_abs, "yaw_hold_cnt": 1.0}


P = dict(cap_init=1.0, cap_max=2.0, cap_step=0.25, max_rel_err=0.25, max_hold_abs=0.05, min_steps=20)


def test_yaw_raises_only_when_every_behaviour_passes():
    env, term = _yaw_env()
    out = _run_yaw(env, term, 40, _stats(0.1, 0.1, 0.1, 0.02), P)
    assert out["cap"] > 1.0 and term.cfg.ranges.ang_vel_z == (-out["cap"], out["cap"])
    for bad in (_stats(0.45, 0.1, 0.1, 0.02),   # weak LEFT turns (as measured on 1200)
                _stats(0.1, 0.45, 0.1, 0.02),   # weak right turns
                _stats(0.1, 0.1, 0.45, 0.02),   # weak in place
                _stats(0.1, 0.1, 0.1, 0.07)):   # drifting while straight
        env, term = _yaw_env()
        out = _run_yaw(env, term, 40, bad, P)
        assert out["cap"] == 1.0, bad


def test_yaw_needs_enough_steps_and_a_measurement():
    env, term = _yaw_env()
    out = _run_yaw(env, term, 40, _stats(0.1, 0.1, 0.1, 0.02), dict(P, min_steps=10_000))
    assert out["cap"] == 1.0
    env, term = _yaw_env()
    s = _stats(0.1, 0.1, 0.1, 0.02)
    s["yaw_p_cnt"] = 0.0
    s["yaw_p_mag"] = 0.0  # no in-place turns measured
    out = _run_yaw(env, term, 40, s, P)
    assert out["cap"] == 1.0


def test_yaw_cap_bounded_and_logged():
    env, term = _yaw_env()
    out = _run_yaw(env, term, 400, _stats(0.1, 0.1, 0.1, 0.02), P)
    assert out["cap"] == 2.0
    assert abs(out["left_rel_err"] - 0.1) < 1e-5 and abs(out["hold_bias"] + 0.02) < 1e-5


def test_yaw_requires_the_stats_metrics():
    env, term = _yaw_env()
    term.metrics.pop("yaw_l_err")
    with pytest.raises(ValueError):
        yaw_from_tracking(env, torch.arange(4), "twist", **P)
