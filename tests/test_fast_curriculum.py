"""Unit tests for the V2-Fast speed-curriculum additions (CPU only, no simulator).

* ``max_fall_rate_down`` / ``max_abs_err_down``: opt-in extra LOWERING
  triggers; with both at None (every older task) the decision is unchanged.
* 0.1 m/s cap steps land on exact values (3.0 -> 3.1).

    pytest tests/test_fast_curriculum.py -q
"""

from __future__ import annotations

import torch

import test_speed_curriculum as tsc

L = tsc.L
V2 = tsc.V2  # the V2 decision (flat exam, |err| < 0.35 to raise), old lowering rule
FAST = dict(V2, cap_step=0.1, max_fall_rate=0.08, max_fall_rate_down=0.20, max_abs_err_down=0.50)


def _run(params, falls_k=0, err=0.1, track=0.95, n=16, cap=3.0, steps=120):
    """All envs on the flat column; envs 0..falls_k-1 end every episode by a fall
    at full length (so every env completes the same number of episodes and the
    exam fall rate is exactly falls_k / n)."""
    env = tsc._env_v2(n, flat_frac=1.0)
    tsc._sim(env, 0, lambda e: torch.zeros(e.num_envs), params=params)
    env._xt_speed_cap = cap
    idx = torch.arange(n)
    fall_fn = lambda e: (idx < falls_k) & (e.episode_length_buf >= L)  # noqa: E731
    log = []
    m = env.command_manager.get_term("twist").metrics

    def score(e):
        m[tsc.ATCAP_ERR_KEY] += err
        m[tsc.ATCAP_STEPS_KEY] += 1.0
        return torch.full((e.num_envs,), track)

    orig = tsc.tag_episode_start

    def tag(e, ids, *a, **k):
        m[tsc.ATCAP_ERR_KEY][ids] = 0.0
        m[tsc.ATCAP_STEPS_KEY][ids] = 0.0
        orig(e, ids, *a, **k)

    tsc.tag_episode_start, saved = tag, tsc.tag_episode_start
    try:
        out = tsc._sim(env, steps, score, fall_fn=fall_fn, params=params, log=log)
    finally:
        tsc.tag_episode_start = saved
    return out, log


def test_falls_above_20pct_lower_the_cap_in_0p1_steps():
    out, log = _run(FAST, falls_k=4)  # 25 % falls, tracking and |err| fine
    assert abs(out["last_fall_rate"] - 0.25) < 1e-6
    assert log and log[0][1] == 2.9  # first change: 3.0 -> 2.9, exact
    assert out["cap"] < 3.0


def test_old_rule_never_lowers_on_falls():
    out, log = _run(V2, falls_k=4)  # same 25 % falls, no lowering triggers set
    assert out["cap"] == 3.0 and not log


def test_large_abs_err_lowers_only_when_opted_in():
    out, _ = _run(FAST, err=0.6)
    assert out["cap"] < 3.0
    out, log = _run(V2, err=0.6)  # raise blocked by |err| >= 0.35, never lowered
    assert out["cap"] == 3.0 and not log


def test_raise_allows_up_to_8pct_falls_and_steps_to_exact_3p1():
    out, log = _run(FAST, falls_k=1)  # 6.25 % falls
    assert log and log[0][1] == 3.1
    out, log = _run(V2, falls_k=1)  # old 5 % bar blocks the same exam
    assert out["cap"] == 3.0 and not log


def test_between_the_bars_holds():
    out, log = _run(FAST, falls_k=2)  # 12.5 %: above the raise bar, below the lower bar
    assert out["cap"] == 3.0 and not log
    out, log = _run(FAST, err=0.42)  # |err| between 0.35 and 0.50
    assert out["cap"] == 3.0 and not log


def test_unmeasured_abs_err_never_lowers():
    env = tsc._env_v2(16, flat_frac=1.0)  # error accumulators stay 0 -> abs_err is nan
    tsc._sim(env, 0, lambda e: torch.zeros(e.num_envs), params=FAST)
    env._xt_speed_cap = 3.0
    out = tsc._sim(env, 120, lambda e: torch.full((e.num_envs,), 0.95), params=FAST)
    assert out["cap"] == 3.0
