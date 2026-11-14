"""SprintTrotSpecNoSlope: SprintTrotSpec without the slope columns, with the
per-terrain speed caps moved only when a window's Wilson bounds clear the fall
bars (sprint_trot_spec_no_slope_env_cfg.py)."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from test_sprint import _norm
from xterra_loco.mjlab.tasks.velocity.mdp import curriculums

SPEC = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotSpecBlendXml-Dhav1w-Phase1"
NOSLOPE = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotSpecNoSlopeBlendXml-Dhav1w-Phase1"
COLUMNS = ("flat", "random_rough", "obstacles", "blocks", "drop")
SLOPES = ("hf_pyramid_slope", "hf_pyramid_slope_inv")
CHANGED_CAP_PARAMS = {"caps", "min_episodes", "min_fall_frac_down", "fall_conf_z"}


# ------------------------------------------------------------------ config
def test_no_slope_keeps_the_deploy_contract_and_the_network():
    env, ref = load_env_cfg(NOSLOPE), load_env_cfg(SPEC)
    assert list(env.observations) == list(ref.observations)
    for k in ref.observations:
        assert _norm(env.observations[k]) == _norm(ref.observations[k]), k
    assert _norm(env.actions) == _norm(ref.actions)
    assert _norm(env.scene.entities) == _norm(ref.scene.entities)  # robot, actuators
    assert (env.sim, env.decimation, env.episode_length_s) == (ref.sim, ref.decimation, ref.episode_length_s)
    assert _norm(env.terminations) == _norm(ref.terminations)
    assert _norm(env.events) == _norm(ref.events)
    assert _norm(load_rl_cfg(NOSLOPE)) == _norm(load_rl_cfg(SPEC))


@pytest.mark.parametrize("play", [False, True])
def test_no_slope_drops_the_slope_columns_and_nothing_else(play):
    env, ref = load_env_cfg(NOSLOPE, play=play), load_env_cfg(SPEC, play=play)
    subs = env.scene.terrain.terrain_generator.sub_terrains
    ref_subs = ref.scene.terrain.terrain_generator.sub_terrains
    assert tuple(subs) == COLUMNS
    assert sum(s.proportion for s in subs.values()) == pytest.approx(1.0)
    kept = sum(ref_subs[n].proportion for n in COLUMNS)
    for name in COLUMNS:  # same relative shares, same terrain otherwise
        assert subs[name].proportion == pytest.approx(ref_subs[name].proportion / kept)
        a, b = copy.copy(subs[name]), copy.copy(ref_subs[name])
        a.proportion = b.proportion = 0.0
        assert _norm(a) == _norm(b), name
    tg, rtg = copy.copy(env.scene.terrain.terrain_generator), copy.copy(ref.scene.terrain.terrain_generator)
    tg.sub_terrains = rtg.sub_terrains = {}
    assert _norm(tg) == _norm(rtg)

    twist, rtwist = env.commands["twist"], ref.commands["twist"]
    assert twist.terrain_speed_caps == {n: c for n, c in rtwist.terrain_speed_caps.items() if n not in SLOPES}
    a, b = copy.copy(twist), copy.copy(rtwist)
    a.terrain_speed_caps = b.terrain_speed_caps = {}
    assert _norm(a) == _norm(b)
    assert [k for k in env.commands if k != "twist"] == [k for k in ref.commands if k != "twist"]
    for k in env.commands:
        if k != "twist":
            assert _norm(env.commands[k]) == _norm(ref.commands[k]), k

    assert list(env.rewards) == list(ref.rewards)
    for name in env.rewards:
        a, b = copy.copy(env.rewards[name]), copy.copy(ref.rewards[name])
        if name == "track_ang_vel_z_barrier":
            assert a.params["_gains"] == {n: 2.0 for n in COLUMNS if n != "flat"}
            a.params = {k: v for k, v in a.params.items() if k != "_gains"}
            b.params = {k: v for k, v in b.params.items() if k != "_gains"}
        assert _norm(a) == _norm(b), name

    assert list(env.curriculum) == list(ref.curriculum)
    for name in env.curriculum:
        if name != "terrain_speed_caps":
            assert _norm(env.curriculum[name]) == _norm(ref.curriculum[name]), name
    if not play:
        p, rp = env.curriculum["terrain_speed_caps"].params, ref.curriculum["terrain_speed_caps"].params
        assert p["caps"] == {n: c for n, c in rp["caps"].items() if n not in SLOPES}
        assert (p["min_episodes"], p["min_fall_frac_down"], p["fall_conf_z"]) == (200, 0.15, 1.645)
        assert "fall_conf_z" not in rp
        assert {k: v for k, v in p.items() if k not in CHANGED_CAP_PARAMS} == {
            k: v for k, v in rp.items() if k not in CHANGED_CAP_PARAMS
        }


# ------------------------------------------------------------------ Wilson bounds
@pytest.mark.parametrize("k,n", [(0, 100), (5, 100), (14, 100), (13, 200), (39, 200), (200, 200)])
def test_wilson_bounds_solve_the_score_equation(k, n):
    """Each bound b is a root of (p - b)^2 = z^2 b (1 - b) / n (score test inversion)."""
    z, p = 1.645, k / n
    lo, hi = curriculums.wilson_bounds(k, n, z)
    assert 0.0 <= lo <= p <= hi <= 1.0
    for b in (lo, hi):
        if 0.0 < b < 1.0:
            assert (p - b) ** 2 == pytest.approx(z * z * b * (1.0 - b) / n, rel=1e-9)
    assert curriculums.wilson_bounds(k, n, 0.0) == pytest.approx((p, p))


def test_wilson_bounds_narrow_with_more_episodes_and_widen_with_z():
    lo1, hi1 = curriculums.wilson_bounds(10, 100, 1.645)
    lo2, hi2 = curriculums.wilson_bounds(20, 200, 1.645)
    lo3, hi3 = curriculums.wilson_bounds(10, 100, 2.326)
    assert hi2 - lo2 < hi1 - lo1 < hi3 - lo3
    assert curriculums.wilson_bounds(0, 0, 1.645) == (0.0, 1.0)


# ------------------------------------------------------------------ curriculum
BLOCKS = COLUMNS.index("blocks")


def _tcap_env(n):
    gen = SimpleNamespace(sub_terrains={k: None for k in COLUMNS}, curriculum=True)
    terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_generator=gen),
                              terrain_types=torch.full((n,), BLOCKS))
    z = lambda: torch.zeros(n)  # noqa: E731
    twist = SimpleNamespace(
        metrics={"tcap_err": z(), "tcap_mag": z(), "tcap_cnt": z()},
        is_sprint_env=torch.zeros(n, dtype=torch.bool),
        cfg=SimpleNamespace(terrain_speed_caps={}),
        _cap_table="cached",
    )
    env = SimpleNamespace(
        command_manager=SimpleNamespace(get_term=lambda name: twist),
        termination_manager=SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool)),
        common_step_counter=10_000, scene=SimpleNamespace(terrain=terrain),
    )
    return env, twist


def _window(env, twist, falls, rel_err=0.1, cap=3.0, **override):
    """Every env finishes an in-band episode on blocks; ``falls`` of them fell."""
    n = twist.metrics["tcap_cnt"].numel()
    twist.metrics["tcap_cnt"][:] = 200.0
    twist.metrics["tcap_mag"][:] = 200.0 * cap
    twist.metrics["tcap_err"][:] = 200.0 * cap * rel_err
    fell = torch.zeros(n, dtype=torch.bool)
    fell[:falls] = True
    env.termination_manager.terminated = fell
    params = {**load_env_cfg(NOSLOPE).curriculum["terrain_speed_caps"].params, **override}
    return curriculums.terrain_speed_caps_from_tracking(env, torch.arange(n), **params)


def _cap(env):
    return env._xt_speed_tcap["blocks"]["cap"]


def test_a_lucky_window_no_longer_raises_the_cap():
    # 16 falls in 200 (0.08 < 0.10): the point estimate passes, the upper bound does not
    env, twist = _tcap_env(200)
    out = _window(env, twist, falls=16, fall_conf_z=0.0)
    assert _cap(env) == pytest.approx(3.25)
    env, twist = _tcap_env(200)
    out = _window(env, twist, falls=16)
    assert _cap(env) == pytest.approx(3.0)
    assert float(out["fall_frac/blocks"]) == pytest.approx(0.08)
    lo, hi = float(out["fall_lo/blocks"]), float(out["fall_hi/blocks"])
    assert lo < 0.08 < 0.10 < hi
    # 13 falls in 200 (upper bound 0.0997) passes
    env, twist = _tcap_env(200)
    _window(env, twist, falls=13)
    assert _cap(env) == pytest.approx(3.25)
    assert twist.cfg.terrain_speed_caps["blocks"] == pytest.approx(3.25) and twist._cap_table is None


def test_a_cut_needs_the_lower_bound_above_015():
    env, twist = _tcap_env(200)
    _window(env, twist, falls=38)  # 0.19 observed, lower bound 0.146
    assert _cap(env) == pytest.approx(3.0)
    _window(env, twist, falls=39)  # lower bound 0.151
    assert _cap(env) == pytest.approx(2.75)
    _window(env, twist, falls=39)  # within the cooldown of that change: judged, not moved
    assert _cap(env) == pytest.approx(2.75)
    env.common_step_counter += 480
    _window(env, twist, falls=39)
    assert _cap(env) == pytest.approx(2.5)
    env, twist = _tcap_env(200)  # old rule: 0.19 holds, 0.26 cuts
    _window(env, twist, falls=38, fall_conf_z=0.0, min_fall_frac_down=0.25)
    assert _cap(env) == pytest.approx(3.0)
    env, twist = _tcap_env(200)  # tracking still cuts on its own
    _window(env, twist, falls=0, rel_err=0.5)
    assert _cap(env) == pytest.approx(2.75)


def test_a_window_waits_for_200_episodes():
    env, twist = _tcap_env(150)
    out = _window(env, twist, falls=0)
    assert _cap(env) == pytest.approx(3.0)
    assert math.isnan(float(out["rel_err/blocks"])) and math.isnan(float(out["fall_hi/blocks"]))
    _window(env, twist, falls=0)  # 300 episodes pooled
    assert _cap(env) == pytest.approx(3.25)


def test_state_from_a_checkpoint_without_the_bounds_still_logs():
    env, twist = _tcap_env(200)
    env._xt_speed_tcap = {"blocks": {"cap": 3.5, "last": 0.0, "err": 0.0, "mag": 0.0, "cnt": 0.0,
                                     "eps": 0.0, "falls": 0.0, "rel_err": 0.1, "fall_frac": 0.05}}
    env.common_step_counter = 0  # first reset: nothing pooled, nothing judged
    out = curriculums.terrain_speed_caps_from_tracking(
        env, torch.arange(200), **load_env_cfg(NOSLOPE).curriculum["terrain_speed_caps"].params)
    assert math.isnan(float(out["fall_hi/blocks"])) and float(out["cap/blocks"]) == pytest.approx(3.5)
    assert float(out["cap/drop"]) == pytest.approx(3.0)  # missing column starts at its start cap


# ------------------------------------------------------------------ real env
N = 8


def test_no_slope_env_builds_five_columns_and_caps_commands():
    cfg = load_env_cfg(NOSLOPE)
    cfg.scene.num_envs = N
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        env.reset()
        assert env.scene.terrain.terrain_origins.shape[1] == len(COLUMNS)
        tw = env.command_manager.get_term("twist")
        table = tw._terrain_cap_table()
        assert math.isinf(float(table[COLUMNS.index("flat"), 0]))
        for name, (start, _ceil) in cfg.curriculum["terrain_speed_caps"].params["caps"].items():
            assert float(table[COLUMNS.index(name), 0]) == pytest.approx(start)
        for _ in range(20):
            env.step(torch.zeros(N, env.action_manager.total_action_dim))
            assert torch.isfinite(env.reward_manager._step_reward).all()
        names = list(cfg.scene.terrain.terrain_generator.sub_terrains)
        cols = env.scene.terrain.terrain_types.long()
        norm = torch.linalg.norm(tw.vel_command_b[:, :2], dim=1)
        for i in range(N):
            cap = tw.cfg.terrain_speed_caps.get(names[int(cols[i])])
            if cap is not None:
                assert float(norm[i]) <= cap + 1e-5
    finally:
        env.close()
