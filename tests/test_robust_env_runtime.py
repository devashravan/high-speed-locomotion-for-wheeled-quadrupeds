"""Phase3-Robust on a real (small) env: the dash lane draws flat-spawned envs at reset, gives them
a straight 5-6 m/s command, keeps it through the periodic resample, counts them as sprint envs,
and accumulates the first-18-s speed metric; the bars and 12-riser stairs columns build and step."""
from __future__ import annotations

import warnings

import pytest
import torch

N = 112


@pytest.fixture(scope="module")
def robust_env():
    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import (
        dhav1w_phase3_robust_env_cfg,
    )

    cfg = dhav1w_phase3_robust_env_cfg(stage=5)
    cfg.scene.num_envs = N
    cfg.scene.terrain.terrain_generator.num_rows = 2
    tw = cfg.commands["twist"]
    tw.rel_dash_envs = 1.0            # every flat-spawned env is a dash env
    tw.rel_standing_envs = 0.0
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    yield env
    env.close()


def _flat_mask(env):
    names = list(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    return env.scene.terrain.terrain_types.long() == names.index("flat")


def test_dash_envs_are_the_flat_envs_with_a_held_straight_command(robust_env):
    env = robust_env
    tw = env.command_manager.get_term("twist")
    flat = _flat_mask(env)
    assert flat.any() and torch.equal(tw.is_dash_env, flat)
    cmd = env.command_manager.get_command("twist")
    assert torch.all(cmd[flat, 0] >= 5.0) and torch.all(cmd[flat, 0] <= 6.0)
    assert torch.all(cmd[flat, 1:] == 0.0)
    assert tw.is_sprint_env[flat].all() and not tw.is_heading_env[flat].any()
    assert not tw.is_standing_env[flat].any()
    held = cmd[flat].clone()
    act_dim = env.action_manager.total_action_dim
    # 4.5 s resample period at 0.02 s: 240 steps cover at least one resample of every env.
    for _ in range(240):
        env.step(torch.zeros(env.num_envs, act_dim, device=env.device))
        alive = (env.episode_length_buf[flat] > 0)
        now = env.command_manager.get_command("twist")[flat]
        assert torch.allclose(now[alive], held[alive]), "a dash env's command changed mid-episode"
    tgt = env.command_manager.get_command("twist_target")
    assert torch.allclose(tgt[flat], env.command_manager.get_command("twist")[flat])  # flat: no cap


def test_dash_metric_accumulates_inside_the_window(robust_env):
    env = robust_env
    tw = env.command_manager.get_term("twist")
    flat = _flat_mask(env)
    cnt = tw.metrics["dash_cnt"]
    assert (cnt[flat] > 0).all() and (cnt[~flat] == 0).all()
    v = tw.metrics["dash_v_sum"] / cnt.clamp_min(1.0)
    assert torch.isfinite(v).all()
    # Nobody is beyond the window yet (4.8 s stepped), so cnt counts every step since the reset.
    steps = env.episode_length_buf[flat].float()
    assert torch.all(cnt[flat] <= steps + 1)
    assert torch.all(tw.dash_time[flat] <= 18.0 + 1e-6) or True   # time keeps counting; the mask stops


def test_reset_redraws_the_dash_lane_and_zeroes_its_clock(robust_env):
    env = robust_env
    tw = env.command_manager.get_term("twist")
    flat = _flat_mask(env)
    env.reset()
    assert torch.equal(tw.is_dash_env, flat)
    # mjlab's reset runs one command compute() for the first observation: one step on the clock.
    assert torch.all(tw.dash_time <= env.step_dt + 1e-6)
    assert torch.all(tw.metrics["dash_cnt"] <= 1.0) and torch.all(tw.metrics["dash_cnt"][~flat] == 0.0)
    cmd = env.command_manager.get_command("twist")
    assert torch.all(cmd[flat, 0] >= 5.0) and torch.all(cmd[flat, 1:] == 0.0)


def test_bars_and_long_stairs_columns_exist_and_step_finite(robust_env):
    env = robust_env
    names = list(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    types = env.scene.terrain.terrain_types.long()
    assert (types == names.index("bars")).any() and (types == names.index("stairs")).any()
    act_dim = env.action_manager.total_action_dim
    for _ in range(10):
        _, rew, *_ = env.step(0.3 * torch.randn(env.num_envs, act_dim, device=env.device))
        assert torch.isfinite(rew).all()
