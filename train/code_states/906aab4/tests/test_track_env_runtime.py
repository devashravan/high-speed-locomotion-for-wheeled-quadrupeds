"""Phase4-Track on a real (small) env: the forward cap starts at 6 m/s, fast commands are straight
(no lateral), dash envs hold a command in the top band of the cap, the yaw budget holds on the
target, the wheel-clearance term is 0 in the standing stance, and the env steps finite."""
from __future__ import annotations

import warnings

import pytest
import torch

N = 128


@pytest.fixture(scope="module")
def track_env():
    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_track_env_cfg import dhav1w_phase4_track_env_cfg

    cfg = dhav1w_phase4_track_env_cfg(stage=5)
    cfg.scene.num_envs = N
    cfg.scene.terrain.terrain_generator.num_rows = 2
    tw = cfg.commands["twist"]
    tw.rel_standing_envs = 0.0
    tw.rel_dash_envs = 0.5            # half of the flat-spawned envs dash
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    yield env
    env.close()


def test_cap_starts_at_six_and_fast_commands_are_straight(track_env):
    env = track_env
    tw = env.command_manager.get_term("twist")
    assert tw.cfg.ranges.lin_vel_x == (-1.0, 6.0)
    seen_fast = seen_slow_lateral = False
    for _ in range(6):                                   # several resamples of the whole fleet
        tw._resample_command(torch.arange(env.num_envs, device=env.device))
        cmd = tw.vel_command_b
        fast = cmd[:, 0].abs() >= 3.0
        assert torch.all(cmd[fast, 1] == 0.0)
        assert not tw.is_sprint_env[~tw.is_dash_env].any()   # no sprint lane
        assert cmd[~tw.is_probe_env, 0].max() <= 6.0 + 1e-5
        seen_fast |= bool(fast.any())
        seen_slow_lateral |= bool((~fast & (cmd[:, 1] != 0.0)).any())
    assert seen_fast and seen_slow_lateral


def test_dash_envs_hold_a_command_in_the_top_band_of_the_cap(track_env):
    env = track_env
    env.reset()
    tw = env.command_manager.get_term("twist")
    dash = tw.is_dash_env
    assert dash.any()
    flat = env.scene.terrain.terrain_types.long() == 0
    assert torch.all(flat[dash])
    cmd = tw.vel_command_b[dash]
    assert torch.all(cmd[:, 0] >= 0.85 * 6.0 - 1e-5) and torch.all(cmd[:, 0] <= 6.0 + 1e-5)
    assert torch.all(cmd[:, 1:] == 0.0)
    held = cmd.clone()
    tw._resample_command(torch.arange(env.num_envs, device=env.device))
    assert torch.equal(tw.vel_command_b[dash], held)    # a periodic resample keeps the dash command


def test_yaw_budget_on_the_target(track_env):
    env = track_env
    tgt = env.command_manager.get_command("twist_target")
    cmd = env.command_manager.get_command("twist")
    assert torch.all(torch.linalg.norm(tgt[:, :2], dim=1) * tgt[:, 2].abs() <= 2.0 + 1e-4)
    assert torch.equal(tgt[:, 2], cmd[:, 2])


def test_wheel_clearance_is_zero_in_the_stance_and_stepping_is_finite(track_env):
    env = track_env
    env.reset()
    term = env.reward_manager.get_term_cfg("wheel_clearance")
    assert torch.all(term.func(env, **term.params) == 0.0)
    act_dim = env.action_manager.total_action_dim
    for _ in range(12):
        _, rew, *_ = env.step(0.3 * torch.randn(env.num_envs, act_dim, device=env.device))
        assert torch.isfinite(rew).all()
    assert "sprint_speed" not in env.reward_manager.active_terms
