"""Phase4-Cruise on a real (small) env: the dash lane draws both the sprint and the cruise speeds and holds them,
the speed-error term is wired and silent while the command is still settling."""
from __future__ import annotations

import warnings

import pytest
import torch

N = 96


@pytest.fixture(scope="module")
def cruise_env():
    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_gait_env_cfg import _cruise_env_cfg

    cfg = _cruise_env_cfg(play=False, base="fast", penalty=True)
    cfg.seed = 5
    cfg.scene.num_envs = N
    cfg.scene.terrain.terrain_generator.num_rows = 2
    cfg.events.pop("push_force", None)
    cfg.commands["twist"].rel_dash_envs = 1.0                    # every flat robot dashes
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    yield env
    env.close()


def test_dash_lane_holds_sprint_and_cruise_speeds(cruise_env):
    env = cruise_env
    tw = env.command_manager.get_term("twist")
    dash = tw.is_dash_env
    assert int(dash.sum()) >= 10
    v = tw._dash_cmd[dash, 0]
    assert float(v.min()) >= 3.5 - 1e-4 and float(v.max()) <= 6.5 + 1e-4
    cruise = v < 5.5
    assert 0.1 < float(cruise.float().mean()) < 0.6             # 30 % of the dashes, on 10-40 draws
    assert torch.equal(tw.is_cruise_env[dash], cruise) and not bool(tw.is_cruise_env[~dash].any())   # latched
    held = v.clone()
    act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    for _ in range(10):
        _, rew, *_ = env.step(act)
        assert torch.isfinite(rew).all()
    still = dash & (env.episode_length_buf >= 10) & tw.is_dash_env
    assert bool(still.any())
    # the command the policy sees is the held dash speed, straight
    cmd = env.command_manager.get_command("twist")
    assert torch.allclose(cmd[still, 0], tw._dash_cmd[still, 0]) and torch.all(cmd[still, 1:].abs() < 1e-6)
    assert torch.allclose(tw._dash_cmd[dash & still, 0], held[still[dash]])
    t = env.reward_manager.get_term_cfg("cruise_speed_error")
    assert "cruise_speed_error" in env.reward_manager.active_terms
    assert torch.all(t.func(env, **t.params) == 0)               # 0.2 s into the command: still settling
    assert torch.all(t.func.t[still & tw.is_cruise_env] > 0.15)
    # 4.2 s later (past the 3.5 s settle time and close to the sampler's 4.5 s tick): the latch has held, the
    # standing cruise robots are charged their full speed error, sprint robots nothing; the cruise telemetry
    # counts only cruise robots and the dash speed sums only the others (Codex round 49)
    cruise_ids = (dash & tw.is_cruise_env).clone()
    for _ in range(210):
        env.step(act)
    alive = env.episode_length_buf >= 220
    cr, sp = cruise_ids & alive & tw.is_dash_env, dash & ~cruise_ids & alive & tw.is_dash_env
    assert bool(cr.any()) and bool(sp.any())
    assert torch.all(tw.is_cruise_env[cr]) and not bool(tw.is_cruise_env[sp].any())
    val = t.func(env, **t.params)
    flat = cr & (val > 0)
    assert bool(flat.any()) and torch.all(val[sp] == 0)
    goal = env.command_manager.get_command("twist_target")[:, 0]
    assert torch.all(val[flat] > 0.5 * goal[flat].clamp(max=2.0))    # they stand: the error is the whole command
    assert torch.all(tw.metrics["cruise_cnt"][cr] > 0) and torch.all(tw.metrics["cruise_cnt"][sp] == 0)
    assert torch.all(tw.metrics["dash_cnt"][cr] == 0) and torch.all(tw.metrics["dash_cnt"][sp] > 0)
