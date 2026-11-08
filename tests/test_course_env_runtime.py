"""Phase3-Course on a real (small) env: the observed command stays high on stairs/obstacles while
the target the rewards read is capped, every reward stays finite, and the terrain exam's
expected displacement integrates the target."""
from __future__ import annotations

import warnings

import pytest
import torch

N = 96


@pytest.fixture(scope="module")
def course_env():
    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import (
        dhav1w_phase3_course_env_cfg,
    )

    cfg = dhav1w_phase3_course_env_cfg(stage=5)
    cfg.scene.num_envs = N
    cfg.scene.terrain.terrain_generator.num_rows = 2
    tw = cfg.commands["twist"]
    tw.rel_sprint_envs = 1.0          # every eligible env gets a 3.5-6 m/s straight command
    tw.rel_standing_envs = 0.0
    tw.rel_heading_envs = 0.0
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    yield env
    env.close()


def _col(env, name):
    names = list(env.cfg.scene.terrain.terrain_generator.sub_terrains.keys())
    return env.scene.terrain.terrain_types.long() == names.index(name)


def test_target_capped_where_command_is_not(course_env):
    env = course_env
    cmd = env.command_manager.get_command("twist")
    tgt = env.command_manager.get_command("twist_target")
    for name, cap in (("stairs", 1.0), ("obstacles", 1.5)):
        m = _col(env, name)
        assert m.any(), name
        assert torch.all(torch.linalg.norm(tgt[m, :2], dim=1) <= cap + 1e-5), name
        assert torch.linalg.norm(cmd[m, :2], dim=1).max() > cap + 0.5, name   # observed stays high
    flat = _col(env, "flat")
    assert torch.allclose(tgt[flat], cmd[flat])


def test_steps_with_finite_rewards_and_target_driven_exam(course_env):
    env = course_env
    act_dim = env.action_manager.total_action_dim
    tw = env.command_manager.get_term("twist")
    tw.metrics["expected_net_dx"].zero_()
    tw.metrics["expected_net_dy"].zero_()
    for _ in range(20):
        a = 0.3 * torch.randn(env.num_envs, act_dim, device=env.device)
        _obs, rew, *_ = env.step(a)
        assert torch.isfinite(rew).all()
    for name in env.reward_manager.active_terms:
        assert torch.isfinite(env.reward_manager._episode_sums[name]).all(), name
    stairs = _col(env, "stairs") & (env.episode_length_buf >= 20)
    if stairs.any():
        exp = torch.hypot(tw.metrics["expected_net_dx"][stairs], tw.metrics["expected_net_dy"][stairs])
        assert torch.all(exp <= 1.0 * 20 * env.step_dt + 1e-3)


def test_cap_curriculum_runs_on_the_real_env_and_moves_the_target(course_env):
    from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import terrain_target_caps_from_falls

    env = course_env
    params = dict(env.cfg.curriculum["terrain_target_caps"].params)
    ids = torch.arange(env.num_envs, device=env.device)
    out = terrain_target_caps_from_falls(env, ids, **{**params, "min_episodes": 1, "cooldown_steps": 0})
    assert set(out) >= {"cap/stairs", "cap/obstacles", "cap/random_rough"}
    # Force a raised stairs cap and check the target follows it.
    env._xt_speed_tcap["stairs"] = 2.0
    terrain_target_caps_from_falls(env, ids[:0], **params)
    tgt = env.command_manager.get_command("twist_target")
    cmd = env.command_manager.get_command("twist")
    m = _col(env, "stairs")
    assert torch.all(torch.linalg.norm(tgt[m, :2], dim=1) <= 2.0 + 1e-5)
    assert torch.linalg.norm(tgt[m, :2], dim=1).max() > 1.0 + 0.5 or torch.linalg.norm(cmd[m, :2], dim=1).max() <= 2.0
    # The caps live under the runner's checkpointed prefix, as a plain dict.
    from xterra_loco.mjlab.rl.runner import _CURRICULUM_PREFIXES
    assert "_xt_speed_tcap".startswith(_CURRICULUM_PREFIXES) and isinstance(env._xt_speed_tcap, dict)
