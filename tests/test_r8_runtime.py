"""rl_ownfast r8s: slope envs draw forward commands between the start speed and their own cap, and the cap moves by one
step on tracked / failed episodes. Run with XT_D2_MIX_FLAT and XT_S_FRAC=0.4 set as in the launcher."""
from __future__ import annotations

import warnings

import pytest
import torch


def test_update_caps():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_r8_env_cfg as m
    cap = torch.tensor([3.0, 3.0, 4.0, 6.0, 3.0, 4.0])
    acc = torch.tensor([[900.0, 1000.0, 300.0],      # tracked 0.9 -> up
                        [500.0, 1000.0, 300.0],      # 0.5 -> unchanged
                        [300.0, 1000.0, 300.0],      # 0.3 -> down
                        [990.0, 1000.0, 300.0],      # at the top -> stays
                        [100.0, 1000.0, 300.0],      # at the bottom -> stays
                        [9.0, 10.0, 10.0]])          # too few climbing steps -> unchanged
    failed = torch.zeros(6, dtype=torch.bool)
    ids = torch.arange(6)
    assert m.r8_update_caps(cap, acc, failed, ids) == (2, 2)
    assert torch.allclose(cap, torch.tensor([3.25, 3.0, 3.75, 6.0, 3.0, 4.0]))
    assert float(acc.abs().sum()) == 0.0
    cap = torch.tensor([4.0]); acc = torch.tensor([[990.0, 1000.0, 300.0]])
    m.r8_update_caps(cap, acc, torch.tensor([True]), torch.arange(1))          # a failed episode goes down
    assert float(cap[0]) == 3.75


@pytest.fixture(scope="module")
def env():
    from mjlab.envs import ManagerBasedRlEnv
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_r8_env_cfg as m
    cfg = m.r8_env_cfg(play=False)
    cfg.seed = 11
    cfg.scene.num_envs = 512
    cfg.events.pop("push_force", None)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = ManagerBasedRlEnv(cfg, device=device)
    e.reset()
    yield e
    e.close()


def test_slope_commands(env):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_r6b_env_cfg as r6b
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_r8_env_cfg as m
    tw = env.command_manager.get_term("twist")
    sl = r6b._mask(env)
    assert 0.08 < float(sl.float().mean()) < 0.25
    cap = m._cap(env)
    cap[sl] = 5.0
    tw._resample_command(torch.arange(env.num_envs, device=env.device))
    c = tw.vel_command_b
    mv = sl & ~tw.is_standing_env
    assert int(mv.sum()) > 10
    assert float(c[mv, 0].min()) >= m.R8_V0 - 1e-5 and float(c[mv, 0].max()) <= 5.0 + 1e-5
    assert float(c[mv, 0].max()) > 4.0 and float(c[mv, 1:].abs().max()) == 0.0
    env.step(torch.zeros(env.num_envs, 16, device=env.device))
    assert float(env._xt_r8_acc[~sl].abs().sum()) == 0.0       # only slope envs are counted (and only while climbing)
    assert "r8_progress" in env.reward_manager.active_terms
