"""rl_ownfast r2a2: the stance-creep quota draws only flat, unloaded, non-dash new episodes and walks its stages; the
calibrated teacher command is the identity outside its band and inverts the measured curve inside; the teacher labels
land only on flat unloaded settled straight low-speed rows. Run with XT_D2_MIX_FLAT set as in the launcher."""
from __future__ import annotations

import os
import warnings

import pytest
import torch

os.environ.setdefault("XT_R2A2_QUOTA", "1.0")


def test_calibrated_command_map():
    from xterra_loco.mjlab.rl.r2a2_bc import calibrated_command as f
    c = torch.tensor([0.0, 0.1, 2.5, 6.0, -0.1, -1.0, 0.25, 0.5, 1.0, -0.5])
    out = f(c)
    assert torch.allclose(out[:6], c[:6])                         # identity outside the band
    assert 0.45 < float(out[6]) < 0.53 and 0.65 < float(out[7]) < 0.72 and 1.15 < float(out[8]) < 1.22
    assert float(out[9]) == -1.0                                  # reverse clipped at the trained limit


@pytest.fixture(scope="module")
def env():
    from mjlab.envs import ManagerBasedRlEnv
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_r2a2_env_cfg as m
    cfg = m.r2a2_env_cfg(play=False)
    cfg.seed = 11
    cfg.scene.num_envs = 128
    cfg.events.pop("push_force", None)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = ManagerBasedRlEnv(cfg, device=device)
    e.reset()
    yield e
    e.close()


def test_quota_stages(env):
    tw = env.command_manager.get_term("twist")
    ids = torch.arange(env.num_envs, device=env.device)
    env._reset_idx(ids)
    st = env._xt_r2q_stage
    _, col = tw.current_tiles()
    picked = st > 0
    assert bool(picked.any())
    assert torch.all(col[picked] == tw.flat_col) and not bool(tw.is_dash_env[picked].any())
    assert not bool(env._xt_loaded[picked].any())
    assert float(tw.vel_command_b[picked, :3].abs().max()) == 0.0          # every sequence starts at zero
    s1 = (st == 1).nonzero().squeeze(1)
    if s1.numel():
        tw._resample_command(s1)
        assert torch.all(st[s1] == 2)
        v = tw.vel_command_b[s1, 0]
        assert bool((v.abs() >= 0.2 - 1e-6).all()) and float(v.max()) <= 2.0 + 1e-6 and float(v.min()) >= -0.5 - 1e-6
        tw._resample_command(s1)
        assert torch.all(st[s1] == 3) and float(tw.vel_command_b[s1, :3].abs().max()) == 0.0
        tw._resample_command(s1)
        assert torch.all(st[s1] == 0)
