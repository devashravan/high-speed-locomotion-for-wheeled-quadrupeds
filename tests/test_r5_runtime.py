"""rl_ownfast r5t: the mid-speed teacher command is the identity outside its band and for an unknown delay, inverts
the per-delay table inside; the env writes the episode delay to extras["r5_lag"]. Run with XT_D2_MIX_FLAT set as in
the launcher."""
from __future__ import annotations

import json
import warnings

import pytest
import torch


def test_mid_command(tmp_path):
    from xterra_loco.mjlab.rl.r5_bc import load_cal, mid_command
    p = tmp_path / "cal.json"
    p.write_text(json.dumps({"lags": {"0": {"cmd": [2.0, 3.0, 4.0, 5.0, 6.0], "speed": [2.0, 2.7, 3.4, 4.8, 6.0]},
                                      "4": {"cmd": [2.0, 3.0, 4.0, 5.0, 6.0], "speed": [2.0, 2.8, 3.7, 5.4, 6.3]}}}))
    cal = load_cal(str(p))
    c = torch.tensor([[1.0], [2.0], [3.4], [4.8], [6.0], [7.0], [3.7], [5.4], [3.4]])
    lag = torch.tensor([0, 0, 0, 0, 0, 0, 4, 4, 2])
    out = mid_command(c, lag, cal, 2.0, 6.0, 0.25).squeeze(1)
    assert torch.allclose(out[[0, 1, 4, 5]], c.squeeze(1)[[0, 1, 4, 5]])      # outside the band / at its ends
    assert abs(float(out[2]) - 4.0) < 1e-5 and abs(float(out[3]) - 5.0) < 1e-5
    assert abs(float(out[6]) - 4.0) < 1e-5 and abs(float(out[7]) - 5.0) < 1e-5   # the other delay's table
    assert float(out[8]) == pytest.approx(3.4)                                # delay not in the table: unchanged
    h = torch.tensor([[3.4] * 6])
    assert torch.allclose(mid_command(h, torch.tensor([0]), cal, 2.0, 6.0, 0.25), torch.full((1, 6), 4.0))


@pytest.fixture(scope="module")
def env():
    from mjlab.envs import ManagerBasedRlEnv
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_r5_env_cfg as m
    cfg = m.r5_env_cfg(play=False)
    cfg.seed = 11
    cfg.scene.num_envs = 64
    cfg.events.pop("push_force", None)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = ManagerBasedRlEnv(cfg, device=device)
    e.reset()
    yield e
    e.close()


def test_lag_feature(env):
    a = torch.zeros(env.num_envs, 16, device=env.device)
    lag0 = env._xt_b1_lag.clone()
    _, _, term, trunc, extras = env.step(a)
    f = extras["r5_lag"]
    assert f.shape == (env.num_envs,)
    keep = ~(term | trunc)
    assert torch.equal(f[keep].long(), lag0[keep])            # the delay of the episode that produced this step
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_arm21s_env_cfg import B1_LAGS
    assert set(f.long().tolist()) <= set(B1_LAGS)
    assert "r1_feat" in extras
