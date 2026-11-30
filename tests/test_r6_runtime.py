"""rl_ownfast r6a: the hip-hold offset is zero inside the dead band, restoring and capped outside; the lateral
teacher command inverts the table per forward speed; the env draws lateral rows only on ordinary flat, unloaded rows.
Run with XT_D2_MIX_FLAT and XT_S_FRAC=0.4 set as in the launcher (the default sprint cohort takes every free flat row)."""
from __future__ import annotations

import os
import warnings

import pytest
import torch

os.environ.setdefault("XT_R6_LAT_P", "1.0")
CAL = os.path.join(os.path.dirname(__file__), "..", "scripts", "rl_ownfast", "latcal_r5t70.json")


def test_hip_hold():
    from xterra_loco.mjlab.rl.r6_bc import hip_hold
    q = torch.tensor([[0.0, 0.05, -0.09, 0.10], [0.15, -0.15, 0.50, -0.50]])
    out = hip_hold(q, 2.0, 0.10, 0.15)
    assert float(out[0].abs().max()) == 0.0                                   # inside the dead band
    assert torch.allclose(out[1, :2], torch.tensor([-0.8, 0.8]), atol=1e-5)   # 2 * 0.05 rad / 0.125, restoring
    assert torch.allclose(out[1, 2:], torch.tensor([-1.2, 1.2]), atol=1e-5)   # capped at 0.15 rad


def test_lat_command():
    from xterra_loco.mjlab.rl.r6_bc import lat_command, load_lat_cal
    cal = load_lat_cal(CAL)
    cy = torch.tensor([0.18, -0.395, 0.56, 0.22, 0.36, 0.30, 0.9])
    cx = torch.tensor([0.0, 0.0, 0.0, 1.0, 2.0, 0.5, 0.0])
    out = lat_command(cy, cx, cal)
    assert torch.allclose(out[:5], torch.tensor([0.5, -0.75, 1.0, 0.5, 1.0]), atol=1e-4)
    assert 0.5 < float(out[5]) < 0.75                                         # between the vx 0 and vx 1 tables
    assert float(out[6]) == pytest.approx(1.25)                               # above what the base reaches: its fastest
    h = lat_command(torch.full((2, 6), 0.18), torch.zeros(2, 6), cal)
    assert torch.allclose(h, torch.full((2, 6), 0.5), atol=1e-4)


@pytest.fixture(scope="module")
def env():
    from mjlab.envs import ManagerBasedRlEnv
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_r6_env_cfg as m
    cfg = m.r6_env_cfg(play=False)
    cfg.seed = 11
    cfg.scene.num_envs = 1024
    cfg.events.pop("push_force", None)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = ManagerBasedRlEnv(cfg, device=device)
    e.reset()
    yield e
    e.close()


def test_lateral_cohort(env):
    tw = env.command_manager.get_term("twist")
    ids = torch.arange(env.num_envs, device=env.device)
    tw._resample_command(ids)
    c = tw.vel_command_b
    lat = c[:, 1].abs() > 0.05
    _, col = tw.current_tiles()
    flat = col == tw.flat_col
    on_flat = lat & flat & ~tw.is_standing_env                 # rough rows may carry the parent's own lateral draws
    assert bool(on_flat.any())
    assert not bool(tw.is_dash_env[on_flat].any()) and not bool(env._xt_loaded[on_flat].any())
    assert bool((env._xt_r2q_stage[on_flat] == 0).all())
    assert not bool(tw.is_sprint_cohort[on_flat].any()) and not bool(env._xt_arm10_exam[on_flat].any())
    v = c[on_flat]
    assert float(v[:, 1].abs().min()) >= 0.1 - 1e-6 and float(v[:, 1].abs().max()) <= 0.5 + 1e-6
    assert float(v[:, 0].min()) >= 0.0 and float(v[:, 0].max()) <= 2.0 + 1e-6 and float(v[:, 2].abs().max()) == 0.0
    assert torch.equal(tw.d2_kind[on_flat], torch.zeros_like(tw.d2_kind[on_flat]))
    assert torch.allclose(tw._d2_set[on_flat], v[:, :3].float())
    env.step(torch.zeros(env.num_envs, 16, device=env.device))
    keep = on_flat & (env.episode_length_buf > 1)
    assert torch.allclose(tw.vel_command_b[keep, 1], v[keep[on_flat], 1])    # the lateral command survives a step


def test_reverse_table():
    import json
    from xterra_loco.mjlab.rl.r2a2_bc import _interp
    raw = json.load(open(os.path.join(os.path.dirname(CAL), "revcal_r6a70.json")))
    out = _interp(torch.tensor([-1.0, -0.73, -0.48, -0.3, -1.05]), raw["speed"], raw["cmd"])
    assert torch.allclose(out[:4], torch.tensor([-3.0, -2.0, -1.0, -0.25]), atol=0.08)
    assert float(out[4]) == pytest.approx(-3.0)                 # below the table: its end command
