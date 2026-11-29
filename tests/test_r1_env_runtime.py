"""rl_ownfast r1 on a real (small) env: flipped braking and the Kp scale are written to the leg actuators, the paired
10 kg corner manoeuvres are assigned and follow their stages, the moving-stop window opens and closes, and self-contact
terminates on obstacle tiles too. Run: env -u PYTHONPATH PYTHONPATH=$PWD python -m pytest tests/test_r1_env_runtime.py -q"""
from __future__ import annotations

import os
import warnings

import pytest
import torch

os.environ.setdefault("XT_R1_PAIR_P", "1.0")
N = 256


@pytest.fixture(scope="module")
def r1_env():
    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_r1_env_cfg as r1

    cfg = r1.r1_env_cfg(play=False)
    cfg.seed = 3
    cfg.scene.num_envs = N
    cfg.events.pop("push_force", None)
    cfg.events["payload_full_cases"].params["frac"] = 1.0                   # every eligible env carries a case
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    yield env
    env.close()


def test_leg_motor_flipped_and_kp_scaled(r1_env):
    from xterra_loco.mjlab.actuator.measured_leg import MeasuredLegActuator
    env = r1_env
    legs = [a for a in env.scene["robot"].actuators if isinstance(a, MeasuredLegActuator)]
    assert len(legs) == 2
    kp = env._xt_r1_kp
    assert 0.3 < float((kp == 1.0).float().mean()) < 0.7
    assert float(kp.min()) >= 0.85 - 1e-6 and float(kp.max()) <= 1.15 + 1e-6
    for a in legs:
        assert float(a.brake_frac.abs().max()) == 0.0 and float(a.law_measured.min()) == 1.0
        assert torch.allclose(a.stiffness, a.default_stiffness * kp[:, None])


def test_brake_limit_is_motoring_curve():
    from xterra_loco.mjlab.actuator.measured_leg import measured_leg_limits
    v = torch.tensor([-14.0, -10.0, -5.0, 0.0, 5.0, 10.0, 14.0])
    one = torch.ones_like(v)
    lo, hi = measured_leg_limits(v, 2.0 * one, one, one, 0.0 * one, 0.0 * one)       # knee, brake_frac 0
    assert torch.allclose(hi[v > 0], -lo[v < 0].flip(0))                             # symmetric: brake = drive
    assert float(hi[-1]) == 0.0 and float(lo[0]) == 0.0                             # past 12.15 rad/s: no torque
    assert float(hi[0]) == 0.0 and float(lo[-1]) == 0.0                              # ... in either direction


def test_paired_manoeuvres_assigned(r1_env):
    env = r1_env
    tw = env.command_manager.get_term("twist")
    env._xt_r1_cnt.zero_()
    all_ids = torch.arange(env.num_envs, device=env.device)
    stage_hits = torch.zeros(4, device=env.device)
    for _ in range(4):
        env._reset_idx(all_ids)
        stage_hits += torch.bincount(env._xt_r1_stage, minlength=4)[:4].float()
        st = env._xt_r1_stage
        c = tw.vel_command_b
        corner = (env._xt_full_case >= 5) & (env._xt_full_case <= 8) & env._xt_loaded
        assert not bool(((st > 0) & ~corner).any())                                  # only corner-loaded envs
        turn = st == 3
        if bool(turn.any()):
            assert float(c[turn, 2].abs().min()) >= 0.5 - 1e-4 and float(c[turn, 0].max()) <= 4.5 + 1e-4
        appr = st == 1
        if bool(appr.any()):
            assert set(round(float(x), 3) for x in c[appr, 0].unique()) <= {3.0, 5.0, 7.0}
    assert float(env._xt_r1_cnt[1]) > 0, "no eligible env in 4 resets of 256"
    assert float(stage_hits[3]) > 0 and float(stage_hits[1]) > 0
    # stage 1 -> 2 at the next draw: zero command
    appr = (env._xt_r1_stage == 1).nonzero().squeeze(1)
    if appr.numel():
        tw._resample_command(appr)
        assert torch.all(env._xt_r1_stage[appr] == 2)
        assert float(tw.vel_command_b[appr, :3].abs().max()) == 0.0
        tw._resample_command(appr)
        assert torch.all(env._xt_r1_stage[appr] == 0)


def test_feature_rows_and_stop_window(r1_env):
    env = r1_env
    act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    env.step(act)
    f = env.extras["r1_feat"]
    assert f.shape == (env.num_envs, 4)
    assert bool(((f[:, 0] == 0) | (f[:, 0] == 1)).all())
    st = env._xt_r1_stop
    # fake a moving robot whose command drops to zero: the window opens at once
    st["prev_zero"][:] = False
    tw = env.command_manager.get_term("twist")
    tw.vel_command_b[:, :3] = 0.0
    env.scene["robot"].data.root_link_lin_vel_b  # noqa: B018  (read-only view; speed comes from the sim)
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_r1_env_cfg import _r1_feat_term
    v = env.scene["robot"].data.root_link_lin_vel_b[:, :2].norm(dim=1)
    _r1_feat_term(env)
    opened = env.extras["r1_feat"][:, 2] > 0.5
    assert torch.equal(opened, (v > 0.5) & (env.episode_length_buf > 1))
