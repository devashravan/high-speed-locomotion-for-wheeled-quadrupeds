"""SprintTrotStraight: config diff against SprintTrotStableRelax, the
``track_bias_avg`` term, and a real 8-env build."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from test_sprint import _norm
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

RELAX = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStableRelaxXml-Dhav1w-Phase1"
STRAIGHT = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStraightXml-Dhav1w-Phase1"
DT = 0.02


# ------------------------------------------------------------------ config
def test_straight_adds_only_the_two_bias_terms():
    env, ref = load_env_cfg(STRAIGHT), load_env_cfg(RELAX)
    yaw, lat = env.rewards.pop("track_bias_yaw"), env.rewards.pop("track_bias_y")
    assert yaw.func is xr.track_bias_avg and lat.func is xr.track_bias_avg
    assert (yaw.weight, lat.weight) == (-3.0, -3.0)
    assert yaw.params == {"command_name": "twist", "axis": "yaw", "tau_s": 1.0, "dead_zone": 0.01, "warmup_s": 1.0}
    assert lat.params == {"command_name": "twist", "axis": "y", "tau_s": 1.0, "dead_zone": 0.02, "warmup_s": 1.0}
    assert _norm(env) == _norm(ref)
    assert _norm(load_rl_cfg(STRAIGHT)) == _norm(load_rl_cfg(RELAX))
    assert "track_bias_yaw" in load_env_cfg(STRAIGHT, play=True).rewards


# ------------------------------------------------------------------ term
def _bias_env(n, cmd_wz=0.0, cmd_vy=0.0):
    data = SimpleNamespace(root_link_ang_vel_b=torch.zeros(n, 3), root_link_lin_vel_b=torch.zeros(n, 3))
    cmd = torch.zeros(n, 3)
    cmd[:, 1], cmd[:, 2] = cmd_vy, cmd_wz
    term = SimpleNamespace(time_since_resample=torch.full((n,), 5.0))
    return SimpleNamespace(
        scene={"robot": SimpleNamespace(data=data)}, step_dt=DT,
        episode_length_buf=torch.full((n,), 100),
        command_manager=SimpleNamespace(get_command=lambda name: cmd, get_term=lambda name: term),
    ), data, term


def _run(env, data, wz_of_k, steps=150, axis="yaw", dz=0.01):
    out = None
    for k in range(steps):
        v = wz_of_k(k)
        if axis == "yaw":
            data.root_link_ang_vel_b[:, 2] = v
        else:
            data.root_link_lin_vel_b[:, 1] = v
        out = xr.track_bias_avg(env, "twist", axis, tau_s=1.0, dead_zone=dz, warmup_s=1.0)
    return out


def test_bias_charges_a_constant_offset_and_ignores_the_stride_wobble():
    # model_25699 at 3 m/s: +0.106 rad/s steady -> charged ~0.096 after 3 s.
    env, data, _ = _bias_env(1)
    assert float(_run(env, data, lambda k: 0.106)[0]) == pytest.approx(0.106 - 0.01, abs=0.005)
    # Trot yaw wobble, zero mean: +-0.3 rad/s at 2.5 Hz leaks ~0.3 / |1 + j 2pi 2.5 tau|
    # = 0.019 rad/s through the 1 s mean, ~0.01 past the dead zone (a tenth of
    # 25699's offset); +-0.15 rad/s (25699's yaw RMS 0.12 at 5 m/s) is ~free.
    env, data, _ = _bias_env(1)
    wob = lambda k: 0.3 * math.sin(2 * math.pi * 2.5 * k * DT)
    assert float(_run(env, data, wob)[0]) < 0.012
    env, data, _ = _bias_env(1)
    assert float(_run(env, data, lambda k: 0.5 * wob(k))[0]) < 1e-3
    # Lateral: -0.173 m/s at 5 m/s, dead zone 0.02.
    env, data, _ = _bias_env(1)
    out = _run(env, data, lambda k: -0.173, axis="y", dz=0.02)
    assert float(out[0]) == pytest.approx(0.153, abs=0.005)


def test_bias_is_relative_to_the_command_and_covers_turns():
    # Tracking a 0.5 rad/s turn exactly: free; 0.1 rad/s short of it: charged.
    env, data, _ = _bias_env(1, cmd_wz=0.5)
    assert float(_run(env, data, lambda k: 0.5)[0]) == 0.0
    env, data, _ = _bias_env(1, cmd_wz=0.5)
    assert float(_run(env, data, lambda k: 0.4)[0]) == pytest.approx(0.09, abs=0.005)


def test_bias_restarts_on_resample_and_waits_out_the_warmup():
    env, data, term = _bias_env(1)
    _run(env, data, lambda k: 0.2)
    # Resample: the mean restarts at the current error and nothing is charged
    # before warmup_s.
    term.time_since_resample[:] = 0.0
    data.root_link_ang_vel_b[:, 2] = 0.0
    assert float(xr.track_bias_avg(env, "twist", "yaw", dead_zone=0.01)[0]) == 0.0
    assert float(env._xt_track_bias_ema["yaw"][0]) == 0.0
    term.time_since_resample[:] = 0.5
    data.root_link_ang_vel_b[:, 2] = 0.5
    assert float(xr.track_bias_avg(env, "twist", "yaw", dead_zone=0.01)[0]) == 0.0  # warm-up
    # Separate state per axis.
    assert "y" not in env._xt_track_bias_ema
    with pytest.raises(ValueError):
        xr.track_bias_avg(env, "twist", "x")


# ------------------------------------------------------------------ real env
N = 8


@pytest.fixture(scope="module")
def env():
    cfg = load_env_cfg(STRAIGHT)
    cfg.scene.num_envs = N
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    e.reset()
    yield e
    e.close()


def test_bias_terms_are_finite_and_nonpositive(env):
    rm = env.reward_manager
    ids = [rm.active_terms.index(n) for n in ("track_bias_yaw", "track_bias_y")]
    for _ in range(80):
        env.step(torch.zeros(N, env.action_manager.total_action_dim))
        assert torch.isfinite(rm._step_reward).all()
        assert (rm._step_reward[:, ids] <= 0).all()
    assert set(env._xt_track_bias_ema) == {"yaw", "y"}
    assert env._xt_track_bias_ema["yaw"].shape == (N,)
