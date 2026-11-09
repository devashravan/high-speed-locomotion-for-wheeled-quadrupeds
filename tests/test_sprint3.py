"""Checks for the highspeed_stride3_gait_sprint3 pieces (CPU only).

    python -m pytest tests/test_sprint3.py -q

* std unfreeze: a checkpointed std above the run's cap gets zero gradient
  through rsl_rl's clamp; after ``unfreeze_clamped_std`` it trains again.
* ``mjlab_writer.twist_envelope``: deploy.yaml gets the TRAINED lin_vel_x range.
* the sprint3 env / rl cfgs: the Run 1 values, everything else as sprint2.
"""

from __future__ import annotations

import types

import pytest
import torch
from tensordict import TensorDict

from xterra_loco.deploy.mjlab_writer import twist_envelope
from xterra_loco.mjlab.rl.std_unfreeze import unfreeze_clamped_std
from xterra_loco.mjlab.rl.velocity_estimator import VelocityEstimatorMLPModel


def _actor(cap: float = 0.35):
    obs = TensorDict({"actor": torch.zeros(1, 360), "estimator_target": torch.zeros(1, 3)},
                     batch_size=[1])
    return VelocityEstimatorMLPModel(
        obs, {"actor": ["actor"]}, "actor", 16, hidden_dims=(64, 32), activation="elu",
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.5,
                          "std_type": "scalar", "std_range": (1e-6, cap)},
        estimator_hidden_dims=(32, 16), mirror=True,
    )


def _std_grad(m) -> torch.Tensor:
    """Gradient of the entropy w.r.t. the std parameter after one forward."""
    m.zero_grad()
    m(TensorDict({"actor": torch.randn(8, 360)}, batch_size=[8]), stochastic_output=True)
    m.distribution.entropy.sum().backward()
    return m.distribution.std_param.grad.clone()


def test_std_above_cap_is_frozen_then_unfrozen():
    m = _actor(cap=0.35)
    with torch.no_grad():
        m.distribution.std_param[:12] = 0.5          # inherited from a 0.5-cap donor
        m.distribution.std_param[12:] = 0.2
    g = _std_grad(m)
    assert torch.all(g[:12] == 0.0), g                # the clamp kills the gradient
    assert torch.all(g[12:] != 0.0), g

    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    m.zero_grad()
    m.distribution.std_param.grad = torch.ones(16)
    opt.step()                                        # create Adam moments
    moved = unfreeze_clamped_std(m.distribution, optimizer=opt)
    assert moved == list(range(12))
    assert torch.allclose(m.distribution.std_param[:12], torch.full((12,), 0.315))
    assert torch.all(opt.state[m.distribution.std_param]["exp_avg"][:12] == 0.0)
    assert torch.all(_std_grad(m) != 0.0)             # every entry trains again


def test_std_inside_cap_loads_unchanged():
    m = _actor(cap=0.35)
    with torch.no_grad():
        m.distribution.std_param[:] = 0.3
    before = m.distribution.std_param.detach().clone()
    assert unfreeze_clamped_std(m.distribution) == []
    assert torch.equal(m.distribution.std_param.detach(), before)


def _ns(**kw):
    return types.SimpleNamespace(**kw)


def test_twist_envelope_is_the_trained_range():
    ranges = _ns(lin_vel_x=(-1.0, 4.6), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0))
    twist = _ns(ranges=ranges, rel_dash_envs=0.35, dash_range=(4.5, 6.5), rel_step_envs=0.25,
                step_range=(2.0, 3.5), step_range_hi=(3.5, 6.5), rel_evaldash_envs=0.15,
                evaldash_range=(5.5, 6.5))
    pose = _ns(ranges=_ns(height=(0, 0), pitch=(0, 0), roll=(0, 0)), default_height=0.44)
    cur = {"speed_levels": _ns(params={"command_name": "twist", "x_max": 6.5, "x_reverse": 1.0})}
    env = twist_envelope({"twist": twist, "base_pose": pose}, cur)
    assert env == {"lin_vel_x": [-1.0, 6.5], "lin_vel_y": [-0.5, 0.5], "ang_vel_z": [-1.0, 1.0]}
    # no curriculum, no lanes: the configured box
    plain = _ns(ranges=ranges)
    assert twist_envelope({"twist": plain}, {})["lin_vel_x"] == [-1.0, 4.6]


def test_sprint3_cfgs():
    pytest.importorskip("mjlab")
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint2_env_cfg import (
        dhav1w_highspeed_stride3_gait_sprint2_env_cfg,
    )
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint3_env_cfg import (
        dhav1w_highspeed_stride3_gait_sprint3_env_cfg,
    )
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint3_rl_cfg import (
        dhav1w_highspeed_stride3_gait_sprint3_ppo_runner_cfg,
    )
    from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraSprint3VelocityCommandCfg

    old, new = dhav1w_highspeed_stride3_gait_sprint2_env_cfg(), dhav1w_highspeed_stride3_gait_sprint3_env_cfg()
    R0, R1 = old.rewards, new.rewards
    assert R1["wheel_brake"].weight == -3.0e-3
    assert R1["energy_eff_run"].weight == 1.5 and R1["energy_eff_run"].params["cot_scale"] == 0.5
    changed = {k for k in R1 if R1[k].weight != R0[k].weight or R1[k].params != R0[k].params}
    assert changed == {"wheel_brake", "energy_eff_run"}, changed
    assert set(R1) == set(R0)
    assert new.curriculum["speed_levels"].params["x_max"] == 6.5
    tw = new.commands["twist"]
    assert isinstance(tw, XTerraSprint3VelocityCommandCfg)
    assert tw.rel_evaldash_envs == 0.15 and tw.evaldash_range == (5.5, 6.5)
    assert tw.step_range_hi == (3.5, 6.5)
    assert tw.rel_step_envs == old.commands["twist"].rel_step_envs
    assert tw.dash_terrains == old.commands["twist"].dash_terrains
    assert set(new.events) == set(old.events)
    assert set(new.observations) == set(old.observations)

    play = dhav1w_highspeed_stride3_gait_sprint3_env_cfg(play=True)
    assert play.rewards["energy_eff_run"].weight == 1.5

    rl = dhav1w_highspeed_stride3_gait_sprint3_ppo_runner_cfg()
    assert rl.max_iterations == 2000
    assert rl.experiment_name == "mjlab/dhav1w_highspeed_stride3_gait_sprint3"
    assert rl.actor.distribution_cfg["std_range"][1] == 0.35
