"""Checks for the hw-clean branch: the fallback still matches the code, and the
pieces ported from teammates behave as their sources did."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from xterra_loco.mjlab.rl.std_unfreeze import project_std
from xterra_loco.mjlab.rl.velocity_estimator import VelocityEstimatorMLPModel, mirror_maps
from xterra_loco.mjlab.tasks.velocity.mdp.hw_curriculums import wilson_bounds
from xterra_loco.mjlab.tasks.velocity.mdp.rewards import speed_gate

ROOT = Path(__file__).resolve().parents[1]
DIST = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar", "std_range": (1e-6, 0.4)}


def _model(hist: int = 12, wheel_ff: dict | None = None, hidden=(64, 32)) -> VelocityEstimatorMLPModel:
    obs = TensorDict({"actor": torch.zeros(2, 60 * hist), "estimator_target": torch.zeros(2, 3)}, batch_size=[2])
    return VelocityEstimatorMLPModel(obs, {"actor": ["actor"]}, "actor", 16, hidden_dims=hidden,
                                     distribution_cfg=dict(DIST), wheel_ff=wheel_ff, mirror=True)


@pytest.mark.skipif(not (ROOT / "submission/final_weights.pt").exists(), reason="submission weights not present")
def test_submission_matches_current_code():
    ck = torch.load(ROOT / "submission/final_weights.pt", map_location="cpu", weights_only=False)
    m = _model(hidden=(512, 256, 128))
    m.load_state_dict(ck["actor_state_dict"], strict=True)
    jit = torch.jit.load(str(ROOT / "submission/final.pt"))
    x = torch.randn(8, 720) * 0.3
    assert torch.allclose(torch.jit.script(m.as_jit())(x), jit(x), atol=1e-6)


@pytest.mark.parametrize("compensated", [False, True])
def test_wheel_ff_export_and_mirror(compensated):
    ff = {"ramp_updates": 10, **({"compensated": True, "window": 6} if compensated else {})}
    m = _model(wheel_ff=ff)
    m.set_ff_alpha(1.0)
    x = torch.randn(5, 720)
    obs = TensorDict({"actor": x, "estimator_target": torch.zeros(5, 3)}, batch_size=[5])
    with torch.no_grad():
        assert torch.allclose(m(obs), torch.jit.script(m.as_jit())(x), atol=1e-5)
        oi, os_, ai, as_ = mirror_maps(720)
        f = m.wheel_feedforward(x)
        f_m = m.wheel_feedforward(x[:, oi] * os_)[:, ai] * as_
        assert torch.allclose(f, f_m, atol=1e-6)
        assert torch.count_nonzero(f[:, [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]]) == 0  # legs untouched


def test_compensated_ff_zero_command_is_zero():
    m = _model(wheel_ff={"compensated": True, "window": 4})
    m.set_ff_alpha(1.0)
    assert torch.count_nonzero(m.wheel_feedforward(torch.zeros(3, 720))) == 0


def test_project_std_caps():
    dist = SimpleNamespace(std_param=torch.full((16,), 0.9), std_range=(1e-6, 0.5))
    project_std(dist, wheel_action_ids=(3, 7, 11, 15), wheel_std_max=0.25, leg_std_max=0.4)
    assert torch.allclose(dist.std_param[[3, 7, 11, 15]], torch.tensor(0.25))
    assert torch.allclose(dist.std_param[[0, 1, 2, 4]], torch.tensor(0.4))


def test_wilson_bounds():
    lo, hi = wilson_bounds(10, 200, 1.645)
    assert lo < 0.05 < hi < 0.09
    assert wilson_bounds(0, 0, 1.645) == (0.0, 1.0)


def test_speed_gate_legs_share():
    cmd = torch.tensor([[2.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 0.5, 0.0]])
    env = SimpleNamespace(command_manager=SimpleNamespace(get_command=lambda name: cmd))
    g = speed_gate(env, "twist", 0.0, 1.0, gate_on="legs", split_speed=2.58)
    assert torch.allclose(g, torch.tensor([0.0, 1.0, 0.5]))
    assert torch.allclose(speed_gate(env, "twist", 3.2, 4.2), torch.tensor([0.0, 0.8, 0.0]))
