"""A1: a checkpointed action std above the run's cap gets zero gradient (rsl_rl builds the
Normal from ``std_param.clamp(*std_range)``), so it never moves. model_11000's wheel std_param
is bit-identical to model_9799's for that reason. ``unfreeze_clamped_std`` pulls such entries
to ``frac * cap`` on load so the gradient reaches them again."""
from __future__ import annotations

import torch
from rsl_rl.modules.distribution import GaussianDistribution

from xterra_loco.mjlab.rl.std_unfreeze import unfreeze_clamped_std

# model_11000 raw std_param, FL/FR/RL/RR x hip/thigh/calf/wheel (checkpoint values).
RAW_11000 = [0.481, 0.411, 0.406, 0.882, 0.467, 0.382, 0.408, 0.853,
             0.492, 0.371, 0.424, 0.895, 0.492, 0.367, 0.399, 1.030]


def _dist(cap: float, std_type: str = "scalar") -> GaussianDistribution:
    d = GaussianDistribution(16, init_std=0.3, std_range=(1e-6, cap), std_type=std_type)
    with torch.no_grad():
        if std_type == "scalar":
            d.std_param.copy_(torch.tensor(RAW_11000))
        else:
            d.log_std_param.copy_(torch.log(torch.tensor(RAW_11000)))
    return d


def _entropy_grad(d: GaussianDistribution) -> torch.Tensor:
    p = d.std_param if d.std_type == "scalar" else d.log_std_param
    p.grad = None
    d.update(torch.zeros(1, 16))
    d.entropy.sum().backward()
    return p.grad.clone()


def test_entries_above_cap_have_no_gradient_before():
    g = _entropy_grad(_dist(0.4))
    above = torch.tensor(RAW_11000) > 0.4
    assert above.sum() == 12                      # 4 hips, 4 wheels, 4 thigh/calf
    assert torch.all(g[above] == 0) and torch.all(g[~above] != 0)


def test_unfreeze_moves_only_clamped_entries_and_restores_gradient():
    d = _dist(0.4)
    moved = unfreeze_clamped_std(d, frac=0.9)
    raw = torch.tensor(RAW_11000)
    assert moved == [i for i, v in enumerate(RAW_11000) if v > 0.4]
    assert torch.allclose(d.std_param[raw > 0.4], torch.tensor(0.36))
    assert torch.equal(d.std_param[raw <= 0.4], raw[raw <= 0.4])
    assert torch.all(_entropy_grad(d) != 0)


def test_unfreeze_log_parameterisation():
    d = _dist(0.4, std_type="log")
    moved = unfreeze_clamped_std(d, frac=0.9)
    assert len(moved) == 12
    assert torch.allclose(torch.exp(d.log_std_param).max(), torch.tensor(0.399), atol=1e-3)
    assert torch.all(_entropy_grad(d) != 0)


def test_unfreeze_zeroes_adam_moments_of_moved_entries():
    d = _dist(0.5)                                # the Sprint cap: only the 4 wheels are above it
    opt = torch.optim.Adam([d.std_param], lr=1e-3)
    d.std_param.grad = torch.ones(16)
    opt.step()
    before = opt.state[d.std_param]["exp_avg"].clone()
    moved = unfreeze_clamped_std(d, optimizer=opt, frac=0.9)
    assert moved == [3, 7, 11, 15]
    st = opt.state[d.std_param]
    assert torch.all(st["exp_avg"][moved] == 0) and torch.all(st["exp_avg_sq"][moved] == 0)
    keep = [i for i in range(16) if i not in moved]
    assert torch.equal(st["exp_avg"][keep], before[keep])


def test_nothing_above_cap_is_a_no_op():
    d = _dist(4.0)
    assert unfreeze_clamped_std(d) == []
    assert torch.equal(d.std_param.detach(), torch.tensor(RAW_11000))


def test_runner_load_unfreezes(monkeypatch, tmp_path):
    """XTerraOnPolicyRunner.load applies it after every load (resume and warm start)."""
    from mjlab.rl import MjlabOnPolicyRunner

    from xterra_loco.mjlab.rl.runner import XTerraOnPolicyRunner

    d = _dist(0.4)
    opt = torch.optim.Adam([d.std_param], lr=1e-3)
    runner = object.__new__(XTerraOnPolicyRunner)
    runner.alg = type("Alg", (), {})()
    runner.alg._raw_actor = type("Actor", (), {"distribution": d})()
    runner.alg.optimizer = opt
    runner.current_learning_iteration = 11000
    monkeypatch.setattr(MjlabOnPolicyRunner, "load", lambda self, *a, **k: {})
    ckpt = tmp_path / "m.pt"
    torch.save({}, ckpt)
    runner.load(str(ckpt))
    assert float(d.std_param.max()) <= 0.4
