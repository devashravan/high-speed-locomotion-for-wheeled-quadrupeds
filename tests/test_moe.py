"""MoE actor in isolation (CPU, no simulator).

Run: pytest tests/test_moe.py -q
"""

from __future__ import annotations

import math

import pytest
import torch
from tensordict import TensorDict

from rsl_rl.models import MLPModel

from xterra_loco.mjlab.rl.moe import (
    MoeActor,
    MoeMeanHead,
    experts_from_single_mlp,
    moe_aux_loss,
    routing_weights,
)

D, A = 360, 16
DIST = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar", "std_range": (1e-6, 4.0)}
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _obs(b=32, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    return TensorDict(
        {"actor": torch.randn(b, D, generator=g).to(device), "critic": torch.randn(b, 414, generator=g).to(device)},
        batch_size=[b],
        device=device,
    )


def _actor(routing="sparse", n=2, k=1, device="cpu", seed=0):
    torch.manual_seed(seed)
    obs = _obs(device=device)
    return MoeActor(obs, {"actor": ["actor"], "critic": ["critic"]}, "actor", A,
                    distribution_cfg=dict(DIST), num_experts=n, top_k=k, routing=routing).to(device)


def _head(routing, n=2, k=1):
    torch.manual_seed(0)
    return MoeMeanHead(D, A, n, (64, 32), "elu", (16,), "elu", k, routing)


# ------------------------------------------------------------- shapes
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("routing", ["sparse", "sparse_st", "dense"])
@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("b", [1, 64])
def test_shapes_finite(device, routing, n, b):
    m = _actor(routing, n=n, device=device)
    obs = _obs(b, device)
    mu = m(obs)
    assert mu.shape == (b, A) and torch.isfinite(mu).all()
    p = m.gate_probs(obs)
    assert p.shape == (b, n) and torch.allclose(p.sum(-1), torch.ones(b, device=device), atol=1e-6)
    a = m(obs, stochastic_output=True)
    assert a.shape == (b, A) and torch.isfinite(m.get_output_log_prob(a)).all()


def test_gate_and_experts_read_only_the_actor_group():
    m = _actor()
    assert m.obs_groups == ["actor"] and m.obs_dim == D
    assert m.mlp.gate[0].in_features == D
    assert all(e[0].in_features == D for e in m.mlp.experts)
    assert all(e[-1].out_features == A for e in m.mlp.experts)
    with pytest.raises(ValueError):
        MoeActor(_obs(), {"actor": ["actor"], "critic": ["critic"]}, "critic", 1)


def test_bad_config_raises():
    with pytest.raises(ValueError):
        _head("topk_noise")
    with pytest.raises(ValueError):
        _head("sparse", n=2, k=3)
    with pytest.raises(ValueError):
        _head("sparse", n=1, k=1)


# ------------------------------------------------------------ routing
@pytest.mark.parametrize("routing", ["sparse", "sparse_st"])
def test_top1_output_is_the_argmax_expert(routing):
    h = _head(routing)
    x = torch.randn(50, D)
    sel = torch.argmax(h.gate_probs(x), -1)
    outs = h.expert_outputs(x)
    expect = outs[torch.arange(50), sel]
    assert torch.allclose(h(x), expect, atol=1e-6)


def test_st_forward_equals_sparse_forward():
    hs, hst = _head("sparse"), _head("sparse_st")
    x = torch.randn(40, D)
    assert torch.allclose(hs(x), hst(x), atol=1e-6)


def test_dense_is_probability_weighted_mixture():
    h = _head("dense")
    x = torch.randn(10, D)
    p = h.gate_probs(x)
    assert torch.allclose(h(x), (p.unsqueeze(-1) * h.expert_outputs(x)).sum(1), atol=1e-6)


def test_topk2_renormalises_over_kept_experts():
    p = torch.tensor([[0.5, 0.3, 0.2]])
    w = routing_weights(p, 2, "sparse")
    assert torch.allclose(w, torch.tensor([[0.625, 0.375, 0.0]]))


# ----------------------------------------------------------- gradients
def _grads(h, x):
    h.zero_grad()
    h(x).pow(2).sum().backward()
    g = torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros(p.numel()) for p in h.gate.parameters()])
    return g.abs().max().item()


def test_gate_gradient_per_routing():
    x = torch.randn(64, D)
    # Paper-literal k=1: the renormalised weight is the constant 1 -> no task
    # gradient, exactly (any rounding residue would be amplified by Adam).
    assert _grads(_head("sparse"), x) == 0.0
    assert _grads(_head("sparse", n=3, k=2), x) > 1e-6  # k>1 keeps the relative weights' gradient
    assert _grads(_head("sparse_st"), x) > 1e-6
    assert _grads(_head("dense"), x) > 1e-6


def test_only_the_selected_expert_gets_gradient():
    h = _head("sparse")
    x = torch.randn(1, D)
    sel = int(torch.argmax(h.gate_probs(x), -1))
    h.zero_grad()
    h(x).sum().backward()
    for i, e in enumerate(h.experts):
        gmax = max(p.grad.abs().max().item() for p in e.parameters())
        assert (gmax > 0) == (i == sel), (i, sel, gmax)


# ---------------------------------------------------------- aux loss
def test_aux_loss_values():
    for n in (2, 3, 4):
        assert moe_aux_loss(torch.full((n,), 1.0 / n)).item() == pytest.approx(-math.log(n), abs=1e-6)
    # Collapse onto one of 2 experts: 0 + 0.5 * (1/2) * (0.5 + 0.5) = 0.25
    assert moe_aux_loss(torch.tensor([1.0, 0.0])).item() == pytest.approx(0.25, abs=1e-6)
    assert moe_aux_loss(torch.tensor([0.9, 0.1])) > moe_aux_loss(torch.tensor([0.6, 0.4]))


def test_aux_loss_trains_gate_toward_balance():
    h = _head("sparse")
    with torch.no_grad():
        h.gate[-1].bias.copy_(torch.tensor([3.0, -3.0]))  # start heavily imbalanced
    x = torch.randn(256, D)
    opt = torch.optim.SGD(h.gate.parameters(), lr=0.5)
    before = h.gate_probs(x).mean(0)
    for _ in range(50):
        opt.zero_grad()
        moe_aux_loss(h.gate_probs(x).mean(0)).backward()
        opt.step()
    after = h.gate_probs(x).mean(0)
    assert abs(after[0] - 0.5) < abs(before[0] - 0.5)
    assert all(p.grad is None or p.grad.abs().sum() == 0 for e in h.experts for p in e.parameters())


# ------------------------------------------------- deterministic + export
@pytest.mark.parametrize("routing", ["sparse", "sparse_st", "dense"])
@pytest.mark.parametrize("n", [2, 3])
def test_jit_export_matches_deterministic_forward(routing, n):
    m = _actor(routing, n=n).eval()
    obs = _obs(17, seed=3)
    eager = m(obs)
    assert torch.equal(eager, m(obs))  # deterministic inference
    jit = torch.jit.script(m.as_jit())
    assert torch.allclose(jit(obs["actor"]), eager, atol=1e-6)
    jit.reset()


def test_log_prob_is_gaussian_around_routed_mean():
    m = _actor("sparse")
    obs = _obs(8)
    a = m(obs, stochastic_output=True)
    mu, std = m(obs), m.output_std
    ref = torch.distributions.Normal(mu, std).log_prob(a).sum(-1)
    assert torch.allclose(m.get_output_log_prob(a), ref, atol=1e-5)


# -------------------------------------------------------------- warm start
def test_single_mlp_donor_reproduced_exactly():
    torch.manual_seed(1)
    obs = _obs(32)
    donor = MLPModel(obs, {"actor": ["actor"]}, "actor", A, (512, 256, 128), "elu", False, dict(DIST))
    with torch.no_grad():
        donor.distribution.std_param.mul_(0.7)
    for routing in ("sparse", "sparse_st", "dense"):
        m = _actor(routing, n=3)
        missing, unexpected = m.load_state_dict(experts_from_single_mlp(donor.state_dict(), 3), strict=False)
        assert all(k.startswith("mlp.gate.") for k in missing) and not unexpected
        assert torch.allclose(m(obs), donor(obs), atol=1e-6)
        m(obs, stochastic_output=True)
        donor(obs, stochastic_output=True)
        assert torch.allclose(m.output_std, donor.output_std)


# ------------------------------------------------------- velocity estimator
def _est_obs(b=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return TensorDict({"actor": torch.randn(b, D, generator=g), "critic": torch.randn(b, 414, generator=g),
                       "estimator_target": torch.randn(b, 3, generator=g)}, batch_size=[b])


def _est_actor(routing="sparse_st", n=2, seed=0):
    torch.manual_seed(seed)
    return MoeActor(_est_obs(), {"actor": ["actor"], "critic": ["critic"]}, "actor", A,
                    distribution_cfg=dict(DIST), num_experts=n, routing=routing, estimator_hidden_dims=(256, 128))


def test_estimator_feeds_gate_and_experts_without_commands():
    from xterra_loco.mjlab.rl.velocity_estimator import actor_layout

    m = _est_actor()
    assert m.mlp.gate[0].in_features == D + 3
    assert all(e[0].in_features == D + 3 for e in m.mlp.experts)
    slices, _ = actor_layout(D)
    assert m.estimator_cols.tolist() == [c for a, b in slices for c in range(a, b)]
    # command (cols 0..17) and pose_commands (last 18) are not estimator inputs
    cols = set(m.estimator_cols.tolist())
    assert not cols & set(range(0, 18)) and not cols & set(range(D - 18, D))
    assert len(cols) == D - 36


def test_ppo_style_loss_never_reaches_the_estimator():
    m = _est_actor()
    obs = _est_obs()
    m(obs, stochastic_output=True)
    m.zero_grad(set_to_none=True)
    m.get_output_log_prob(torch.randn(32, A)).mean().backward()
    assert all(p.grad is None for p in m.estimator.parameters())
    m.zero_grad(set_to_none=True)
    m.estimator_loss(obs).backward()
    assert all(p.grad is not None for p in m.estimator.parameters())
    assert all(p.grad is None for p in m.mlp.parameters())


@pytest.mark.parametrize("routing", ["sparse", "sparse_st", "dense"])
def test_estimator_jit_matches_eager(routing):
    m = _est_actor(routing, n=3).eval()
    obs = _est_obs(17, seed=4)
    jit = torch.jit.script(m.as_jit())
    assert torch.allclose(jit(obs["actor"]), m(obs), atol=1e-6)


def test_velocity_estimator_donor_reproduced_exactly():
    from xterra_loco.mjlab.rl.velocity_estimator import VelocityEstimatorMLPModel

    torch.manual_seed(2)
    obs = _est_obs()
    donor = VelocityEstimatorMLPModel(obs, {"actor": ["actor"]}, "actor", A, (512, 256, 128), "elu", False,
                                      dict(DIST), estimator_hidden_dims=(256, 128))
    m = _est_actor("sparse_st", n=2)
    missing, unexpected = m.load_state_dict(experts_from_single_mlp(donor.state_dict(), 2), strict=False)
    assert all(k.startswith("mlp.gate.") for k in missing) and not unexpected
    assert torch.allclose(m(obs), donor(obs), atol=1e-6)
