"""CPU tests for the critic-only CPG input: PPO with a 418-wide critic and the
appended-input warm start (xterra_loco/mjlab/rl/runner.py).

No simulator. Run: pytest tests/test_cpg_critic.py -q
"""

from __future__ import annotations

import copy

import pytest
import torch
from rsl_rl.algorithms import PPO
from tensordict import TensorDict

from xterra_loco.mjlab.rl.runner import widen_appended_inputs

N_ENVS = 16
T = 6
ACTOR_DIM = 360  # 60-d frame x 6 history: the deploy contract, unchanged
CRITIC_BASE = 414
CPG_DIMS = 4
N_ACT = 16


class _FakeEnv:
    num_envs = N_ENVS
    num_actions = N_ACT


def _obs(critic_dim: int, n: int = N_ENVS, seed: int = 0) -> TensorDict:
    g = torch.Generator().manual_seed(seed)
    critic = torch.randn(n, critic_dim, generator=g)
    if critic_dim > CRITIC_BASE:  # the CPG states live in [0, 1]
        critic[:, CRITIC_BASE:] = torch.rand(n, critic_dim - CRITIC_BASE, generator=g)
    return TensorDict(
        {"actor": torch.randn(n, ACTOR_DIM, generator=g), "critic": critic},
        batch_size=[n],
    )


def _cfg() -> dict:
    mlp = {"class_name": "MLPModel", "hidden_dims": (512, 256, 128),
           "activation": "elu", "obs_normalization": False}
    return {
        "actor": {**mlp, "distribution_cfg": {
            "class_name": "GaussianDistribution", "init_std": 1.0,
            "std_type": "scalar", "std_range": (1e-6, 4.0)}},
        "critic": dict(mlp),
        "algorithm": {
            "class_name": "PPO", "num_learning_epochs": 2, "num_mini_batches": 2,
            "learning_rate": 1e-3, "schedule": "adaptive", "gamma": 0.99,
            "lam": 0.95, "entropy_coef": 0.01, "desired_kl": 0.01,
            "max_grad_norm": 1.0, "value_loss_coef": 1.0,
            "use_clipped_value_loss": True, "clip_param": 0.2,
            "normalize_advantage_per_mini_batch": False, "optimizer": "adam",
        },
        "obs_groups": {"actor": ["actor"], "critic": ["critic"]},
        "num_steps_per_env": T,
        "multi_gpu": None,
    }


def _build(critic_dim: int, seed: int = 0) -> PPO:
    torch.manual_seed(seed)
    return PPO.construct_algorithm(_obs(critic_dim), _FakeEnv(), copy.deepcopy(_cfg()), "cpu")


def _raw(alg: PPO, which: str):
    return getattr(alg, f"_raw_{which}", None) or getattr(alg, which)


def test_critic_is_418_and_actor_is_unchanged():
    base, cpg = _build(CRITIC_BASE), _build(CRITIC_BASE + CPG_DIMS)
    assert _raw(cpg, "critic").state_dict()["mlp.0.weight"].shape == (512, 418)
    a0 = {k: v.shape for k, v in _raw(base, "actor").state_dict().items()}
    a1 = {k: v.shape for k, v in _raw(cpg, "actor").state_dict().items()}
    assert a0 == a1
    assert a1["mlp.0.weight"] == (512, ACTOR_DIM)


def test_ppo_forward_backward_finite_with_cpg_critic():
    alg = _build(CRITIC_BASE + CPG_DIMS)
    alg.train_mode()
    g = torch.Generator().manual_seed(1)
    obs = _obs(CRITIC_BASE + CPG_DIMS, seed=1)
    with torch.inference_mode():
        for t in range(T):
            alg.act(obs)
            obs = _obs(CRITIC_BASE + CPG_DIMS, seed=100 + t)
            alg.process_env_step(obs, torch.randn(N_ENVS, generator=g), torch.zeros(N_ENVS), {})
        alg.compute_returns(obs)
    before = {k: v.clone() for k, v in _raw(alg, "critic").state_dict().items()}
    losses = alg.update()
    for name, val in losses.items():
        assert torch.isfinite(torch.as_tensor(val)).all(), name
    after = _raw(alg, "critic").state_dict()
    assert not torch.equal(before["mlp.0.weight"], after["mlp.0.weight"])
    # the CPG columns receive gradient (they are real inputs, not dead weight)
    assert not torch.equal(
        before["mlp.0.weight"][:, CRITIC_BASE:], after["mlp.0.weight"][:, CRITIC_BASE:]
    )
    for v in after.values():
        assert torch.isfinite(v).all()


def test_widen_copies_old_columns_and_zeros_new():
    donor = _raw(_build(CRITIC_BASE, seed=3), "critic").state_dict()
    target = _raw(_build(CRITIC_BASE + CPG_DIMS, seed=4), "critic").state_dict()
    sd, report = widen_appended_inputs(donor, target, CPG_DIMS)
    w = sd["mlp.0.weight"]
    assert w.shape == (512, 418)
    assert torch.equal(w[:, :CRITIC_BASE], donor["mlp.0.weight"])
    assert torch.count_nonzero(w[:, CRITIC_BASE:]) == 0
    for k in donor:
        if k != "mlp.0.weight":
            assert torch.equal(sd[k], donor[k])
    assert "[414:418] zeroed" in report


def test_widened_critic_matches_donor_values_for_any_cpg_input():
    donor_alg = _build(CRITIC_BASE, seed=5)
    new_alg = _build(CRITIC_BASE + CPG_DIMS, seed=6)
    sd, _ = widen_appended_inputs(
        _raw(donor_alg, "critic").state_dict(), _raw(new_alg, "critic").state_dict(), CPG_DIMS
    )
    _raw(new_alg, "critic").load_state_dict(sd, strict=True)
    obs_new = _obs(CRITIC_BASE + CPG_DIMS, seed=7)
    obs_old = TensorDict(
        {"actor": obs_new["actor"], "critic": obs_new["critic"][:, :CRITIC_BASE]},
        batch_size=[N_ENVS],
    )
    with torch.no_grad():
        v_old = _raw(donor_alg, "critic")(obs_old)
        v_new = _raw(new_alg, "critic")(obs_new)
    assert torch.allclose(v_old, v_new, atol=1e-6)


def test_widen_identical_shapes_is_a_plain_copy():
    sd0 = _raw(_build(CRITIC_BASE + CPG_DIMS, seed=8), "critic").state_dict()
    sd, report = widen_appended_inputs(sd0, sd0, CPG_DIMS)
    assert report.startswith("shapes identical")
    assert all(torch.equal(sd[k], sd0[k]) for k in sd0)


@pytest.mark.parametrize("donor_dim", [CRITIC_BASE - 1, CRITIC_BASE + 1, CRITIC_BASE + 8])
def test_widen_rejects_other_input_mismatch(donor_dim):
    donor = _raw(_build(donor_dim), "critic").state_dict()
    target = _raw(_build(CRITIC_BASE + CPG_DIMS), "critic").state_dict()
    with pytest.raises(ValueError):
        widen_appended_inputs(donor, target, CPG_DIMS)


def test_widen_rejects_hidden_width_mismatch():
    cfg = _cfg()
    cfg["critic"]["hidden_dims"] = (256, 256, 128)
    torch.manual_seed(0)
    other = PPO.construct_algorithm(_obs(CRITIC_BASE), _FakeEnv(), cfg, "cpu")
    target = _raw(_build(CRITIC_BASE + CPG_DIMS), "critic").state_dict()
    with pytest.raises(ValueError):
        widen_appended_inputs(_raw(other, "critic").state_dict(), target, CPG_DIMS)


def test_widen_rejects_missing_keys():
    target = _raw(_build(CRITIC_BASE + CPG_DIMS), "critic").state_dict()
    donor = dict(target)
    donor.pop("mlp.2.bias")
    with pytest.raises(ValueError):
        widen_appended_inputs(donor, target, CPG_DIMS)


def test_exported_actor_runs_without_cpg():
    alg = _build(CRITIC_BASE + CPG_DIMS)
    jit = _raw(alg, "actor").as_jit()
    scripted = torch.jit.script(jit) if not isinstance(jit, torch.jit.ScriptModule) else jit
    out = scripted(torch.randn(3, ACTOR_DIM))
    assert out.shape == (3, N_ACT)
    assert torch.isfinite(out).all()
