"""Unit tests for the VPIES actor and PPO (xterra_loco/vpies).

CPU only, no simulator: needs torch, tensordict and rsl-rl-lib==5.4.0.

    pytest tests/test_vpies.py -q
"""

from __future__ import annotations

import copy
import math

import pytest
import torch
from tensordict import TensorDict

from xterra_loco.vpies.model import (
    SCAFFOLD_EPS_KEY,
    VpiesActor,
    term_major_to_frame_major_index,
)
from xterra_loco.vpies.ppo import VpiesPPO

TERM_DIMS = (3, 3, 3, 16, 16, 16, 3)
FRAME = sum(TERM_DIMS)  # 60
H = 50
N_ENVS = 16
T = 6
CRITIC_DIM = 414
SCAFFOLD_DIM = 199
N_ACT = 16


class _FakeEnv:
    num_envs = N_ENVS
    num_actions = N_ACT


def _obs(n: int = N_ENVS, seed: int = 0) -> TensorDict:
    g = torch.Generator().manual_seed(seed)
    return TensorDict(
        {
            "actor": torch.randn(n, FRAME * H, generator=g),
            "critic": torch.randn(n, CRITIC_DIM, generator=g),
            "scaffold": torch.randn(n, SCAFFOLD_DIM, generator=g) * 0.3 + 0.4,
            "vel_target": torch.randn(n, 3, generator=g),
        },
        batch_size=[n],
    )


def _actor_cfg(use_scaffold: bool = True) -> dict:
    return {
        "class_name": "xterra_loco.vpies.model:VpiesActor",
        "hidden_dims": (512, 256, 128),
        "activation": "elu",
        "obs_normalization": False,
        "distribution_cfg": {
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
            "std_range": (1e-6, 4.0),
        },
        "term_dims": TERM_DIMS,
        "history_long": H,
        "history_short": 5,
        "use_scaffold": use_scaffold,
        "latent_dim": 12,
    }


def _alg_cfg() -> dict:
    return {
        "class_name": "xterra_loco.vpies.ppo:VpiesPPO",
        "num_learning_epochs": 2,
        "num_mini_batches": 2,
        "learning_rate": 1e-3,
        "schedule": "adaptive",
        "gamma": 0.99,
        "lam": 0.95,
        "entropy_coef": 0.01,
        "desired_kl": 0.01,
        "max_grad_norm": 1.0,
        "value_loss_coef": 1.0,
        "use_clipped_value_loss": True,
        "clip_param": 0.2,
        "normalize_advantage_per_mini_batch": False,
        "optimizer": "adam",
    }


def _build(use_scaffold: bool = True, seed: int = 0) -> VpiesPPO:
    torch.manual_seed(seed)
    cfg = {
        "actor": _actor_cfg(use_scaffold),
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": (512, 256, 128),
            "activation": "elu",
            "obs_normalization": False,
        },
        "algorithm": _alg_cfg(),
        "obs_groups": {"actor": ["actor"], "critic": ["critic"]},
        "num_steps_per_env": T,
        "multi_gpu": None,
    }
    return VpiesPPO.construct_algorithm(_obs(), _FakeEnv(), copy.deepcopy(cfg), "cpu")


def _rollout(alg: VpiesPPO, seed: int = 1) -> None:
    alg.train_mode()
    g = torch.Generator().manual_seed(seed)
    obs = _obs(seed=seed)
    with torch.inference_mode():
        for t in range(T):
            alg.act(obs)
            obs = _obs(seed=seed * 100 + t)
            rew = torch.randn(N_ENVS, generator=g)
            dones = torch.zeros(N_ENVS)
            alg.process_env_step(obs, rew, dones, {})
        alg.compute_returns(obs)


# ------------------------------------------------------------------ layout
def test_term_major_to_frame_major():
    # Encode (term, frame, comp) into each value of a hand-built term-major vector.
    flat = []
    for t, d in enumerate(TERM_DIMS):
        for h in range(H):
            for c in range(d):
                flat.append(t * 1e6 + h * 1e3 + c)
    x = torch.tensor(flat, dtype=torch.float64).unsqueeze(0)
    idx = term_major_to_frame_major_index(TERM_DIMS, H)
    seq = x[:, idx].view(1, H, FRAME)
    for h in (0, 17, H - 1):
        expect = []
        for t, d in enumerate(TERM_DIMS):
            expect += [t * 1e6 + h * 1e3 + c for c in range(d)]
        assert torch.equal(seq[0, h], torch.tensor(expect, dtype=torch.float64))


def test_long_encoder_lengths_and_latent_width():
    alg = _build()
    actor = alg.actor
    assert actor.long_encoder.out_len == 13  # 50 -> 13 -> 13 -> 13 with causal padding
    assert actor.long_encoder.proj.in_features == 32 * 13
    assert actor._get_latent_dim() == 64 + 64 + 12 + 60 + 3 == 203
    assert actor.mlp[0].in_features == 203


def test_latent_order_eq13():
    alg = _build()
    actor = alg.actor
    obs = _obs()
    obs[SCAFFOLD_EPS_KEY] = torch.randn(N_ENVS, 12)
    with torch.no_grad():
        lat = actor.get_latent(obs)
        seq = actor.frames(obs)
        h_s, h_l = actor.encode(seq)
        mu, log_std = actor.scaffold_params(obs)
        z = mu + torch.exp(log_std) * obs[SCAFFOLD_EPS_KEY]
        v = actor.velocity_estimator(h_l)
    torch.testing.assert_close(lat[:, 0:64], h_s)
    torch.testing.assert_close(lat[:, 64:128], h_l)
    torch.testing.assert_close(lat[:, 128:140], z)
    torch.testing.assert_close(lat[:, 140:200], seq[:, -1])
    torch.testing.assert_close(lat[:, 200:203], v)
    # o_t is the newest frame of the term-major input
    newest = []
    off = 0
    for d in TERM_DIMS:
        newest.append(obs["actor"][:, off + (H - 1) * d : off + H * d])
        off += H * d
    torch.testing.assert_close(seq[:, -1], torch.cat(newest, dim=-1))


def test_deployment_latent_is_zero():
    alg = _build()
    actor = alg.actor
    obs = _obs()
    obs[SCAFFOLD_EPS_KEY] = torch.randn(N_ENVS, 12)
    with torch.no_grad(), actor.deployment_latent():
        lat = actor.get_latent(obs)
    assert torch.count_nonzero(lat[:, 128:140]) == 0
    del obs[SCAFFOLD_EPS_KEY]
    with torch.no_grad():
        lat2 = actor.get_latent(obs)  # no eps -> prior mean
    assert torch.count_nonzero(lat2[:, 128:140]) == 0


def test_jit_export_matches_eq14():
    alg = _build()
    actor = alg.actor
    actor.eval()
    obs = _obs()
    scripted = torch.jit.script(actor.as_jit())
    with torch.no_grad(), actor.deployment_latent():
        ref = actor(obs)  # deterministic output = mean
        out = scripted(obs["actor"])
    torch.testing.assert_close(out, ref)
    assert out.shape == (N_ENVS, N_ACT)
    names = {n for n, _ in scripted.named_parameters()}
    assert not any(n.startswith("scaffold") for n in names)


# ---------------------------------------------------------- gradient routing
def test_ppo_loss_never_reaches_estimator():
    alg = _build()
    actor = alg.actor
    obs = _obs()
    obs[SCAFFOLD_EPS_KEY] = torch.randn(N_ENVS, 12)
    actor(obs, stochastic_output=True)
    loss = actor.get_output_log_prob(torch.randn(N_ENVS, N_ACT)).mean() + actor.scaffold_kl(obs).mean()
    actor.zero_grad(set_to_none=True)
    loss.backward()
    assert all(p.grad is None for p in actor.velocity_estimator.parameters())
    assert any(p.grad is not None for p in actor.long_encoder.parameters())
    assert any(p.grad is not None for p in actor.short_encoder.parameters())
    assert any(p.grad is not None for p in actor.scaffold_mu.parameters())


def test_velocity_loss_reaches_estimator_only():
    alg = _build()
    actor = alg.actor
    actor.zero_grad(set_to_none=True)
    obs = _obs()
    (actor.estimate_velocity(obs) - obs["vel_target"]).square().sum(-1).mean().backward()
    assert all(p.grad is not None for p in actor.velocity_estimator.parameters())
    for mod in (actor.short_encoder, actor.long_encoder, actor.mlp, actor.scaffold_trunk):
        assert all(p.grad is None for p in mod.parameters())


def test_estimator_excluded_from_ppo_optimizer_and_clip():
    alg = _build()
    est = {id(p) for p in alg.actor.velocity_estimator.parameters()}
    opt = {id(p) for g in alg.optimizer.param_groups for p in g["params"]}
    assert est.isdisjoint(opt)
    assert est.isdisjoint({id(p) for p in alg._ppo_actor_params})
    assert est == {id(p) for g in alg.est_optimizer.param_groups for p in g["params"]}
    # everything else in the actor and critic IS optimised by PPO
    rest = {id(p) for p in alg.actor.parameters()} - est
    assert rest | {id(p) for p in alg.critic.parameters()} == opt


# ------------------------------------------------- ratio, normalizer, update
def test_ratio_is_one_on_first_minibatch_and_normalizer_frozen():
    alg = _build()
    _rollout(alg)
    norm = alg.actor.scaffold_normalizer
    count_before = int(norm.count)
    batch = next(alg.storage.mini_batch_generator(alg.num_mini_batches, 1))
    with torch.no_grad():
        alg.actor(batch.observations, stochastic_output=True)
        logp = alg.actor.get_output_log_prob(batch.actions)
    torch.testing.assert_close(logp, batch.old_actions_log_prob.squeeze(-1))
    # Without the stored eps the ratio would NOT be 1
    obs_no_eps = batch.observations.clone()
    obs_no_eps[SCAFFOLD_EPS_KEY] = torch.randn_like(obs_no_eps[SCAFFOLD_EPS_KEY])
    with torch.no_grad():
        alg.actor(obs_no_eps, stochastic_output=True)
        logp2 = alg.actor.get_output_log_prob(batch.actions)
    assert not torch.allclose(logp2, batch.old_actions_log_prob.squeeze(-1))
    assert int(norm.count) == count_before == 0  # not touched during rollout
    loss_dict = alg.update()
    assert int(norm.count) == T * N_ENVS  # updated once, with the whole rollout
    for k in ("value", "surrogate", "entropy", "estimator/vel_mse", "scaffold_kl",
              "diag/skl_beta", "diag/skl_delta_J", "diag/skl_kl_avg", "diag/skl_kl_target"):
        assert k in loss_dict and math.isfinite(loss_dict[k])
    assert alg.skl_iter == 1
    assert all(p.grad is None for p in alg.actor.velocity_estimator.parameters())


def test_no_scaffold_variant():
    alg = _build(use_scaffold=False)
    _rollout(alg)
    assert SCAFFOLD_EPS_KEY not in alg.storage.observations.keys()
    loss_dict = alg.update()
    assert "diag/skl_beta" not in loss_dict
    assert not hasattr(alg.actor, "scaffold_mu")


# --------------------------------------------------------------- KL and S-KL
def test_kl_closed_form():
    alg = _build()
    obs = _obs()
    with torch.no_grad():
        mu, log_std = alg.actor.scaffold_params(obs)
        ref = torch.distributions.kl_divergence(
            torch.distributions.Normal(mu, torch.exp(log_std)),
            torch.distributions.Normal(torch.zeros_like(mu), torch.ones_like(mu)),
        ).sum(-1)
        torch.testing.assert_close(alg.actor.scaffold_kl(obs), ref)


def test_skl_beta_rule_table2():
    alg = _build()
    assert alg.beta == 0.01
    assert alg.kl_target(0) == pytest.approx(5.5)
    assert alg.kl_target(600) == pytest.approx(5.5 * math.exp(-1.0))
    # Eq. 8/10 by hand
    b, dj, kl, tau = 0.2, 0.01, 3.0, 2.0
    expect = b + 1e-3 * math.tanh(dj / 5e-2) + 5e-4 * (kl - tau)
    assert alg.skl_beta_step(b, dj, kl, tau) == pytest.approx(expect)
    # sign: deployment latent hurts (dJ < 0) and KL under target -> beta decreases
    assert alg.skl_beta_step(0.2, -0.1, 1.0, 2.0) < 0.2
    # clipping
    assert alg.skl_beta_step(0.01, -10.0, 0.0, 5.5) == 0.01
    assert alg.skl_beta_step(0.5, 10.0, 100.0, 0.0) == 0.5


def test_delta_j_matches_definition():
    alg = _build()
    _rollout(alg)
    st = alg.storage
    obs = st.observations.flatten(0, 1)
    act = st.actions.flatten(0, 1)
    adv = st.advantages.flatten(0, 1).reshape(-1)
    with torch.no_grad():
        alg.actor(obs, stochastic_output=True)
        lq = alg.actor.get_output_log_prob(act)
        with alg.actor.deployment_latent():
            alg.actor(obs, stochastic_output=True)
            lp = alg.actor.get_output_log_prob(act)
        ref_dj = (adv * (lp - lq)).mean().item()
        ref_kl = alg.actor.scaffold_kl(obs).mean().item()
    dj, kl = alg._full_batch_signals()
    assert dj == pytest.approx(ref_dj, rel=1e-5, abs=1e-7)
    assert kl == pytest.approx(ref_kl, rel=1e-5)


# ---------------------------------------------------------------- resume
def test_save_load_roundtrip_and_identical_next_update():
    a = _build(seed=3)
    _rollout(a, seed=5)
    a.update()
    a.beta = 0.123
    a.learning_rate = 7.7e-4
    for g in a.optimizer.param_groups:
        g["lr"] = a.learning_rate
    saved = copy.deepcopy(a.save())

    b = _build(seed=99)
    b.load(copy.deepcopy(saved), None, True)
    assert b.beta == pytest.approx(0.123)
    assert b.learning_rate == pytest.approx(7.7e-4)
    assert b.skl_iter == a.skl_iter
    for sa, sb in ((a.actor.state_dict(), b.actor.state_dict()), (a.critic.state_dict(), b.critic.state_dict())):
        assert sa.keys() == sb.keys()
        for k in sa:
            torch.testing.assert_close(sa[k], sb[k])

    # Same rollout + same RNG -> identical next update
    torch.manual_seed(11)
    _rollout(a, seed=7)
    la = a.update()
    torch.manual_seed(11)
    _rollout(b, seed=7)
    lb = b.update()
    for k in la:
        assert la[k] == pytest.approx(lb[k], rel=1e-6, abs=1e-9), k
    for pa, pb in zip(a.actor.parameters(), b.actor.parameters()):
        torch.testing.assert_close(pa, pb)
    assert a.beta == pytest.approx(b.beta)


def test_warm_start_style_load_resets_skl():
    a = _build(seed=3)
    _rollout(a)
    a.update()
    a.beta = 0.3
    saved = copy.deepcopy(a.save())
    b = _build(seed=4)
    b.load(saved, {"actor": True, "critic": True, "optimizer": False, "iteration": False, "rnd": False}, True)
    assert b.beta == 0.01 and b.skl_iter == 0
