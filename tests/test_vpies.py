"""Unit tests for the VPIES actor and PPO without scaffold (xterra_loco/mjlab/rl/vpies*.py).

CPU only, no simulator: needs torch, tensordict and rsl-rl-lib==5.4.0.

    pytest tests/test_vpies.py -q
"""

from __future__ import annotations

import copy
import math

import pytest
import torch
from tensordict import TensorDict

from xterra_loco.mjlab.rl.vpies import VpiesActor, term_major_to_frame_major_index
from xterra_loco.mjlab.rl.vpies_ppo import VpiesPPO

TERM_DIMS = (3, 3, 3, 16, 16, 16, 3)
FRAME = sum(TERM_DIMS)  # 60
H = 50
N_ENVS = 16
T = 6
CRITIC_DIM = 414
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
            "vel_target": torch.randn(n, 3, generator=g),
        },
        batch_size=[n],
    )


def _cfg() -> dict:
    return {
        "actor": {
            "class_name": "xterra_loco.mjlab.rl.vpies:VpiesActor",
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
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": (512, 256, 128),
            "activation": "elu",
            "obs_normalization": False,
        },
        "algorithm": {
            "class_name": "xterra_loco.mjlab.rl.vpies_ppo:VpiesPPO",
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
        },
        "obs_groups": {"actor": ["actor"], "critic": ["critic"]},
        "num_steps_per_env": T,
        "multi_gpu": None,
    }


def _build(seed: int = 0) -> VpiesPPO:
    torch.manual_seed(seed)
    return VpiesPPO.construct_algorithm(_obs(), _FakeEnv(), copy.deepcopy(_cfg()), "cpu")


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
    actor = _build().actor
    assert actor.long_encoder.out_len == 13  # 50 -> 13 -> 13 -> 13 with causal padding
    assert actor.long_encoder.proj.in_features == 32 * 13
    assert actor._get_latent_dim() == 64 + 64 + 60 + 3 == 191
    assert actor.mlp[0].in_features == 191


def test_no_scaffold_anywhere():
    alg = _build()
    names = {n for n, _ in alg.actor.named_parameters()} | {n for n, _ in alg.actor.named_buffers()}
    assert not any("scaffold" in n for n in names)
    _rollout(alg)
    assert set(alg.storage.observations.keys()) == {"actor", "critic", "vel_target"}


def test_latent_order():
    actor = _build().actor
    obs = _obs()
    with torch.no_grad():
        lat = actor.get_latent(obs)
        seq = actor.frames(obs)
        h_s, h_l = actor.encode(seq)
        v = actor.velocity_estimator(h_l)
    torch.testing.assert_close(lat[:, 0:64], h_s)
    torch.testing.assert_close(lat[:, 64:128], h_l)
    torch.testing.assert_close(lat[:, 128:188], seq[:, -1])
    torch.testing.assert_close(lat[:, 188:191], v)
    # o_t is the newest frame of the term-major input
    newest = []
    off = 0
    for d in TERM_DIMS:
        newest.append(obs["actor"][:, off + (H - 1) * d : off + H * d])
        off += H * d
    torch.testing.assert_close(seq[:, -1], torch.cat(newest, dim=-1))


def test_jit_export_matches_actor():
    actor = _build().actor
    actor.eval()
    obs = _obs()
    scripted = torch.jit.script(actor.as_jit())
    with torch.no_grad():
        ref = actor(obs)  # deterministic output = mean
        out = scripted(obs["actor"])
    torch.testing.assert_close(out, ref)
    assert out.shape == (N_ENVS, N_ACT)


# ---------------------------------------------------------- gradient routing
def test_ppo_loss_never_reaches_estimator():
    actor = _build().actor
    obs = _obs()
    actor(obs, stochastic_output=True)
    loss = actor.get_output_log_prob(torch.randn(N_ENVS, N_ACT)).mean()
    actor.zero_grad(set_to_none=True)
    loss.backward()
    assert all(p.grad is None for p in actor.velocity_estimator.parameters())
    assert any(p.grad is not None for p in actor.long_encoder.parameters())
    assert any(p.grad is not None for p in actor.short_encoder.parameters())


def test_velocity_loss_reaches_estimator_only():
    actor = _build().actor
    actor.zero_grad(set_to_none=True)
    obs = _obs()
    (actor.estimate_velocity(obs) - obs["vel_target"]).square().sum(-1).mean().backward()
    assert all(p.grad is not None for p in actor.velocity_estimator.parameters())
    for mod in (actor.short_encoder, actor.long_encoder, actor.mlp):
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


# ------------------------------------------------------------------ update
def test_ratio_is_one_on_first_minibatch_and_update_runs():
    alg = _build()
    _rollout(alg)
    batch = next(alg.storage.mini_batch_generator(alg.num_mini_batches, 1))
    with torch.no_grad():
        alg.actor(batch.observations, stochastic_output=True)
        logp = alg.actor.get_output_log_prob(batch.actions)
    torch.testing.assert_close(logp, batch.old_actions_log_prob.squeeze(-1))
    est_before = [p.detach().clone() for p in alg.actor.velocity_estimator.parameters()]
    loss_dict = alg.update()
    for k in ("value", "surrogate", "entropy", "estimator/vel_mse"):
        assert k in loss_dict and math.isfinite(loss_dict[k])
    assert not any(k.startswith("diag/skl") or k == "scaffold_kl" for k in loss_dict)
    assert all(p.grad is None for p in alg.actor.velocity_estimator.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(est_before, alg.actor.velocity_estimator.parameters()))


# ---------------------------------------------------------------- resume
def test_save_load_roundtrip_and_identical_next_update():
    a = _build(seed=3)
    _rollout(a, seed=5)
    a.update()
    a.learning_rate = 7.7e-4
    for g in a.optimizer.param_groups:
        g["lr"] = a.learning_rate
    saved = copy.deepcopy(a.save())

    b = _build(seed=99)
    b.load(copy.deepcopy(saved), None, True)
    assert b.learning_rate == pytest.approx(7.7e-4)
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


def test_warm_start_style_load_keeps_fresh_optimizer():
    a = _build(seed=3)
    _rollout(a)
    a.update()
    a.learning_rate = 5e-4
    saved = copy.deepcopy(a.save())
    b = _build(seed=4)
    b.load(saved, {"actor": True, "critic": True, "optimizer": False, "iteration": False, "rnd": False}, True)
    assert b.learning_rate == pytest.approx(1e-3)
    assert len(b.est_optimizer.state) == 0
