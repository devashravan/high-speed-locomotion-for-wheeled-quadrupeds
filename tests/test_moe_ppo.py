"""MoE actor inside PPO (xterra_loco/mjlab/rl/moe_ppo.py), CPU, no simulator.

    pytest tests/test_moe_ppo.py -q
"""

from __future__ import annotations

import copy
import math

import pytest
import torch
from tensordict import TensorDict

from xterra_loco.mjlab.rl.moe import MoeActor
from xterra_loco.mjlab.rl.moe_ppo import MoePPO

ACTOR_DIM, CRITIC_DIM, N_ACT = 360, 414, 16
N_ENVS, T = 16, 6
SPEED_IDX = 15  # newest commanded vx: (H - 1) * 3 with H = 6
WHEELS = (3, 7, 11, 15)
EDGES = (1.0, 2.5, 3.44)


class _FakeEnv:
    num_envs = N_ENVS
    num_actions = N_ACT


def _obs(n: int = N_ENVS, seed: int = 0) -> TensorDict:
    g = torch.Generator().manual_seed(seed)
    actor = torch.randn(n, ACTOR_DIM, generator=g)
    actor[:, SPEED_IDX] = torch.rand(n, generator=g) * 4.5  # spread over all speed bands
    return TensorDict({"actor": actor, "critic": torch.randn(n, CRITIC_DIM, generator=g)}, batch_size=[n])


def _cfg(routing="sparse", aux=0.01, n=2, k=1, schedule="adaptive") -> dict:
    return {
        "actor": {
            "class_name": "xterra_loco.mjlab.rl.moe:MoeActor",
            "hidden_dims": (64, 32),
            "activation": "elu",
            "obs_normalization": False,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
                "std_range": (1e-6, 4.0),
            },
            "num_experts": n,
            "top_k": k,
            "routing": routing,
            "gate_hidden_dims": (32, 16),
            "gate_activation": "elu",
            "speed_obs_index": SPEED_IDX,
        },
        "critic": {"class_name": "MLPModel", "hidden_dims": (64, 32), "activation": "elu", "obs_normalization": False},
        "algorithm": {
            "class_name": "xterra_loco.mjlab.rl.moe_ppo:MoePPO",
            "num_learning_epochs": 2,
            "num_mini_batches": 2,
            "learning_rate": 1e-3,
            "schedule": schedule,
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
            "moe_aux_coef": aux,
            "moe_dead_frac": 0.01,
            "wheel_action_ids": WHEELS,
            "speed_band_edges": EDGES,
        },
        "obs_groups": {"actor": ["actor"], "critic": ["critic"]},
        "num_steps_per_env": T,
        "multi_gpu": None,
    }


def _build(seed=0, **kw) -> MoePPO:
    torch.manual_seed(seed)
    return MoePPO.construct_algorithm(_obs(), _FakeEnv(), copy.deepcopy(_cfg(**kw)), "cpu")


def _rollout(alg: MoePPO, seed: int = 1) -> None:
    alg.train_mode()
    g = torch.Generator().manual_seed(seed)
    obs = _obs(seed=seed)
    with torch.inference_mode():
        for t in range(T):
            alg.act(obs)
            obs = _obs(seed=seed * 100 + t)
            alg.process_env_step(obs, torch.randn(N_ENVS, generator=g), torch.zeros(N_ENVS), {})
        alg.compute_returns(obs)


def _snap(module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in module.parameters()]


def _same(a, b) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b))


# ------------------------------------------------------------- construction
def test_construct_builds_moe_actor_and_optimises_every_parameter():
    alg = _build()
    assert isinstance(alg.actor, MoeActor) and alg.actor.obs_dim == ACTOR_DIM
    assert alg.critic.obs_dim == CRITIC_DIM
    opt = {id(p) for g in alg.optimizer.param_groups for p in g["params"]}
    assert opt == {id(p) for p in alg.actor.parameters()} | {id(p) for p in alg.critic.parameters()}
    gate = {id(p) for p in alg.actor.mlp.gate.parameters()}
    assert gate and gate <= opt


def test_bad_algorithm_config_raises():
    cfg = _cfg()
    cfg["actor"] = {k: v for k, v in cfg["critic"].items()} | {"distribution_cfg": cfg["actor"]["distribution_cfg"]}
    with pytest.raises(TypeError):
        MoePPO.construct_algorithm(_obs(), _FakeEnv(), cfg, "cpu")
    with pytest.raises(ValueError):
        _build(aux=-0.1)


# ------------------------------------------------------------------- update
def test_ratio_is_one_on_first_minibatch():
    alg = _build()
    _rollout(alg)
    batch = next(alg.storage.mini_batch_generator(alg.num_mini_batches, 1))
    with torch.no_grad():
        alg.actor(batch.observations, stochastic_output=True)
        logp = alg.actor.get_output_log_prob(batch.actions)
    torch.testing.assert_close(logp, batch.old_actions_log_prob.squeeze(-1))


@pytest.mark.parametrize("routing", ["sparse", "sparse_st", "dense"])
def test_update_runs_and_logs_routing(routing):
    alg = _build(routing=routing)
    _rollout(alg)
    d = alg.update()
    for k in ("value", "surrogate", "entropy", "moe/aux", "moe/rerouted_frac", "moe/route_entropy",
              "moe/gate_entropy", "moe/dead_experts"):
        assert k in d and math.isfinite(d[k]), k
    assert sum(d[f"moe/route_frac_{i}"] for i in range(2)) == pytest.approx(1.0)
    assert sum(d[f"moe/gate_mean_{i}"] for i in range(2)) == pytest.approx(1.0)
    assert sum(d[f"moe/band{b}_share"] for b in range(len(EDGES) + 1)) == pytest.approx(1.0)
    for b in range(len(EDGES) + 1):
        if d[f"moe/band{b}_share"] > 0:
            assert sum(d[f"moe/band{b}_route_frac_{i}"] for i in range(2)) == pytest.approx(1.0)
    for i in range(2):
        assert f"moe/act_leg_abs_{i}" in d and f"moe/act_wheel_abs_{i}" in d
    assert -math.log(2) - 1e-6 <= d["moe/aux"] <= 0.25 + 1e-6
    for k in ("moe/expert_gap_leg", "moe/expert_gap_wheel"):
        assert math.isfinite(d[k]) and d[k] > 0.0, k  # fresh experts differ
    for b in range(len(EDGES) + 1):
        if d[f"moe/band{b}_share"] > 0:
            assert sum(d[f"moe/band{b}_gate_mean_{i}"] for i in range(2)) == pytest.approx(1.0)
            assert d[f"moe/band{b}_expert_gap_leg"] > 0.0 and d[f"moe/band{b}_expert_gap_wheel"] > 0.0
    assert alg.storage.step == 0  # cleared


@pytest.mark.parametrize("routing", ["sparse_st", "dense"])
def test_expert_gap_is_zero_for_identical_experts(routing):
    # The routing stats are taken on the rollout before the update.
    alg = _build(routing=routing)
    with torch.no_grad():
        alg.actor.mlp.experts[1].load_state_dict(alg.actor.mlp.experts[0].state_dict())
    _rollout(alg)
    d = alg.update()
    assert d["moe/expert_gap_leg"] == 0.0 and d["moe/expert_gap_wheel"] == 0.0
    for b in range(len(EDGES) + 1):
        if d[f"moe/band{b}_share"] > 0:
            assert d[f"moe/band{b}_expert_gap_leg"] == 0.0


# ------------------------------------------------------ gate gradient sources
@pytest.mark.parametrize(
    "routing, aux, gate_moves",
    [
        ("sparse", 0.0, False),  # paper-literal, no aux: nothing trains the gate
        ("sparse", 0.01, True),  # paper: only L_aux trains the gate
        ("sparse_st", 0.0, True),  # ours: PPO gradient via straight-through
        ("dense", 0.0, True),
    ],
)
def test_gate_trains_only_when_it_has_a_gradient_source(routing, aux, gate_moves):
    alg = _build(routing=routing, aux=aux)
    _rollout(alg)
    gate0, experts0 = _snap(alg.actor.mlp.gate), _snap(alg.actor.mlp.experts)
    d = alg.update()
    assert (not _same(gate0, _snap(alg.actor.mlp.gate))) == gate_moves
    assert not _same(experts0, _snap(alg.actor.mlp.experts))  # experts always learn from PPO
    if not gate_moves:
        assert d["moe/rerouted_frac"] == 0.0


def test_aux_coef_does_not_touch_the_critic():
    # Fixed LR so the (actor-dependent) adaptive schedule cannot couple them.
    crit = []
    for aux in (0.0, 0.05):
        alg = _build(seed=4, aux=aux, schedule="fixed")
        _rollout(alg, seed=2)
        torch.manual_seed(123)  # same minibatch permutation
        alg.update()
        crit.append(_snap(alg.critic))
    assert _same(*crit)


def test_aux_loss_pushes_routing_toward_balance():
    alg = _build(seed=0, routing="sparse", aux=1.0, schedule="fixed")
    with torch.no_grad():
        alg.actor.mlp.gate[-1].bias.copy_(torch.tensor([4.0, -4.0]))
    _rollout(alg)
    d0 = alg.update()
    for s in range(2, 12):
        _rollout(alg, seed=s)
        d = alg.update()
    assert d["moe/gate_mean_1"] > d0["moe/gate_mean_1"]
    assert d["moe/aux"] < d0["moe/aux"]


# ----------------------------------------------------------- save / export
def test_save_load_roundtrip_and_identical_next_update():
    a = _build(seed=3, routing="sparse_st")
    _rollout(a, seed=5)
    a.update()
    saved = copy.deepcopy(a.save())
    b = _build(seed=99, routing="sparse_st")
    b.load(copy.deepcopy(saved), None, True)
    for sa, sb in ((a.actor.state_dict(), b.actor.state_dict()), (a.critic.state_dict(), b.critic.state_dict())):
        assert sa.keys() == sb.keys()
        for k in sa:
            torch.testing.assert_close(sa[k], sb[k])
    b.learning_rate = a.learning_rate
    for g in b.optimizer.param_groups:
        g["lr"] = b.learning_rate
    torch.manual_seed(11)
    _rollout(a, seed=7)
    la = a.update()
    torch.manual_seed(11)
    _rollout(b, seed=7)
    lb = b.update()
    for k in la:
        assert la[k] == pytest.approx(lb[k], rel=1e-6, abs=1e-9), k


@pytest.mark.parametrize("routing", ["sparse", "sparse_st", "dense"])
def test_policy_jit_after_training_matches_eager(routing):
    alg = _build(routing=routing)
    _rollout(alg)
    alg.update()
    pol = alg.get_policy().eval()
    obs = _obs(32, seed=9)
    scripted = torch.jit.script(pol.as_jit())
    with torch.no_grad():
        torch.testing.assert_close(scripted(obs["actor"]), pol(obs))


# ------------------------------------------------------- velocity estimator
def _est_build(seed=0, routing="sparse_st"):
    torch.manual_seed(seed)
    cfg = _cfg(routing=routing)
    cfg["actor"]["estimator_hidden_dims"] = (32, 16)
    obs = _obs()
    obs["estimator_target"] = torch.randn(N_ENVS, 3)
    return MoePPO.construct_algorithm(obs, _FakeEnv(), cfg, "cpu")


def _est_rollout(alg, seed=1):
    alg.train_mode()
    g = torch.Generator().manual_seed(seed)

    def o(s):
        x = _obs(seed=s)
        x["estimator_target"] = x["actor"][:, 30:33].clone()  # a learnable label
        return x

    obs = o(seed)
    with torch.inference_mode():
        for t in range(T):
            alg.act(obs)
            obs = o(seed * 100 + t)
            alg.process_env_step(obs, torch.randn(N_ENVS, generator=g), torch.zeros(N_ENVS), {})
        alg.compute_returns(obs)


def test_estimator_trained_by_its_own_optimizer_only():
    alg = _est_build()
    est = {id(p) for p in alg.actor.estimator.parameters()}
    assert est == {id(p) for g in alg.estimator_optimizer.param_groups for p in g["params"]}
    _est_rollout(alg)
    batch = next(alg.storage.mini_batch_generator(alg.num_mini_batches, 1))
    with torch.no_grad():
        alg.actor(batch.observations, stochastic_output=True)
        logp = alg.actor.get_output_log_prob(batch.actions)
    torch.testing.assert_close(logp, batch.old_actions_log_prob.squeeze(-1))  # still on-policy
    before = _snap(alg.actor.estimator)
    losses = []
    for s in range(1, 6):
        if s > 1:
            _est_rollout(alg, seed=s)
        d = alg.update()
        losses.append(d["estimator"])
        assert math.isfinite(d["estimator"]) and "moe/aux" in d
    assert not _same(before, _snap(alg.actor.estimator))
    assert losses[-1] < losses[0]
    assert len(alg.optimizer.state) and all(id(p) not in est for p in alg.optimizer.state)


def test_estimator_optimizer_saved_and_restored():
    a = _est_build(seed=3)
    _est_rollout(a)
    a.update()
    saved = copy.deepcopy(a.save())
    assert "estimator_optimizer_state_dict" in saved
    b = _est_build(seed=9)
    b.load(copy.deepcopy(saved), None, True)
    assert b.estimator_optimizer.state_dict()["state"].keys() == a.estimator_optimizer.state_dict()["state"].keys()
    obs = _obs(8, seed=4)
    torch.testing.assert_close(b.get_policy().as_jit()(obs["actor"]), a.get_policy().as_jit()(obs["actor"]))


# ----------------------------------------------- LR schedule on kept routes
def _kept_build(**kw) -> MoePPO:
    torch.manual_seed(0)
    cfg = copy.deepcopy(_cfg(**kw))
    cfg["algorithm"]["kl_on_kept_routes"] = True
    return MoePPO.construct_algorithm(_obs(), _FakeEnv(), cfg, "cpu")


def test_kept_route_kl_logged_and_rollout_key_removed():
    alg = _kept_build(routing="sparse_st")
    for seed in (1, 2):  # a second rollout must still fit the storage
        _rollout(alg, seed)
        out = alg.update()
        assert "_moe_rollout_expert" not in alg.storage.observations.keys()
        assert 0.0 <= out["moe/kept_frac"] <= 1.0
        assert math.isfinite(out["moe/kl_kept"]) and math.isfinite(out["moe/kl_all"])


def test_without_rerouting_kept_kl_is_the_stock_kl():
    # sparse + aux 0: the gate gets no gradient, so no state changes expert.
    alg = _kept_build(routing="sparse", aux=0.0)
    _rollout(alg)
    out = alg.update()
    assert out["moe/kept_frac"] == 1.0 and out["moe/rerouted_frac"] == 0.0
    assert out["moe/kl_kept"] == pytest.approx(out["moe/kl_all"])


def test_schedule_reads_only_the_kept_states(monkeypatch):
    alg = _kept_build(routing="sparse", aux=0.0)
    _rollout(alg)
    real = alg._raw_actor.selected_expert

    def half_rerouted(obs):  # pretend every state with actor[:, 0] < 0 switched expert
        sel = real(obs)
        return torch.where(obs["actor"][:, 0] < 0, 1 - sel, sel)

    monkeypatch.setattr(alg._raw_actor, "selected_expert", half_rerouted)
    out = alg.update()
    assert 0.2 < out["moe/kept_frac"] < 0.8
    assert out["moe/kl_kept"] != pytest.approx(out["moe/kl_all"])


def test_flag_off_keeps_the_stock_schedule_and_logs():
    alg = _build(routing="sparse_st")
    _rollout(alg)
    out = alg.update()
    assert "moe/kl_kept" not in out and "moe/kl_all" in out


# ----------------------------------------------- std projected into its range
def _std_build(project: bool) -> MoePPO:
    torch.manual_seed(0)
    cfg = copy.deepcopy(_cfg())
    cfg["actor"]["distribution_cfg"]["std_range"] = (1e-6, 0.5)
    cfg["algorithm"]["project_std"] = project
    alg = MoePPO.construct_algorithm(_obs(), _FakeEnv(), cfg, "cpu")
    p = alg._raw_actor.distribution.std_param
    with torch.no_grad():  # wheel dims above the cap, as in model_4999
        p.fill_(0.3)
        p[list(WHEELS)] = 1.02
    return alg


def test_std_above_the_cap_is_frozen_without_projection():
    alg = _std_build(project=False)
    _rollout(alg)
    alg.update()
    p = alg._raw_actor.distribution.std_param.detach()
    assert torch.allclose(p[list(WHEELS)], torch.tensor(1.02))  # no gradient through the clamp


def test_projected_std_stays_in_range_and_keeps_learning():
    alg = _std_build(project=True)
    for seed in (1, 2):
        _rollout(alg, seed)
        alg.update()
    p = alg._raw_actor.distribution.std_param.detach()
    assert (p <= 0.5).all() and (p > 0).all()
    legs = [i for i in range(p.numel()) if i not in WHEELS]
    assert not torch.allclose(p[legs], torch.tensor(0.3))  # in-range dims still learn


def test_wheel_std_cap_projects_only_the_wheel_dims_and_they_keep_learning():
    torch.manual_seed(0)
    cfg = copy.deepcopy(_cfg())
    cfg["actor"]["distribution_cfg"]["std_range"] = (1e-6, 0.5)
    cfg["algorithm"]["project_std"] = True
    cfg["algorithm"]["wheel_std_max"] = 0.25
    alg = MoePPO.construct_algorithm(_obs(), _FakeEnv(), cfg, "cpu")
    p = alg._raw_actor.distribution.std_param
    with torch.no_grad():
        p.fill_(0.45)
    after = []
    for seed in (1, 2, 3):
        _rollout(alg, seed)
        alg.update()
        after.append(p.detach().clone())
    wheels, legs = list(WHEELS), [i for i in range(p.numel()) if i not in WHEELS]
    assert (after[-1][wheels] <= 0.25).all() and (after[-1][legs] <= 0.5).all()
    assert not torch.allclose(after[-1][legs], torch.tensor(0.45))  # legs keep their own cap
    assert not torch.equal(after[0][wheels], after[-1][wheels])      # wheel dims below the cap still move


def test_wheel_std_cap_needs_projection():
    cfg = copy.deepcopy(_cfg())
    cfg["algorithm"]["wheel_std_max"] = 0.25
    with pytest.raises(ValueError, match="wheel_std_max"):
        MoePPO.construct_algorithm(_obs(), _FakeEnv(), cfg, "cpu")


def test_leg_std_cap_projects_only_the_leg_dims():
    torch.manual_seed(0)
    cfg = copy.deepcopy(_cfg())
    cfg["actor"]["distribution_cfg"]["std_range"] = (1e-6, 0.5)
    cfg["algorithm"].update(project_std=True, wheel_std_max=0.25, leg_std_max=0.30)
    alg = MoePPO.construct_algorithm(_obs(), _FakeEnv(), cfg, "cpu")
    p = alg._raw_actor.distribution.std_param
    with torch.no_grad():
        p.fill_(0.45)
    _rollout(alg)
    alg.update()
    wheels, legs = list(WHEELS), [i for i in range(p.numel()) if i not in WHEELS]
    assert (p[legs] <= 0.30 + 1e-6).all() and (p[wheels] <= 0.25 + 1e-6).all()


def test_leg_std_cap_needs_projection():
    cfg = copy.deepcopy(_cfg())
    cfg["algorithm"]["leg_std_max"] = 0.3
    with pytest.raises(ValueError, match="leg_std_max"):
        MoePPO.construct_algorithm(_obs(), _FakeEnv(), cfg, "cpu")


# ------------------------------------------------------- mean-action exam envs
def test_mean_action_envs_act_with_the_mean_and_get_zero_advantage():
    alg = _build()
    mask = torch.zeros(N_ENVS, dtype=torch.bool)
    mask[::4] = True
    alg.set_mean_action_envs(lambda: mask)
    alg.train_mode()
    with torch.inference_mode():
        obs = _obs()
        a = alg.act(obs)
        mean = alg.actor.output_mean
        assert torch.allclose(a[mask], mean[mask])            # exam envs: the mean
        assert not torch.allclose(a[~mask], mean[~mask])      # the rest: sampled
        assert torch.allclose(alg.transition.actions_log_prob, alg.actor.get_output_log_prob(a))
    alg.storage.clear()
    _rollout(alg)
    adv = alg.storage.advantages
    assert (adv[:, mask] == 0).all() and (adv[:, ~mask] != 0).any()
    alg.update()  # trains with the zeroed samples


def test_no_mask_leaves_act_and_returns_stock():
    alg = _build()
    alg.set_mean_action_envs(lambda: None)
    _rollout(alg)
    assert (alg.storage.advantages != 0).all()


# ------------------------------------------------------- gate entropy loss
def test_gate_entropy_loss_is_zero_one_hot_and_ln_n_uniform():
    from xterra_loco.mjlab.rl.moe_ppo import gate_entropy_loss

    assert float(gate_entropy_loss(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))) == pytest.approx(0.0, abs=1e-9)
    assert float(gate_entropy_loss(torch.full((4, 2), 0.5))) == pytest.approx(math.log(2))


def test_gate_entropy_coef_must_be_non_negative():
    cfg = copy.deepcopy(_cfg())
    cfg["algorithm"]["moe_gate_entropy_coef"] = -0.1
    with pytest.raises(ValueError):
        MoePPO.construct_algorithm(_obs(), _FakeEnv(), cfg, "cpu")


def _gate_build(coef, seed=0):
    torch.manual_seed(seed)
    cfg = copy.deepcopy(_cfg(routing="sparse", aux=1.0, schedule="fixed"))
    cfg["algorithm"]["moe_gate_entropy_coef"] = coef
    return MoePPO.construct_algorithm(_obs(), _FakeEnv(), cfg, "cpu")


def test_gate_entropy_loss_sharpens_the_gate_and_keeps_both_experts():
    # sparse top-1: the PPO loss sends no gradient to the gate, so only the two
    # gate losses move it. A gate at EXACTLY 50/50 is the entropy maximum, a
    # stationary point; from the default init (near, not at, uniform) it moves.
    out = {}
    for coef in (0.0, 1.0):
        alg = _gate_build(coef)
        for s in range(1, 16):
            torch.manual_seed(100 + s)
            _rollout(alg, seed=s)
            d = alg.update()
        out[coef] = d
    assert out[1.0]["moe/gate_entropy"] < out[0.0]["moe/gate_entropy"] - 0.05  # decisive per state
    assert "moe/gate_entropy_loss" in out[1.0] and "moe/gate_entropy_loss" not in out[0.0]
    for i in (0, 1):  # no collapse: both experts still carry real traffic
        assert out[1.0][f"moe/route_frac_{i}"] > 0.2


def test_gate_entropy_loss_off_is_the_stock_update():
    a, b = _gate_build(0.0), _build(seed=0, routing="sparse", aux=1.0, schedule="fixed")
    torch.manual_seed(7)
    _rollout(a)
    da = a.update()
    torch.manual_seed(7)
    _rollout(b)
    db = b.update()
    assert _same(_snap(a.actor), _snap(b.actor))
    assert da["moe/aux"] == db["moe/aux"]
