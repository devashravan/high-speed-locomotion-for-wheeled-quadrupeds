"""Function-preserving widening of a MoE checkpoint to a longer actor history
(rl/history_widen.py, XTerraMoeHistoryRunner) and the 12-frame task."""

from __future__ import annotations

import copy
from dataclasses import asdict

import pytest
import torch
from tensordict import TensorDict

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_sprint import _norm
from xterra_loco.mjlab.rl.history_widen import (
    checkpoint_history,
    estimator_column_map,
    history_column_map,
    widen_actor_state_dict,
    widen_moe_checkpoint,
)
from xterra_loco.mjlab.rl.moe import MoeActor
from xterra_loco.mjlab.rl.velocity_estimator import ACTOR_TERMS, ONE_STEP_WIDTH, actor_layout

NOSLOPE = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotSpecNoSlopeBlendXml-Dhav1w-Phase1"
H12 = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotSpecNoSlopeH12BlendXml-Dhav1w-Phase1"
A = 16
DIST = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar", "std_range": (1e-6, 4.0)}


def _stack(x_old: torch.Tensor, old: int, new: int, seed: int = 1) -> torch.Tensor:
    """A ``new``-frame term-major vector whose newest ``old`` frames are ``x_old``
    and whose added (older) frames are random, built term by term."""
    g = torch.Generator().manual_seed(seed)
    parts, off = [], 0
    for _name, dim in ACTOR_TERMS:
        block = x_old[:, off: off + dim * old]
        parts += [torch.randn(x_old.shape[0], dim * (new - old), generator=g) * 3.0, block]
        off += dim * old
    return torch.cat(parts, dim=1)


def _obs(width: int, b: int = 64, seed: int = 0) -> TensorDict:
    g = torch.Generator().manual_seed(seed)
    return TensorDict({"actor": torch.randn(b, width, generator=g), "critic": torch.randn(b, 414, generator=g),
                       "estimator_target": torch.randn(b, 3, generator=g)}, batch_size=[b])


def _actor(hist: int, routing: str, estimator: bool, normalize: bool, seed: int = 0) -> MoeActor:
    torch.manual_seed(seed)
    m = MoeActor(_obs(hist * ONE_STEP_WIDTH), {"actor": ["actor"], "critic": ["critic"]}, "actor", A,
                 obs_normalization=normalize, distribution_cfg=dict(DIST), num_experts=2, routing=routing,
                 speed_obs_index=(hist - 1) * 3, estimator_hidden_dims=(64, 32) if estimator else None)
    if normalize:  # non-trivial statistics, as after training
        n = m.obs_normalizer
        n._mean.uniform_(-1.0, 1.0)
        n._std.uniform_(0.5, 2.0)
        n._var.copy_(n._std ** 2)
    return m.eval()


# ------------------------------------------------------------------ column maps
@pytest.mark.parametrize("old,new", [(6, 12), (6, 6), (4, 9)])
def test_column_map_puts_the_old_history_in_the_newest_frames(old, new):
    x_old = torch.randn(8, old * ONE_STEP_WIDTH)
    x_new = _stack(x_old, old, new)
    dest, src = history_column_map(old, new)
    assert torch.equal(x_new[:, dest], x_old)
    assert torch.equal(src[dest], torch.arange(old * ONE_STEP_WIDTH))  # mapped columns keep their own stats
    added = torch.ones(new * ONE_STEP_WIDTH, dtype=torch.bool)
    added[dest] = False
    assert int(added.sum()) == (new - old) * ONE_STEP_WIDTH


def test_estimator_map_follows_the_command_free_columns():
    old_cols = [c for a, b in actor_layout(6 * ONE_STEP_WIDTH)[0] for c in range(a, b)]
    new_cols = [c for a, b in actor_layout(12 * ONE_STEP_WIDTH)[0] for c in range(a, b)]
    dest, src = history_column_map(6, 12)
    est_dest, est_src = estimator_column_map(6, 12)
    assert [new_cols[int(k)] for k in est_dest] == [int(dest[c]) for c in old_cols]
    assert [old_cols[int(k)] for k in est_src] == [int(src[c]) for c in new_cols]


def test_history_can_only_grow():
    with pytest.raises(ValueError):
        history_column_map(12, 6)


# ------------------------------------------------------------------ policy preserved
@pytest.mark.parametrize("routing", ["dense", "sparse_st"])
@pytest.mark.parametrize("estimator", [True, False])
@pytest.mark.parametrize("normalize", [True, False])
def test_widened_actor_is_exactly_the_donor_policy(routing, estimator, normalize):
    old, new = _actor(6, routing, estimator, normalize), _actor(12, routing, estimator, normalize, seed=1)
    assert checkpoint_history(old.state_dict()) == 6
    sd, widened = widen_actor_state_dict(old.state_dict(), 6, 12)
    new.load_state_dict(sd, strict=True)
    assert checkpoint_history(new.state_dict()) == 12
    x6 = _obs(6 * ONE_STEP_WIDTH)
    x12 = x6.clone()
    x12["actor"] = _stack(x6["actor"], 6, 12)
    with torch.no_grad():
        assert torch.allclose(new(x12), old(x6), atol=1e-5)
        assert torch.allclose(new.gate_probs(x12), old.gate_probs(x6), atol=1e-6)
        if estimator:
            assert torch.allclose(new.estimate(x12["actor"]), old.estimate(x6["actor"]), atol=1e-5)
        jit_old, jit_new = torch.jit.script(old.as_jit()), torch.jit.script(new.as_jit())
        assert torch.allclose(jit_new(x12["actor"]), jit_old(x6["actor"]), atol=1e-5)
    assert torch.equal(new.distribution.std_param, old.distribution.std_param)
    expect = {"mlp.gate.0.weight", "mlp.experts.0.0.weight", "mlp.experts.1.0.weight"}
    assert set(widened) == expect | ({"estimator.0.weight"} if estimator else set())


def test_added_columns_start_at_zero_and_receive_gradient():
    old, new = _actor(6, "dense", True, False), _actor(12, "dense", True, False, seed=1)
    sd, _ = widen_actor_state_dict(old.state_dict(), 6, 12)
    new.load_state_dict(sd)
    dest, _ = history_column_map(6, 12)
    added = torch.ones(12 * ONE_STEP_WIDTH, dtype=torch.bool)
    added[dest] = False
    w = new.mlp.experts[0][0].weight
    assert torch.count_nonzero(w[:, : 12 * ONE_STEP_WIDTH][:, added]) == 0
    new.train()
    new(_obs(12 * ONE_STEP_WIDTH)).pow(2).sum().backward()
    assert w.grad[:, : 12 * ONE_STEP_WIDTH][:, added].abs().sum() > 0


# ------------------------------------------------------------------ optimizer moments
def _params(actor, opt):
    names = {id(p): n for n, p in actor.named_parameters()}
    return [(names.get(id(p)), tuple(p.shape)) for g in opt.param_groups for p in g["params"]]


def test_optimizer_moments_follow_the_weights():
    old, new = _actor(6, "dense", True, False).train(), _actor(12, "dense", True, False, seed=1).train()
    critic = torch.nn.Linear(4, 1)
    opt_old = torch.optim.Adam(list(old.parameters()) + list(critic.parameters()), lr=1e-3)
    (old(_obs(6 * ONE_STEP_WIDTH)).pow(2).sum() + critic(torch.randn(3, 4)).sum()).backward()
    opt_old.step()
    est_old = torch.optim.Adam(old.estimator.parameters(), lr=1e-3)  # its own supervised Adam (MoeRoutePPO)
    old.estimate(_obs(6 * ONE_STEP_WIDTH)["actor"]).pow(2).mean().backward()
    est_old.step()
    ckpt = {"actor_state_dict": old.state_dict(), "optimizer_state_dict": opt_old.state_dict(),
            "estimator_optimizer_state_dict": est_old.state_dict(), "iter": 7}
    opt_new = torch.optim.Adam(list(new.parameters()) + list(critic.parameters()), lr=1e-3)
    est_new = torch.optim.Adam(new.estimator.parameters(), lr=1e-3)
    out = widen_moe_checkpoint(ckpt, 12, {k: tuple(v.shape) for k, v in new.state_dict().items()},
                               _params(new, opt_new), _params(new, est_new))
    assert out["iter"] == 7 and out["xt_history_widened"]["from"] == 6
    new.load_state_dict(out["actor_state_dict"])
    opt_new.load_state_dict(out["optimizer_state_dict"])
    est_new.load_state_dict(out["estimator_optimizer_state_dict"])
    dest, src = history_column_map(6, 12)
    W6, W12 = 6 * ONE_STEP_WIDTH, 12 * ONE_STEP_WIDTH
    added = torch.ones(W12, dtype=torch.bool)
    added[dest] = False
    p_old, p_new = old.mlp.gate[0].weight, new.mlp.gate[0].weight
    for name in ("exp_avg", "exp_avg_sq"):
        m_old, m_new = opt_old.state[p_old][name], opt_new.state[p_new][name]
        assert torch.equal(m_new[:, dest], m_old[:, :W6])
        assert torch.equal(m_new[:, W12:], m_old[:, W6:])  # v_hat columns
    m_new, v_old, v_new = opt_new.state[p_new]["exp_avg"], opt_old.state[p_old]["exp_avg_sq"], opt_new.state[p_new]["exp_avg_sq"]
    assert m_new[:, :W12][:, added].count_nonzero() == 0  # no momentum direction for the added frames
    assert torch.equal(v_new[:, :W12][:, added], v_old[:, src[added]])  # step size of the same component
    e_old, e_new = old.estimator[0].weight, new.estimator[0].weight
    est_dest, est_src = estimator_column_map(6, 12)
    assert torch.equal(est_new.state[e_new]["exp_avg_sq"], est_old.state[e_old]["exp_avg_sq"][:, est_src])
    assert torch.equal(est_new.state[e_new]["exp_avg"][:, est_dest], est_old.state[e_old]["exp_avg"])
    assert est_new.state[e_new]["exp_avg"].count_nonzero() == est_old.state[e_old]["exp_avg"].count_nonzero()
    q_old, q_new = old.mlp.experts[0][2].weight, new.mlp.experts[0][2].weight  # deeper layer: unchanged
    assert torch.equal(opt_new.state[q_new]["exp_avg"], opt_old.state[q_old]["exp_avg"])
    opt_new.zero_grad()
    new(_obs(12 * ONE_STEP_WIDTH)).pow(2).sum().backward()
    opt_new.step()  # moments and parameters agree in shape
    new.estimate(_obs(12 * ONE_STEP_WIDTH)["actor"]).pow(2).mean().backward()
    est_new.step()


def test_a_checkpoint_that_does_not_fit_is_refused():
    old, new = _actor(6, "dense", True, False), _actor(12, "dense", False, False)
    with pytest.raises(ValueError):  # estimator in the checkpoint, none in the new actor
        widen_moe_checkpoint({"actor_state_dict": old.state_dict()}, 12,
                             {k: tuple(v.shape) for k, v in new.state_dict().items()})
    with pytest.raises(KeyError):
        checkpoint_history({"mlp.0.weight": torch.zeros(4, 360)})


# ------------------------------------------------------------------ task configs
def test_h12_task_changes_only_the_actor_history_and_the_speed_column():
    for play in (False, True):
        env, ref = load_env_cfg(H12, play=play), load_env_cfg(NOSLOPE, play=play)
        assert (env.observations["actor"].history_length, ref.observations["actor"].history_length) == (12, 6)
        a, b = copy.copy(env.observations["actor"]), copy.copy(ref.observations["actor"])
        a.history_length = b.history_length = 0
        assert _norm(a) == _norm(b)
        e, r = copy.copy(env), copy.copy(ref)
        e.observations = {k: v for k, v in env.observations.items() if k != "actor"}
        r.observations = {k: v for k, v in ref.observations.items() if k != "actor"}
        assert _norm(e) == _norm(r)
    cfg, ref = load_rl_cfg(H12), load_rl_cfg(NOSLOPE)
    assert (cfg.actor.speed_obs_index, ref.actor.speed_obs_index) == (33, 15)
    cfg.actor.speed_obs_index = ref.actor.speed_obs_index
    assert _norm(cfg) == _norm(ref)
    runner = load_runner_cls(H12)
    assert runner.__name__ == "Dhav1wMoeHistoryRunner" and runner.widen_from == 6


# ------------------------------------------------------------------ real runners
def _runner(task, log_dir, n=4):
    env_cfg = load_env_cfg(task)
    env_cfg.scene.num_envs = n
    agent = load_rl_cfg(task)
    agent.num_steps_per_env = 4
    agent.logger = "tensorboard"
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device="cpu"), clip_actions=agent.clip_actions)
    return load_runner_cls(task)(env, asdict(agent), str(log_dir), "cpu")


def test_runner_resumes_a_6_frame_checkpoint_onto_12_frames(tmp_path):
    r6 = _runner(NOSLOPE, tmp_path / "h6")
    u6 = r6.env.unwrapped
    u6._xt_speed_cap_x, u6._xt_speed_best_cap_x = 4.2, 4.3
    r6.current_learning_iteration = 123
    path = tmp_path / "h6" / "model_123.pt"
    r6.save(str(path))
    jit6 = torch.jit.script(r6.alg.get_policy().as_jit()).eval()
    r6.env.close()

    r12 = _runner(H12, tmp_path / "h12")
    assert r12.alg.get_policy().obs_dim == 12 * ONE_STEP_WIDTH
    r12.load(str(path))  # a --resume
    assert (tmp_path / "h12" / "widened_model_123_h12.pt").is_file()
    assert r12.current_learning_iteration == 123
    u12 = r12.env.unwrapped
    assert (u12._xt_speed_cap_x, u12._xt_speed_best_cap_x) == (4.2, 4.3)
    x12 = r12.env.get_observations()["actor"]
    dest, _ = history_column_map(6, 12)
    jit12 = torch.jit.script(r12.alg.get_policy().as_jit()).eval()
    with torch.no_grad():
        assert torch.allclose(jit12(x12), jit6(x12[:, dest]), atol=1e-5)
    r12.widen_from = 5
    with pytest.raises(SystemExit):
        r12.load(str(path))
    r12.env.close()
