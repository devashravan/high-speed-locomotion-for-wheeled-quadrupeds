"""Gait-phase estimator in the MoE actor (rl/moe.py ``phase_hidden_dims``), its
target (mdp.gait_phase_target), the 12 -> 30-frame widening that adds it
(rl/history_widen.py) and the RsiImitH30Phase task."""

from __future__ import annotations

from dataclasses import asdict

import pytest
import torch
from tensordict import TensorDict

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_history_widen import _stack
from xterra_loco.mjlab.rl.history_widen import (
    checkpoint_has_phase,
    checkpoint_history,
    history_column_map,
    widen_moe_checkpoint,
)
from xterra_loco.mjlab.rl.moe import PHASE_OUTPUT_DIM, MoeActor
from xterra_loco.mjlab.rl.velocity_estimator import ESTIMATOR_OUTPUT_DIM, ONE_STEP_WIDTH

RSI_IMIT = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiImitH12BlendXml-Dhav1w-Phase1"
H30_PHASE = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiImitH30PhaseBlendXml-Dhav1w-Phase1"
A = 16
DIST = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar", "std_range": (1e-6, 4.0)}


def _obs(width: int, b: int = 64, seed: int = 0) -> TensorDict:
    g = torch.Generator().manual_seed(seed)
    return TensorDict({"actor": torch.randn(b, width, generator=g), "critic": torch.randn(b, 414, generator=g),
                       "estimator_target": torch.randn(b, 3, generator=g),
                       "phase_target": torch.rand(b, PHASE_OUTPUT_DIM, generator=g)}, batch_size=[b])


def _actor(hist: int, phase: bool, seed: int = 0) -> MoeActor:
    torch.manual_seed(seed)
    return MoeActor(_obs(hist * ONE_STEP_WIDTH), {"actor": ["actor"], "critic": ["critic"]}, "actor", A,
                    distribution_cfg=dict(DIST), num_experts=2, routing="dense",
                    speed_obs_index=(hist - 1) * 3, estimator_hidden_dims=(64, 32),
                    phase_hidden_dims=(64, 32) if phase else None).eval()


def _params(actor, opt):
    names = {id(p): n for n, p in actor.named_parameters()}
    return [(names.get(id(p)), tuple(p.shape)) for g in opt.param_groups for p in g["params"]]


# ------------------------------------------------------------------ the model
def test_phase_estimate_enters_the_head_detached():
    m = _actor(30, phase=True).train()
    W = 30 * ONE_STEP_WIDTH
    assert m.mlp.gate[0].weight.shape[1] == W + ESTIMATOR_OUTPUT_DIM + PHASE_OUTPUT_DIM
    assert checkpoint_history(m.state_dict()) == 30 and checkpoint_has_phase(m.state_dict())
    obs = _obs(W)
    m(obs).pow(2).sum().backward()  # the PPO side
    assert all(p.grad is None for p in m.phase_estimator.parameters())
    m.zero_grad()
    m.phase_loss(obs).backward()  # its own supervised loss
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.phase_estimator.parameters())
    assert all(p.grad is None for p in m.mlp.parameters())


def test_phase_estimator_reads_only_the_command_free_history():
    m = _actor(30, phase=True)
    x = _obs(30 * ONE_STEP_WIDTH)["actor"]
    y = x.clone()
    cmd = torch.zeros(x.shape[1], dtype=torch.bool)
    cmd[: 3 * 30] = True  # command term (first)
    cmd[-3 * 30:] = True  # pose command term (last)
    y[:, cmd] += 5.0
    with torch.no_grad():
        assert torch.equal(m.estimate_phase(x), m.estimate_phase(y))


def test_jit_export_matches_the_training_mean():
    m = _actor(30, phase=True)
    x = _obs(30 * ONE_STEP_WIDTH)
    jit = torch.jit.script(m.as_jit()).eval()
    with torch.no_grad():
        assert torch.allclose(jit(x["actor"]), m(x), atol=1e-5)


# ------------------------------------------------------------------ widening 12 -> 30 + phase
def _widened(old: MoeActor, new: MoeActor, opt_old=None, opt_new=None):
    ckpt = {"actor_state_dict": old.state_dict(), "iter": 3}
    if opt_old is not None:
        ckpt["optimizer_state_dict"] = opt_old.state_dict()
    return widen_moe_checkpoint(ckpt, 30, {k: tuple(v.shape) for k, v in new.state_dict().items()},
                                _params(new, opt_new) if opt_new is not None else None,
                                fresh_actor_sd=new.state_dict())


def test_widened_actor_with_a_new_phase_head_is_exactly_the_donor_policy():
    old, new = _actor(12, phase=False), _actor(30, phase=True, seed=1)
    fresh_phase = {k: v.clone() for k, v in new.state_dict().items() if k.startswith("phase_estimator.")}
    out = _widened(old, new)
    new.load_state_dict(out["actor_state_dict"], strict=True)
    assert out["xt_history_widened"]["phase_added"] == sorted(fresh_phase)
    for k, v in fresh_phase.items():  # fresh init kept
        assert torch.equal(new.state_dict()[k], v)
    x12 = _obs(12 * ONE_STEP_WIDTH)
    x30 = x12.clone()
    x30["actor"] = _stack(x12["actor"], 12, 30)
    with torch.no_grad():
        assert torch.allclose(new(x30), old(x12), atol=1e-5)
        assert torch.allclose(new.gate_probs(x30), old.gate_probs(x12), atol=1e-6)
        assert torch.allclose(new.estimate(x30["actor"]), old.estimate(x12["actor"]), atol=1e-5)
        jit_old, jit_new = torch.jit.script(old.as_jit()), torch.jit.script(new.as_jit())
        assert torch.allclose(jit_new(x30["actor"]), jit_old(x12["actor"]), atol=1e-5)
    W = 30 * ONE_STEP_WIDTH
    for w in (new.mlp.gate[0].weight, new.mlp.experts[0][0].weight, new.mlp.experts[1][0].weight):
        assert torch.count_nonzero(w[:, W + ESTIMATOR_OUTPUT_DIM:]) == 0  # phase columns at zero
    new.train()
    new(_obs(W)).pow(2).sum().backward()
    assert new.mlp.experts[0][0].weight.grad[:, W + ESTIMATOR_OUTPUT_DIM:].abs().sum() > 0  # and they learn


def test_optimizer_gains_the_phase_parameters_with_empty_state():
    old, new = _actor(12, phase=False).train(), _actor(30, phase=True, seed=1).train()
    critic = torch.nn.Linear(4, 1)
    opt_old = torch.optim.Adam(list(old.parameters()) + list(critic.parameters()), lr=1e-3)
    (old(_obs(12 * ONE_STEP_WIDTH)).pow(2).sum() + critic(torch.randn(3, 4)).sum()).backward()
    opt_old.step()
    opt_new = torch.optim.Adam(list(new.parameters()) + list(critic.parameters()), lr=1e-3)
    out = _widened(old, new, opt_old, opt_new)
    new.load_state_dict(out["actor_state_dict"])
    opt_new.load_state_dict(out["optimizer_state_dict"])
    for p in new.phase_estimator.parameters():
        assert p not in opt_new.state or not opt_new.state[p]
    q_old, q_new = old.mlp.experts[0][2].weight, new.mlp.experts[0][2].weight  # deeper layer: unchanged
    assert torch.equal(opt_new.state[q_new]["exp_avg_sq"], opt_old.state[q_old]["exp_avg_sq"])
    assert torch.equal(opt_new.state[critic.weight]["exp_avg"], opt_old.state[critic.weight]["exp_avg"])
    W12, W30 = 12 * ONE_STEP_WIDTH, 30 * ONE_STEP_WIDTH
    g_old, g_new = opt_old.state[old.mlp.gate[0].weight], opt_new.state[new.mlp.gate[0].weight]
    tail = slice(W30 + ESTIMATOR_OUTPUT_DIM, None)
    assert g_new["exp_avg"][:, tail].count_nonzero() == 0
    v_hat_sq = g_old["exp_avg_sq"][:, W12:]  # the velocity-estimate columns' second moment
    assert torch.allclose(g_new["exp_avg_sq"][:, tail], v_hat_sq.mean(dim=1, keepdim=True).expand(-1, PHASE_OUTPUT_DIM))
    dest, _ = history_column_map(12, 30)
    assert torch.equal(g_new["exp_avg"][:, dest], g_old["exp_avg"][:, :W12])
    opt_new.zero_grad()
    new(_obs(W30)).pow(2).sum().backward()
    opt_new.step()  # moments and parameters agree in shape


def test_a_phase_head_cannot_be_added_without_its_fresh_weights():
    old, new = _actor(12, phase=False), _actor(30, phase=True, seed=1)
    with pytest.raises(ValueError, match="fresh_actor_sd"):
        widen_moe_checkpoint({"actor_state_dict": old.state_dict()}, 30,
                             {k: tuple(v.shape) for k, v in new.state_dict().items()})


# ------------------------------------------------------------------ the task
def _runner(task, log_dir, n=4):
    env_cfg = load_env_cfg(task)
    env_cfg.scene.num_envs = n
    agent = load_rl_cfg(task)
    agent.num_steps_per_env = 4
    agent.logger = "tensorboard"
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device="cpu"), clip_actions=agent.clip_actions)
    return load_runner_cls(task)(env, asdict(agent), str(log_dir), "cpu")


def test_h30_phase_task_changes_only_the_history_the_target_and_the_actor():
    base, new = load_env_cfg(RSI_IMIT), load_env_cfg(H30_PHASE)
    assert base.observations["actor"].history_length == 12
    assert new.observations["actor"].history_length == 30
    assert set(new.observations) - set(base.observations) == {"phase_target"}
    assert list(new.observations["actor"].terms) == list(base.observations["actor"].terms)
    assert new.rewards.keys() == base.rewards.keys() and new.commands.keys() == base.commands.keys()
    rl_base, rl_new = load_rl_cfg(RSI_IMIT), load_rl_cfg(H30_PHASE)
    assert rl_new.actor.speed_obs_index == 29 * 3
    assert rl_new.actor.phase_hidden_dims == rl_new.actor.estimator_hidden_dims
    assert rl_base.actor.phase_hidden_dims is None
    assert rl_new.obs_groups == rl_base.obs_groups  # nothing new reaches the actor or critic


def test_runner_resumes_a_12_frame_rsi_imit_checkpoint_onto_the_phase_task(tmp_path):
    r12 = _runner(RSI_IMIT, tmp_path / "h12")
    r12.current_learning_iteration = 77
    path = tmp_path / "h12" / "model_77.pt"
    r12.save(str(path))
    jit12 = torch.jit.script(r12.alg.get_policy().as_jit()).eval()
    r12.env.close()

    r30 = _runner(H30_PHASE, tmp_path / "h30")
    actor = r30.alg.get_policy()
    assert actor.obs_dim == 30 * ONE_STEP_WIDTH and actor.phase_estimator is not None
    r30.load(str(path))  # a --resume
    assert r30.current_learning_iteration == 77
    obs = r30.env.get_observations()
    tgt = obs["phase_target"]
    assert tgt.shape[1] == PHASE_OUTPUT_DIM and float(tgt.min()) >= 0.0 and float(tgt.max()) <= 1.0
    dest, _ = history_column_map(12, 30)
    jit30 = torch.jit.script(r30.alg.get_policy().as_jit()).eval()
    with torch.no_grad():
        assert torch.allclose(jit30(obs["actor"]), jit12(obs["actor"][:, dest]), atol=1e-5)
    r30.learn(num_learning_iterations=1)  # PPO + both estimators update on the widened network
    assert r30.alg.phase_optimizer.state  # its Adam has stepped
    r30.save(str(tmp_path / "h30" / "model_78.pt"))
    assert (tmp_path / "h30" / "model_78_jit.pt").is_file()
    ckpt = torch.load(tmp_path / "h30" / "model_78.pt", map_location="cpu", weights_only=False)
    assert "phase_optimizer_state_dict" in ckpt and checkpoint_has_phase(ckpt["actor_state_dict"])
    r30.load(str(tmp_path / "h30" / "model_78.pt"))  # a 30-frame phase checkpoint loads as is
    r30.env.close()


H12_PHASE = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiImitH12PhaseBlendXml-Dhav1w-Phase1"


def test_h12_phase_task_changes_only_the_target_and_the_actor_network():
    base, new = load_env_cfg(RSI_IMIT), load_env_cfg(H12_PHASE)
    assert new.observations["actor"].history_length == base.observations["actor"].history_length == 12
    assert set(new.observations) - set(base.observations) == {"phase_target"}
    assert list(new.observations["actor"].terms) == list(base.observations["actor"].terms)
    assert new.rewards.keys() == base.rewards.keys() and new.commands.keys() == base.commands.keys()
    rl_base, rl_new = load_rl_cfg(RSI_IMIT), load_rl_cfg(H12_PHASE)
    assert rl_new.actor.speed_obs_index == rl_base.actor.speed_obs_index == 11 * 3
    assert rl_new.actor.phase_hidden_dims == rl_new.actor.estimator_hidden_dims
    assert rl_new.obs_groups == rl_base.obs_groups  # nothing new reaches the actor or critic


def test_runner_resumes_an_rsi_imit_checkpoint_onto_the_h12_phase_task(tmp_path):
    r12 = _runner(RSI_IMIT, tmp_path / "base")
    r12.current_learning_iteration = 77
    path = tmp_path / "base" / "model_77.pt"
    r12.save(str(path))
    jit12 = torch.jit.script(r12.alg.get_policy().as_jit()).eval()
    r12.env.close()

    rp = _runner(H12_PHASE, tmp_path / "phase")
    actor = rp.alg.get_policy()
    assert actor.obs_dim == 12 * ONE_STEP_WIDTH and actor.phase_estimator is not None
    rp.load(str(path))  # a --resume: same history, phase head added
    assert rp.current_learning_iteration == 77
    obs = rp.env.get_observations()
    assert obs["phase_target"].shape[1] == PHASE_OUTPUT_DIM
    jitp = torch.jit.script(rp.alg.get_policy().as_jit()).eval()
    with torch.no_grad():
        assert torch.allclose(jitp(obs["actor"]), jit12(obs["actor"]), atol=1e-5)
    rp.learn(num_learning_iterations=1)
    assert rp.alg.phase_optimizer.state
    rp.save(str(tmp_path / "phase" / "model_78.pt"))
    ckpt = torch.load(tmp_path / "phase" / "model_78.pt", map_location="cpu", weights_only=False)
    assert "phase_optimizer_state_dict" in ckpt and checkpoint_has_phase(ckpt["actor_state_dict"])
    rp.load(str(tmp_path / "phase" / "model_78.pt"))  # a phase checkpoint loads as is
    rp.env.close()
