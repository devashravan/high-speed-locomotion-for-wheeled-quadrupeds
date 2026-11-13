"""MoeRoutePPO (speed-supervised gate, one-shot expert copy, mirror
loss), the SprintTrotLean task, and the mirror maps against the real robot.

    pytest tests/test_moe_route.py -q
"""

from __future__ import annotations

import copy
import dataclasses
import math

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from test_moe_ppo import N_ENVS, T, _cfg, _FakeEnv, _obs, _same, _snap
from test_sprint import _norm
from xterra_loco.mjlab.rl.moe_ppo import MoePPO
from xterra_loco.mjlab.rl.moe_route_ppo import MoeRoutePPO, route_coef, route_label
from xterra_loco.mjlab.rl.velocity_estimator import mirror_maps

STRAIGHT = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStraightXml-Dhav1w-Phase1"
LEAN = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotLeanXml-Dhav1w-Phase1"
REMOVED = ("riser_push", "pair_double_lift", "wheel_overspeed", "base_height",
           "track_avg_lin_vel_xy", "stance_symmetry", "hip_symmetry_avg")


# ------------------------------------------------------------------ helpers
def _o(seed):
    """Obs with a true-velocity label spread over 0-6 m/s."""
    x = _obs(seed=seed)
    g = torch.Generator().manual_seed(seed + 1000)
    v = torch.zeros(N_ENVS, 3)
    v[:, 0] = torch.rand(N_ENVS, generator=g) * 6.0
    x["estimator_target"] = v
    x["actor"][:, 15] = v[:, 0]  # the newest commanded vx tracks the true speed: the split is learnable
    return x


def _route_cfg(schedule="adaptive", **alg_kw) -> dict:
    cfg = _cfg(routing="sparse_st", aux=0.0, schedule=schedule)
    cfg["actor"]["estimator_hidden_dims"] = (32, 16)
    cfg["algorithm"]["class_name"] = "xterra_loco.mjlab.rl.moe_route_ppo:MoeRoutePPO"
    cfg["algorithm"].update(alg_kw)
    return cfg


def _build(seed=0, cls=MoeRoutePPO, **alg_kw):
    torch.manual_seed(seed)
    cfg = _route_cfg(**alg_kw) if cls is MoeRoutePPO else _plain_cfg()
    return cls.construct_algorithm(_o(0), _FakeEnv(), copy.deepcopy(cfg), "cpu")


def _plain_cfg() -> dict:
    cfg = _cfg(routing="sparse_st", aux=0.0)
    cfg["actor"]["estimator_hidden_dims"] = (32, 16)
    return cfg


def _zero_adv(alg):
    with torch.inference_mode():
        alg.storage.advantages[:] = 0.0  # no surrogate gradient


def _rollout(alg, seed=1):
    alg.train_mode()
    g = torch.Generator().manual_seed(seed)
    obs = _o(seed)
    with torch.inference_mode():
        for t in range(T):
            alg.act(obs)
            obs = _o(seed * 100 + t)
            alg.process_env_step(obs, torch.randn(N_ENVS, generator=g), torch.zeros(N_ENVS), {})
        alg.compute_returns(obs)


# ------------------------------------------------------------------ label / schedule
def test_route_label_and_coef_values():
    y = route_label(torch.tensor([0.0, 3.0, 3.8, -3.8, 4.6, -6.0]), 3.8, 0.2)
    assert y.tolist() == pytest.approx([0.0, 0.018, 0.5, 0.5, 0.982, 1.0], abs=2e-3)
    assert route_coef(0, 0.5, 0.05, 1500) == pytest.approx(0.5)
    assert route_coef(750, 0.5, 0.05, 1500) == pytest.approx(0.275)
    assert route_coef(1500, 0.5, 0.05, 1500) == pytest.approx(0.05)
    assert route_coef(9999, 0.5, 0.05, 1500) == pytest.approx(0.05)
    assert route_coef(3, 0.5, 0.05, 0) == pytest.approx(0.05)


def test_bad_route_config_raises():
    with pytest.raises(ValueError):
        _build(route_width=0.0)
    with pytest.raises(ValueError):
        _build(route_high_expert=2)
    with pytest.raises(ValueError):
        _build(symmetry_coef=-1.0)
    cfg = _route_cfg()
    del cfg["actor"]["estimator_hidden_dims"]  # no true-velocity group
    with pytest.raises(ValueError):
        MoeRoutePPO.construct_algorithm(_obs(), _FakeEnv(), cfg, "cpu")


# ------------------------------------------------------------------ routing loss
def test_routing_loss_moves_the_gate_to_the_speed_split_and_spares_the_experts():
    # Fixed LR: the adaptive schedule reads the KL of re-routed states and drops.
    a = _build(seed=2, schedule="fixed", route_coef_start=5.0, route_coef_end=5.0, upcycle_from=None)
    # Freeze everything PPO would move so only the routing loss acts on the gate.
    a.entropy_coef = 0.0
    logs = []
    for it in range(40):
        _rollout(a, seed=10 + it)
        _zero_adv(a)
        experts = _snap(a._raw_actor.mlp.experts)
        logs.append(a.update())
        assert _same(experts, _snap(a._raw_actor.mlp.experts))  # gate-only loss
    assert logs[-1]["moe/route_loss"] < logs[0]["moe/route_loss"]
    assert logs[-1]["moe/route_acc"] > max(0.65, logs[0]["moe/route_acc"])
    assert logs[-1]["moe/route_p_high_fast"] > logs[-1]["moe/route_p_high_slow"] + 0.3
    assert logs[-1]["moe/route_coef"] == pytest.approx(5.0)


def test_route_loss_is_logged_but_not_applied_at_zero_weight():
    a = _build(seed=4, route_coef_start=0.0, route_coef_end=0.0, upcycle_from=None)
    _rollout(a, seed=3)
    _zero_adv(a)
    a.entropy_coef = 0.0
    gate = _snap(a._raw_actor.mlp.gate)
    log = a.update()
    assert _same(gate, _snap(a._raw_actor.mlp.gate))
    assert math.isfinite(log["moe/route_loss"]) and log["moe/route_coef"] == 0.0


# ------------------------------------------------------------------ upcycle
def test_upcycle_runs_once_on_a_pre_route_checkpoint_and_keeps_the_deployed_policy():
    donor = _build(seed=5, cls=MoePPO)
    _rollout(donor, seed=6)
    donor.update()  # optimizer state for every parameter
    saved = copy.deepcopy(donor.save())
    x = _o(77)
    e0_out = donor._raw_actor.mlp.experts[0](donor._raw_actor.get_latent(x)).detach()

    a = _build(seed=9, upcycle_from=0)
    a.load(copy.deepcopy(saved), None, True)
    e = a._raw_actor.mlp.experts
    for p0, p1 in zip(e[0].parameters(), e[1].parameters()):
        assert torch.equal(p0, p1)
    lat = a._raw_actor.get_latent(x)
    torch.testing.assert_close(e[0](lat), e0_out)
    torch.testing.assert_close(e[1](lat), e0_out)  # either route gives expert 0's action
    for p in (*e[1].parameters(), *a._raw_actor.mlp.gate.parameters()):
        assert p not in a.optimizer.state  # fresh Adam moments
    assert all(p in a.optimizer.state for p in e[0].parameters())
    # The exported policy equals the donor's expert 0 whatever the gate says.
    jit = a._raw_actor.as_jit()
    torch.testing.assert_close(jit(x["actor"]), a._raw_actor.distribution.as_deterministic_output_module()(e0_out))

    # A checkpoint written by this algorithm carries the flag: no second copy.
    _rollout(a, seed=8)
    a.update()
    saved2 = copy.deepcopy(a.save())
    assert saved2["moe_route_state"] == {"iter": 1}
    b = _build(seed=12, upcycle_from=0)
    b.load(copy.deepcopy(saved2), None, True)
    assert b._route_iter == 1
    eb = b._raw_actor.mlp.experts
    assert not all(torch.equal(p0, p1) for p0, p1 in zip(eb[0].parameters(), eb[1].parameters()))


def test_upcycle_off_leaves_the_experts_alone():
    donor = _build(seed=5, cls=MoePPO)
    saved = copy.deepcopy(donor.save())
    a = _build(seed=9, upcycle_from=None)
    a.load(copy.deepcopy(saved), None, True)
    e = a._raw_actor.mlp.experts
    assert not all(torch.equal(p0, p1) for p0, p1 in zip(e[0].parameters(), e[1].parameters()))


# ------------------------------------------------------------------ mirror
def test_mirror_maps_are_involutions():
    oi, os_, ai, as_ = mirror_maps(360)
    x, a = torch.randn(5, 360), torch.randn(5, 16)
    xm = x.index_select(-1, oi) * os_
    torch.testing.assert_close(xm.index_select(-1, oi) * os_, x)
    am = a.index_select(-1, ai) * as_
    torch.testing.assert_close(am.index_select(-1, ai) * as_, a)
    assert not torch.equal(xm, x)


def test_mirror_loss_is_logged_and_makes_the_mean_action_equivariant():
    def asym(alg):
        oi, os_, ai, as_ = mirror_maps(360)
        x = _o(500)
        xm = x.clone()
        xm["actor"] = x["actor"].index_select(-1, oi) * os_
        with torch.no_grad():
            mu = alg.actor(x)
            mu_m = alg.actor(xm).index_select(-1, ai) * as_
        return float(torch.square(mu - mu_m).mean())

    def train(coef):
        a = _build(seed=21, schedule="fixed", symmetry_coef=coef, route_coef_start=0.0, route_coef_end=0.0,
                   upcycle_from=None)
        a.entropy_coef = 0.0
        start, logs = asym(a), []
        for it in range(25):
            torch.manual_seed(100 + it)
            _rollout(a, seed=40 + it)
            _zero_adv(a)  # no surrogate gradient: the mirror loss alone moves the actor
            logs.append(a.update())
        return start, asym(a), logs

    s0, off, log_off = train(0.0)
    s1, on, log_on = train(1.0)
    assert s0 == pytest.approx(s1)
    assert "moe/sym_loss" in log_on[-1] and "moe/sym_loss" not in log_off[-1]
    assert log_on[-1]["moe/sym_loss"] < 0.5 * log_on[0]["moe/sym_loss"]
    assert on < 0.5 * off and on < 0.5 * s1  # held-out states: the mirror mismatch halves at least


# ------------------------------------------------------------------ task
def test_lean_removes_only_the_listed_rewards_and_swaps_the_algorithm():
    env, ref = load_env_cfg(LEAN), load_env_cfg(STRAIGHT)
    for name in REMOVED:
        assert name not in env.rewards
        del ref.rewards[name]
    assert len(env.rewards) == 49
    assert _norm(env) == _norm(ref)
    for t in env.curriculum["tracking_weights"].params["terms"]:
        assert t in env.rewards
    cfg, base = load_rl_cfg(LEAN), load_rl_cfg(STRAIGHT)
    a = cfg.algorithm
    assert a.class_name == "xterra_loco.mjlab.rl.moe_route_ppo:MoeRoutePPO"
    assert (a.route_v0, a.route_width, a.route_coef_start, a.route_coef_end, a.route_anneal_iters) == (
        3.8, 0.2, 0.5, 0.05, 1500)
    assert (a.route_high_expert, a.upcycle_from, a.symmetry_coef, a.moe_aux_coef) == (1, 0, 0.1, 0.0)
    assert (a.wheel_std_max, a.leg_std_max, a.project_std, a.kl_on_kept_routes) == (0.25, 0.30, True, True)
    assert _norm(cfg.actor) == _norm(base.actor) and _norm(cfg.critic) == _norm(base.critic)


# ------------------------------------------------------------------ real robot
def test_mirror_maps_match_the_robot_model():
    """Two envs from the symmetric default pose on flat ground, no
    randomisation: env 1 gets the mirrored actions of env 0, so its
    observation must stay the mirror of env 0's."""
    cfg = load_env_cfg(LEAN, play=True)
    cfg.scene.num_envs = 2
    cfg.curriculum = {}
    gen = cfg.scene.terrain.terrain_generator
    if gen is not None:
        for name, st in gen.sub_terrains.items():
            st.proportion = 1.0 if name == "flat" else 0.0
        cfg.scene.terrain.max_init_terrain_level = 0
    for k in [k for k in cfg.events if k not in ("reset_base", "reset_robot_joints")]:
        cfg.events.pop(k)
    cfg.events["reset_base"].params["pose_range"] = {k: (0.0, 0.0) for k in ("x", "y", "yaw")}
    tw = cfg.commands["twist"]
    tw.ranges.lin_vel_x, tw.ranges.lin_vel_y, tw.ranges.ang_vel_z = (1.0, 1.0), (0.0, 0.0), (0.0, 0.0)
    for f in ("rel_standing_envs", "rel_heading_envs", "rel_atcap_envs", "rel_lowspeed_envs", "rel_probe_envs",
              "rel_axis_only_envs", "rel_sprint_envs", "rel_forward_envs"):
        if hasattr(tw, f):
            setattr(tw, f, 0.0)
    cfg.observations["actor"].enable_corruption = False
    # Same (zero) action delay in both envs: the per-env random lag is the one
    # asymmetry left.
    for entity in cfg.scene.entities.values():
        articulation = getattr(entity, "articulation", None)
        new = []
        for act in getattr(articulation, "actuators", None) or ():
            if hasattr(act, "delay_max_lag"):
                try:
                    act.delay_min_lag, act.delay_max_lag = 0, 0
                except dataclasses.FrozenInstanceError:
                    act = dataclasses.replace(act, delay_min_lag=0, delay_max_lag=0)
            new.append(act)
        if new:
            try:
                articulation.actuators = tuple(new)
            except dataclasses.FrozenInstanceError:
                pass
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    obs, _ = env.reset()
    oi, os_, ai, as_ = mirror_maps(obs["actor"].shape[-1])
    g = torch.Generator().manual_seed(0)
    exact, worst = 0.0, 0.0
    for t in range(25):
        a0 = 0.5 * torch.randn(16, generator=g)
        a0[1] += 0.3  # a lopsided action, so a wrong map shows
        act = torch.stack((a0, a0.index_select(-1, ai) * as_))
        obs, *_ = env.step(act)
        x = obs["actor"]
        err = float((x[1] - x[0].index_select(-1, oi) * os_).abs().max())
        assert float((x[0] - x[1]).abs().max()) > 1e-3  # the two envs do differ
        if t < 2:
            exact = max(exact, err)
        worst = max(worst, err)
    env.close()
    # A wrong permutation or sign is an O(0.1) error from the first step. The
    # first two steps (joints already moving, lopsided actions) mirror exactly;
    # later the contact solver, which is not mirror-symmetric to the last bit,
    # lets single joints differ by a few percent for a step (0.09 worst).
    assert exact < 1e-3, exact
    assert worst < 0.2, worst
