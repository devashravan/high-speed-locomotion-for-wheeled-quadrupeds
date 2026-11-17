"""Checks for Robust7.7 (``highspeed_stride3_gait_sprint10_robust``), CPU only.

    python -m pytest tests/test_sprint10_robust.py -q            # unit tests, seconds
    XT_SLOW=1 python -m pytest tests/test_sprint10_robust.py -q  # + a 32-env CPU env (~2 min)

* lane assignment: shares, spread over the env index (so over terrain columns);
* severity lerp of the per-env ranges; the latency cap;
* ``robust_lanes``: severity up on a clean window, down on falls, lane caps;
* ``stall`` and ``lane_scaled`` rewards;
* the anchor mixin: teacher frozen at the first update, KL 0 then > 0 after a
  change, mask respected, saved and restored on resume;
* the cfg (lanes, events, caps, curbs, anchor group, runner classes);
* (slow) a real env: lanes get their worlds at severity 1, the speed lane keeps
  Speed6's, latency caps 4 / 8 steps.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

FRACS = (0.40, 0.15, 0.15, 0.15, 0.15)


def _env(n: int, **kw):
    return SimpleNamespace(num_envs=n, device="cpu", **kw)


def test_lane_index_shares_and_spread():
    from xterra_loco.mjlab.tasks.velocity.mdp.domain_randomization import lane_index

    env = _env(8192)
    lane = lane_index(env, FRACS)
    share = torch.bincount(lane, minlength=5).float() / 8192
    assert torch.allclose(share, torch.tensor(FRACS), atol=0.005)
    # every contiguous block (a terrain column) gets every lane at its share
    blk = torch.bincount(lane[:820], minlength=5).float() / 820
    assert torch.allclose(blk, torch.tensor(FRACS), atol=0.02)
    assert lane_index(env, FRACS) is lane                     # cached
    with pytest.raises(AssertionError):
        lane_index(env, (0.5, 0.5))


def test_per_env_lerp_and_latency_cap():
    from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr

    env = _env(1000)
    lane = xdr.lane_index(env, FRACS)
    sev = xdr.lane_severity(env, 5)
    sev[3] = 0.5
    lo, hi = xdr._per_env_lerp(env, FRACS, (3,), (50.0, 150.0), (150.0, 300.0))
    assert torch.all(lo[lane == 3] == 100.0) and torch.all(hi[lane == 3] == 225.0)
    assert torch.all(lo[lane != 3] == 50.0) and torch.all(hi[lane != 3] == 150.0)
    sev[1:] = 1.0
    cap_lo, _ = xdr._per_env_lerp(env, FRACS, (1, 2, 3, 4), (4.0, 0.0), (8.0, 0.0))
    assert torch.all(cap_lo[lane == 0] == 4.0) and torch.all(cap_lo[lane > 0] == 8.0)


class _Term:
    def __init__(self, n_lanes, caps):
        self.cfg = SimpleNamespace(lane_caps=caps)
        self.lane_caps = torch.full((n_lanes,), float("inf"))
        for k, (s, _h) in caps.items():
            self.lane_caps[k] = s
        self.lane_stat_steps = torch.zeros(n_lanes)
        self.lane_stat_ratio = torch.zeros(n_lanes)


def test_robust_lanes_curriculum():
    from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
    from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr

    n = 1000
    term = _Term(5, {1: (6.0, 9.0)})
    env = _env(n, common_step_counter=0,
               command_manager=SimpleNamespace(get_term=lambda name: term),
               termination_manager=SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool)))
    kw = dict(lane_fracs=FRACS, lanes=(1, 2, 3, 4), lane_names=("speed", "grass", "payload", "push", "turn"),
              period_steps=10, min_ends=20, cap_min_steps=100)
    xc.robust_lanes(env, None, **kw)
    lane = xdr.lane_index(env, FRACS)
    ids = torch.arange(n)
    # clean window: every lane +0.1, the grass cap rises (ratio 0.9 over 200 clipped steps)
    term.lane_stat_steps[1], term.lane_stat_ratio[1] = 200.0, 180.0
    env.common_step_counter = 5
    xc.robust_lanes(env, ids, **kw)
    env.common_step_counter = 10
    out = xc.robust_lanes(env, ids, **kw)
    assert float(out["sev/grass"]) == pytest.approx(0.1) and float(out["sev/turn"]) == pytest.approx(0.1)
    assert float(out["cap/grass"]) == pytest.approx(6.25)
    # the push lane falls a lot: its severity drops back, the others keep rising
    env.termination_manager.terminated = lane == 3
    env.common_step_counter = 15
    xc.robust_lanes(env, ids, **kw)
    env.common_step_counter = 20
    out = xc.robust_lanes(env, ids, **kw)
    assert float(out["sev/push"]) == pytest.approx(0.0, abs=1e-6) and float(out["sev/payload"]) == pytest.approx(0.2)
    assert float(out["fall/push"]) == pytest.approx(1.0)


def test_stall_and_lane_scaled():
    from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

    n = 4
    cmd = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 0.0, 0.0], [1.0, 0.0, 0.0]])
    vel = torch.tensor([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    robot = SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=vel))
    env = _env(n, step_dt=0.02, episode_length_buf=torch.tensor([300, 300, 300, 10]),
               command_manager=SimpleNamespace(get_command=lambda name: cmd), scene={"robot": robot})
    out = None
    for _ in range(200):
        out = xr.stall(env, "twist_target")
    # stuck at 1 m/s -> 1; moving -> 0; small command -> 0; inside the grace time -> 0
    assert out.tolist() == [1.0, 0.0, 0.0, 0.0]

    env2 = _env(1000)
    from xterra_loco.mjlab.tasks.velocity.mdp.domain_randomization import lane_index

    xr._SPEED_RELAXED_INNER["test.ones"] = lambda env: torch.ones(env.num_envs)
    val = xr.lane_scaled(env2, _linner="test.ones", _lfracs=FRACS, _llanes=(4,), _lscale=3.0)
    lane = lane_index(env2, FRACS)
    assert torch.all(val[lane == 4] == 3.0) and torch.all(val[lane != 4] == 1.0)


# ------------------------------------------------------------------ anchor
class _FakeActor(torch.nn.Module):
    """obs["actor"] -> mean through ``mlp``; Gaussian-like std param."""

    def __init__(self):
        super().__init__()
        self.mlp = torch.nn.Sequential(torch.nn.Linear(3, 2))
        self.distribution = SimpleNamespace(std_type="scalar", std_param=torch.full((2,), 0.5),
                                            std_range=(1e-6, 4.0))

    def forward(self, obs, **_kw):
        return self.mlp(obs["actor"])


class _Storage:
    def __init__(self, obs):
        self.obs = obs

    def mini_batch_generator(self, num_mini_batches, num_epochs=1):
        for _ in range(num_epochs):
            yield SimpleNamespace(observations=self.obs)


class _Base:
    """Stands in for the PPO class under the mixin."""

    def __init__(self, actor, critic, storage, **kw):
        self.actor = actor
        self._raw_actor = actor
        self.storage = storage
        self.learning_rate = 1e-2
        self.num_mini_batches = 1
        self.max_grad_norm = 1.0
        self.device = "cpu"

    def update(self):
        return {"surrogate": 0.0}

    def save(self):
        return {"actor_state_dict": self.actor.state_dict()}

    def load(self, loaded_dict, load_cfg, strict):
        return bool(load_cfg is None or load_cfg.get("iteration", True))


def test_anchor_mixin():
    from tensordict import TensorDict
    from xterra_loco.mjlab.rl.anchor_ppo import _AnchorMixin

    class Anchored(_AnchorMixin, _Base):
        pass

    obs = TensorDict({"actor": torch.randn(64, 3), "anchor": (torch.arange(64) % 2).float().unsqueeze(-1)},
                     batch_size=[64])
    alg = Anchored(_FakeActor(), None, _Storage(obs), anchor_beta=1.0, anchor_beta_min=0.0,
                   anchor_decay_updates=10)
    out = alg.update()                                       # teacher = student: KL 0
    assert out["anchor_kl"] == pytest.approx(0.0, abs=1e-9) and out["anchor_frac"] == pytest.approx(0.5)
    w0 = alg._teacher.mlp[0].weight.clone()
    with torch.no_grad():
        alg.actor.mlp[0].weight.add_(0.5)                    # PPO moved the student
    kl1 = alg.update()["anchor_kl"]
    assert kl1 > 0.0
    kls = [alg.update()["anchor_kl"] for _ in range(30)]
    assert kls[-1] < kl1                                     # pulled back toward the teacher
    assert torch.equal(alg._teacher.mlp[0].weight, w0)      # teacher frozen
    assert alg.beta() == pytest.approx(0.0)
    saved = alg.save()
    alg2 = Anchored(_FakeActor(), None, _Storage(obs))
    alg2.load(saved, None, True)                             # resume: teacher restored
    assert torch.equal(alg2._teacher.mlp[0].weight, w0) and alg2.anchor_updates == alg.anchor_updates
    alg3 = Anchored(_FakeActor(), None, _Storage(obs))
    alg3.load(saved, {"iteration": False}, True)             # warm start: teacher made at the first update
    assert alg3._teacher is None


def test_anchor_ignores_unmasked_samples():
    from tensordict import TensorDict
    from xterra_loco.mjlab.rl.anchor_ppo import _AnchorMixin

    class Anchored(_AnchorMixin, _Base):
        pass

    obs = TensorDict({"actor": torch.randn(16, 3), "anchor": torch.zeros(16, 1)}, batch_size=[16])
    alg = Anchored(_FakeActor(), None, _Storage(obs))
    alg.update()
    with torch.no_grad():
        alg.actor.mlp[0].weight.add_(0.5)
    w = alg.actor.mlp[0].weight.clone()
    out = alg.update()
    assert out["anchor_frac"] == 0.0 and torch.equal(alg.actor.mlp[0].weight, w)


# ------------------------------------------------------------------ cfg
def test_robust_cfg():
    pytest.importorskip("mjlab")
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import highspeed_stride3_gait_sprint10_robust_env_cfg as rb
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import highspeed_stride3_gait_sprint10_robust_rl_cfg as rr
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint10_speed6_env_cfg import (
        dhav1w_highspeed_stride3_gait_sprint10_speed6_env_cfg as s6)

    cfg = rb.dhav1w_highspeed_stride3_gait_sprint10_robust_env_cfg()
    base = s6()
    assert rb.LANE_FRACS == FRACS
    # actor observations and gains untouched
    assert list(cfg.observations["actor"].terms) == list(base.observations["actor"].terms)
    for a, b in zip(cfg.scene.entities["robot"].articulation.actuators,
                    base.scene.entities["robot"].articulation.actuators):
        assert (a.stiffness, a.damping) == (b.stiffness, b.damping) and a.delay_max_lag == 8
    # every Speed6 reward kept with its weight, plus stall
    for k, t in base.rewards.items():
        assert cfg.rewards[k].weight == t.weight, k
    assert cfg.rewards["stall"].weight == -2.0 and cfg.rewards["track_yaw_run"].params["_lscale"] == 3.0
    # curbs
    gen = cfg.scene.terrain.terrain_generator
    assert sum(s.proportion for s in gen.sub_terrains.values()) == pytest.approx(1.0)
    assert cfg.commands["twist"].terrain_speed_caps == {"curbs": 2.0, "curbs_inv": 2.0}
    # lanes
    E = cfg.events
    assert E["push_force"].params["force_magnitude_hard"] == (150.0, 300.0)
    assert E["lane_grass"].params["friction_range_hard"] == (0.4, 0.6)
    assert E["lane_payload"].params["mass_range_hard"] == (0.0, 15.0)
    order = list(E)
    for later, earlier in (("lane_motor", "motor_strength"), ("lane_payload", "payload"),
                           ("lane_grass", "wheel_contact_softness"), ("yaw_moment", "push_force")):
        assert order.index(later) > order.index(earlier), (later, earlier)
    assert cfg.commands["twist_target"].lane_caps == {1: (6.0, 9.0), 2: (6.0, 9.0), 3: (7.0, 9.0)}
    assert cfg.curriculum["speed_envelope"].params["lanes"] == (0,)
    assert "anchor" in cfg.observations
    # play: Speed6's commands and latency
    play = rb.dhav1w_highspeed_stride3_gait_sprint10_robust_env_cfg(play=True)
    assert all(a.delay_max_lag == 4 for a in play.scene.entities["robot"].articulation.actuators)
    # runners
    main = rr.dhav1w_highspeed_stride3_gait_sprint10_robust_ppo_runner_cfg()
    abl = rr.dhav1w_highspeed_stride3_gait_sprint10_robust_noanchor_ppo_runner_cfg()
    assert main.algorithm.class_name.endswith("AnchoredCaTVelocityEstimatorPPO")
    assert abl.algorithm.class_name.endswith(":CaTVelocityEstimatorPPO")
    assert main.experiment_name != abl.experiment_name and main.actor.mirror


# ------------------------------------------------------------------ slow: real env
@pytest.mark.skipif(not os.environ.get("XT_SLOW"), reason="set XT_SLOW=1 (builds a CPU env, ~2 min)")
def test_robust_env_lanes_cpu():
    pytest.importorskip("mjlab")
    from mjlab.envs import ManagerBasedRlEnv
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import highspeed_stride3_gait_sprint10_robust_env_cfg as rb
    from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr

    cfg = rb.dhav1w_highspeed_stride3_gait_sprint10_robust_env_cfg()
    cfg.scene.num_envs = 40
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        lane = xdr.lane_index(env, rb.LANE_FRACS)
        sev = xdr.lane_severity(env, 5)
        sev[1:] = 1.0
        ids = torch.arange(env.num_envs)
        env.event_manager.apply(mode="reset", env_ids=ids, global_env_step_count=env.common_step_counter)
        mjm = env.sim.mj_model
        wi = [g for g in range(mjm.ngeom) if mjm.geom(g).name.endswith("FL_wheel_collision")]
        assert len(wi) == 1, wi
        mu = env.sim.model.geom_friction[:, wi[0], 0]
        roll = env.sim.model.geom_friction[:, wi[0], 2]
        g = lane == rb.GRASS
        assert torch.all((mu[g] >= 0.4 - 1e-6) & (mu[g] <= 0.6 + 1e-6))
        assert torch.all((roll[g] >= 0.015 - 1e-6) & (roll[g] <= 0.025 + 1e-6))
        s = lane == rb.SPEED
        assert torch.all(mu[s] >= 0.6 - 1e-6)
        kg = env._xt_payload_kg
        assert torch.all((kg[s] == 0.0) | ((kg[s] >= 5.0 - 1e-4) & (kg[s] <= 11.0 + 1e-4)))
        assert torch.all(kg[lane == rb.PAYLOAD] <= 15.0 + 1e-6)
        cap = env._xt_latency_cap()
        assert torch.all(cap[s] == 4) and torch.all(cap[~s] == 8)
        obs, _ = env.reset()
        assert obs["anchor"].shape == (env.num_envs, 1)
        for _ in range(5):
            obs, *_ = env.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim))
        assert bool(torch.all(obs["anchor"][~s] == 0.0))
    finally:
        env.close()


def test_robust_lanes_relative_gate():
    """Robust2: thresholds relative to the speed lane's fall share."""
    from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
    from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr

    n = 2000
    term = _Term(5, {})
    env = _env(n, common_step_counter=0,
               command_manager=SimpleNamespace(get_term=lambda name: term),
               termination_manager=SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool)))
    kw = dict(lane_fracs=FRACS, lanes=(1, 2, 3, 4), lane_names=("speed", "grass", "payload", "push", "turn"),
              period_steps=10, min_ends=20, ref_lane=0, sev_start=0.3)
    xc.robust_lanes(env, None, **kw)
    lane = xdr.lane_index(env, FRACS)
    ids = torch.arange(n)
    # every lane falls 30 %: the old absolute gate would lower everything; relative: all at ref -> +0.1
    base = (torch.arange(n) * 7 % 10) < 3                # exactly 30 % in every lane, no sampling noise
    env.termination_manager.terminated = base
    env.common_step_counter = 5
    xc.robust_lanes(env, ids, **kw)
    env.common_step_counter = 10
    out = xc.robust_lanes(env, ids, **kw)
    assert float(out["sev/grass"]) == pytest.approx(0.4, abs=1e-6)
    assert float(out["fall/speed"]) == pytest.approx(0.30, abs=0.05)
    # push lane falls 30 points more than the speed lane: it steps back
    env.termination_manager.terminated = base | ((lane == 3) & ((torch.arange(n) * 3 % 10) < 5))
    env.common_step_counter = 15
    xc.robust_lanes(env, ids, **kw)
    env.common_step_counter = 20
    out = xc.robust_lanes(env, ids, **kw)
    assert float(out["sev/push"]) == pytest.approx(0.3, abs=1e-6) and float(out["sev/turn"]) == pytest.approx(0.5, abs=1e-6)


def test_robust2_cfg():
    pytest.importorskip("mjlab")
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import highspeed_stride3_gait_sprint10_robust2_env_cfg as r2
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import highspeed_stride3_gait_sprint10_robust_rl_cfg as rr

    cfg = r2.dhav1w_highspeed_stride3_gait_sprint10_robust2_env_cfg()
    rough = cfg.scene.terrain.terrain_generator.sub_terrains["random_rough"]
    assert tuple(rough.noise_range) == (0.005, 0.10) and rough.scale_with_difficulty
    p = cfg.curriculum["robust_lanes"].params
    assert p["ref_lane"] == 0 and p["sev_start"] == 0.3 and (p["sev_fall_up"], p["sev_fall_down"]) == (0.05, 0.15)
    assert tuple(cfg.events["lane_payload"].params["mass_range_hard"]) == (5.0, 10.0)
    play = r2.dhav1w_highspeed_stride3_gait_sprint10_robust2_env_cfg(play=True)
    assert play.scene.terrain.terrain_generator.sub_terrains["random_rough"].scale_with_difficulty
    run = rr.dhav1w_highspeed_stride3_gait_sprint10_robust2_ppo_runner_cfg()
    assert run.experiment_name.endswith("robust2") and run.algorithm.class_name.endswith("AnchoredCaTVelocityEstimatorPPO")
