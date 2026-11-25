"""Arm 9 (24 Nov): arm 8's loaded uneven lane + an anchor to the start policy that acts ONLY on unloaded flat
sprint states, with its own optimiser (the old anchor shared PPO's Adam, Codex round 53)."""
import copy
import types as T

import torch
from torch import nn


class _TinyActor(nn.Module):
    """Stands in for EstimatorMLPModel: mean MLP + estimator + std; sets output_distribution_params."""

    def __init__(self, d=4, a=2):
        super().__init__()
        self.mlp = nn.Linear(d, a)
        self.estimator = nn.Linear(d, 3)
        self.std = nn.Parameter(torch.full((a,), 0.3))
        self.output_distribution_params = None

    def forward(self, obs, stochastic_output=False):
        mu = self.mlp(obs)
        sd = self.std.expand_as(mu)
        self.output_distribution_params = (mu, sd)
        return mu + sd * torch.randn_like(mu) if stochastic_output else mu


def _alg(t=6, n=5, d=4, lr=1e-2):
    from xterra_loco.mjlab.rl.estimator import EstimatorPPO
    torch.manual_seed(0)
    o = EstimatorPPO.__new__(EstimatorPPO)
    nn.Module.__init__(o) if isinstance(o, nn.Module) else None
    actor = _TinyActor(d)
    o.actor = o._raw_actor = actor
    o._anchor_ref = copy.deepcopy(actor).eval()
    for q in o._anchor_ref.parameters():
        q.requires_grad_(False)
    with torch.no_grad():                                   # the live actor has drifted from the start policy
        actor.mlp.weight.add_(0.5)
    o.optimizer = torch.optim.Adam(actor.parameters(), lr=1e-3)   # PPO's optimiser: must stay untouched
    o.storage = T.SimpleNamespace(observations=torch.randn(t, n, d), step=0, num_envs=n,
                                  num_transitions_per_env=t)
    o.num_mini_batches = 2
    o.max_grad_norm = 1.0
    o.device = "cpu"
    o._setup_masked_anchor("anchor_mask", lr, epochs=10)
    return o


def _dev(o, obs):
    with torch.no_grad():
        mu = o._raw_actor.mlp(obs)
        ref = o._anchor_ref.mlp(obs)
        return float(((mu - ref) ** 2).mean())


def test_mask_is_carried_to_the_next_transition_and_dropped_on_reset():
    """Codex round 68 (b): the mask is computed after env.step, i.e. for the state the NEXT stored observation
    comes from. So it labels the next transition; a robot that was reset this step is not labelled at all."""
    o = _alg()
    no = torch.zeros(5, dtype=torch.bool)
    o.storage.step = 0
    o._record_anchor_mask({"anchor_mask": torch.tensor([True, True, False, True, False])}, no)
    assert not o._anchor_mask_buf[0].any()                  # the first transition has no mask yet
    o.storage.step = 1
    done = torch.tensor([False, True, False, False, False])
    o._record_anchor_mask({"anchor_mask": torch.tensor([True, True, True, False, False])}, done)
    assert o._anchor_mask_buf[1].tolist() == [True, True, False, True, False]    # last step's mask
    o.storage.step = 2
    o._record_anchor_mask({}, no)                            # no key this step
    assert o._anchor_mask_buf[2].tolist() == [True, False, True, False, False]   # env 1 was reset
    o.storage.step = 3
    o._record_anchor_mask({}, no)
    assert not o._anchor_mask_buf[3].any()


def test_masked_anchor_pulls_only_masked_states_with_its_own_optimiser():
    o = _alg()
    o._anchor_mask_buf[:, 0] = True                          # env 0 = the unloaded flat sprinter
    obs = o.storage.observations
    est0 = [p.clone() for p in o._raw_actor.estimator.parameters()]
    std0 = o._raw_actor.std.clone()
    rng0 = torch.get_rng_state()
    before = _dev(o, obs[:, 0])
    out = o._masked_anchor_pass(1.0)
    assert _dev(o, obs[:, 0]) < 0.5 * before                 # pulled toward the start policy
    assert out["anchor_dev_post"] < out["anchor_dev_pre"]    # paired probe on the same masked sample
    assert abs(out["anchor_frac"] - 1 / 5) < 1e-6
    for p, p0 in zip(o._raw_actor.estimator.parameters(), est0):
        assert torch.equal(p, p0)                            # estimator untouched
    assert torch.equal(o._raw_actor.std, std0)               # exploration std untouched
    assert len(o.optimizer.state) == 0                       # PPO's Adam never stepped
    assert torch.equal(torch.get_rng_state(), rng0)          # PPO's random stream unchanged


def test_masked_anchor_draws_no_unmasked_transition(monkeypatch):
    o = _alg()
    o._anchor_mask_buf[:, 2] = True
    seen = []
    real = o._raw_actor.forward

    def spy(obs, stochastic_output=False):
        seen.append(obs.detach().clone())
        return real(obs, stochastic_output)

    monkeypatch.setattr(o._raw_actor, "forward", spy)
    o._masked_anchor_pass(1.0)
    allowed = o.storage.observations[:, 2]
    for batch in seen:
        for row in batch:
            assert (allowed == row).all(-1).any()


def test_empty_mask_is_a_no_op():
    o = _alg()
    w0 = o._raw_actor.mlp.weight.clone()
    out = o._masked_anchor_pass(1.0)
    assert out["anchor_frac"] == 0.0 and torch.equal(o._raw_actor.mlp.weight, w0)


def _fake_env(tt, pure, loaded, vx, dy, pitch_deg=None):
    n = len(tt)
    pos = torch.zeros(n, 3)
    pos[:, 1] = torch.tensor(dy)
    g = torch.zeros(n, 3)
    g[:, 2] = -1.0
    if pitch_deg is not None:
        th = torch.deg2rad(torch.tensor(pitch_deg))
        g[:, 0], g[:, 2] = th.sin(), -th.cos()               # body frame gravity for a pitch about y
    cmd = torch.zeros(n, 3)
    cmd[:, 0] = torch.tensor(vx)
    robot = T.SimpleNamespace(data=T.SimpleNamespace(root_link_pos_w=pos, projected_gravity_b=g))

    class _Scene(T.SimpleNamespace):
        def __getitem__(self, key):
            return {"robot": robot}[key]

    scene = _Scene(terrain=T.SimpleNamespace(terrain_types=torch.tensor(tt)), env_origins=torch.zeros(n, 3))
    return T.SimpleNamespace(extras={}, num_envs=n, device="cpu", _xt_pure=torch.tensor(pure),
                             _xt_loaded=torch.tensor(loaded), scene=scene,
                             command_manager=T.SimpleNamespace(get_command=lambda name: cmd))


def test_mask_term_marks_unloaded_pure_flat_sprinters_only():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm9_env_cfg as a9
    env = _fake_env(tt=[0, 0, 3, 0, 0, 0, 0], pure=[True, False, True, True, True, True, True],
                    loaded=[False, False, True, True, False, False, False],
                    vx=[6.0, 6.0, 6.0, 6.0, 3.0, 4.0, 6.0], dy=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5])
    out = a9.anchor_mask_term(env, loaded_col=3)
    assert not out.any()                                     # never terminates anything
    #           ok    not pure  lane   loaded slow   4.0 ok  off the centreline
    assert env.extras["anchor_mask"].tolist() == [True, False, False, False, False, True, False]


def test_lane_tilt_penalty_only_on_the_loaded_lane_beyond_10_degrees():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm9_env_cfg as a9
    env = _fake_env(tt=[3, 3, 3, 3, 0], pure=[True] * 5, loaded=[True] * 4 + [False],
                    vx=[6.0] * 5, dy=[0.0] * 5, pitch_deg=[5.0, 20.0, -20.0, 30.0, 30.0])
    r = a9.lane_tilt_sq(env, loaded_col=3, limit_deg=10.0)
    ten, twenty = torch.deg2rad(torch.tensor(10.0)), torch.deg2rad(torch.tensor(20.0))
    assert r[0] == 0.0 and r[4] == 0.0                       # under the limit / not on the lane
    assert torch.isclose(r[1], ten ** 2, atol=1e-4) and torch.isclose(r[2], r[1])   # both signs
    assert torch.isclose(r[3], twenty ** 2, atol=1e-4)


def test_arm9_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm8_env_cfg as a8

    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm9"
    cfg = load_env_cfg(name)
    assert a8.LOADED in cfg.scene.terrain.terrain_generator.sub_terrains
    assert cfg.commands["twist"].dash_range == (3.0, 6.5)
    assert cfg.commands["twist"].dash_frac_by_terrain["flat"] == 0.0     # loaded lane is the only dash column
    col = cfg.terminations["arm8_finish"].params["loaded_col"]
    assert cfg.terminations["anchor_mask"].params["loaded_col"] == col
    tilt = cfg.rewards["lane_tilt"]
    assert tilt.params == {"loaded_col": col, "limit_deg": 10.0} and tilt.weight == -3.0
    alg = load_rl_cfg(name).algorithm
    assert alg.anchor_mask_key == "anchor_mask" and alg.anchor_lambda == alg.anchor_lambda_end == 1.0
    assert alg.anchor_learning_rate == 1e-5 and alg.anchor_epochs == 1 and alg.num_mini_batches == 8
    assert alg.schedule == "fixed" and alg.learning_rate == 3e-6 and alg.actor_freeze_updates == 15
    play = load_env_cfg(name, play=True)
    assert "anchor_mask" not in play.terminations
    strong = load_rl_cfg(name + "A3").algorithm             # dose screen: 3 masked passes per update
    assert strong.anchor_epochs == 3 and strong.anchor_learning_rate == 1e-5
    assert load_env_cfg(name + "A3").commands["twist"].dash_range == (3.0, 6.5)
