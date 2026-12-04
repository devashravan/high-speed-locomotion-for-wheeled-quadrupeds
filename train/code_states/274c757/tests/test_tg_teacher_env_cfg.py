"""Teacher env cfg (spec 3D, 5): observation layouts, rewards, terrain, mirror maps, reset order."""
import dataclasses
import math
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.rl.estimator import ACTOR_TERMS, _LEG_PERM, _LEG_SIGN
from xterra_loco.mjlab.rl.teacher import (
    ACTOR_OBS_DIM, TEACHER_CRITIC_EXTRA, TEACHER_OBS_DIM, TEACHER_TERMS, teacher_mirror_maps,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase3_env_cfg as p3
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import GaitClockCommandCfg
from xterra_loco.mjlab.tg.decoder import LEG_COLS, WHEEL_COLS, GaitTGDecoder, default_q16

MOD = "xterra_loco.mjlab.tasks.velocity.mdp.rewards"


def _term_layout(env, group):
    """[(name, one-frame dim, frames)] of an observation group, from the built manager."""
    om = env.observation_manager
    grp = env.cfg.observations[group]
    out = []
    for name, dims in zip(om.active_terms[group], om.group_obs_term_dim[group]):
        n = math.prod(dims if isinstance(dims, (tuple, list)) else (dims,))
        hist = int(grp.history_length or grp.terms[name].history_length or 1)
        out.append((name, n // hist, hist))
    return out


def _width(layout):
    return sum(d * h for _, d, h in layout)


# ---- built env ---------------------------------------------------------------------------------

def test_actor_group_360_and_actions_16(tg_env):
    actor = _term_layout(tg_env, "actor")
    assert [(n, d) for n, d, _ in actor] == list(ACTOR_TERMS)
    assert {h for *_, h in actor} == {6}
    assert _width(actor) == ACTOR_OBS_DIM == 360
    assert dict((n, d) for n, d, _ in actor)["actions"] == 16
    assert tg_env.observation_manager.group_obs_dim["actor"] == (360,)
    critic = _term_layout(tg_env, "critic")
    assert dict((n, d) for n, d, _ in critic)["actions"] == 16
    assert _width(critic) == 414
    for group in ("actor", "critic"):
        assert tg_env.cfg.observations[group].terms["actions"].params == {"action_name": "tg"}


def test_teacher_group_385_matches_terms(tg_env):
    assert tuple(_term_layout(tg_env, "teacher")) == TEACHER_TERMS
    assert TEACHER_OBS_DIM == 385
    assert tg_env.observation_manager.group_obs_dim["teacher"] == (385,)


def test_teacher_critic_is_critic_plus_18(tg_env):
    critic = _term_layout(tg_env, "critic")
    tc = _term_layout(tg_env, "teacher_critic")
    assert tc[: len(critic)] == critic
    assert [(n, d) for n, d, _ in tc[len(critic):]] == list(TEACHER_CRITIC_EXTRA)
    assert _width(tc) == _width(critic) + 18


def test_teacher_obs_values(tg_env):
    env = tg_env
    obs, *_ = env.step(torch.zeros(env.num_envs, 20, device=env.device))
    t = obs["teacher"]
    clock = env.command_manager.get_term("gait_clock")
    assert torch.allclose(t[:, 367:377], clock.command, atol=1e-6)
    assert torch.allclose(t[:, 377:385], xo.tg_state(env, "gait_clock", "twist"), atol=1e-6)
    # first 360 columns: the actor's layout (noise differs per draw; the noise-free terms match)
    assert torch.allclose(t[:, 0:18], obs["actor"][:, 0:18])                  # command x 6
    assert torch.allclose(t[:, 246:342], obs["actor"][:, 246:342])            # actions x 6


def test_first_obs_after_reset_carries_new_clock(tg_env):
    """Ruling 5: mjlab's step() runs command_manager.compute (the clock's _update_command, which
    rebuilds the 10-d vector for EVERY env) after _reset_idx and before the observations, so the
    first post-reset observation already carries the freshly drawn clock."""
    env = tg_env
    clock = env.command_manager.get_term("gait_clock")
    for _ in range(3):
        env.step(torch.zeros(env.num_envs, 20, device=env.device))
    before = clock.command[0].clone()
    env.episode_length_buf[0] = env.max_episode_length          # time out env 0 in this step
    obs, _, _, time_outs, _ = env.step(torch.zeros(env.num_envs, 20, device=env.device))
    assert bool(time_outs[0]) and int(env.episode_length_buf[0]) == 0
    assert bool(clock.on[0])
    phi = (clock.phase[0] + clock.offsets[0]) % 1.0
    want = torch.cat([torch.stack([torch.sin(2 * math.pi * phi), torch.cos(2 * math.pi * phi)], -1).reshape(8),
                      torch.stack([clock.swing[0], clock.freq[0] / 4.0])])
    assert torch.allclose(obs["teacher"][0, 367:377], want, atol=1e-5)
    assert not torch.allclose(before, want, atol=1e-3)            # a new draw, not the old clock
    # the reset env's decoded-action history is zero (ActionManager.reset parity)
    assert torch.count_nonzero(obs["actor"][0, 246:342]) == 0


# ---- cfg only ----------------------------------------------------------------------------------

def _cfg():
    return p3.dhav1w_phase3_tg_teacher_env_cfg()


def test_command_order_and_clock_cfg():
    cfg = _cfg()
    names = list(cfg.commands)
    assert names.index("gait_clock") > names.index("twist")
    gc = cfg.commands["gait_clock"]
    assert isinstance(gc, GaitClockCommandCfg) and gc.mode == "sample"
    assert gc.fixed == ("bound", 2.5, 0.65, 0.05)
    fixed = p3.dhav1w_phase3_tg_teacher_env_cfg(clock_mode="fixed", fixed=("trot", 2.5, 0.70, 0.04))
    assert fixed.commands["gait_clock"].mode == "fixed"
    assert fixed.commands["gait_clock"].fixed == ("trot", 2.5, 0.70, 0.04)
    assert list(cfg.actions) == ["tg"]


def _inner_name(t):
    return t.params.get("_inner", f"{t.func.__module__}.{t.func.__qualname__}")


def test_stock_action_rewards_removed():
    stock = {f"{MOD}.{n}" for n in ("action_rate_l2_term", "smoothness_term", "action_saturation_l2_term")}
    for name, t in _cfg().rewards.items():
        assert _inner_name(t) not in stock, name
        assert t.func.__qualname__ not in ("action_rate_l2_term", "smoothness_term"), name
        assert "action_term_names" not in t.params, name


def test_reward_table():
    s5 = p3.dhav1w_phase3_env_cfg(stage=5).rewards
    R = _cfg().rewards
    for name in ("bound_gait", "wheel_air_time", "stance_retraction"):
        assert name not in R
    # kept verbatim
    for name in ("track_lin_vel_x", "track_lin_vel_x_lin", "track_avg_lin_vel_xy", "track_lin_vel_y",
                 "track_lin_vel_y_lin", "track_ang_vel_z", "track_ang_vel_z_lin", "directional_progress",
                 "wheel_overspeed", "wheel_slip", "joint_torques", "joint_torque_rate",
                 "joint_pos_limits", "self_collision", "leg_terrain_contact", "heading_hold", "stand_still",
                 "no_command_motion", "off_direction", "joint_deviation_hip"):
        assert R[name].func is s5[name].func and R[name].weight == s5[name].weight, name
        assert repr(R[name].params) == repr(s5[name].params), name
    # sprint_speed: stage-5 term, weight ramped 0.5 -> 1.0 by the sprint_weight curriculum (spec 6)
    assert R["sprint_speed"].func is s5["sprint_speed"].func and R["sprint_speed"].weight == 0.5
    assert repr(R["sprint_speed"].params) == repr(s5["sprint_speed"].params)
    assert R["ground_reaction_force_moving"].params["reference_force"] == 250.0
    # clock-off gated, speed relaxation removed
    for name in ("wheel_air_dwell", "wheel_contact_cycles", "joint_pos_penalty", "base_height"):
        t = R[name]
        assert t.func is xr.clock_off_gated and t.weight == s5[name].weight, name
        assert t.params["_clock"] == "gait_clock"
        assert not {"speed_relax", "speed_v0", "speed_v1", "_relax", "_v0", "_v1"} & set(t.params), name
    assert R["base_height"].params["_inner"] == f"{MOD}.base_height_command"
    # speed-relaxed (spec 5)
    for name, relax in (("lin_vel_z", 0.9), ("ang_vel_xy", 0.8), ("flat_orientation", 0.5),
                        ("energy_eff", 1.0), ("soft_landing", 0.5), ("action_rate", 0.5), ("smoothness", 0.5)):
        t = R[name]
        assert t.func is xr.speed_relaxed and t.params["_relax"] == relax, name
        assert (t.params["_v0"], t.params["_v1"]) == (3.2, 4.2), name
    assert R["soft_landing"].params["max_force"] == 300.0
    assert R["soft_landing"].weight == s5["soft_landing"].weight
    # action-rate family on the 20-d residual (v2.4): legs = dphi + dp blocks, wheels = dv block
    legs, wheels = ("phi", "p"), ("v",)
    for name, inner, blocks, w in (("action_rate", "residual_action_rate_l2", legs, s5["action_rate"].weight),
                                   ("smoothness", "residual_smoothness", legs, s5["smoothness"].weight),
                                   ("wheel_action_rate", "residual_action_rate_l2", wheels, -0.01),
                                   ("wheel_action_smoothness", "residual_smoothness", wheels, -0.005)):
        t = R[name]
        assert _inner_name(t) == f"{MOD}.{inner}" and t.weight == w, name
        assert tuple(t.params["blocks"]) == blocks and t.params["action_name"] == "tg", name
        assert "cols" not in t.params, name
    # the wheel terms are not speed-relaxed
    assert R["wheel_action_rate"].func is xr.residual_action_rate_l2
    assert R["wheel_action_smoothness"].func is xr.residual_smoothness
    # guards
    slip = R["stance_slip"]
    assert slip.func is xr.clock_on_gated and slip.weight == -0.5
    assert slip.params["_inner"] == f"{MOD}.wheel_slip"
    assert slip.params["lateral_only"] is False and slip.params["max_slip"] == 1.0
    assert repr(slip.params["site_cfg"]) == repr(s5["wheel_slip"].params["site_cfg"])
    assert repr(slip.params["wheel_cfg"]) == repr(s5["wheel_slip"].params["wheel_cfg"])
    for name, func, w in (("swing_force", xr.tg_swing_force, -4.0), ("swing_clear", xr.tg_swing_clear, -1.5),
                          ("stance_load", xr.tg_stance_load, 0.5)):
        assert R[name].func is func and R[name].weight == w, name
    for block, w in (("phi", -0.05), ("p", -0.01), ("v", -0.01)):
        t = R[f"tg_residual_{block}"]
        assert t.func is xr.tg_residual_l1 and t.weight == w and t.params["block"] == block
    assert not any(t.func is xr.gait_gated for t in R.values())


def test_terrain_and_episode():
    cfg = _cfg()
    subs = cfg.scene.terrain.terrain_generator.sub_terrains
    assert {k: v.proportion for k, v in subs.items()} == {"flat": 0.5, "random_rough": 0.5}
    assert cfg.episode_length_s == 20.0
    caps = cfg.commands["twist"].terrain_speed_caps or {}
    assert set(caps) <= set(subs)
    play = p3.dhav1w_phase3_tg_teacher_env_cfg(play=True)
    assert list(play.actions) == ["tg"] and "teacher" in play.observations


def _summary(cfg):
    return (
        {k: (type(v).__name__, repr(v)) for k, v in cfg.actions.items()},
        {k: (t.func.__qualname__, t.weight, repr(t.params)) for k, t in cfg.rewards.items()},
        {g: [(n, t.func.__qualname__, repr(t.params)) for n, t in grp.terms.items()]
         for g, grp in cfg.observations.items()},
        list(cfg.commands), cfg.episode_length_s,
        {k: v.proportion for k, v in cfg.scene.terrain.terrain_generator.sub_terrains.items()},
    )


def test_stage5_env_unchanged():
    before = _summary(p3.dhav1w_phase3_env_cfg(stage=5))
    _cfg()
    after = _summary(p3.dhav1w_phase3_env_cfg(stage=5))
    assert before == after
    assert list(p3.dhav1w_phase3_env_cfg(stage=5).actions)[:2] == ["Pos_FL", "Vel_FL"]


def test_teacher_groups_from_stock_cfg():
    """The builder copies the `actions` term of the cfg it is given (student env: the stock one)."""
    stock = p3.dhav1w_phase3_env_cfg(stage=5)
    stock.commands["gait_clock"] = GaitClockCommandCfg(mode="fixed")
    p3.build_teacher_groups(stock)
    teacher = _cfg()
    for group in ("teacher", "teacher_critic"):
        a, b = stock.observations[group], teacher.observations[group]
        assert list(a.terms) == list(b.terms), group
        for name in a.terms:
            ta, tb = a.terms[name], b.terms[name]
            assert ta.func is tb.func and ta.history_length == tb.history_length, (group, name)
            if name == "actions":
                assert ta.params == {} and tb.params == {"action_name": "tg"}
            else:
                assert repr(ta.params) == repr(tb.params), (group, name)
        assert a.enable_corruption == b.enable_corruption
    assert stock.observations["teacher"].enable_corruption == stock.observations["actor"].enable_corruption


# ---- mirror maps -------------------------------------------------------------------------------

def _involution(idx, sgn):
    assert sorted(idx.tolist()) == list(range(idx.numel()))
    assert torch.equal(idx[idx], torch.arange(idx.numel()))
    assert torch.equal(sgn * sgn[idx], torch.ones(idx.numel()))


def test_mirror_maps_involution_and_equivariance(stub_env):
    oi, osg, ai, asg = teacher_mirror_maps()
    assert oi.numel() == TEACHER_OBS_DIM and ai.numel() == 20
    _involution(oi, osg)
    _involution(ai, asg)
    # mirror-averaged map f(x) = (g(x) + M_a g(M_s x)) / 2 is equivariant: f(M_s x) = M_a f(x)
    torch.manual_seed(0)
    W = torch.randn(20, TEACHER_OBS_DIM)
    f = lambda x: 0.5 * (x @ W.T + ((x[:, oi] * osg) @ W.T)[:, ai] * asg)  # noqa: E731
    x = torch.randn(8, TEACHER_OBS_DIM)
    assert torch.allclose(f(x[:, oi] * osg), f(x)[:, ai] * asg, atol=1e-5)

    # The 20-d action map is the decoder's own symmetry: mirrored state + mirrored residual
    # decodes to the student's mirrored 16-d action (estimator._LEG_PERM / _LEG_SIGN).
    B, P = 64, [1, 0, 3, 2]
    gallop = torch.tensor([0.6, 0.5, 0.0, 0.1]).expand(B, 4)
    clk = SimpleNamespace(phase=torch.rand(B), freq=torch.full((B,), 2.5), swing=torch.full((B,), 0.72),
                          h_s=torch.full((B,), 0.05), offsets=gallop.clone(), time_on=torch.rand(B) * 0.4,
                          on=torch.ones(B, dtype=torch.bool))
    clk_m = SimpleNamespace(**{**vars(clk), "offsets": gallop[:, P].clone()})
    tw = torch.stack([4 + torch.rand(B), 0.3 * torch.randn(B), 0.5 * torch.randn(B)], -1)
    g = torch.nn.functional.normalize(torch.tensor([0.0, 0.0, -1.0]) + 0.1 * torch.randn(B, 3), dim=-1)
    res = 0.5 * torch.randn(B, 20)
    dec = GaitTGDecoder(B, "cpu", default_q16())
    vb = tw[:, 0] - 0.5 * torch.rand(B)                    # body forward speed: mirror-invariant
    out = dec(clk, tw, g, res, vb).raw16
    out_m = dec(clk_m, tw * torch.tensor([1.0, -1.0, -1.0]), g * torch.tensor([1.0, -1.0, 1.0]),
                res[:, ai] * asg, vb).raw16
    assert torch.allclose(out_m, out[:, list(_LEG_PERM)] * torch.tensor(_LEG_SIGN), atol=1e-5)

    # The clock block perm matches the clock command of the mirrored gait (other-lead gallop).
    env = stub_env(1, twist_vx=5.0)
    cmd = []
    for offs in ((0.6, 0.5, 0.0, 0.1), (0.5, 0.6, 0.1, 0.0)):
        term = GaitClockCommandCfg(mode="fixed", fixed=("gallop", 2.5, 0.72, 0.05)).build(env)
        term._resample_command(torch.arange(1))
        term.offsets[:] = torch.tensor(offs)
        term.phase[:] = 0.13
        term._update_command()
        cmd.append(term.command[0].clone())
    clock_cols = oi[367:377] - 367
    assert torch.allclose(cmd[1], cmd[0][clock_cols] * osg[367:377], atol=1e-6)
    # base_lin_vel (1, -1, 1), contacts swapped, tg_state wheels swapped
    assert osg[360:363].tolist() == [1.0, -1.0, 1.0]
    assert (oi[363:367] - 363).tolist() == P and (oi[377:381] - 377).tolist() == P
    assert torch.equal(oi[381:385], torch.arange(381, 385)) and bool((osg[363:] == 1).all())
    assert dataclasses.is_dataclass(GaitClockCommandCfg)
