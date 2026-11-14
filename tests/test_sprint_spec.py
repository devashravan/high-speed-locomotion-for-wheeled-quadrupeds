"""SprintTrotSpec: PS terrains without stairs, vx 6.5 / vy 0.6 / wz 1.1,
whole-body payload, lateral-biased pushes, changing wheel friction,
per-terrain speed caps, speed-scaled heading hold, mirror loss 0.3."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.dr.body import _reconstruct_pseudo_inertia_J
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from test_sprint import _norm
from xterra_loco.mjlab.tasks.velocity.mdp import curriculums
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

SPEC = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotSpecBlendXml-Dhav1w-Phase1"
BLEND = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotSweepWideBlendXml-Dhav1w-Phase1"
COLUMNS = ("flat", "random_rough", "hf_pyramid_slope", "hf_pyramid_slope_inv", "obstacles", "blocks", "drop")
CHANGED_REWARDS = ("track_lin_vel_x", "track_lin_vel_y", "directional_progress", "sprint_speed",
                   "heading_hold", "track_ang_vel_z_barrier")


# ------------------------------------------------------------------ config
def test_spec_keeps_the_deploy_contract_and_the_network():
    env, ref = load_env_cfg(SPEC), load_env_cfg(BLEND)
    for k in ref.observations:
        assert _norm(env.observations[k]) == _norm(ref.observations[k]), k
    assert list(env.observations) == list(ref.observations)
    assert _norm(env.actions) == _norm(ref.actions)
    assert _norm(env.scene.entities) == _norm(ref.scene.entities)  # robot, actuators
    assert (env.sim, env.decimation, env.episode_length_s) == (ref.sim, ref.decimation, ref.episode_length_s)
    assert _norm(env.terminations) == _norm(ref.terminations)
    cfg, rcfg = load_rl_cfg(SPEC), load_rl_cfg(BLEND)
    assert (cfg.algorithm.symmetry_coef, rcfg.algorithm.symmetry_coef) == (0.3, 0.1)
    cfg.algorithm.symmetry_coef = rcfg.algorithm.symmetry_coef
    assert _norm(cfg) == _norm(rcfg)


def test_spec_env_changes_only_the_listed_terms():
    env, ref = load_env_cfg(SPEC), load_env_cfg(BLEND)
    # terrain: the PS columns, shares sum to one, stairs gone
    subs = env.scene.terrain.terrain_generator.sub_terrains
    assert tuple(subs) == COLUMNS
    assert sum(s.proportion for s in subs.values()) == pytest.approx(1.0)
    assert subs["random_rough"].scale_with_difficulty and subs["random_rough"].noise_range == (0.01, 0.10)
    assert subs["blocks"].height_range == (0.03, 0.15)
    assert (subs["drop"].min_drop, subs["drop"].drop_height) == (0.03, 0.15)
    ref_subs = ref.scene.terrain.terrain_generator.sub_terrains
    for name in ("flat", "hf_pyramid_slope", "hf_pyramid_slope_inv", "obstacles"):
        a, b = copy.copy(subs[name]), copy.copy(ref_subs[name])
        a.proportion = b.proportion
        assert _norm(a) == _norm(b), name  # geometry unchanged
    # commands
    tw, rtw = env.commands["twist"], ref.commands["twist"]
    assert (tw.ranges.lin_vel_y, tw.ranges.ang_vel_z) == ((-0.6, 0.6), (-1.1, 1.1))
    assert tw.max_lat_acc == pytest.approx(1.1 * 4.5) and tw.sprint_range == (3.5, 6.5)
    assert tw.terrain_yaw_caps == {} and tw.terrain_cap_metrics
    assert tw.terrain_speed_caps == {"random_rough": 4.5, "obstacles": 4.0, "hf_pyramid_slope": 3.0,
                                     "hf_pyramid_slope_inv": 3.0, "blocks": 3.0, "drop": 3.0}
    for f in ("ranges", "max_lat_acc", "sprint_range", "terrain_speed_caps", "terrain_yaw_caps",
              "terrain_cap_metrics"):
        setattr(tw, f, getattr(rtw, f))
    assert _norm(env.commands) == _norm(ref.commands)
    # rewards: one new term, six changed, the rest untouched
    assert list(env.rewards) == list(ref.rewards) + ["push_recovery_lateral"]
    assert env.rewards.pop("push_recovery_lateral").weight == -0.5
    R, Rr = env.rewards, ref.rewards
    assert R["track_lin_vel_x"].params["std_max"] == pytest.approx(2.6)
    assert (R["track_lin_vel_y"].params["std_min"], R["track_lin_vel_y"].params["std_max"]) == (0.3, 0.3)
    assert R["directional_progress"].params["max_progress_rate"] == 6.5
    assert R["sprint_speed"].params["v_ceiling"] == 6.5
    h, hr = R["heading_hold"], Rr["heading_hold"]
    assert h.func is xr.speed_scaled and h.weight == hr.weight and h.params["_gain"] == 0.5
    assert {k: v for k, v in h.params.items() if not k.startswith("_")} == hr.params
    assert set(R["track_ang_vel_z_barrier"].params["_gains"]) == set(COLUMNS) - {"flat"}
    for name in CHANGED_REWARDS:
        R.pop(name), Rr.pop(name)
    assert _norm(R) == _norm(Rr)
    # curriculum
    C, Cr = env.curriculum, ref.curriculum
    assert C["speed_levels"].params["x_max"] == 6.5 and C["tracking_weights"].params["cap_full"] == 6.5
    assert C["terrain_levels"].params["promote_ratio_by_terrain"] == {}
    assert C.pop("terrain_speed_caps").params["caps"]["hf_pyramid_slope"] == (3.0, 5.0)
    C["speed_levels"].params["x_max"] = Cr["speed_levels"].params["x_max"]
    C["tracking_weights"].params["cap_full"] = Cr["tracking_weights"].params["cap_full"]
    C["terrain_levels"].params["promote_ratio_by_terrain"] = Cr["terrain_levels"].params["promote_ratio_by_terrain"]
    assert _norm(C) == _norm(Cr)
    # events
    E, Er = env.events, ref.events
    assert set(E) == (set(Er) - {"base_inertia"}) | {"friction_change", "payload"}
    push = E["push_force"].params
    assert (push["force_magnitude"], push["duration_s"], push["lateral_frac"]) == ((200.0, 300.0), (0.1, 0.2), 0.7)
    assert E["foot_friction"].mode == "reset" and E["friction_change"].interval_range_s == (4.0, 8.0)
    pay = E["payload"].params
    assert (pay["mass_range"], pay["zero_frac"], pay["com_shift_z"]) == ((10.0, 20.0), 0.25, (0.0, 0.14))
    for name in ("reset_base", "reset_robot_joints", "encoder_bias", "yaw_moment"):
        assert _norm(E[name]) == _norm(Er[name]), name
    assert list(E)[:5] == [n for n in Er if n not in ("base_inertia", "foot_friction")]  # step order kept


def test_spec_play_cfg_commands_the_full_envelope():
    play = load_env_cfg(SPEC, play=True)
    tw = play.commands["twist"]
    assert (tw.ranges.lin_vel_x[1], tw.ranges.lin_vel_y, tw.ranges.ang_vel_z) == (6.5, (-0.6, 0.6), (-1.1, 1.1))
    assert not play.curriculum and "payload" not in play.events


# ------------------------------------------------------------------ payload maths
def _inertia_tensor(inertia, iquat):
    from mjlab.utils.lab_api.math import matrix_from_quat

    R = matrix_from_quat(iquat)
    return R @ torch.diag_embed(inertia) @ R.mT


def test_payload_position_moves_the_whole_body_com_by_delta():
    g = torch.Generator().manual_seed(0)
    c0 = torch.tensor([0.01, -0.02, -0.05])
    m0 = 22.9
    m_p = 10.0 + 10.0 * torch.rand(64, generator=g)
    delta = (torch.rand(64, 3, generator=g) - 0.5) * torch.tensor([0.14, 0.14, 0.28])
    p = xdr.payload_position_for_com_shift(c0, m0, m_p, delta)
    com = (m0 * c0 + m_p[:, None] * p) / (m0 + m_p)[:, None]
    assert torch.allclose(com - c0, delta, atol=1e-6)
    # 10 kg and a +14 cm whole-body shift: the box sits 0.46 m above c0
    p1 = xdr.payload_position_for_com_shift(c0, m0, torch.tensor([10.0]), torch.tensor([[0.0, 0.0, 0.14]]))
    assert float(p1[0, 2] - c0[2]) == pytest.approx(0.14 * 32.9 / 10.0)


def test_box_payload_adds_mass_com_and_parallel_axis_inertia():
    n = 5
    mass = torch.full((n,), 8.079, dtype=torch.float64)
    ipos = torch.tensor([[0.01, 0.002, -0.01]], dtype=torch.float64).repeat(n, 1)
    inertia = torch.tensor([[0.05, 0.12, 0.15]], dtype=torch.float64).repeat(n, 1)
    iquat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64).repeat(n, 1)
    m_p = torch.tensor([0.0, 10.0, 12.5, 15.0, 20.0], dtype=torch.float64)
    p = torch.tensor([[0.0, 0.0, 0.0], [0.2, -0.1, 0.3], [-0.15, 0.1, 0.2], [0.0, 0.2, 0.4], [0.1, 0.1, 0.1]],
                     dtype=torch.float64)
    a = (0.10, 0.08, 0.05)
    m2, c2, I2, q2 = xdr.add_box_payload(mass, ipos, inertia, iquat, m_p, p, a)
    assert torch.allclose(m2, mass + m_p)
    assert torch.allclose(c2, (mass[:, None] * ipos + m_p[:, None] * p) / (mass + m_p)[:, None])
    # reference: each part's inertia about the new COM by the parallel-axis theorem
    eye = torch.eye(3, dtype=torch.float64)

    def shift(I, m, d):
        return I + m[:, None, None] * ((d * d).sum(-1)[:, None, None] * eye - d[:, :, None] * d[:, None, :])

    box = torch.tensor([a[1] ** 2 + a[2] ** 2, a[0] ** 2 + a[2] ** 2, a[0] ** 2 + a[1] ** 2], dtype=torch.float64)
    I_box = m_p[:, None, None] * torch.diag(box) / 3.0
    ref = shift(_inertia_tensor(inertia, iquat), mass, ipos - c2) + shift(I_box, m_p, p - c2)
    assert torch.allclose(_inertia_tensor(I2, q2), ref, atol=1e-9)
    assert (I2 > 0).all()
    J = _reconstruct_pseudo_inertia_J(m2, c2, I2, q2)
    assert (torch.linalg.eigvalsh(J) > 0).all()  # physically consistent


# ------------------------------------------------------------------ push, friction, reward kernels
def test_lateral_push_heading_points_at_the_body_side():
    n = 4000
    g = torch.Generator().manual_seed(1)
    yaw = (torch.rand(n, generator=g) - 0.5) * 2 * math.pi
    h = xdr.lateral_push_heading(yaw, torch.rand(n, generator=g), torch.rand(n, generator=g), math.radians(30))
    rel = torch.atan2(torch.sin(h - yaw), torch.cos(h - yaw))
    off = torch.minimum((rel - math.pi / 2).abs(), (rel + math.pi / 2).abs())
    assert (off <= math.radians(30) + 1e-5).all()
    left = (rel > 0).float().mean()
    assert 0.45 < float(left) < 0.55


def test_friction_mix_shares_one_value_except_the_split_fraction():
    torch.manual_seed(2)
    v = xdr.friction_mix_values(20000, 4, (0.25, 1.5), 0.25, "cpu")
    assert v.shape == (20000, 4) and float(v.min()) >= 0.25 and float(v.max()) <= 1.5
    same = (v == v[:, :1]).all(dim=1).float().mean()
    assert float(same) == pytest.approx(0.75, abs=0.02)
    assert (xdr.friction_mix_values(100, 4, (0.25, 1.5), 0.0, "cpu").std(dim=1) == 0).all()


def _k_inner(env, k):
    return torch.full((3,), float(k))


def test_speed_scaled_grows_with_the_commanded_forward_speed():
    cmd = torch.tensor([[0.0, 0.3, 0.1], [2.0, 0.0, 0.0], [-6.0, 0.0, 0.0]])
    env = SimpleNamespace(command_manager=SimpleNamespace(get_command=lambda name: cmd))
    out = xr.speed_scaled(env, _inner=f"{__name__}._k_inner", _cmd="twist", _gain=0.5, k=3.0)
    assert torch.allclose(out, torch.tensor([3.0, 6.0, 12.0]))


# ------------------------------------------------------------------ terrain speed-cap curriculum
def _tcap_env(types):
    n = len(types)
    gen = SimpleNamespace(sub_terrains={k: None for k in COLUMNS}, curriculum=True)
    terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_generator=gen), terrain_types=torch.tensor(types))
    z = lambda: torch.zeros(n)  # noqa: E731
    twist = SimpleNamespace(
        metrics={"tcap_err": z(), "tcap_mag": z(), "tcap_cnt": z()},
        is_sprint_env=torch.zeros(n, dtype=torch.bool),
        cfg=SimpleNamespace(terrain_speed_caps={"random_rough": 4.5}),
        _cap_table="cached",
    )
    env = SimpleNamespace(
        command_manager=SimpleNamespace(get_term=lambda name: twist),
        termination_manager=SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool)),
        common_step_counter=10_000, scene=SimpleNamespace(terrain=terrain),
    )
    return env, twist


def _window(env, twist, rel_err, cap, falls=0.0, sprint_falls=False):
    n = twist.metrics["tcap_cnt"].numel()
    twist.metrics["tcap_cnt"][:] = 200.0
    twist.metrics["tcap_mag"][:] = 200.0 * cap
    twist.metrics["tcap_err"][:] = 200.0 * cap * rel_err
    fell = torch.zeros(n, dtype=torch.bool)
    fell[: int(round(falls * n))] = True
    env.termination_manager.terminated = fell
    twist.is_sprint_env = fell.clone() if sprint_falls else torch.zeros(n, dtype=torch.bool)
    params = load_env_cfg(SPEC).curriculum["terrain_speed_caps"].params
    return curriculums.terrain_speed_caps_from_tracking(env, torch.arange(n), **params)


SLOPE = COLUMNS.index("hf_pyramid_slope")


def test_terrain_cap_rises_on_good_tracking_for_that_column_only():
    env, twist = _tcap_env([SLOPE] * 300)
    out = _window(env, twist, rel_err=0.1, cap=3.0)
    assert env._xt_speed_tcap["hf_pyramid_slope"]["cap"] == pytest.approx(3.25)
    assert twist.cfg.terrain_speed_caps["hf_pyramid_slope"] == pytest.approx(3.25)
    assert twist.cfg.terrain_speed_caps["blocks"] == 3.0 and twist.cfg.terrain_speed_caps["random_rough"] == 4.5
    assert twist._cap_table is None  # cached table dropped
    assert float(out["cap/hf_pyramid_slope"]) == pytest.approx(3.25)
    assert float(out["rel_err/hf_pyramid_slope"]) == pytest.approx(0.1, rel=1e-4)
    _window(env, twist, rel_err=0.1, cap=3.25)  # within the cooldown: judged, not moved
    assert env._xt_speed_tcap["hf_pyramid_slope"]["cap"] == pytest.approx(3.25)
    env.common_step_counter += 480
    _window(env, twist, rel_err=0.1, cap=3.25)
    assert env._xt_speed_tcap["hf_pyramid_slope"]["cap"] == pytest.approx(3.5)


def test_terrain_cap_falls_on_poor_tracking_or_falls_within_its_bounds():
    env, twist = _tcap_env([SLOPE] * 300)
    _window(env, twist, rel_err=0.5, cap=3.0)
    assert env._xt_speed_tcap["hf_pyramid_slope"]["cap"] == pytest.approx(2.75)
    env, twist = _tcap_env([SLOPE] * 300)
    _window(env, twist, rel_err=0.1, cap=3.0, falls=0.3)
    assert env._xt_speed_tcap["hf_pyramid_slope"]["cap"] == pytest.approx(2.75)
    env, twist = _tcap_env([SLOPE] * 300)  # sprint-segment falls are not charged
    _window(env, twist, rel_err=0.1, cap=3.0, falls=0.3, sprint_falls=True)
    assert env._xt_speed_tcap["hf_pyramid_slope"]["cap"] == pytest.approx(3.25)
    env, twist = _tcap_env([SLOPE] * 300)
    env._xt_speed_tcap = {"hf_pyramid_slope": {**curriculums._fresh_tcap_state(2.0)}}
    _window(env, twist, rel_err=0.9, cap=2.0)
    assert env._xt_speed_tcap["hf_pyramid_slope"]["cap"] == 2.0  # floor
    env, twist = _tcap_env([SLOPE] * 300)
    env._xt_speed_tcap = {"hf_pyramid_slope": {**curriculums._fresh_tcap_state(5.0)}}
    _window(env, twist, rel_err=0.05, cap=5.0)
    assert env._xt_speed_tcap["hf_pyramid_slope"]["cap"] == 5.0  # ceiling


def test_terrain_cap_ignores_the_first_reset_and_short_windows():
    env, twist = _tcap_env([SLOPE] * 300)
    env.common_step_counter = 0
    _window(env, twist, rel_err=0.1, cap=3.0)
    assert env._xt_speed_tcap["hf_pyramid_slope"]["cnt"] == 0.0
    env, twist = _tcap_env([SLOPE] * 50)  # 50 episodes < min_episodes
    _window(env, twist, rel_err=0.1, cap=3.0)
    st = env._xt_speed_tcap["hf_pyramid_slope"]
    assert st["cap"] == 3.0 and st["eps"] == 50.0


# ------------------------------------------------------------------ real env
N = 8


@pytest.fixture(scope="module")
def env():
    cfg = load_env_cfg(SPEC)
    cfg.scene.num_envs = N
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    e.reset()
    yield e
    e.close()


def _robot_com_base(env, i, pay):
    """Whole-robot COM in the base frame at the default pose, with env i's
    randomized base inertials, from a CPU MuJoCo pass."""
    m = copy.deepcopy(env.sim.mj_model)
    b = int(pay._body[0])
    mod = env.sim.model
    m.body_mass[b] = float(mod.body_mass[i, b])
    m.body_ipos[b] = mod.body_ipos[i, b].cpu().numpy()
    m.body_inertia[b] = mod.body_inertia[i, b].cpu().numpy()
    m.body_iquat[b] = mod.body_iquat[i, b].cpu().numpy()
    d = mujoco.MjData(m)
    robot = env.scene["robot"]
    fq = robot.indexing.free_joint_q_adr.cpu().numpy()
    d.qpos[fq[:3]] = 0.0
    d.qpos[fq[3:7]] = (1.0, 0.0, 0.0, 0.0)
    d.qpos[robot.indexing.joint_q_adr.cpu().numpy()] = robot.data.default_joint_pos[0].cpu().numpy()
    mujoco.mj_kinematics(m, d)
    ids = robot.indexing.body_ids.cpu().numpy()
    mass = m.body_mass[ids]
    com = (mass[:, None] * d.xipos[ids]).sum(0) / mass.sum()
    return d.xmat[b].reshape(3, 3).T @ (com - d.xpos[b]), float(mass.sum())


def test_payload_moves_the_whole_robot_com_in_the_sim_model(env):
    pay = env.event_manager.get_term_cfg("payload").func
    c0, m0 = pay.nominal_com(env)
    assert 20.0 < m0 < 26.0
    for _ in range(3):  # several draws, so carriers and empty envs both occur
        ids = torch.arange(N, device=env.device)
        pay(env, ids, **{k: v for k, v in env.cfg.events["payload"].params.items() if k != "asset_cfg"})
        for i in range(N):
            com, mass = _robot_com_base(env, i, pay)
            assert mass == pytest.approx(m0 + float(pay.payload_kg[i]), abs=1e-3)
            np.testing.assert_allclose(com, (c0 + pay.com_shift[i]).cpu().numpy(), atol=2e-4)
            if float(pay.payload_kg[i]) == 0.0:
                b = int(pay._body[0])
                assert float(env.sim.model.body_mass[i, b]) == pytest.approx(float(env.sim.mj_model.body_mass[b]))
            else:
                assert 10.0 <= float(pay.payload_kg[i]) <= 20.0
    exam = getattr(env, "_xt_speed_exam_env", None)
    if exam is not None and bool(exam.any()):
        assert (pay.payload_kg[exam] == 0).all()


def test_spec_env_steps_with_finite_signed_rewards_and_terrain_caps(env):
    names = list(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    assert tuple(names) == COLUMNS and env.scene.terrain.terrain_origins.shape[1] == len(COLUMNS)
    tw = env.command_manager.get_term("twist")
    rm = env.reward_manager
    neg = [rm.active_terms.index(n) for n in ("heading_hold", "push_recovery_lateral")]
    friction = env.sim.model.geom_friction
    for _ in range(40):
        env.step(torch.zeros(N, env.action_manager.total_action_dim))
        assert torch.isfinite(rm._step_reward).all()
        assert (rm._step_reward[:, neg] <= 0).all()
        for k in ("tcap_err", "tcap_mag", "tcap_cnt"):
            assert (tw.metrics[k] >= 0).all()
    # commands on a capped column never exceed its cap
    caps = tw.cfg.terrain_speed_caps
    cols = env.scene.terrain.terrain_types.long()
    norm = torch.linalg.norm(tw.vel_command_b[:, :2], dim=1)
    for i in range(N):
        cap = caps.get(names[int(cols[i])])
        if cap is not None:
            assert float(norm[i]) <= cap + 1e-5
        assert abs(float(tw.vel_command_b[i, 2])) <= 1.1 + 1e-5
    wheels = env.event_manager.get_term_cfg("foot_friction").params["asset_cfg"]
    gids = env.scene["robot"].indexing.geom_ids[wheels.geom_ids].long()
    mu = friction[:, gids, 0]
    assert float(mu.min()) >= 0.25 - 1e-6 and float(mu.max()) <= 1.5 + 1e-6
