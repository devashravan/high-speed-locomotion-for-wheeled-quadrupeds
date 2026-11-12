"""SprintTrotStable: config diff against SprintTrotExam, the four new reward
terms, and a real 8-env build."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from test_sprint import EXAM, _norm
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

STABLE = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStableXml-Dhav1w-Phase1"
NEW_REWARDS = {"calf_limit_overrun": -10.0, "hip_symmetry_avg": -1.0, "track_lin_vel_x_transient": -0.5}
ROUGH = ("random_rough", "hf_pyramid_slope", "hf_pyramid_slope_inv", "obstacles", "stairs")


# ------------------------------------------------------------------ config
def test_stable_env_changes_only_the_exam_and_the_listed_rewards():
    env, ref = load_env_cfg(STABLE), load_env_cfg(EXAM)
    R, Rr = env.rewards, ref.rewards
    for name, w in NEW_REWARDS.items():
        assert R.pop(name).weight == w
    assert R["stance_width"].params.pop("min_half_width") == 0.17
    assert Rr["stance_width"].params.pop("min_half_width") == 0.15
    yaw, yaw_r = R["track_ang_vel_z_barrier"], Rr["track_ang_vel_z_barrier"]
    assert yaw.func is xr.terrain_scaled and yaw_r.func is xr.track_vel_barrier
    assert yaw.weight == yaw_r.weight == -0.1
    p = dict(yaw.params)
    assert p.pop("_inner") == "xterra_loco.mjlab.tasks.velocity.mdp.rewards.track_vel_barrier"
    assert p.pop("_gains") == {n: 2.0 for n in ROUGH}
    assert (p.pop("speed_gain"), p.pop("speed_ref")) == (1.0, 3.0)
    assert p == yaw_r.params  # margin, delta, axis, command unchanged
    yaw.func, yaw.params = yaw_r.func, yaw_r.params
    tw, twr = env.commands["twist"], ref.commands["twist"]
    assert (tw.band_settle_s, tw.band_push_skip_s, tw.rise_min_gap) == (2.0, 1.0, 1.0)
    tw.band_settle_s, tw.band_push_skip_s, tw.rise_min_gap = twr.band_settle_s, None, None
    sp, spr = env.curriculum["speed_levels"].params, ref.curriculum["speed_levels"].params
    assert (sp["max_abs_err_up"], sp["max_abs_err_up_frac"], sp["max_abs_err_down"], sp["max_abs_err_down_frac"],
            sp.pop("min_accel_frac")) == (0.35, 0.08, 0.5, 0.14, 0.75)
    sp["max_abs_err_up_frac"], sp["max_abs_err_down_frac"] = spr["max_abs_err_up_frac"], spr["max_abs_err_down_frac"]
    # Terrain, pushes, events, gait terms, observations, actions: all untouched.
    assert _norm(env) == _norm(ref)


def test_stable_drops_the_steady_terms():
    R = load_env_cfg(STABLE).rewards
    for name in ("leg_power_low_speed", "speed_gap_closing", "push_recovery_lateral"):
        assert name not in R


def test_stable_rl_cfg_is_the_exam_one_with_wheel_std_025():
    cfg, ref = load_rl_cfg(STABLE), load_rl_cfg(EXAM)
    assert _norm(cfg) == _norm(ref)
    assert cfg.algorithm.wheel_std_max == 0.25 and cfg.algorithm.project_std
    assert cfg.algorithm.moe_gate_entropy_coef == 0.0


def test_no_term_relies_on_an_unresolved_default_selector():
    """The manager resolves only SceneEntityCfgs in ``params``: a function's
    default selector keeps joint_ids = every joint (SprintTrotSteady's
    leg_power_low_speed charged the wheels this way)."""
    import importlib
    import inspect

    from mjlab.managers.scene_entity_config import SceneEntityCfg

    cfg = load_env_cfg(STABLE)
    bad = []
    for group in (cfg.rewards, cfg.terminations, cfg.observations["actor"].terms, cfg.observations["critic"].terms):
        for name, t in group.items():
            fn = t.func
            if inspect.isclass(fn):
                continue
            if fn.__name__ in ("speed_relaxed", "terrain_scaled"):
                mod, attr = t.params["_inner"].rsplit(".", 1)
                fn = getattr(importlib.import_module(mod), attr)
            for pname, p in inspect.signature(fn).parameters.items():
                d = p.default
                if isinstance(d, SceneEntityCfg) and pname not in t.params and (
                        d.joint_names is not None or d.body_names is not None):
                    bad.append(f"{name}.{pname}")
    assert bad == []


# ------------------------------------------------------------------ rewards
def _joint_env(q, lim):
    data = SimpleNamespace(joint_pos=torch.tensor(q), joint_pos_limits=torch.tensor(lim))
    return SimpleNamespace(scene={"robot": SimpleNamespace(data=data)})


def test_joint_limit_overrun_charges_from_the_margin_against_the_hard_limit():
    lim = [[[-2.8, -0.86]] * 2] * 3
    q = [[-1.5, -1.5],          # well inside: free
         [-0.88, -0.86],        # 0.03 and 0.05 into the margin
         [-0.80, -2.78]]        # 0.06 past the stop (+0.05 margin), 0.03 into the lower margin
    env = _joint_env(q, lim)
    cfg = SimpleNamespace(name="robot", joint_ids=[0, 1])
    out = xr.joint_limit_overrun(env, margin=0.05, asset_cfg=cfg)
    assert out.tolist() == pytest.approx([0.0, 0.03 + 0.05, 0.11 + 0.03])


def _hip_env(n, wz=0.0, step_dt=0.02):
    q = torch.zeros(n, 4)
    cmd = torch.zeros(n, 3)
    cmd[:, 0], cmd[:, 2] = 4.0, wz
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=SimpleNamespace(joint_pos=q))}, step_dt=step_dt,
                          episode_length_buf=torch.full((n,), 10),
                          command_manager=SimpleNamespace(get_command=lambda name: cmd))
    return env, q


def _run_hip(env, q, seq, steps=200):
    cfg = SimpleNamespace(name="robot", joint_ids=[0, 1, 2, 3])
    out = None
    for k in range(steps):
        q[:] = torch.tensor(seq(k))
        out = xr.hip_symmetry_avg(env, "twist", tau_s=1.0, dead_zone=0.02, asset_cfg=cfg)
    return out


def test_hip_symmetry_avg_ignores_the_trot_and_charges_a_lopsided_stance():
    # Trot: each pair alternates +-0.1 rad of mismatch every 0.2 s -> averages out.
    env, q = _hip_env(1)
    trot = lambda k: [[0.1, 0.0, 0.0, -0.1]] if (k // 10) % 2 else [[0.0, -0.1, 0.1, 0.0]]
    assert float(_run_hip(env, q, trot)[0]) < 0.02
    # Lopsided like model_21999 at 5 m/s: front sum -0.083, rear -0.133.
    env, q = _hip_env(1)
    lop = lambda k: [[-0.233, 0.150, -0.307, 0.174]]
    assert float(_run_hip(env, q, lop)[0]) == pytest.approx((0.083 - 0.02) + (0.133 - 0.02), abs=0.01)
    # Symmetric (mirrored) stance, however wide or narrow: free.
    env, q = _hip_env(1)
    assert float(_run_hip(env, q, lambda k: [[-0.2, 0.2, -0.3, 0.3]])[0]) == 0.0


def test_hip_symmetry_avg_is_off_while_turning_and_restarts_each_episode():
    env, q = _hip_env(1, wz=1.0)
    assert float(_run_hip(env, q, lambda k: [[-0.3, 0.1, -0.3, 0.1]])[0]) == 0.0
    env, q = _hip_env(1)
    _run_hip(env, q, lambda k: [[-0.3, 0.1, -0.3, 0.1]])
    env.episode_length_buf[:] = 1  # new episode, now symmetric: no carried mean
    assert float(_run_hip(env, q, lambda k: [[0.0, 0.0, 0.0, 0.0]], steps=1)[0]) == 0.0


def _terrain_env(types, names, curriculum=True):
    gen = SimpleNamespace(sub_terrains={n: None for n in names}, curriculum=curriculum)
    return SimpleNamespace(
        scene=SimpleNamespace(terrain=SimpleNamespace(terrain_types=torch.tensor(types))),
        cfg=SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(terrain_generator=gen))),
    )


def test_terrain_scaled_multiplies_by_the_column_gain():
    names = ("flat", "random_rough", "obstacles")
    env = _terrain_env([0, 1, 2, 1], names)
    inner = "xterra_loco.mjlab.tasks.velocity.mdp.rewards.speed_gate"
    env.command_manager = SimpleNamespace(get_command=lambda n: torch.tensor([[5.0, 0, 0]] * 4))
    out = xr.terrain_scaled(env, inner, {"random_rough": 2.0, "obstacles": 3.0}, command_name="twist")
    assert out.tolist() == [1.0, 2.0, 3.0, 2.0]
    # A second wrapper on the same inner with other gains gets its own table.
    out = xr.terrain_scaled(env, inner, {"random_rough": 5.0}, command_name="twist")
    assert out.tolist() == [1.0, 5.0, 1.0, 5.0]
    with pytest.raises(ValueError):
        xr.terrain_scaled(env, inner, {"lava": 2.0}, command_name="twist")
    env = _terrain_env([1, 1, 1, 1], names, curriculum=False)  # play: no columns
    env.command_manager = SimpleNamespace(get_command=lambda n: torch.tensor([[5.0, 0, 0]] * 4))
    assert xr.terrain_scaled(env, inner, {"random_rough": 2.0}, command_name="twist").tolist() == [1.0] * 4


def test_transient_charges_the_gap_only_after_a_resample_and_overshoot_equally():
    cmd = torch.tensor([[3.0, 0, 0], [3.0, 0, 0], [3.0, 0, 0], [0.2, 0, 0], [-2.0, 0, 0]])
    v = torch.tensor([[1.0, 0, 0], [5.0, 0, 0], [1.0, 0, 0], [1.0, 0, 0], [-1.0, 0, 0]])
    term = SimpleNamespace(time_since_resample=torch.tensor([0.5, 0.5, 2.5, 0.5, 1.0]))
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=v))},
                          command_manager=SimpleNamespace(get_command=lambda n: cmd, get_term=lambda n: term))
    out = xr.track_lin_vel_x_transient(env, "twist", window_s=2.0, min_cmd=0.5)
    # lag 2, overshoot 2, settled (off), slow command (off), reverse lag 1
    assert out.tolist() == [2.0, 2.0, 0.0, 0.0, 1.0]
    term.time_since_resample = None
    assert xr.track_lin_vel_x_transient(env, "twist").tolist() == [0.0] * 5


# ------------------------------------------------------------------ real env
N = 8


@pytest.fixture(scope="module")
def env():
    cfg = load_env_cfg(STABLE)
    cfg.scene.num_envs = N
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    e.reset()
    yield e
    e.close()


def test_new_terms_resolve_the_right_joints(env):
    robot = env.scene["robot"]
    rm = env.reward_manager
    calf = rm.get_term_cfg("calf_limit_overrun").params["asset_cfg"]
    assert [robot.joint_names[i] for i in calf.joint_ids] == ["FL_calf_joint", "FR_calf_joint",
                                                             "RL_calf_joint", "RR_calf_joint"]
    hip = rm.get_term_cfg("hip_symmetry_avg").params["asset_cfg"]
    assert [robot.joint_names[i] for i in hip.joint_ids] == ["FL_hip_joint", "FR_hip_joint",
                                                            "RL_hip_joint", "RR_hip_joint"]
    lim = robot.data.joint_pos_limits[0, calf.joint_ids]
    assert lim[:, 1].tolist() == pytest.approx([-0.86] * 4)  # hard limit, not the soft one


def test_every_reward_term_is_finite_and_the_new_costs_signed(env):
    rm = env.reward_manager
    neg = [rm.active_terms.index(n) for n in (*NEW_REWARDS, "track_ang_vel_z_barrier", "stance_width")]
    for _ in range(40):
        env.step(torch.zeros(N, env.action_manager.total_action_dim))
        assert torch.isfinite(rm._step_reward).all()
        assert (rm._step_reward[:, neg] <= 0).all()
    assert env._xt_hip_sym_ema.shape == (N, 2)


# ------------------------------------------------------------------ relax
RELAX = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStableRelaxXml-Dhav1w-Phase1"


def test_relax_changes_only_the_raise_bar():
    env, ref = load_env_cfg(RELAX), load_env_cfg(STABLE)
    sp = env.curriculum["speed_levels"].params
    assert sp["max_abs_err_up_frac"] == 0.10 and ref.curriculum["speed_levels"].params["max_abs_err_up_frac"] == 0.08
    sp["max_abs_err_up_frac"] = 0.08
    assert _norm(env) == _norm(ref)
    assert _norm(load_rl_cfg(RELAX)) == _norm(load_rl_cfg(STABLE))
    assert "speed_levels" not in load_env_cfg(RELAX, play=True).curriculum
