"""SprintTrotSteady: settled/unpushed speed exam with an acceleration floor,
4-20 cm obstacles without stairs, longer pushes, push recovery, speed-scaled
yaw barrier, gap closing and low-speed leg power."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from test_sprint import EXAM, _norm
from xterra_loco.mjlab.tasks.velocity.mdp import curriculums
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

STEADY = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotSteadyXml-Dhav1w-Phase1"
NEW_REWARDS = ("push_recovery_lateral", "speed_gap_closing", "leg_power_low_speed")


# ------------------------------------------------------------------ config
def test_steady_env_changes_only_exam_terrain_pushes_and_the_new_rewards():
    env, ref = load_env_cfg(STEADY), load_env_cfg(EXAM)
    R, Rr = env.rewards, ref.rewards
    for name, w in {"push_recovery_lateral": -0.5, "speed_gap_closing": 0.5, "leg_power_low_speed": -2.0}.items():
        assert R.pop(name).weight == w
    yaw = R["track_ang_vel_z_barrier"].params
    assert (yaw.pop("speed_gain"), yaw.pop("speed_ref")) == (1.0, 3.0)
    tw, twr = env.commands["twist"], ref.commands["twist"]
    assert (tw.band_settle_s, tw.band_push_skip_s, tw.rise_min_gap) == (2.0, 1.0, 1.0)
    tw.band_settle_s, tw.band_push_skip_s, tw.rise_min_gap = twr.band_settle_s, None, None
    assert "stairs" not in tw.terrain_speed_caps and "stairs" not in tw.terrain_yaw_caps
    tw.terrain_speed_caps, tw.terrain_yaw_caps = twr.terrain_speed_caps, twr.terrain_yaw_caps
    sp, spr = env.curriculum["speed_levels"].params, ref.curriculum["speed_levels"].params
    assert (sp["max_abs_err_up"], sp["max_abs_err_up_frac"], sp["max_abs_err_down"], sp["max_abs_err_down_frac"],
            sp.pop("min_accel_frac")) == (0.35, 0.08, 0.5, 0.14, 0.75)
    sp["max_abs_err_up_frac"], sp["max_abs_err_down_frac"] = spr["max_abs_err_up_frac"], spr["max_abs_err_down_frac"]
    tl = env.curriculum["terrain_levels"].params
    assert "stairs" not in tl["promote_ratio_by_terrain"]
    tl["promote_ratio_by_terrain"] = ref.curriculum["terrain_levels"].params["promote_ratio_by_terrain"]
    subs, subs_r = env.scene.terrain.terrain_generator.sub_terrains, ref.scene.terrain.terrain_generator.sub_terrains
    assert "stairs" not in subs
    assert sum(s.proportion for s in subs.values()) == pytest.approx(1.0)  # shares still sum to one
    obs, obs_r = subs["obstacles"], subs_r["obstacles"]
    assert obs.obstacle_height_range == (0.04, 0.20)
    assert obs.proportion == pytest.approx(obs_r.proportion + subs_r["stairs"].proportion)
    obs.obstacle_height_range, obs.proportion = obs_r.obstacle_height_range, obs_r.proportion
    subs_r.pop("stairs")
    push = env.events["push_force"].params
    assert push["duration_s"] == (0.1, 0.2)
    push["duration_s"] = ref.events["push_force"].params["duration_s"]
    assert _norm(env) == _norm(ref)


def test_steady_rl_cfg_adds_only_the_gate_entropy_loss():
    cfg, ref = load_rl_cfg(STEADY), load_rl_cfg(EXAM)
    assert cfg.algorithm.moe_gate_entropy_coef == 0.01 and ref.algorithm.moe_gate_entropy_coef == 0.0
    cfg.algorithm.moe_gate_entropy_coef = 0.0
    assert _norm(cfg) == _norm(ref)
    assert cfg.actor == ref.actor and cfg.critic == ref.critic  # same network: Exam checkpoints resume


# ------------------------------------------------------------------ rewards
def _vx_env(cmd_x, step_dt=0.02):
    v = torch.zeros(len(cmd_x), 3)
    c = torch.zeros(len(cmd_x), 3)
    c[:, 0] = torch.tensor(cmd_x)
    robot = SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=v, root_link_ang_vel_b=torch.zeros_like(v)))
    env = SimpleNamespace(scene={"robot": robot}, step_dt=step_dt,
                          command_manager=SimpleNamespace(get_command=lambda n: c),
                          episode_length_buf=torch.full((len(cmd_x),), 10))
    return env, v


def test_speed_gap_closing_telescopes_so_overshoot_and_return_earns_nothing():
    env, v = _vx_env([3.0, 3.0])
    total = torch.zeros(2)
    # env 0 ramps 0 -> 3 directly; env 1 overshoots to 3.8 and comes back to 3.
    a = [0.0, 1.0, 2.0, 3.0, 3.0, 3.0, 3.0]
    b = [0.0, 1.5, 3.0, 3.8, 3.4, 3.0, 3.0]
    for x, y in zip(a, b):
        v[0, 0], v[1, 0] = x, y
        total += xr.speed_gap_closing(env, "twist", max_rate=1e9) * env.step_dt
    assert total.tolist() == pytest.approx([3.0, 3.0])  # the starting gap, either way
    # First step of an episode: no previous speed of its own, so no reward.
    env.episode_length_buf[:] = 1
    v[:, 0] = 2.0
    assert xr.speed_gap_closing(env, "twist").tolist() == [0.0, 0.0]


def test_speed_gap_closing_pays_sooner_closing_more_under_discounting():
    gamma = 0.99

    def discounted(trace):
        env, v = _vx_env([3.0])
        out = 0.0
        for k, x in enumerate(trace):
            v[0, 0] = x
            out += gamma ** k * float(xr.speed_gap_closing(env, "twist", max_rate=1e9)[0]) * env.step_dt
        return out
    fast = [0.0] + [min(3.0, 0.1 * k) for k in range(1, 100)]
    slow = [0.0] + [min(3.0, 0.05 * k) for k in range(1, 100)]
    assert discounted(fast) > discounted(slow) > 0.0


def test_push_recovery_lateral_charges_only_during_and_after_a_push():
    env, v = _vx_env([0.0, 0.0, 0.0])
    v[:, 1] = torch.tensor([1.0, 1.0, 1.0])
    push = SimpleNamespace(time_since_push=torch.tensor([0.0, 0.5, 2.0]))
    env.event_manager = SimpleNamespace(get_term_cfg=lambda n: SimpleNamespace(func=push))
    assert xr.push_recovery_lateral(env, "twist", window_s=1.0).tolist() == [1.0, 1.0, 0.0]

    def missing(n):
        raise ValueError(n)
    env.event_manager = SimpleNamespace(get_term_cfg=missing)  # task without the push term
    assert xr.push_recovery_lateral(env, "twist").tolist() == [0.0, 0.0, 0.0]


def test_leg_power_low_speed_is_charged_below_v0_and_gone_above_v1():
    B = 3
    cmd = torch.zeros(B, 3)
    cmd[:, 0] = torch.tensor([2.0, 3.7, 5.0])
    data = SimpleNamespace(qfrc_actuator=torch.ones(B, 12) * 10.0, joint_vel=torch.ones(B, 12))
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)},
                          command_manager=SimpleNamespace(get_command=lambda n: cmd))
    cfg = SimpleNamespace(name="robot", joint_ids=list(range(12)))
    out = xr.leg_power_low_speed(env, "twist", v0=3.2, v1=4.2, mass_kg=20.0, asset_cfg=cfg)
    cot = 120.0 / (20.0 * 9.81 * cmd[:, 0])
    assert out.tolist() == pytest.approx([float(cot[0]), float(cot[1]) * 0.5, 0.0])


def test_yaw_barrier_speed_gain_scales_the_cost_with_forward_command():
    def cost(cmd_x, gain):
        c = torch.tensor([[cmd_x, 0.0, 0.0]])
        w = torch.tensor([[0.0, 0.0, 0.5]])
        robot = SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=torch.zeros(1, 3), root_link_ang_vel_b=w))
        env = SimpleNamespace(scene={"robot": robot}, command_manager=SimpleNamespace(get_command=lambda n: c))
        return float(xr.track_vel_barrier(env, "twist", "yaw", 0.3, 0.2, speed_gain=gain, speed_ref=3.0)[0])
    assert cost(6.0, 0.0) == cost(0.0, 0.0) == cost(0.0, 1.0) > 0
    assert cost(6.0, 1.0) == pytest.approx(3.0 * cost(6.0, 0.0))


# ------------------------------------------------------------------ exam
def _accel_window(env, twist, accel, err=0.1, cap=5.0, n=300):
    twist.metrics["band_x_cnt"][:] = 200.0
    twist.metrics["band_x_err"][:] = 200.0 * err
    twist.metrics["band_x_mag"][:] = 200.0 * cap
    for k in ("rise_gap", "rise_time", "rise_seg", "rise_cnt"):
        twist.metrics[k] = torch.zeros(n)
    twist.metrics["rise_cnt"][:] = 1.0
    twist.metrics["rise_seg"][:] = 1.0
    twist.metrics["rise_gap"][:] = 3.0
    twist.metrics["rise_time"][:] = 3.0 / accel
    params = {**load_env_cfg(STEADY).curriculum["speed_levels"].params, "exam_terrains": None,
              "exam_env_frac": None, "cooldown_steps": 0}
    curriculums.speed_from_tracking(env, torch.arange(n), **params)


def test_acceleration_floor_blocks_a_raise_only_after_a_slower_response():
    from test_speed6 import _fake_env

    env, twist = _fake_env(4.0)
    for k in range(3):                        # reference: mean of the first three windows
        _accel_window(env, twist, accel=2.0, cap=env._xt_speed_cap_x)
    assert env._xt_speed_accel_ref == pytest.approx(2.0)
    assert env._xt_speed_cap_x == pytest.approx(4.3)   # raised meanwhile (no reference yet = no block)
    _accel_window(env, twist, accel=1.6, cap=env._xt_speed_cap_x)   # 80 % of the reference: allowed
    assert env._xt_speed_cap_x == pytest.approx(4.4)
    _accel_window(env, twist, accel=1.4, cap=env._xt_speed_cap_x)   # 70 %: blocked
    assert env._xt_speed_cap_x == pytest.approx(4.4)
    assert float(env._xt_speed_accel) == pytest.approx(1.4)
    _accel_window(env, twist, accel=1.4, err=2.0, cap=env._xt_speed_cap_x)   # a failing error still demotes
    assert env._xt_speed_cap_x == pytest.approx(4.3)


def test_without_rise_metrics_the_exam_is_unchanged():
    from test_speed6 import _fake_env

    env, twist = _fake_env(4.0)
    twist.metrics["band_x_cnt"][:] = 200.0
    twist.metrics["band_x_err"][:] = 200.0 * 0.1
    twist.metrics["band_x_mag"][:] = 200.0 * 4.0
    params = {**load_env_cfg(STEADY).curriculum["speed_levels"].params, "exam_terrains": None, "exam_env_frac": None}
    curriculums.speed_from_tracking(env, torch.arange(300), **params)
    assert env._xt_speed_cap_x == pytest.approx(4.1)
    assert not hasattr(env, "_xt_speed_accel_ref")


def _mask_env(types, names=("flat", "random_rough", "obstacles")):
    gen = SimpleNamespace(sub_terrains={k: None for k in names})
    terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_generator=gen), terrain_types=torch.tensor(types))
    return SimpleNamespace(num_envs=len(types), device="cpu", scene=SimpleNamespace(terrain=terrain))


def test_restored_exam_mask_is_rebuilt_only_when_it_leaves_the_exam_terrain():
    env = _mask_env([0] * 40 + [1] * 40 + [2] * 20)
    good = curriculums._exam_env_mask(env, 0.1, ("flat",))
    assert curriculums._exam_mask_valid(env, good, ("flat",))
    stale = torch.zeros(100, dtype=torch.bool)
    stale[50:60] = True                                     # old layout: these are no longer flat
    assert not curriculums._exam_mask_valid(env, stale, ("flat",))
    assert not curriculums._exam_mask_valid(env, good[:50], ("flat",))   # other fleet size
    assert curriculums._exam_mask_valid(env, stale, None)   # no terrain restriction: anything goes


# ------------------------------------------------------------------ real env
N = 8


@pytest.fixture(scope="module")
def env():
    cfg = load_env_cfg(STEADY)
    cfg.scene.num_envs = N
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    e.reset()
    yield e
    e.close()


def test_every_reward_term_is_finite_and_signed_on_the_steady_env(env):
    rm = env.reward_manager
    for name in NEW_REWARDS:
        assert name in rm.active_terms
    neg = [rm.active_terms.index(n) for n in ("push_recovery_lateral", "leg_power_low_speed",
                                               "track_ang_vel_z_barrier")]
    tw = env.command_manager.get_term("twist")
    push = env.event_manager.get_term_cfg("push_force").func
    for _ in range(40):
        env.step(torch.zeros(N, env.action_manager.total_action_dim))
        assert torch.isfinite(rm._step_reward).all()
        assert (rm._step_reward[:, neg] <= 0).all()
        assert (push.time_since_push >= 0).all()
        for k in ("rise_gap", "rise_time", "rise_seg", "rise_cnt"):
            assert (tw.metrics[k] >= 0).all()
        assert (tw.metrics["rise_cnt"] <= tw.metrics["rise_seg"]).all()
    names = list(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    assert "stairs" not in names and int(env.scene.terrain.terrain_types.max()) < len(names)
    mask = env._xt_speed_exam_env
    assert curriculums._exam_mask_valid(env, mask, ("flat",))
