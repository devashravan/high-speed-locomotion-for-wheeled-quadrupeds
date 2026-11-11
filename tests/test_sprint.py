"""Sprint task (M3bEstV2ContS6SprintXml): config diff, reward kernels, sprint lane on the real env.

    pytest tests/test_sprint.py -q        (~1-2 min: one CPU env build)
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.sprint_env_cfg import SPEED_RELAXED
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

TASK = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintXml-Dhav1w-Phase1"
PARENT = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6-Dhav1w-Phase1"
NEW_REWARDS = ["sprint_speed", "stance_retraction", "wheel_air_time", "bound_gait", "wheel_overspeed"]
SPRINT_FIELDS = ("rel_sprint_envs", "sprint_range", "sprint_terrains", "terrain_speed_caps")


def _norm(cfg) -> str:
    return re.sub(r" at 0x[0-9A-Fa-f]+", "", repr(cfg))


# ------------------------------------------------------------------ config
def test_env_changes_only_rewards_sprint_lane_and_wheel_contact():
    env, ref = load_env_cfg(TASK), load_env_cfg(PARENT)
    # Deploy contract and network inputs: identical.
    for k in ref.observations:
        assert _norm(env.observations[k]) == _norm(ref.observations[k]), k
    assert _norm(env.actions) == _norm(ref.actions)
    for part in ("curriculum", "terminations", "events"):
        assert _norm(getattr(env, part)) == _norm(getattr(ref, part)), part
    assert (env.sim, env.decimation, env.episode_length_s) == (ref.sim, ref.decimation, ref.episode_length_s)
    assert _norm(env.scene.terrain) == _norm(ref.scene.terrain)
    assert _norm(env.scene) != _norm(ref.scene)  # the XML wheel contact
    # Commands: only the sprint lane on twist.
    tw, rtw = env.commands["twist"], ref.commands["twist"]
    assert (tw.rel_sprint_envs, tw.sprint_range, tw.sprint_terrains) == (0.7, (3.5, 6.0), ("flat", "random_rough"))
    assert tw.terrain_speed_caps == {**rtw.terrain_speed_caps, "random_rough": 4.5}
    for f in SPRINT_FIELDS:
        setattr(tw, f, getattr(rtw, f))
    assert _norm(env.commands) == _norm(ref.commands)
    # Rewards: five new terms, the stride penalties relaxed, the rest untouched.
    assert list(env.rewards) == list(ref.rewards) + NEW_REWARDS
    for name, relax in SPEED_RELAXED.items():
        t, r = env.rewards[name], ref.rewards[name]
        assert t.func is xr.speed_relaxed and t.weight == r.weight
        assert t.params["_relax"] == relax and (t.params["_v0"], t.params["_v1"]) == (3.2, 4.2)
        assert t.params["_inner"] == f"{r.func.__module__}.{r.func.__qualname__}"
        assert {k: v for k, v in t.params.items() if not k.startswith("_")} == r.params
    assert env.rewards["joint_pos_penalty"].params["speed_relax"] == 0.9
    for name in ("wheel_air_dwell", "wheel_contact_cycles"):
        p = env.rewards[name].params
        assert (p["speed_relax"], p["command_name"]) == (1.0, "twist")
    changed = set(SPEED_RELAXED) | {"joint_pos_penalty", "wheel_air_dwell", "wheel_contact_cycles"} | set(NEW_REWARDS)
    for name in ref.rewards:
        if name not in changed:
            assert _norm(env.rewards[name]) == _norm(ref.rewards[name]), name
    play = load_env_cfg(TASK, play=True)
    assert play.commands["twist"].rel_sprint_envs == 0.0
    assert play.commands["twist"].ranges.lin_vel_x[1] == 6.0


def test_rl_cfg_changes_only_std_cap_and_entropy():
    cfg, ref = load_rl_cfg(TASK), load_rl_cfg(PARENT)
    assert cfg.actor.distribution_cfg["std_range"] == (1e-6, 0.5)
    assert cfg.algorithm.entropy_coef == 0.003
    assert cfg.experiment_name == ref.experiment_name  # resumable from the parent's runs
    cfg.actor.distribution_cfg = ref.actor.distribution_cfg
    cfg.algorithm.entropy_coef = ref.algorithm.entropy_coef
    assert _norm(cfg) == _norm(ref)


def test_sprint5_changes_only_the_sprint_range():
    task5 = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6Sprint5Xml-Dhav1w-Phase1"
    env, ref = load_env_cfg(task5), load_env_cfg(TASK)
    assert env.commands["twist"].sprint_range == (3.5, 5.0)
    env.commands["twist"].sprint_range = ref.commands["twist"].sprint_range
    assert _norm(env) == _norm(ref)
    assert _norm(load_env_cfg(task5, play=True)) == _norm(load_env_cfg(TASK, play=True))
    assert _norm(load_rl_cfg(task5)) == _norm(load_rl_cfg(TASK))


def test_sprint5cap_changes_only_the_sprint_speed_cap():
    task5 = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6Sprint5Xml-Dhav1w-Phase1"
    cap = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6Sprint5CapXml-Dhav1w-Phase1"
    for play in (False, True):
        env, ref = load_env_cfg(cap, play=play), load_env_cfg(task5, play=play)
        assert env.rewards["sprint_speed"].params.pop("cap_at_command") is True
        assert _norm(env) == _norm(ref)
    assert _norm(load_rl_cfg(cap)) == _norm(load_rl_cfg(task5))


# ------------------------------------------------------------------ reward kernels
def _kernel_env(cmd_x, v_base_x, v_axle_x, contact_n, air):
    """Identity orientation, 4 wheels; just what the sprint kernels read."""
    B, W = len(cmd_x), 4
    cmd = torch.zeros(B, 3)
    cmd[:, 0] = torch.tensor(cmd_x)
    v_base = torch.zeros(B, 3)
    v_base[:, 0] = torch.tensor(v_base_x)
    v_axle = torch.zeros(B, W, 3)
    v_axle[..., 0] = torch.tensor(v_axle_x)
    fh = torch.zeros(B, W, 4, 3)
    fh[..., 2] = torch.tensor(contact_n).unsqueeze(-1)
    robot = SimpleNamespace(data=SimpleNamespace(
        root_link_lin_vel_b=v_base,
        root_link_quat_w=torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(B, 4),
        site_lin_vel_w=v_axle,
    ))
    sensor = SimpleNamespace(data=SimpleNamespace(force_history=fh, current_air_time=torch.tensor(air)))
    return SimpleNamespace(
        scene={"robot": robot, "wheels_ground_contact": sensor},
        command_manager=SimpleNamespace(get_command=lambda name: cmd),
    )


SITES = SimpleNamespace(name="robot", site_ids=slice(None))
ALL_DOWN = [[60.0] * 4]


def test_sprint_speed_pays_speed_above_the_floor_on_fast_commands_only():
    env = _kernel_env([5.0, 5.0, 5.0, 3.0], [2.5, 4.2, 9.0, 4.2], [[0.0] * 4] * 4, ALL_DOWN * 4, [[0.0] * 4] * 4)
    r = xr.sprint_speed(env, "twist", cmd_min=3.5, v_floor=3.0, v_ceiling=6.0)
    assert torch.allclose(r, torch.tensor([0.0, 1.2, 3.0, 0.0]))


def test_sprint_speed_capped_at_command_does_not_pay_overshoot():
    # cmd 4.0: below, at and above the command; cmd 3.0: below cmd_min.
    env = _kernel_env([4.0, 4.0, 4.0, 3.0], [3.5, 4.0, 4.8, 4.2], [[0.0] * 4] * 4, ALL_DOWN * 4, [[0.0] * 4] * 4)
    r = xr.sprint_speed(env, "twist", cmd_min=3.5, v_floor=3.0, v_ceiling=6.0, cap_at_command=True)
    assert torch.allclose(r, torch.tensor([0.5, 1.0, 1.0, 0.0]))


def test_stance_retraction_is_zero_when_rolling_and_pays_outrunning_axles():
    # cmd 5 m/s (gate 1). Row 0: pure rolling (axles move with the body).
    # Row 1: all stance axles 1 m/s slower than the body. Row 2: same, but only
    # FL is on the ground (the airborne wheels do not count). Row 3: gate 0.
    v_axle = [[4.0] * 4, [3.0] * 4, [3.0, 4.0, 4.0, 4.0], [2.0] * 4]
    contact = ALL_DOWN * 2 + [[60.0, 0.0, 0.0, 0.0]] + ALL_DOWN
    env = _kernel_env([5.0, 5.0, 5.0, 3.0], [4.0, 4.0, 4.0, 3.0], v_axle, contact, [[0.0] * 4] * 4)
    r = xr.stance_retraction(env, "wheels_ground_contact", SITES, "twist")
    assert torch.allclose(r, torch.tensor([0.0, 1.0, 1.0, 0.0]))


def test_wheel_air_time_is_gated_and_bounded():
    air = [[0.1, 0.1, 0.0, 0.0], [1.0] * 4, [1.0] * 4]
    env = _kernel_env([5.0, 5.0, 3.7], [0.0] * 3, [[0.0] * 4] * 3, ALL_DOWN * 3, air)
    r = xr.wheel_air_time(env, "wheels_ground_contact", "twist", max_air=0.25)
    assert torch.allclose(r, torch.tensor([0.05, 0.25, 0.125]))


# ------------------------------------------------------------------ speed exam
def _exam(n_fell: int, fell_sprinting: bool, sprint_lane: bool = True) -> object:
    """One judged window at a 3.3 m/s cap: every episode tracked well in the
    band (0.25 m/s), ``n_fell`` of 300 fell, during a sprint segment or not."""
    from test_speed6 import _fake_env

    from xterra_loco.mjlab.tasks.velocity.mdp import curriculums

    n, cap = 300, 3.3
    env, twist = _fake_env(cap, n)
    twist.metrics["band_x_cnt"][:] = 200.0
    twist.metrics["band_x_err"][:] = 200.0 * 0.25
    twist.metrics["band_x_mag"][:] = 200.0 * cap
    env.termination_manager.terminated[:n_fell] = True
    if sprint_lane:
        twist.is_sprint_env = torch.zeros(n, dtype=torch.bool)
        twist.is_sprint_env[:n_fell] = fell_sprinting
    params = {**load_env_cfg(TASK).curriculum["speed_levels"].params, "exam_terrains": None}
    out = curriculums.speed_from_tracking(env, torch.arange(n), **params)
    return env, out


def test_sprint_falls_do_not_hold_the_speed_cap_down():
    # 45/300 = 15 % falls: above the 8 % promote bar if charged to the exam.
    env, out = _exam(45, fell_sprinting=True)
    assert env._xt_speed_cap_x == pytest.approx(3.4)  # promoted: the falls were sprints
    assert float(out["atcap_fall_frac"]) == 0.0
    assert float(out["atcap_sprint_fall_frac"]) == pytest.approx(0.15)
    env, out = _exam(45, fell_sprinting=False)  # the same falls AT the cap still block
    assert env._xt_speed_cap_x == pytest.approx(3.3)
    assert float(out["atcap_fall_frac"]) == pytest.approx(0.15)
    assert float(out["atcap_sprint_fall_frac"]) == 0.0
    env, out = _exam(45, fell_sprinting=False, sprint_lane=False)  # tasks without the lane: unchanged
    assert env._xt_speed_cap_x == pytest.approx(3.3)
    assert float(out["atcap_fall_frac"]) == pytest.approx(0.15)


# ------------------------------------------------------------------ real env
N = 16


@pytest.fixture(scope="module")
def env():
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = N
    tw = cfg.commands["twist"]
    tw.rel_sprint_envs = 1.0          # every eligible env sprints ...
    tw.rel_standing_envs = 0.0
    tw.rel_heading_envs = 0.0         # ... and every env is eligible on its column
    tw.sprint_terrains = ("flat",)
    for name in [k for k, e in cfg.events.items() if e.mode == "interval"]:
        cfg.events.pop(name)
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    e.reset()
    yield e
    e.close()


def test_sprint_lane_commands_flat_envs_straight_ahead_and_never_certifies(env):
    tw = env.command_manager.get_term("twist")
    names = list(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    on_flat = env.scene.terrain.terrain_types.long() == names.index("flat")
    assert on_flat.any() and not on_flat.all()
    assert torch.equal(tw.is_sprint_env, on_flat)
    assert not (tw.is_atcap_env & tw.is_sprint_env).any() and not (tw.is_probe_env & tw.is_sprint_env).any()
    # 1.2 s: past the continuation term's 1 s start ramp (fresh episodes start
    # from rest) and past band_settle_s, so certifying envs start counting.
    for _ in range(60):
        env.step(torch.zeros(N, env.action_manager.total_action_dim))
    assert torch.equal(tw.is_sprint_env, on_flat)  # no resample (4.5 s) yet
    cmd = tw.vel_command_b[on_flat]
    assert ((cmd[:, 0] >= 3.5) & (cmd[:, 0] <= 6.0)).all()
    assert (cmd[:, 1:] == 0).all()
    assert (tw.metrics["band_x_cnt"][tw.is_sprint_env] == 0).all()
    assert (tw.metrics["sprint_cnt"][tw.is_sprint_env] > 0).all()
    assert (tw.metrics["sprint_cnt"][~tw.is_sprint_env] == 0).all()


def test_every_reward_term_is_finite_on_the_real_env(env):
    rm = env.reward_manager
    for name in NEW_REWARDS + list(SPEED_RELAXED):
        assert name in rm.active_terms
    env.step(torch.zeros(N, env.action_manager.total_action_dim))
    assert torch.isfinite(rm._step_reward).all()


# ------------------------------------------------------------------ sprint turn
TURN = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTurnXml-Dhav1w-Phase1"
CAP = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6Sprint5CapXml-Dhav1w-Phase1"


def test_sprint_turn_changes_only_turning_cap_margin_and_fine_tracking():
    env, ref = load_env_cfg(TURN), load_env_cfg(CAP)
    tw = env.commands["twist"]
    assert (tw.sprint_turn_frac, tw.sprint_cap_margin, tw.sprint_range) == (0.5, 1.0, (3.5, 6.0))
    tw.sprint_turn_frac, tw.sprint_cap_margin = 0.0, None
    tw.sprint_range = ref.commands["twist"].sprint_range
    fine = env.rewards.pop("track_lin_vel_x_fine")
    assert fine.func is xr.track_lin_vel_x_percmd_exp and fine.weight == 1.0
    assert fine.params == {"command_name": "twist", "k": 0.0, "std_min": 0.3, "std_max": 0.3}
    terms = env.curriculum["tracking_weights"].params["terms"]
    assert terms == (*ref.curriculum["tracking_weights"].params["terms"], "track_lin_vel_x_fine")
    env.curriculum["tracking_weights"].params["terms"] = terms[:-1]
    assert _norm(env) == _norm(ref)
    play = load_env_cfg(TURN, play=True)
    assert play.commands["twist"].sprint_turn_frac == 0.0 and play.commands["twist"].rel_sprint_envs == 0.0
    assert _norm(load_rl_cfg(TURN)) == _norm(load_rl_cfg(CAP))


def test_fine_tracking_kernel_has_a_fixed_std():
    env = _kernel_env([5.0, 5.0, 1.0], [4.55, 5.0, 0.7], [[0.0] * 4] * 3, ALL_DOWN * 3, [[0.0] * 4] * 3)
    r = xr.track_lin_vel_x_percmd_exp(env, "twist", k=0.0, std_min=0.3, std_max=0.3)
    assert torch.allclose(r, torch.exp(-torch.tensor([0.45, 0.0, 0.3]) ** 2 / 0.09))


def test_sprint_lane_turns_and_follows_the_cap_when_enabled(env):
    tw = env.command_manager.get_term("twist")
    cfg = tw.cfg
    saved = (cfg.sprint_turn_frac, cfg.sprint_cap_margin, cfg.sprint_range, cfg.ranges.lin_vel_x)
    try:
        cfg.ranges.lin_vel_x = (-1.0, 4.0)          # cap 4.0 -> sprint U(3.5, 5.0)
        cfg.sprint_range, cfg.sprint_cap_margin = (3.5, 6.0), 1.0
        ids = torch.arange(N)
        cfg.sprint_turn_frac = 1.0
        for _ in range(5):
            tw._resample_command(ids)
            c = tw.vel_command_b[tw.is_sprint_env]
            assert c.shape[0] > 0
            assert ((c[:, 0] >= 3.5) & (c[:, 0] <= 5.0)).all()
            assert (c[:, 2].abs() <= cfg.max_lat_acc / c[:, 0] + 1e-6).all()
            assert (c[:, 1:] != 0).any()             # sampled turns kept
        cfg.sprint_turn_frac = 0.0
        tw._resample_command(ids)
        assert (tw.vel_command_b[tw.is_sprint_env][:, 1:] == 0).all()
        cfg.ranges.lin_vel_x = (-1.0, 0.5)          # cap below the range: pinned to lo
        tw._resample_command(ids)
        assert torch.allclose(tw.vel_command_b[tw.is_sprint_env][:, 0], torch.tensor(3.5))
    finally:
        cfg.sprint_turn_frac, cfg.sprint_cap_margin, cfg.sprint_range, cfg.ranges.lin_vel_x = saved


def test_sprint_turn_std_changes_only_the_std_projection():
    std = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTurnStdXml-Dhav1w-Phase1"
    assert _norm(load_env_cfg(std)) == _norm(load_env_cfg(TURN))
    cfg, ref = load_rl_cfg(std), load_rl_cfg(TURN)
    assert cfg.algorithm.project_std is True and ref.algorithm.project_std is False
    cfg.algorithm.project_std = False
    assert _norm(cfg) == _norm(ref)


# ------------------------------------------------------------------ sprint trot
TROT = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotXml-Dhav1w-Phase1"


def test_sprint_trot_env_changes_only_gait_stability_heading_obstacles_and_push():
    env, ref = load_env_cfg(TROT), load_env_cfg(TURN)
    R, Rr = env.rewards, ref.rewards
    assert "bound_gait" not in R and "wheel_air_time" not in R
    assert R["trot_gait"].func is xr.trot_gait and R["trot_gait"].weight == 0.5
    assert R["flight_penalty"].func is xr.flight_penalty and R["flight_penalty"].weight == -1.0
    for name, relax in {"lin_vel_z": 0.5, "ang_vel_xy": 0.0, "flat_orientation": 0.0, "energy_eff": 0.5}.items():
        assert R[name].params["_relax"] == relax
        R[name].params["_relax"] = Rr[name].params["_relax"]
    for name in ("wheel_air_dwell", "wheel_contact_cycles"):
        assert R[name].params["speed_relax"] == 0.5
        R[name].params["speed_relax"] = Rr[name].params["speed_relax"]
    assert R["heading_hold"].weight == -2.0
    R["heading_hold"].weight = Rr["heading_hold"].weight
    for name in ("trot_gait", "flight_penalty"):
        R.pop(name)
    for name in ("bound_gait", "wheel_air_time"):
        Rr.pop(name)
    tw, rtw = env.commands["twist"], ref.commands["twist"]
    assert tw.sprint_terrains == ("flat", "random_rough", "obstacles")
    assert tw.terrain_speed_caps == {**rtw.terrain_speed_caps, "obstacles": 4.0}
    tw.sprint_terrains, tw.terrain_speed_caps = rtw.sprint_terrains, rtw.terrain_speed_caps
    assert env.events["push_force"].params["force_magnitude"] == (150.0, 300.0)
    env.events["push_force"].params["force_magnitude"] = ref.events["push_force"].params["force_magnitude"]
    assert _norm(env) == _norm(ref)


def test_sprint_trot_rl_cfg_adds_std_projection_and_low_entropy():
    cfg, ref = load_rl_cfg(TROT), load_rl_cfg(TURN)
    assert cfg.algorithm.project_std is True and cfg.algorithm.entropy_coef == 0.001
    assert cfg.actor.distribution_cfg["std_range"] == (1e-6, 0.5)
    cfg.algorithm.project_std, cfg.algorithm.entropy_coef = ref.algorithm.project_std, ref.algorithm.entropy_coef
    assert _norm(cfg) == _norm(ref)


def _gait_env(cmd_x, air, con):
    cmd = torch.zeros(len(cmd_x), 3)
    cmd[:, 0] = torch.tensor(cmd_x)
    sensor = SimpleNamespace(data=SimpleNamespace(
        current_air_time=torch.tensor(air), current_contact_time=torch.tensor(con)))
    return SimpleNamespace(scene={"wheels_ground_contact": sensor},
                           command_manager=SimpleNamespace(get_command=lambda name: cmd))


# Wheel order FL, FR, RL, RR. Trot: FL+RR swing 0.2 s while FR+RL have been down 0.2 s.
TROT_AIR, TROT_CON = [0.2, 0.0, 0.0, 0.2], [0.0, 0.2, 0.2, 0.0]
BOUND_AIR, BOUND_CON = [0.2, 0.2, 0.0, 0.0], [0.0, 0.0, 0.2, 0.2]
ROLL_AIR, ROLL_CON = [0.0] * 4, [2.0] * 4


def test_trot_gait_pays_a_diagonal_trot_only_at_speed():
    env = _gait_env([5.0, 5.0, 5.0, 3.0], [TROT_AIR, BOUND_AIR, ROLL_AIR, TROT_AIR],
                    [TROT_CON, BOUND_CON, ROLL_CON, TROT_CON])
    r = xr.trot_gait(env, "wheels_ground_contact", "twist")
    assert r[0] > 0.9                 # diagonal trot at full gate
    assert r[1] < 0.05 and r[2] < 0.05  # bound, pure rolling
    assert r[3] == 0.0                # gate closed below 3.2 m/s


def test_flight_penalty_counts_wheels_up_beyond_two():
    air = [[0.0] * 4, TROT_AIR, [0.1, 0.1, 0.1, 0.0], [0.1] * 4]
    env = _gait_env([5.0] * 4, air, [[0.0] * 4] * 4)
    assert torch.equal(xr.flight_penalty(env, "wheels_ground_contact"), torch.tensor([0.0, 0.0, 1.0, 2.0]))


def test_every_reward_term_is_finite_on_the_trot_env():
    cfg = load_env_cfg(TROT)
    cfg.scene.num_envs = 8
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        e.reset()
        rm = e.reward_manager
        assert {"trot_gait", "flight_penalty"} <= set(rm.active_terms)
        assert not {"bound_gait", "wheel_air_time"} & set(rm.active_terms)
        for _ in range(30):
            e.step(torch.zeros(8, e.action_manager.total_action_dim))
            assert torch.isfinite(rm._step_reward).all()
    finally:
        e.close()


# ------------------------------------------------------------ sprint-trot-wide
WIDE = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotWideXml-Dhav1w-Phase1"
WIDE_NEW = ("diagonal_swing", "non_diagonal_lift", "stance_width", "stance_symmetry", "stance_wheel_headroom")


def test_sprint_trot_wide_env_changes_only_gait_stance_thrust_and_roll_rate():
    env, ref = load_env_cfg(WIDE), load_env_cfg(TROT)
    R, Rr = env.rewards, ref.rewards
    assert "trot_gait" not in R
    assert {n: R[n].func for n in WIDE_NEW} == {
        "diagonal_swing": xr.diagonal_swing, "non_diagonal_lift": xr.non_diagonal_lift,
        "stance_width": xr.stance_width, "stance_symmetry": xr.stance_symmetry,
        "stance_wheel_headroom": xr.stance_wheel_headroom}
    assert {n: R[n].weight for n in WIDE_NEW} == {
        "diagonal_swing": 1.0, "non_diagonal_lift": -1.0, "stance_width": -0.2,
        "stance_symmetry": -0.2, "stance_wheel_headroom": 1.0}
    assert R["stance_width"].params["min_half_width"] == 0.15
    for name, w in {"flight_penalty": -2.0, "stance_retraction": 1.0, "ang_vel_xy": -0.2}.items():
        assert R[name].weight == w
        R[name].weight = Rr[name].weight
    for name in WIDE_NEW:
        R.pop(name)
    Rr.pop("trot_gait")
    assert _norm(env) == _norm(ref)


def test_sprint_trot_wide_rl_cfg_adds_only_the_wheel_std_cap():
    cfg, ref = load_rl_cfg(WIDE), load_rl_cfg(TROT)
    assert cfg.algorithm.wheel_std_max == 0.25 and cfg.algorithm.wheel_action_ids == (3, 7, 11, 15)
    cfg.algorithm.wheel_std_max = ref.algorithm.wheel_std_max
    assert _norm(cfg) == _norm(ref)


# Wheels up (air time > 0), order FL, FR, RL, RR.
UP = {"none": [0.0] * 4, "diag_a": [0.2, 0.0, 0.0, 0.2], "diag_b": [0.0, 0.2, 0.2, 0.0],
      "front": [0.2, 0.2, 0.0, 0.0], "rear": [0.0, 0.0, 0.2, 0.2], "left": [0.2, 0.0, 0.2, 0.0],
      "one": [0.2, 0.0, 0.0, 0.0], "three": [0.2, 0.2, 0.2, 0.0], "all": [0.2] * 4}


def test_diagonal_swing_pays_only_a_diagonal_pair_up_and_only_at_speed():
    keys = list(UP)
    air = [UP[k] for k in keys] + [UP["diag_a"]]
    env = _gait_env([5.0] * len(keys) + [3.0], air, [[0.0] * 4] * len(air))
    r = xr.diagonal_swing(env, "wheels_ground_contact", "twist")
    assert r.tolist() == [1.0 if k in ("diag_a", "diag_b") else 0.0 for k in keys] + [0.0]


def test_non_diagonal_lift_charges_bound_gallop_and_pace_pairs_only():
    keys = list(UP)
    env = _gait_env([1.0] * len(keys), [UP[k] for k in keys], [[0.0] * 4] * len(keys))
    r = xr.non_diagonal_lift(env, "wheels_ground_contact")
    assert r.tolist() == [1.0 if k in ("front", "rear", "left") else 0.0 for k in keys]


def _site_env(y, joint_vel=None, ang_vel=None, axle_vel=None, force=None, cmd_x=5.0, base_vx=0.0):
    """Robot at the origin, unrotated; axle i at (0, y_i, 0)."""
    B = len(y)
    pos = torch.zeros(B, 4, 3)
    pos[..., 1] = torch.tensor(y)
    data = SimpleNamespace(
        site_pos_w=pos, root_link_pos_w=torch.zeros(B, 3),
        root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * B),
        site_lin_vel_w=torch.zeros(B, 4, 3) if axle_vel is None else torch.tensor(axle_vel),
        body_link_ang_vel_w=torch.zeros(B, 4, 3) if ang_vel is None else torch.tensor(ang_vel),
        joint_vel=torch.zeros(B, 4) if joint_vel is None else torch.tensor(joint_vel),
        qfrc_actuator=torch.zeros(B, 4),
        root_link_lin_vel_b=torch.tensor([[base_vx, 0.0, 0.0]] * B))
    robot = SimpleNamespace(data=data, actuators=[SimpleNamespace(
        target_ids=[0, 1, 2, 3], cfg=SimpleNamespace(velocity_limit=45.0, effort_limit=14.0))])
    fh = torch.zeros(B, 4, 1, 3)
    fh[..., 2] = 60.0 if force is None else torch.tensor(force).unsqueeze(-1)
    cmd = torch.zeros(B, 3)
    cmd[:, 0] = cmd_x
    sensor = SimpleNamespace(data=SimpleNamespace(force_history=fh))
    return SimpleNamespace(scene={"robot": robot, "wheels_ground_contact": sensor}, device="cpu",
                           num_envs=B, command_manager=SimpleNamespace(get_command=lambda name: cmd))


AXLES = SimpleNamespace(name="robot", site_ids=slice(None))
WHEEL_J = SimpleNamespace(name="robot", joint_ids=[0, 1, 2, 3])
WHEEL_B = SimpleNamespace(name="robot", body_ids=slice(None))
WIDE_Y = [[0.2, -0.2, 0.2, -0.2]]


def test_stance_width_charges_only_wheels_inside_the_minimum():
    env = _site_env([[0.1975, -0.1975, 0.1975, -0.1975],  # default stance
                     [0.25, -0.25, 0.25, -0.25],          # wider: free
                     [0.10, -0.10, 0.15, -0.15]])         # front axles 5 cm inside
    assert torch.allclose(xr.stance_width(env, AXLES), torch.tensor([0.0, 0.0, 2.0]))


def _headroom(env):
    return xr.stance_wheel_headroom(env, "wheels_ground_contact", "twist", AXLES, WHEEL_J, WHEEL_B).item()


def test_stance_wheel_headroom_pays_slow_gripping_stance_wheels_at_speed():
    v, R = 4.0, 0.086
    # Pure rolling at 4 m/s: the wheel is past its no-load speed, no torque left.
    rolling = _site_env(WIDE_Y, joint_vel=[[v / R] * 4], ang_vel=[[[0.0, v / R, 0.0]] * 4],
                        axle_vel=[[[v, 0.0, 0.0]] * 4])
    assert _headroom(rolling) == 0.0
    # Leg-driven stance: contact patch at rest, wheel joint at 9 rad/s -> 1 - 9/45.
    assert abs(_headroom(_site_env(WIDE_Y, joint_vel=[[9.0] * 4])) - 0.8) < 1e-5
    # Same joint speed, but the patch skids at 2 m/s: no grip, no pay.
    assert _headroom(_site_env(WIDE_Y, joint_vel=[[9.0] * 4], axle_vel=[[[2.0, 0.0, 0.0]] * 4])) < 1e-3
    # Wheels in the air do not count; the gate is closed below 3.2 m/s.
    assert _headroom(_site_env(WIDE_Y, joint_vel=[[9.0] * 4], force=[[0.0] * 4])) == 0.0
    assert _headroom(_site_env(WIDE_Y, joint_vel=[[9.0] * 4], cmd_x=3.0)) == 0.0


def test_every_reward_term_is_finite_on_the_wide_trot_env():
    cfg = load_env_cfg(WIDE)
    cfg.scene.num_envs = 8
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        e.reset()
        rm = e.reward_manager
        assert set(WIDE_NEW) <= set(rm.active_terms) and "trot_gait" not in rm.active_terms
        idx = [rm.active_terms.index(n) for n in ("stance_width", "stance_symmetry", "non_diagonal_lift")]
        for _ in range(30):
            e.step(torch.zeros(8, e.action_manager.total_action_dim))
            assert torch.isfinite(rm._step_reward).all()
            assert (rm._step_reward[:, idx] <= 0).all()
    finally:
        e.close()


# ------------------------------------------------------------ SprintTrotBarrier
BARRIER = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotBarrierXml-Dhav1w-Phase1"


def test_sprint_trot_barrier_env_changes_only_barrier_headroom_symmetry_flight_and_floor():
    env, ref = load_env_cfg(BARRIER), load_env_cfg(WIDE)
    R, Rr = env.rewards, ref.rewards
    b = R.pop("track_lin_vel_x_barrier")
    assert b.func is xr.track_lin_vel_x_barrier and b.weight == -0.1
    assert {k: b.params[k] for k in ("margin", "delta_under", "delta_over", "v0", "v1")} == {
        "margin": 0.3, "delta_under": 0.15, "delta_over": 0.2, "v0": 2.0, "v1": 3.0}
    assert R["stance_wheel_headroom"].params.pop("speed_ratio_power") == 2.0
    sym = R["stance_symmetry"].params
    assert (sym.pop("fade_v0"), sym.pop("fade_v1")) == (3.2, 4.2)
    assert R["flight_penalty"].weight == -1.0
    R["flight_penalty"].weight = Rr["flight_penalty"].weight
    assert env.curriculum["speed_levels"].params.pop("max_drop_below_best") == 0.2
    assert _norm(env) == _norm(ref)


def test_sprint_trot_barrier_rl_cfg_changes_only_the_entropy_coef():
    cfg, ref = load_rl_cfg(BARRIER), load_rl_cfg(WIDE)
    assert cfg.algorithm.entropy_coef == 0.002 and ref.algorithm.entropy_coef == 0.001
    cfg.algorithm.entropy_coef = ref.algorithm.entropy_coef
    assert _norm(cfg) == _norm(ref)


def test_relaxed_log_barrier_is_log_inside_and_continuous_at_delta():
    z = torch.tensor([0.3, 0.2, 0.15 + 1e-6, 0.15 - 1e-6, 0.0, -1.0])
    b = xr.relaxed_log_barrier(z, 0.15)
    assert torch.allclose(b[:2], torch.log(z[:2]))
    assert abs(b[2] - b[3]) < 1e-4  # value continuous at delta
    assert torch.isfinite(b).all() and b[4] > b[5]


def _barrier_env(cmd_x, vx, sprint=None):
    B = len(cmd_x)
    cmd = torch.zeros(B, 3)
    cmd[:, 0] = torch.tensor(cmd_x)
    robot = SimpleNamespace(data=SimpleNamespace(
        root_link_lin_vel_b=torch.stack([torch.tensor(vx), torch.zeros(B), torch.zeros(B)], dim=1)))
    twist = SimpleNamespace(is_sprint_env=torch.zeros(B, dtype=torch.bool) if sprint is None
                            else torch.tensor(sprint))
    return SimpleNamespace(scene={"robot": robot}, command_manager=SimpleNamespace(
        get_command=lambda name: cmd, get_term=lambda name: twist))


def test_speed_barrier_charges_lag_more_than_overshoot_and_exempts_sprints_and_slow_commands():
    c = xr.track_lin_vel_x_barrier(_barrier_env(
        [5.0, 5.0, 5.0, 5.0, 5.0, -5.0, 1.5], [5.0, 4.8, 4.5, 5.5, 4.0, -4.5, 0.5]), "twist")
    exact, small, under, over, lag1, rev, slow = c.tolist()
    assert exact == 0.0 and slow == 0.0           # exact tracking; gate shut below 2 m/s
    assert 0.5 < small < 2.0                      # 0.2 m/s off: inside the band, ~1.1
    assert under > over > small                    # behind the command costs more than ahead
    assert abs(rev - under) < 1e-5                 # sign-symmetric in the command direction
    assert 0.1 * lag1 > 2.0                        # 1 m/s behind costs > 2 /s at weight -0.1
    sprinting = xr.track_lin_vel_x_barrier(_barrier_env([5.0], [4.0], sprint=[True]), "twist")
    assert sprinting.item() == 0.0


def test_stance_wheel_headroom_speed_ratio_stops_paying_for_lagging():
    def h(vx):
        env = _site_env(WIDE_Y, joint_vel=[[9.0] * 4], base_vx=vx)
        return xr.stance_wheel_headroom(env, "wheels_ground_contact", "twist", AXLES, WHEEL_J, WHEEL_B,
                                        speed_ratio_power=2.0).item()
    assert abs(h(5.0) - 0.8) < 1e-5 and abs(h(6.0) - 0.8) < 1e-5  # at or above the command: full
    assert abs(h(2.5) - 0.8 * 0.25) < 1e-5                          # half the command: a quarter
    assert h(-1.0) == 0.0


def test_stance_symmetry_fades_out_at_trot_speed():
    B = 3
    action = torch.zeros(B, 16)
    action[:, 1] = 0.5  # FL thigh off its mirror: mismatch 0.5
    cmd = torch.tensor([[2.0, 0.0, 0.0], [3.7, 0.0, 0.0], [5.0, 0.0, 0.0]])
    env = SimpleNamespace(action_manager=SimpleNamespace(action=action),
                          command_manager=SimpleNamespace(get_command=lambda name: cmd))
    import unittest.mock as um
    with um.patch.object(xr, "riser_any", lambda env: torch.zeros(B, dtype=torch.bool)):
        full = xr.stance_symmetry(env, "twist")
        faded = xr.stance_symmetry(env, "twist", fade_v0=3.2, fade_v1=4.2)
    assert torch.allclose(full, torch.tensor([0.5, 0.5, 0.5]))
    assert torch.allclose(faded, torch.tensor([0.5, 0.25, 0.0]))


def _floor_exam(cap, best, err):
    from test_speed6 import _fake_env

    from xterra_loco.mjlab.tasks.velocity.mdp import curriculums

    n = 300
    env, twist = _fake_env(cap, n)
    if best is not None:
        env._xt_speed_best_cap_x = best
    twist.metrics["band_x_cnt"][:] = 200.0
    twist.metrics["band_x_err"][:] = 200.0 * err
    twist.metrics["band_x_mag"][:] = 200.0 * cap
    params = {**load_env_cfg(BARRIER).curriculum["speed_levels"].params, "exam_terrains": None}
    curriculums.speed_from_tracking(env, torch.arange(n), **params)
    return env


def test_speed_cap_never_demotes_more_than_the_floor_below_its_best():
    env = _floor_exam(4.5, best=4.7, err=1.5)    # failing exam at the floor: held
    assert env._xt_speed_cap_x == pytest.approx(4.5)
    env = _floor_exam(4.7, best=4.7, err=1.5)    # above the floor: still demotes
    assert env._xt_speed_cap_x == pytest.approx(4.6)
    env = _floor_exam(4.7, best=None, err=1.5)   # no best yet (old checkpoint): the cap is the best
    assert env._xt_speed_cap_x == pytest.approx(4.6) and env._xt_speed_best_cap_x == pytest.approx(4.7)
    env = _floor_exam(4.6, best=4.7, err=0.05)   # promotion unaffected
    assert env._xt_speed_cap_x == pytest.approx(4.7)


def test_every_reward_term_is_finite_on_the_barrier_env():
    cfg = load_env_cfg(BARRIER)
    cfg.scene.num_envs = 8
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        e.reset()
        rm = e.reward_manager
        i = rm.active_terms.index("track_lin_vel_x_barrier")
        for _ in range(30):
            e.step(torch.zeros(8, e.action_manager.total_action_dim))
            assert torch.isfinite(rm._step_reward).all()
            assert (rm._step_reward[:, i] <= 0).all()
    finally:
        e.close()


# ------------------------------------------------------------- SprintTrotExam
EXAM = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotExamXml-Dhav1w-Phase1"


def test_sprint_trot_exam_env_changes_only_exam_barriers_headroom_and_off_direction():
    env, ref = load_env_cfg(EXAM), load_env_cfg(BARRIER)
    R, Rr = env.rewards, ref.rewards
    yaw, lat = R.pop("track_ang_vel_z_barrier"), R.pop("track_lin_vel_y_barrier")
    assert yaw.func is xr.track_vel_barrier and yaw.weight == -0.1
    assert {k: yaw.params[k] for k in ("axis", "margin", "delta")} == {"axis": "yaw", "margin": 0.3, "delta": 0.2}
    assert lat.func is xr.track_vel_barrier and lat.weight == -0.05
    assert {k: lat.params[k] for k in ("axis", "margin", "delta")} == {"axis": "y", "margin": 0.2, "delta": 0.15}
    b = R["track_lin_vel_x_barrier"].params
    assert (b["v0"], b["v1"]) == (0.5, 1.5)
    b["v0"], b["v1"] = Rr["track_lin_vel_x_barrier"].params["v0"], Rr["track_lin_vel_x_barrier"].params["v1"]
    for name, w in {"stance_wheel_headroom": 2.0, "off_direction": -1.0}.items():
        assert R[name].weight == w
        R[name].weight = Rr[name].weight
    sp, spr = env.curriculum["speed_levels"].params, ref.curriculum["speed_levels"].params
    assert sp.pop("exam_env_frac") == 0.1
    assert (sp["max_abs_err_up"], sp["max_abs_err_up_frac"], sp["max_abs_err_down"], sp["max_abs_err_down_frac"]) == (
        0.35, None, 0.5, None)
    for k in ("max_abs_err_up", "max_abs_err_up_frac", "max_abs_err_down", "max_abs_err_down_frac"):
        sp[k] = spr[k]
    assert _norm(env) == _norm(ref)


def test_sprint_trot_exam_rl_cfg_changes_only_leg_std_cap_and_entropy():
    cfg, ref = load_rl_cfg(EXAM), load_rl_cfg(BARRIER)
    assert cfg.algorithm.leg_std_max == 0.30 and cfg.algorithm.entropy_coef == 0.001
    cfg.algorithm.leg_std_max, cfg.algorithm.entropy_coef = ref.algorithm.leg_std_max, ref.algorithm.entropy_coef
    assert _norm(cfg) == _norm(ref)


def test_yaw_and_lateral_barriers_charge_drift_from_any_command():
    def cost(axis, cmd, vel):
        B = len(cmd)
        c = torch.zeros(B, 3)
        c[:, {"y": 1, "yaw": 2}.get(axis, 0)] = torch.tensor(cmd)
        v = torch.zeros(B, 3)
        v[:, {"y": 1, "yaw": 2}.get(axis, 0)] = torch.tensor(vel)
        robot = SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=v, root_link_ang_vel_b=v))
        env = SimpleNamespace(scene={"robot": robot}, command_manager=SimpleNamespace(get_command=lambda n: c))
        return xr.track_vel_barrier(env, "twist", axis, margin=0.3, delta=0.2).tolist()
    exact, drift, turn_lag, big = cost("yaw", [0.0, 0.0, 1.0, 1.0], [0.0, 0.2, 0.5, -0.5])
    assert exact == 0.0 and 0 < drift < turn_lag < big       # straight-line drift is charged too
    assert cost("y", [0.3], [0.1]) == cost("y", [-0.3], [-0.1])  # sign-symmetric
    with pytest.raises(ValueError):
        cost("z", [0.0], [0.0])


def _mask_env(types, n_cols=6):
    from xterra_loco.mjlab.tasks.velocity.mdp import curriculums
    gen = SimpleNamespace(sub_terrains={k: None for k in
                                        ["flat", "random_rough", "hf_pyramid_slope", "hf_pyramid_slope_inv", "obstacles", "stairs"]})
    terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_generator=gen), terrain_types=torch.tensor(types))
    env = SimpleNamespace(num_envs=len(types), device="cpu", scene=SimpleNamespace(terrain=terrain))
    return curriculums._exam_env_mask(env, 0.1, ("flat",))


def test_exam_env_mask_takes_the_fraction_of_all_envs_from_the_exam_terrain_only():
    types = [0] * 40 + [1] * 40 + [5] * 20  # 100 envs, 40 on flat
    m = _mask_env(types)
    assert int(m.sum()) == 10 and bool(m[:40].sum() == 10) and not m[40:].any()
    assert int(_mask_env([0] * 3 + [1] * 97).sum()) == 3  # fewer flat envs than the fraction: all of them


def test_speed_exam_judges_only_the_exam_envs():
    from test_speed6 import _fake_env

    from xterra_loco.mjlab.tasks.velocity.mdp import curriculums

    n, cap = 600, 5.0  # 300 exam envs x 200 band steps: above the 50k-step window
    env, twist = _fake_env(cap, n)
    env.num_envs, env.device = n, "cpu"
    env._xt_speed_exam_env = torch.zeros(n, dtype=torch.bool)
    env._xt_speed_exam_env[::2] = True
    twist.metrics["band_x_cnt"][:] = 200.0
    twist.metrics["band_x_mag"][:] = 200.0 * cap
    twist.metrics["band_x_err"][:] = 200.0 * 1.5               # noisy envs: far off the cap ...
    twist.metrics["band_x_err"][::2] = 200.0 * 0.1             # ... the mean-action envs track it
    params = {**load_env_cfg(EXAM).curriculum["speed_levels"].params, "exam_terrains": None}
    curriculums.speed_from_tracking(env, torch.arange(n), **params)
    assert env._xt_speed_cap_x == pytest.approx(5.1)           # promoted on the exam envs alone
    assert float(env._xt_speed_abs_err) == pytest.approx(0.1)


def test_every_reward_term_is_finite_on_the_exam_env():
    cfg = load_env_cfg(EXAM)
    cfg.scene.num_envs = 8
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        e.reset()
        rm = e.reward_manager
        idx = [rm.active_terms.index(n) for n in ("track_ang_vel_z_barrier", "track_lin_vel_y_barrier")]
        assert getattr(e, "_xt_speed_exam_env", None) is not None   # created by the first curriculum call
        for _ in range(30):
            e.step(torch.zeros(8, e.action_manager.total_action_dim))
            assert torch.isfinite(rm._step_reward).all()
            assert (rm._step_reward[:, idx] <= 0).all()
    finally:
        e.close()
