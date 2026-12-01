from types import SimpleNamespace as NS

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm10_env_cfg as base
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm11_env_cfg as arm
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm12_env_cfg as continuation
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_arm10_env_cfg import ORDINARY_CAPS


TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm11"
CONTINUATION_TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm12"


def test_arm11_wiring():
    cfg = load_env_cfg(TASK)
    twist = cfg.commands["twist"]
    assert isinstance(twist, arm.Arm11CommandCfg)
    assert twist.ranges.lin_vel_x == (-1.0, 4.25)
    assert twist.terrain_speed_caps == ORDINARY_CAPS and not twist.terrain_target_caps
    assert twist.dash_range == (5.5, 6.5) and twist.dash_full_target
    assert cfg.curriculum["speed_levels"].func is arm._FastSpeedExam
    assert cfg.events["leg_motor_law"].params["exact_frac"] == 1.0
    assert cfg.rewards["nose_down"].weight == -0.40
    assert load_env_cfg(TASK, play=True).commands["twist"].ranges.lin_vel_x == (-1.0, 6.5)
    runner = load_rl_cfg(TASK)
    assert runner.max_iterations == 151 and runner.save_interval == 50 and runner.num_steps_per_env == 48
    assert runner.algorithm.actor_freeze_updates == 15 and runner.algorithm.learning_rate == 3e-6
    assert runner.algorithm.anchor_mask_key == "anchor_mask"


def test_settled_metrics_score_absolute_error_and_check_flat_exposure():
    vx = torch.tensor([6.0, 5.0, 6.0, 6.0, float("nan"), 6.0, 6.0])
    cols = torch.tensor([1, 1, 1, 0, 1, 1, 1])
    env = NS(_xt_arm10_exam=torch.tensor([True, True, True, True, True, False, True]),
             episode_length_buf=torch.tensor([200, 399, 199, 250, 250, 250, 400]))
    cmd = NS(_env=env, flat_col=1, window_start=200, window_end=400,
             robot=NS(data=NS(root_link_lin_vel_b=torch.stack((vx, vx * 0, vx * 0), dim=1))),
             exam_goal=torch.full_like(vx, 5.5),
             metrics={key: torch.zeros_like(vx) for key in ("exam_abs_err", "exam_count", "exam_invalid")})
    assert arm._exam_window(0.02) == (200, 400)
    assert arm.Arm11Command._exam_speed(cmd) == 5.5
    arm.Arm11Command._update_exam_metrics(cmd, cols)
    assert cmd.metrics["exam_abs_err"].tolist() == [0.5, 0.5, 0., 0., 0., 0., 0.]
    assert cmd.metrics["exam_count"].tolist() == [1., 1., 0., 0., 0., 0., 0.]
    assert cmd.metrics["exam_invalid"].tolist() == [0., 0., 0., 1., 1., 0., 0.]


def test_exam_earns_rungs_without_raising_ordinary_caps_and_backs_off():
    n = 100
    ids = torch.arange(n)
    twist = NS(cfg=NS(ranges=NS(lin_vel_x=(-1.0, 4.25)), terrain_speed_caps=dict(ORDINARY_CAPS)),
               window_start=200, window_end=400, exam_goal=torch.full((n,), 5.5),
               exam_start=torch.zeros(n, dtype=torch.long),
               metrics={"exam_count": torch.full((n,), 200.), "exam_abs_err": torch.full((n,), 120.),
                        "exam_invalid": torch.zeros(n)})
    failed = torch.zeros(n, dtype=torch.bool)
    boundary = torch.zeros_like(failed)
    env = NS(device="cpu", num_envs=n, common_step_counter=1440, _xt_arm10_exam=torch.ones_like(failed),
             command_manager=NS(get_term=lambda _: twist),
             termination_manager=NS(terminated=failed, get_term=lambda _: boundary))
    exam = arm._FastSpeedExam(NS(params={}), env)
    result = exam(env, ids)
    assert result["speed_cap_x"] == 5.75 and result["exam_checked_x"] == result["exam_passed_x"] == 5.5
    assert result["exam_steps"] == 20_000 and result["atcap_abs_err"] == pytest.approx(0.60)
    assert twist.cfg.ranges.lin_vel_x == (-1.0, 4.25) and twist.cfg.terrain_speed_caps == ORDINARY_CAPS
    assert arm.Arm11Command._exam_speed(NS(_env=env)) == 5.75

    env.common_step_counter += 1440
    twist.exam_goal.fill_(5.75)
    assert exam(env, ids)["exam_checked_x"] == 5.5  # Older assignments cannot count.
    assert not exam.window.any()

    env.common_step_counter += 240
    twist.exam_start.fill_(1440)
    result = exam(env, ids)
    assert result["speed_cap_x"] == 5.75 and result["exam_checked_x"] == 5.75
    assert result["exam_passed_x"] == 5.5  # The same error is too large at this rung.

    env.common_step_counter += 240
    for value in twist.metrics.values():
        value.zero_()
    result = exam(env, ids)  # All ended before the complete sample window.
    assert result["speed_cap_x"] == 5.5 and result["exam_passed_x"] == 5.5
    assert result["exam_episodes"] == n and result["exam_steps"] == 0 and result["atcap_fall_frac"] == 1.0


def test_arm12_keeps_reference_training_and_exposes_7_5_in_play():
    cfg = load_env_cfg(CONTINUATION_TASK)
    reference = load_env_cfg(TASK)
    twist = cfg.commands["twist"]
    assert isinstance(twist, continuation.Arm12CommandCfg)
    assert twist.dash_range == (5.5, 6.5) and twist.dash_full_target
    gen = cfg.scene.terrain.terrain_generator
    assert tuple(gen.sub_terrains) == twist.dash_terrains == ("obstacles", "flat", "random_rough")
    assert gen.num_cols == 3 and gen.num_rows == reference.scene.terrain.terrain_generator.num_rows
    assert {name: sub.proportion for name, sub in gen.sub_terrains.items()} == continuation.TERRAIN_PROPORTIONS
    assert twist.dash_frac_by_terrain == {"obstacles": 0.15, "flat": 0.20, "random_rough": 0.15}
    assert twist.ranges.lin_vel_x == (-1.0, 4.25)
    assert twist.terrain_speed_caps == {"obstacles": 3.5, "random_rough": 4.0}
    assert cfg.events["reset_base"].params["flat_extension_frac"] == 0.15
    for name in ("leg_motor_law", "payload_full_cases", "payload_ps_uniform", "push_force"):
        assert cfg.events[name].params == reference.events[name].params
    assert cfg.curriculum["terrain_levels"].params == reference.curriculum["terrain_levels"].params
    assert cfg.terminations["anchor_mask"].func is base._anchor_mask
    assert cfg.rewards["nose_down"].weight == -0.40
    assert cfg.rewards["fast_tilt_rate"].weight == continuation.FAST_TILT_RATE_WEIGHT
    assert cfg.rewards["forward_high_nose_down"].params["rough_col"] == 2
    play = load_env_cfg(CONTINUATION_TASK, play=True)
    assert play.commands["twist"].ranges.lin_vel_x == (-1.0, 7.5)
    assert tuple(play.scene.terrain.terrain_generator.sub_terrains) == twist.dash_terrains
    assert "fast_tilt_rate" not in play.rewards
    assert load_runner_cls(CONTINUATION_TASK) is continuation.Arm12Runner
    runner = load_rl_cfg(CONTINUATION_TASK)
    assert runner.max_iterations == 251 and runner.save_interval == 50 and runner.num_steps_per_env == 48
    assert runner.algorithm == load_rl_cfg(TASK).algorithm


def test_extension_adds_unanchored_inward_flat_starts(monkeypatch):
    ids = torch.arange(7)
    env = NS(device="cpu", num_envs=len(ids),
             cfg=NS(commands={"twist": load_env_cfg(CONTINUATION_TASK).commands["twist"]}),
             scene=NS(terrain=NS(terrain_types=torch.tensor([1, 1, 1, 1, 0, 0, 1])),
                      env_origins=torch.tensor([[-1., 0., 0.]] * 7)))
    flat = env.cfg.commands["twist"].dash_terrains.index("flat")
    assert flat == 1
    monkeypatch.setattr(torch, "rand", lambda *args, **kwargs: torch.tensor([.1, .3, .8, .8, .8, .8, .8]))
    draws = iter((torch.tensor([.9, .9, .1, .9, .1, .9, .9]), torch.tensor([.1, .1, .1, .1, .1, .1, .9])))
    monkeypatch.setattr(torch, "rand_like", lambda _: next(draws))
    aligned, other = [], []
    monkeypatch.setattr(base, "reset_root_state_uniform", lambda env, ids, **params: aligned.extend(ids.tolist()))
    monkeypatch.setattr(base, "_reset_stab2", lambda env, ids, *args, **kwargs: other.extend(ids.tolist()))
    base._reset_arm10(env, ids, {}, {}, flat_extension_frac=0.15)
    assert env._xt_pure.nonzero().flatten().tolist() == [0, 1]
    assert env._xt_arm10_exam.nonzero().flatten().tolist() == [1]
    assert env._xt_force_dash.nonzero().flatten().tolist() == [0, 2, 3, 4]
    assert env._xt_flat_extension.nonzero().flatten().tolist() == [3]
    assert aligned == [0, 1, 3, 4] and other == [2, 5, 6]


def test_only_extension_draws_follow_exam_without_exceeding_max():
    cmd = object.__new__(continuation.Arm12Command)
    cmd.cfg = NS(dash_range=(5.5, 6.5))
    cmd._env = NS(_xt_flat_extension=torch.tensor([False, True, False, True]),
                  _xt_loaded=torch.tensor([False, True, True, False]))
    ids = torch.arange(4)
    u = torch.tensor([0.5, 0., 0.5, 1.])
    assert cmd._fixed_dash_speed(ids, u).tolist() == [6., 6.5, 6., 6.75]
    cmd._env._xt_speed_cap_x = 6.75
    assert cmd._fixed_dash_speed(ids, u).tolist() == [6., 6.75, 6., 7.]
    cmd._env._xt_speed_cap_x = 7.5
    assert cmd._fixed_dash_speed(ids, u).tolist() == [6., 7.25, 6., 7.5]


def test_extended_exam_moves_above_6_5_and_requires_a_7_5_window():
    n = 100
    ids = torch.arange(n)
    failed = torch.zeros(n, dtype=torch.bool)
    twist = NS(window_start=200, window_end=400, exam_goal=torch.full((n,), 6.5),
               exam_start=torch.zeros(n, dtype=torch.long),
               metrics={"exam_count": torch.full((n,), 200.), "exam_abs_err": torch.full((n,), 80.),
                        "exam_invalid": torch.zeros(n)})
    env = NS(device="cpu", num_envs=n, common_step_counter=0, _xt_arm10_exam=~failed,
             command_manager=NS(get_term=lambda _: twist),
             termination_manager=NS(terminated=failed, get_term=lambda _: failed))
    exam = continuation._ExtendedSpeedExam(NS(params={}), env)
    for rung in (6.5, 6.75, 7., 7.25, 7.5):
        twist.exam_start.fill_(env.common_step_counter)
        twist.exam_goal.fill_(rung)
        env.common_step_counter += base.EXAM_COOLDOWN
        result = exam(env, ids)
        assert result["exam_checked_x"] == result["exam_passed_x"] == rung
        assert result["speed_cap_x"] == min(7.5, rung + 0.25)

    failed.fill_(True)
    env.common_step_counter += base.EXAM_COOLDOWN
    twist.exam_start.fill_(env.common_step_counter - base.EXAM_COOLDOWN)
    result = exam(env, ids)
    assert result["speed_cap_x"] == 7.25 and result["exam_passed_x"] == 0.


def test_stability_cost_tracks_occupied_tile_and_ignores_yaw():
    col = torch.tensor([0, 0, 1, -1, 0, 2, 2])
    rates = torch.tensor([[0., -1.75, 0.], [0., 0.75, 10.], [0., 2., 0.], [0., 2., 0.], [0., 2., 0.],
                          [-4., 0., 0.], [0., 0., 10.]])
    cmd = NS(current_tiles=lambda: (None, col), is_dash_env=torch.tensor([1, 1, 1, 1, 0, 1, 1], dtype=torch.bool),
             flat_col=1, robot=NS(data=NS(root_link_ang_vel_b=rates)))
    env = NS(command_manager=NS(get_term=lambda _: cmd),
             _xt_loaded=torch.tensor([False, False, True, False, False, False, True]))
    assert continuation._fast_tilt_rate(env).tolist() == [1., 0., 2.34375, 0., 0., 4., 0.]


@pytest.mark.parametrize("term_name", ["track_lin_vel_x", "track_lin_vel_x_lin", "track_avg_lin_vel_xy"])
def test_loaded_straight_forward_tracking_rewards_have_room_to_slow(term_name):
    cfg = load_env_cfg(CONTINUATION_TASK)
    term = cfg.rewards[term_name]
    reference = load_env_cfg(TASK).rewards[term_name]
    command = torch.tensor([[6., 0., 0.]] * 8)
    command[5, 2] = 0.2  # turning
    command[6, 0] = 4.0  # ordinary speed
    command[7, 0] = 5.5  # minimum forward band edge is 4.5
    original_command = command.clone()
    vx = torch.tensor([6., 4.5, 4., 6.5, 4.5, 4.5, 3., 4.])
    robot = NS(data=NS(root_link_lin_vel_b=torch.stack((vx, vx * 0, vx * 0), dim=1)))
    env = NS(scene={"robot": robot}, step_dt=0.02, episode_length_buf=torch.full((8,), 100),
             command_manager=NS(get_command=lambda _: command, get_term=lambda _: NS()),
             _xt_loaded=torch.tensor([True, True, True, True, False, True, True, True]))
    score = term.func(env, **term.params)
    old_score = reference.func(env, **reference.params)
    assert score[:2].tolist() == [1.0, 1.0]
    assert old_score[2] < score[2] < 1.0 and old_score[7] < score[7] < 1.0
    assert torch.equal(score[3:7], old_score[3:7])
    assert torch.equal(command, original_command)


def test_forward_high_pitch_penalty_follows_physical_rough_tile():
    gravity = torch.tensor([[0.30901699, 0., -0.95]] * 5)
    gravity[4, 0] *= -1
    col = torch.tensor([2, 1, 2, 2, 2])
    twist = NS(current_tiles=lambda: (None, col), robot=NS(data=NS(projected_gravity_b=gravity)))
    env = NS(command_manager=NS(get_term=lambda _: twist), _xt_loaded=torch.ones(5, dtype=torch.bool),
             _xt_full_case=torch.tensor([1, 1, 0, -1, 1]),
             _xt_payload_shift=torch.tensor([[0.07, 0., 0.14], [0.07, 0., 0.14], [0., 0., 0.14],
                                            [0.07, 0., 0.14], [0.07, 0., 0.14]]))
    assert continuation._forward_high_nose_down(env, 2).tolist() == pytest.approx([1., 0., 0., 0., 0.])


@pytest.mark.parametrize("old_cols", [5, 3])
def test_warm_start_preserves_rows_and_rung_before_first_reset(old_cols):
    rows = torch.tensor([8, 9, 10, 11, 19])
    cols = torch.arange(5) % old_cols
    env = NS(num_envs=5, scene=NS(terrain=NS(terrain_origins=torch.zeros(20, 3, 3))))
    restored = []
    runner = object.__new__(continuation.Arm12Runner)
    runner.env = NS(unwrapped=env, reset=lambda: restored.append(env._xt_speed_cap_x))
    runner._restore_terrain = lambda state: restored.append((env._xt_speed_cap_x, state))
    runner._inherit_curriculum({"xt_terrain": {"terrain_levels": rows, "terrain_types": cols, "num_cols": old_cols},
                                "xt_curriculum": {"_xt_speed_cap_x": 6.75}})
    cap, state = restored[0]
    assert cap == restored[1] == 6.75 and env._xt_speed_last_change == 0
    assert state["num_cols"] == 3 and torch.equal(state["terrain_levels"], rows)
    assert torch.equal(state["terrain_types"][cols < 3], cols[cols < 3])
    assert torch.isin(state["terrain_types"][cols >= 3], torch.tensor([0, 2])).all()
