from types import SimpleNamespace as NS

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm10_env_cfg as arm


TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm10"


def test_arm10_wiring():
    cfg = load_env_cfg(TASK)
    play = load_env_cfg(TASK, play=True)
    gen = cfg.scene.terrain.terrain_generator
    twist = cfg.commands["twist"]
    assert isinstance(twist, arm.Arm10CommandCfg)
    assert set(twist.dash_terrains) == set(gen.sub_terrains)
    assert gen.num_rows == 20 and cfg.scene.terrain.max_init_terrain_level == 4
    assert gen.sub_terrains["random_rough"].scale_with_difficulty
    assert gen.sub_terrains["obstacles"].obstacle_height_range == (0.02, 0.10)
    assert twist.dash_range == (5.5, 6.5) and twist.dash_cap_band == 0.0
    assert twist.dash_frac_by_terrain == {name: 0.20 if name == "flat" else 0.15 for name in gen.sub_terrains}
    assert twist.ranges.lin_vel_x == (-1.0, 4.25)
    assert twist.dash_full_target and not twist.terrain_target_caps and twist.turn_accel_budget == 0.0
    assert twist.terrain_speed_caps == arm.ORDINARY_CAPS and "terrain_target_caps" not in cfg.curriculum
    assert cfg.curriculum["speed_levels"].func is arm._SpeedExam
    assert cfg.episode_length_s == 20.0 and cfg.terminations["terrain_horizon"].time_out
    assert "terrain_horizon" not in play.terminations
    levels = cfg.curriculum["terrain_levels"].params
    assert levels["retain_top_row"] and levels["exclude_boundary_promotions"]
    assert levels["promote_ratio"] == 0.75 and levels["demote_ratio"] == 0.40
    assert cfg.events["reset_base"].func is arm._reset_arm10
    assert set(cfg.events["payload_full_cases"].params["cases"]) == set(arm.FULL_EXTENT_CASES)
    for key in ("push_force", "yaw_moment"):
        assert cfg.events[key].params["exclude_attr"] == "_xt_pure"
    assert cfg.events["push_force"].params["force_magnitude"] == (250.0, 250.0)
    assert cfg.events["push_force"].params["duration_s"] == (0.1, 0.1)
    for variant in (cfg, play):
        law = variant.events["leg_motor_law"].params
        assert law["exact_frac"] == law["measured_frac"] == 1.0
        assert {"base_contact", "fell_over"} <= variant.terminations.keys()
    assert not set(arm.LATCHED) & cfg.terminations.keys()
    assert set(arm.LATCHED) <= play.terminations.keys()
    assert "anchor_mask" not in play.terminations
    assert cfg.rewards["limb_contact"].weight == -4.0
    assert cfg.rewards["nose_down"].weight == -0.40
    assert cfg.rewards["loaded_pitch_rate"].weight == -0.12
    assert "gait_template" not in cfg.rewards
    runner = load_rl_cfg(TASK)
    alg = runner.algorithm
    assert runner.max_iterations == 401 and runner.save_interval == 50 and runner.num_steps_per_env == 48
    assert alg.schedule == "fixed" and alg.learning_rate == 3e-6 and alg.actor_freeze_updates == 15
    assert alg.anchor_mask_key == "anchor_mask" and alg.anchor_lambda == alg.anchor_lambda_end == 1.0
    assert alg.anchor_learning_rate == 1e-5 and alg.anchor_epochs == 1 and alg.num_mini_batches == 8


def test_mask_excludes_launch_other_tiles_other_cohorts_and_low_command():
    class Scene(NS):
        def __getitem__(self, key):
            return self.robot

    vx = torch.tensor([5.5, 6.0, 6.0, 5.49, 6.0, 6.0, 6.0, 6.0])
    cols = torch.tensor([1, 1, 0, 1, 1, 1, 1, -1])
    twist = NS(command=torch.stack((vx, vx * 0, vx * 0), dim=1), current_tiles=lambda: (None, cols),
               is_dash_env=torch.tensor([True, True, True, True, False, True, True, True]),
               dash_time=torch.tensor([3.0, 2.99, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0]))
    pos = torch.zeros(8, 3)
    pos[6, 1] = 1.1
    env = NS(extras={}, _xt_pure=torch.ones(8, dtype=torch.bool), _xt_loaded=torch.arange(8) == 5,
             scene=Scene(env_origins=torch.zeros_like(pos), robot=NS(data=NS(root_link_pos_w=pos))),
             command_manager=NS(get_term=lambda _: twist))
    assert not arm._anchor_mask(env, flat_col=1).any()
    assert env.extras["anchor_mask"].tolist() == [True, False, False, False, False, False, False, False]


def test_exam_keeps_fixed_sprint_and_backs_off_on_early_failures():
    n = 100
    twist = NS(cfg=NS(ranges=NS(lin_vel_x=(-1, 4.25)), terrain_speed_caps=dict(arm.ORDINARY_CAPS)),
               exam_goal=torch.full((n,), 4.25), exam_start=torch.zeros(n, dtype=torch.long),
               metrics=dict(band_x_cnt=torch.full((n,), 120.), band_x_mag=torch.full((n,), 510.),
                            band_x_err=torch.full((n,), 60.)))
    failed = torch.zeros(n, dtype=torch.bool)
    env = NS(device="cpu", num_envs=n, common_step_counter=1440, _xt_arm10_exam=torch.ones(n, dtype=torch.bool),
             command_manager=NS(get_term=lambda _: twist),
             termination_manager=NS(terminated=failed, get_term=lambda _: torch.zeros_like(failed)))
    exam = arm._SpeedExam(NS(params={}), env)
    ids = torch.arange(n)
    assert exam(env, ids)["speed_cap_x"] == 4.50
    assert twist.cfg.terrain_speed_caps["obstacles"] == 3.75
    assert arm.SPRINT_RANGE == (5.5, 6.5)

    # The next batch finished the older exam after promotion. It cannot count again.
    env.common_step_counter += 1440
    assert exam(env, ids)["speed_cap_x"] == 4.50
    assert not exam.window.any()

    twist.exam_goal.fill_(4.50)
    twist.exam_start.fill_(1440)
    for value in twist.metrics.values():
        value.zero_()
    failed[:] = True
    env.common_step_counter += 240
    result = exam(env, ids)
    assert result["speed_cap_x"] == 4.25
    assert result["exam_episodes"] == 100 and result["atcap_fall_frac"] == 1.0


def test_nose_down_cost_is_directional_and_keeps_loaded_feedback_after_launch():
    class Scene:
        def __getitem__(self, key):
            p = torch.deg2rad(torch.tensor([17., -17., 22., 22., 17.]))
            return NS(data=NS(projected_gravity_b=torch.stack((p.sin(), p * 0, -p.cos()), dim=1)))

    twist = NS(is_dash_env=torch.tensor([True, True, True, True, False]),
               dash_time=torch.tensor([1., 1., 5., 5., 1.]))
    env = NS(scene=Scene(), _xt_loaded=torch.tensor([False, True, True, False, False]),
             _xt_arm10_exam=torch.tensor([False, False, False, False, True]),
             episode_length_buf=torch.full((5,), 50), step_dt=0.02,
             command_manager=NS(get_term=lambda _: twist))
    assert arm._pitch_cost(env).tolist() == pytest.approx([1., 0., 1., 0., 1.])


def test_terrain_horizon_spares_only_the_pure_sprint():
    twist = NS(is_dash_env=torch.tensor([True, False, True, False]))
    env = NS(_xt_pure=torch.tensor([True, True, False, False]),
             episode_length_buf=torch.tensor([600, 600, 600, 599]), step_dt=0.02,
             command_manager=NS(get_term=lambda _: twist))
    assert arm._terrain_horizon(env).tolist() == [False, True, True, False]
