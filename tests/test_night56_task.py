from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_night56_env_cfg as night


def contacts(onsets):
    tick = torch.arange(16)[:, None]
    return ((tick - torch.tensor(onsets)) % 16 < 6).float()


@pytest.mark.parametrize(("onsets", "other", "flight_ticks"), [
    (night.HALF_BOUND, night.FLYING_TROT, 2),
    (night.FLYING_TROT, night.HALF_BOUND, 4),
])
def test_template_score_is_phase_and_lead_invariant(onsets, other, flight_ticks):
    cfg = SimpleNamespace(params={"onsets": onsets})
    term = night.GaitTemplateReward(cfg, SimpleNamespace(num_envs=2, device="cpu", step_dt=0.02))
    fl, fr, rl, rr = onsets
    assert (~contacts(onsets).bool().any(dim=1)).sum() == flight_ticks
    for lead in (onsets, (fr, fl, rr, rl)):
        for phase in range(16):
            for frame in contacts(lead).roll(phase, dims=0):
                score = term.record(frame.expand(2, -1))
            assert score.tolist() == pytest.approx([1, 1])
    term.reset(torch.tensor([0]))
    assert term.history[0].count_nonzero() == 0 and term.history[1].any()
    for frame in contacts(other):
        score = term.record(frame.expand(2, -1))
    assert score.max() < 0.4
    for _ in range(16):
        score = term.record(torch.ones(2, 4))
    assert score.abs().max() < 1e-6


@pytest.mark.parametrize(("suffix", "onsets", "speed_floor"), [
    ("Night56", night.HALF_BOUND, 2.0),
    ("Night56Trot", night.FLYING_TROT, 2.0),
    ("Night56Cap6", night.HALF_BOUND, 6.0),
    ("Night56TrotCap6", night.FLYING_TROT, 6.0),
    ("Night56TrotCap6SoftContact", night.FLYING_TROT, 6.0),
    ("Night56TrotCap6SoftContactFixedLR", night.FLYING_TROT, 6.0),
])
def test_registered_curriculum_and_motor(suffix, onsets, speed_floor):
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    name = f"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-{suffix}"
    cfg = load_env_cfg(name)
    play = load_env_cfg(name, play=True)
    for variant in (cfg, play):
        law = variant.events["leg_motor_law"]
        assert law.params["measured_frac"] == law.params["exact_frac"] == 1
    tw = cfg.commands["twist"]
    assert set(tw.dash_terrains) == set(cfg.scene.terrain.terrain_generator.sub_terrains)
    assert tw.dash_cap_band == 0.10 and not tw.dash_full_target
    assert tw.dash_frac_by_terrain == {n: 0.50 if n == "flat" else 0.25 for n in tw.dash_terrains}
    assert tw.terrain_target_caps == {"obstacles": 1.5, "random_rough": 2.0,
                                      "hf_pyramid_slope": 2.0, "hf_pyramid_slope_inv": 2.0}
    assert tw.ranges.lin_vel_x == (-1.0, speed_floor)
    assert play.commands["twist"].ranges.lin_vel_x == (-1.0, 7.5)
    exam = cfg.curriculum["speed_levels"].params
    assert exam["x_min"] == speed_floor and exam["x_max"] == 7.5 and exam["step"] == 0.25
    assert exam["exam_terrains"] == ("flat",) and exam["max_fall_frac_up"] == 0.05
    assert exam["promote_err"] == 0.10 and exam["max_abs_err_up"] == 0.35
    assert cfg.scene.terrain.max_init_terrain_level == 0
    assert cfg.events["reset_base"].params["hard_frac"] == 0
    assert cfg.rewards["gait_template"].weight == 2
    assert cfg.rewards["gait_template"].params == {"onsets": onsets}
    runner = load_rl_cfg(name)
    assert runner.num_steps_per_env == 48
    assert runner.max_iterations == 2500 and runner.save_interval == 250
    alg = runner.algorithm
    assert alg.actor_freeze_updates == 25 and alg.live_learning_epochs is None
    assert alg.desired_kl == 0.01
    if suffix == "Night56TrotCap6SoftContactFixedLR":
        soft_alg = load_rl_cfg(name.removesuffix("FixedLR")).algorithm
        assert alg == replace(soft_alg, schedule="fixed", learning_rate=1e-5, max_learning_rate=None)
    else:
        assert alg.schedule == "adaptive"
        assert alg.learning_rate == 1e-4 and alg.max_learning_rate == 3e-4


@pytest.mark.parametrize("suffix", ["SoftContact", "SoftContactFixedLR"])
def test_soft_contact_arm_keeps_penalty_and_strict_play(suffix):
    from mjlab.tasks.registry import load_env_cfg

    from xterra_loco.mjlab.sensor.episode_contact import EpisodeContactSensorCfg
    from xterra_loco.mjlab.tasks.velocity.mdp.deploy_rewards import step_contact_penalty

    control_id = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Night56TrotCap6"
    control = load_env_cfg(control_id)
    arm = load_env_cfg(control_id + suffix)
    play = load_env_cfg(control_id + suffix, play=True)

    assert set(control.terminations) - set(arm.terminations) == set(night.LATCHED)
    assert set(arm.terminations) < set(control.terminations)
    assert {"base_contact", "fell_over"} <= arm.terminations.keys()
    assert "self_collision" not in arm.terminations
    for name in night.LATCHED:
        term = play.terminations[name]
        assert term.func is night.latched_any_contact
        assert term.params == {"sensor_name": name}

    sensors = {s.name: s for s in arm.scene.sensors}
    assert all(isinstance(sensors[name], EpisodeContactSensorCfg) for name in night.LATCHED)
    penalty = arm.rewards["limb_contact"]
    assert penalty.func is step_contact_penalty
    assert penalty.weight == control.rewards["limb_contact"].weight == -4.0
    assert penalty.params == control.rewards["limb_contact"].params
    assert set(penalty.params["sensor_names"]) == {*night.LATCHED, "leg_terrain_contact"}
    assert penalty.params["cap"] == 2.0

    clearance = arm.rewards["wheel_clearance_fore_aft"]
    assert clearance.weight == -2.0
    assert clearance.params["pairs"] == ((0, 2), (1, 3))
    assert clearance.params["d_safe"] == 0.38 and clearance.params["d_touch"] == 0.18


def test_full_target_arm_pays_the_observed_command_everywhere():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Night56SoftFull"
    cfg = load_env_cfg(name)
    play = load_env_cfg(name, play=True)
    tw = cfg.commands["twist"]
    assert tw.dash_full_target
    assert set(tw.terrain_target_caps) == set(tw.dash_terrains) - {"flat"}
    assert all(c >= 7.5 for c in tw.terrain_target_caps.values())          # never below a command the exam allows
    caps = cfg.curriculum["terrain_target_caps"].params["caps"]
    assert all(lo == hi == 7.5 for lo, hi in caps.values())
    exam = cfg.curriculum["speed_levels"].params
    assert exam["x_min"] == 2.0 and exam["x_max"] == 7.5 and tw.ranges.lin_vel_x == (-1.0, 2.0)
    assert not set(night.LATCHED) & set(cfg.terminations)                   # soft contact in training
    assert set(night.LATCHED) <= set(play.terminations)                     # strict in play
    assert cfg.rewards["limb_contact"].weight == -4.0
    assert cfg.rewards["gait_template"].params["onsets"] == night.FLYING_TROT
    alg = load_rl_cfg(name).algorithm
    assert alg.schedule == "adaptive" and alg.learning_rate == 1e-4 and alg.max_learning_rate == 3e-4
    ctl = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Night56")  # the arm-1 env otherwise
    assert list(cfg.rewards) == list(ctl.rewards)
    assert cfg.curriculum["terrain_levels"].params == ctl.curriculum["terrain_levels"].params


def test_dash10_soft_differs_only_in_contact_terminations():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    base = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Night56Dash10"
    ctl, arm = load_env_cfg(base), load_env_cfg(base + "Soft")
    assert set(ctl.terminations) - set(arm.terminations) == set(night.LATCHED)
    assert set(night.LATCHED) <= set(load_env_cfg(base + "Soft", play=True).terminations)
    assert arm.commands["twist"].dash_frac_by_terrain == ctl.commands["twist"].dash_frac_by_terrain
    assert arm.commands["twist"].terrain_target_caps == ctl.commands["twist"].terrain_target_caps
    assert not arm.commands["twist"].dash_full_target
    assert list(arm.rewards) == list(ctl.rewards) and arm.rewards["limb_contact"].weight == -4.0
    assert arm.rewards["gait_template"].params == ctl.rewards["gait_template"].params
    assert load_rl_cfg(base + "Soft").algorithm == load_rl_cfg(base).algorithm
