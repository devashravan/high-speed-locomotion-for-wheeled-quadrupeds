"""Arm 16 (24 Nov, ChatGPT round 9): loaded launch posture. Every checkpoint dives ~40 deg nose-down in the forward-high 10 kg
launch and the curriculum counted it as success (10 m without a fall). From 15b @250: launch cohort always at full load with
commands 50 % U(3, 4.5) / 25 % 5.0 / 25 % 6.0, a launch-posture cost -0.5 w_v clip((pitch - 0.20) / 0.20, 0, 4) for the
first 3 s, success = peak pitch <= 20 deg in the first 3 s and 10 m within 8 s without a fall, logged per command; uneven
cohort frozen at L1."""
import math

import torch


def test_launch_command_sampling():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm16_env_cfg as a16
    torch.manual_seed(0)
    n = 40000
    v = a16.sample_launch_speed(torch.rand(n), torch.rand(n))
    five, six = (v == 5.0).float().mean(), (v == 6.0).float().mean()
    assert 0.23 < float(five) < 0.27 and 0.23 < float(six) < 0.27
    rest = v[(v != 5.0) & (v != 6.0)]
    assert 0.48 < rest.numel() / n < 0.52 and float(rest.min()) >= 3.0 and float(rest.max()) <= 4.5


def test_launch_posture_cost():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm16_env_cfg as a16
    pitch = torch.tensor([0.0, 0.20, 0.40, math.radians(40.0), 1.0, 2.0, -0.5])
    c = a16.launch_posture_cost(pitch)
    assert torch.allclose(c[:3], torch.tensor([0.0, 0.0, 1.0]), atol=1e-6)
    assert abs(float(c[3]) - (math.radians(40.0) - 0.2) / 0.2) < 1e-5           # ~2.49: not saturated at 40 deg
    assert float(c[4]) == 4.0 and float(c[5]) == 4.0 and float(c[6]) == 0.0


def test_launch_success():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm16_env_cfg as a16
    peak = torch.tensor([math.radians(15.0), math.radians(21.0), math.radians(15.0), math.radians(15.0)])
    t10 = torch.tensor([3.0, 3.0, 8.5, 3.0])
    fell = torch.tensor([False, False, False, True])
    assert a16.launch_success(peak, t10, fell).tolist() == [True, False, False, False]
    assert not bool(a16.launch_success(peak[:1], torch.tensor([float("inf")]), fell[:1])[0])   # never reached 10 m


def test_frozen_uneven_and_no_launch_rehearsal(monkeypatch):
    import types as T
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm15_env_cfg as a15
    monkeypatch.setenv("A15_START_LAUNCH", "4")
    monkeypatch.setenv("A15_START_UNEVEN", "1")
    env = T.SimpleNamespace(num_envs=4, device="cpu", _xt_a15_uneven_frozen=True, _xt_a15_launch_rehearsal=False)
    lv = a15._levels(env)
    assert lv["uneven"].max_level == 1 and lv["uneven"].level == 1
    lv["uneven"].record(torch.ones(400, dtype=torch.bool))
    assert lv["uneven"].level == 1                                     # frozen: never promotes
    torch.manual_seed(0)
    assert bool((a15.cohort_levels(env, "launch", 1000, 4) == 4).all())  # no rehearsal: always the full load
    assert float((a15.cohort_levels(env, "uneven", 5000, 1) == 0).float().mean()) > 0.15   # uneven keeps its rehearsal


def test_arm16_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm16_env_cfg as a16
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm16"
    cfg = load_env_cfg(name)
    base = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm15b")
    assert set(cfg.rewards) == set(base.rewards) | {"a16_launch_posture"}       # the one new reward term
    w_v = abs(base.rewards["track_lin_vel_x"].weight)
    assert abs(cfg.rewards["a16_launch_posture"].weight - (-0.5 * w_v)) < 1e-9
    assert "a16_launch_stats" in cfg.curriculum and "a15_levels" in cfg.curriculum
    assert cfg.commands["twist"].build.__qualname__.startswith("Arm16CommandCfg")
    assert a16.Arm16Command.line_hold and a16.Arm16Command.uneven_frozen and not a16.Arm16Command.launch_rehearsal
    rl = load_rl_cfg(name)
    assert rl.max_iterations == 100 and rl.save_interval == 5
