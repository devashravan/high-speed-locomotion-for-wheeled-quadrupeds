"""Arm 16b (24 Nov, ChatGPT rounds 10 / 10b): same-side front-rear wheel clearance margin. The evaluator fails a run on ANY
robot-robot contact (teammate A's _contacts.py, every physics step, geom margin 0), and loaded training twice ate the few mm of wheel
margin on 10 cm obstacles. Cost per side: clip((0.005 - g) / 0.01, 0, 3)^2, g = signed wheel-surface clearance from a
cylinder approximation validated against mj_geomDistance (<= 0.7 mm error near contact; conservative at rim-edge offsets)."""
import math

import torch


def _axis_y(n):
    return torch.tensor([[0.0, 1.0, 0.0]]).expand(n, 3)


def test_clearance_coaxial_and_offset():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm16b_env_cfg as b
    ca = torch.tensor([[0.20, 0.0, 0.0], [0.17, 0.06, 0.0], [0.30, 0.0, 0.10], [0.16, 0.0, 0.0]])
    cb = torch.zeros(4, 3)
    g = b.wheel_clearance(ca, cb, _axis_y(4), _axis_y(4))
    assert abs(float(g[0]) - (0.20 - 0.172)) < 1e-6                       # side by side in the wheel plane
    assert abs(float(g[1]) - 0.006) < 1e-6                                # rims offset 6 mm beyond their width
    assert abs(float(g[2]) - (math.hypot(0.30, 0.10) - 0.172)) < 1e-6
    assert abs(float(g[3]) - (0.16 - 0.172)) < 1e-6                       # 12 mm penetration


def test_clearance_tilt_is_conservative_at_rim_edge():
    """Rim-edge geometry with tilted axes (blocks s0: exact ~0 mm, plain approximation +5.9 mm): subtract r sin(tilt)."""
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm16b_env_cfg as b
    t = math.radians(14.0)
    aa = torch.tensor([[0.0, 1.0, 0.0]])
    ab = torch.tensor([[0.0, math.cos(t), math.sin(t)]])
    g = b.wheel_clearance(torch.tensor([[0.1645, -0.0606, 0.0044]]), torch.zeros(1, 3), aa, ab)
    assert float(g[0]) < 0.0
    # inside the rim width the tilt correction is not applied
    g2 = b.wheel_clearance(torch.tensor([[0.20, 0.0, 0.0]]), torch.zeros(1, 3), aa, ab)
    assert abs(float(g2[0]) - (0.20 - 0.172)) < 2e-3


def test_both_cohorts_frozen(monkeypatch):
    import types as T
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm15_env_cfg as a15
    monkeypatch.setenv("A15_START_LAUNCH", "3")
    monkeypatch.setenv("A15_START_UNEVEN", "1")
    env = T.SimpleNamespace(num_envs=4, device="cpu", _xt_a15_uneven_frozen=True, _xt_a15_launch_frozen=True)
    lv = a15._levels(env)
    lv["launch"].record(torch.ones(400, dtype=torch.bool))
    lv["uneven"].record(torch.ones(400, dtype=torch.bool))
    assert lv["launch"].level == 3 and lv["uneven"].level == 1


def test_arm16b_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm16b_env_cfg as b
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm16b"
    cfg = load_env_cfg(name)
    base = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm15b")
    assert set(cfg.rewards) == set(base.rewards) | {"a16b_wheel_margin"}       # margin only, no launch posture term
    assert abs(cfg.rewards["a16b_wheel_margin"].weight + 0.5 * abs(base.rewards["track_lin_vel_x"].weight)) < 1e-9
    assert "a16b_margin_stats" in cfg.curriculum
    assert b.Arm16bCommand.line_hold and b.Arm16bCommand.uneven_frozen and b.Arm16bCommand.launch_frozen
    assert b.Arm16bCommand.launch_rehearsal and b.Arm16bCommand.uneven_top is None     # the parent's own task otherwise
    rl = load_rl_cfg(name)
    assert rl.max_iterations == 100 and rl.save_interval == 5


def test_margin_cost():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm16b_env_cfg as b
    c = b.margin_cost(torch.tensor([0.05, 0.005, 0.003, 0.0, -0.005, -0.025, -0.1]))
    assert torch.allclose(c, torch.tensor([0.0, 0.0, 0.04, 0.25, 1.0, 9.0, 9.0]), atol=1e-6)
