"""Arm 14 (24 Nov, ChatGPT round 4b + Claude): mid-command gait regulation from arm 12 @50. Two unloaded flat cohorts (clean /
lateral pushes 150-250 N) commanded mostly near 3 m/s; one new term: overshoot cost -0.35 x clip(max(0, vx - cmd - 0.05) / 0.25, 0, 4)."""
import torch


def test_overshoot_cost_is_one_sided():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm14_env_cfg as a14
    vx = torch.tensor([2.8, 3.04, 3.05, 3.30, 3.55, 5.0, 3.30])
    cmd = torch.full((7,), 3.0)
    active = torch.tensor([True] * 6 + [False])
    c = a14.overshoot_cost(vx, cmd, active)
    assert torch.allclose(c, torch.tensor([0.0, 0.0, 0.0, 1.0, 2.0, 4.0, 0.0]), atol=1e-5)


def test_mid_command_sampling():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm14_env_cfg as a14
    torch.manual_seed(0)
    v = a14.mid_commands(20000, "cpu")
    exact = (v == 3.0).float().mean()
    low = ((v >= 2.5) & (v <= 3.5) & (v != 3.0)).float().mean()
    high = ((v > 3.5) & (v <= 5.5)).float().mean()
    assert abs(float(exact) - 0.4) < 0.02 and abs(float(low) - 0.3) < 0.02 and abs(float(high) - 0.3) < 0.02
    assert float(v.min()) >= 2.5 and float(v.max()) <= 5.5


def test_arm14_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm14_env_cfg as a14
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm14"
    cfg = load_env_cfg(name)
    assert cfg.rewards["overshoot"].weight == -0.35
    assert "push_recovery" not in cfg.rewards and "cruise_ripple" not in cfg.rewards
    assert cfg.events["cohort_push"].mode == "step"
    assert abs(a14.PUSH_SHARE * 0.45 - 0.1875) < 1e-9 and abs(a14.CLEAN_SHARE * 0.45 - 0.1875) < 1e-9
    rl = load_rl_cfg(name)
    assert rl.max_iterations == 100 and rl.save_interval == 25
