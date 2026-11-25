"""S1 (24 Nov, ChatGPT round 3 in the browser): laptop speed screen from arm 12 @50 - unloaded flat only, half the robots at
6.5 m/s and half at 7.0, anchor off, one extra reward 0.5 x clip((min(vx, v_cmd) - 6.0) / 0.5, -2, 2) from 3 s after reset."""
import torch


def test_speed_incentive_values():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm12s1_env_cfg as s1
    vx = torch.tensor([6.19, 6.35, 6.50, 7.20, 7.20, 5.0, 4.0, 6.5])
    cmd = torch.tensor([7.0, 7.0, 7.0, 7.0, 6.5, 7.0, 7.0, 7.0])
    active = torch.tensor([True] * 7 + [False])
    r = s1.speed_incentive(vx, cmd, active)
    assert torch.allclose(r, torch.tensor([0.38, 0.70, 1.00, 2.00, 1.00, -2.00, -2.00, 0.0]), atol=1e-5)


def test_commands_split_half_and_half():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm12s1_env_cfg as s1
    v = s1.fixed_speed(torch.arange(10))
    assert v.tolist() == [6.5, 7.0] * 5


def test_s1_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm12S1"
    cfg = load_env_cfg(name)
    assert set(cfg.scene.terrain.terrain_generator.sub_terrains) == {"flat"}
    assert cfg.rewards["speed_incentive"].weight == 0.5
    alg = load_rl_cfg(name).algorithm
    assert alg.anchor_lambda == 0.0 and alg.anchor_mask_key is None
    assert load_rl_cfg(name).max_iterations == 300
