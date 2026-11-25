"""Arm 20c (24 Nov, ChatGPT round 20): standing-only posture correction. Arm 20b moved standing / launch height +12 mm but
its running-posture terms broke 10 cm steps (new falls), so: from 16b @349, the sprint anchor back at 100 % on every
action, no running terms; half the unloaded fast flat sprints stand first (1 s / 3 s / U(0.5, 3) s) and ONLY while
standing at zero command:
  height  -1.0 w_v clip((0.42 - h) / 0.05, 0, 3)^2                       (default pose stands at 0.440 m, FK-checked)
  pose    -0.5 w_v mean_12 clip((q - q_default) / 0.30, -3, 3)^2         (hip / thigh / calf, wheels excluded)
not gated on velocity (no escape by creeping). Learning rate 1e-5, actor freeze 5, 75 updates."""
import torch


def test_costs():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20a_env_cfg as a
    h = a.stand_height_cost(torch.tensor([0.45, 0.42, 0.37, 0.32, 0.20]))
    assert torch.allclose(h, torch.tensor([0.0, 0.0, 1.0, 4.0, 9.0]), atol=1e-5)
    dq = torch.zeros(2, 12)
    dq[1, 0] = 0.30                      # one joint 0.30 rad off: (1)^2 / 12
    dq[1, 1] = -1.5                      # clipped at -3 -> 9 / 12
    p = a.stand_pose_cost(dq)
    assert torch.allclose(p, torch.tensor([0.0, (1.0 + 9.0) / 12.0]), atol=1e-6)


def test_arm20c_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20a_env_cfg as a
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20c"
    cfg = load_env_cfg(name)
    base = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm16b")
    assert set(cfg.rewards) == set(base.rewards) | {"a20c_stand_height", "a20c_stand_pose"}
    w_v = abs(base.rewards["track_lin_vel_x"].weight)
    assert abs(cfg.rewards["a20c_stand_height"].weight + 1.0 * w_v) < 1e-9
    assert abs(cfg.rewards["a20c_stand_pose"].weight + 0.5 * w_v) < 1e-9
    assert cfg.terminations["time_out"].func is a._a20a_time_out
    assert cfg.commands["twist"].build.__qualname__.startswith("Arm20aCommandCfg")
    assert "a20c_stats" in cfg.curriculum
    rl = load_rl_cfg(name)
    assert rl.algorithm.anchor_action_weights is None                     # full anchor on every action
    assert rl.algorithm.learning_rate == 1e-5 and rl.algorithm.actor_freeze_updates == 5
    assert rl.max_iterations == 75 and rl.save_interval == 5
