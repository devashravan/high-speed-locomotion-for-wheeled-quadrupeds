"""Arm 20d (24 Nov, ChatGPT round 22): standing posture by imitation. Attribution (collab/tools/stand_reward_attrib.py, 16b
@349): holding the default joint pose while standing earns +5.22 per step against the policy's +1.51, stands at 0.410 m
(deploy gains; FK 0.440 minus gravity sag) with |vx| 0.037 m/s, and a smooth blend to it does as well; nothing in the reward
pays for the crouch, so the policy sits in a local optimum PPO does not leave. Arm 20c's setup (from 16b @349, lr 1e-5,
freeze 5, sprint anchor 100 %, half the unloaded fast flat sprints stand first) plus a SECOND masked behavioural-cloning
pass with its own Adam: on standing transitions (mutually exclusive with the sprint anchor mask) the actor mean is pulled
to the default-pose action, zero raw action on all 16 actions: L = mean(mu^2) over masked samples, same lambda as the
sprint anchor, skipped during the actor freeze. Standing height target 0.41 m."""
import torch


def test_stand_bc_loss():
    from xterra_loco.mjlab.rl.estimator import stand_bc_loss
    mu = torch.tensor([[0.0] * 16, [1.0] * 8 + [0.0] * 8])
    assert abs(float(stand_bc_loss(mu)) - (8.0 / 32.0)) < 1e-7          # mean over masked samples x 16 actions


def test_stand_height_target_parameter():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20a_env_cfg as a
    c = a.stand_height_cost(torch.tensor([0.41, 0.36]), target=0.41)
    assert torch.allclose(c, torch.tensor([0.0, 1.0]), atol=1e-6)


def test_stand_mask_term():
    import types
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20a_env_cfg as a
    env = types.SimpleNamespace(num_envs=3, device="cpu", extras={})
    orig = a._standing
    try:
        a._standing = lambda e: torch.tensor([True, False, True])
        out = a._stand_mask_term(env)
    finally:
        a._standing = orig
    assert env.extras["stand_mask"].tolist() == [True, False, True] and not out.any()   # never terminates


def test_arm20d_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20d"
    cfg = load_env_cfg(name)
    base = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20c")
    assert set(cfg.rewards) == set(base.rewards)
    assert cfg.rewards["a20c_stand_height"].params["target"] == 0.41
    assert "stand_mask" in cfg.terminations and not cfg.terminations["stand_mask"].time_out
    rl = load_rl_cfg(name)
    a = rl.algorithm
    assert a.stand_bc_mask_key == "stand_mask" and a.stand_bc_learning_rate == 1e-5
    assert a.anchor_mask_key == "anchor_mask" and a.anchor_action_weights is None
    assert a.learning_rate == 1e-5 and a.actor_freeze_updates == 5
    assert rl.max_iterations == 75 and rl.save_interval == 5
