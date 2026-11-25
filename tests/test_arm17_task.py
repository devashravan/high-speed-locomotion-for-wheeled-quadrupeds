"""Arm 17 (24 Nov, ChatGPT rounds 11 / 11b): stand-to-launch. The evaluator stands the robot at zero command (--settle-s,
default 1 s) before stepping the command; training launched from the reset pose, and the loaded robot cannot hold still
(training sim and evaluator both creep forward nose-down by 3 s). Both loaded cohorts now stand first: 25 % exactly 1 s,
25 % exactly 3 s, 50 % U(0.5, 3) s, then the step; no reset in between."""
import torch


def test_stand_time_sampling():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm17_env_cfg as a17
    torch.manual_seed(0)
    n = 40000
    t = a17.sample_stand_time(torch.rand(n), torch.rand(n))
    one, three = (t == 1.0).float().mean(), (t == 3.0).float().mean()
    assert 0.23 < float(one) < 0.27 and 0.23 < float(three) < 0.27
    rest = t[(t != 1.0) & (t != 3.0)]
    assert 0.48 < rest.numel() / n < 0.52 and float(rest.min()) >= 0.5 and float(rest.max()) <= 3.0


def test_standing_mask():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm17_env_cfg as a17
    t = torch.tensor([0.0, 0.98, 1.0, 2.0, 0.5])
    stand = torch.tensor([1.0, 1.0, 1.0, 3.0, 1.0])
    loaded = torch.tensor([True, True, True, True, False])
    assert a17.standing(t, stand, loaded).tolist() == [True, True, False, True, False]


def test_time_out_extended_by_stand():
    """ChatGPT 11b: loaded episodes get their stand time added to the 20 s horizon (no lost locomotion, no early timeouts)."""
    import types as T
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm17_env_cfg as a17
    env = T.SimpleNamespace(num_envs=4, device="cpu", step_dt=0.02, max_episode_length=1000,
                            episode_length_buf=torch.tensor([1000, 1000, 1049, 1050]),
                            _xt_a15_launch=torch.tensor([False, True, True, False]),
                            _xt_a15_uneven=torch.tensor([False, False, False, True]),
                            _xt_a17_stand=torch.tensor([3.0, 1.0, 1.0, 1.0]))
    assert a17._a17_time_out(env).tolist() == [True, False, False, True]


def test_arm17_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm17_env_cfg as a17
    base = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm15b")
    for name, extra in (("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm17", {"a16b_wheel_margin"}),
                        ("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm17-NoMargin", set())):
        cfg = load_env_cfg(name)
        assert set(cfg.rewards) == set(base.rewards) | extra                 # no posture cost, no other new reward
        assert cfg.commands["twist"].build.__qualname__.startswith("Arm17CommandCfg")
        assert "a17_stand_stats" in cfg.curriculum
        assert cfg.terminations["time_out"].func is a17._a17_time_out and cfg.terminations["time_out"].time_out
        rl = load_rl_cfg(name)
        assert rl.max_iterations == 100 and rl.save_interval == 5
    c = a17.Arm17Command
    assert c.line_hold and c.uneven_frozen and c.launch_frozen and not c.launch_rehearsal
