"""Arm 15c (24 Nov, ChatGPT round 8): forward-high payload at speed on bumps. Uneven table reordered speed before height,
half of the episodes at the level's top command, and from L3 promotion also needs 85 % of the last 100 top-command
episodes. Resume from arm 15b @298 with launch level 4 / uneven level 2. No reward changes."""
import torch


def test_uneven_table_15c():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm15_env_cfg as a15
    t = a15.UNEVEN_LEVELS_C
    assert [t[i] for i in range(3)] == [a15.UNEVEN_LEVELS[i] for i in range(3)]   # L0-L2 as in arm 15 (rehearsal)
    assert t[3] == (1.0, 0.03, (3.0, 5.0)) and t[4] == (1.0, 0.03, (3.0, 6.0))
    assert t[5] == (1.0, 0.06, (3.0, 6.0)) and t[6] == (1.0, 0.10, (3.0, 6.0))
    assert a15.UNEVEN_TOP_C == {3: 4.5, 4: 5.5, 5: 5.5, 6: 5.5}


def test_top_command_sampling():
    """L2: U(3, 4). L3: 50 % U(3, 4.5), 50 % exactly 5. L4+: 50 % U(3, 5.5), 50 % exactly 6."""
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm15_env_cfg as a15
    torch.manual_seed(0)
    n = 20000
    for level, top, ulim in ((3, 5.0, 4.5), (4, 6.0, 5.5), (6, 6.0, 5.5)):
        v = a15.sample_uneven_speed(torch.full((n,), level), torch.rand(n), torch.rand(n), a15.UNEVEN_LEVELS_C,
                                    a15.UNEVEN_TOP_C)
        at_top = v == top
        assert 0.47 < float(at_top.float().mean()) < 0.53
        rest = v[~at_top]
        assert float(rest.min()) >= 3.0 and float(rest.max()) <= ulim
    v = a15.sample_uneven_speed(torch.full((n,), 2), torch.rand(n), torch.rand(n), a15.UNEVEN_LEVELS_C, a15.UNEVEN_TOP_C)
    assert float(v.min()) >= 3.0 and float(v.max()) <= 4.0 and float((v == 4.0).float().mean()) < 0.01


def test_promotion_needs_top_command_window_from_l3():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm15_env_cfg as a15
    tr = a15.LevelTracker(max_level=6, top_from=3)
    tr.level = 3
    ok = torch.ones(200, dtype=torch.bool)
    tr.record(ok, top=torch.zeros(200, dtype=torch.bool))        # 100 % overall, but no top-command episodes yet
    assert tr.level == 3
    tr.record(torch.tensor([True] * 80 + [False] * 20), top=torch.ones(100, dtype=torch.bool))   # top 80 %
    assert tr.level == 3
    tr.record(torch.ones(100, dtype=torch.bool), top=torch.ones(100, dtype=torch.bool))   # last 100 top: 100 %
    assert tr.level == 4 and tr.window == [] and tr.top_window == []
    low = a15.LevelTracker(max_level=6, top_from=3)
    low.record(torch.ones(200, dtype=torch.bool))                 # below L3 the top window is not required
    assert low.level == 1


def test_arm15c_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm15_env_cfg as a15
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm15c"
    cfg = load_env_cfg(name)
    assert cfg.commands["twist"].build.__qualname__.startswith("Arm15cCommandCfg")
    assert a15.Arm15cCommand.line_hold and a15.Arm15cCommand.uneven_levels is a15.UNEVEN_LEVELS_C
    assert a15.Arm15cCommand.uneven_top is a15.UNEVEN_TOP_C and a15.Arm15bCommand.uneven_top is None
    base = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm15")
    assert set(cfg.rewards) == set(base.rewards)                # no new reward terms
    assert load_rl_cfg(name).max_iterations == 100


def test_arm15c2_saves_every_5_updates():
    """Round 8b: restart from 15b @250; group E is evaluated right at the launch L3->L4 and uneven L1->L2 promotions, so the
    run needs a checkpoint every 5 updates. Same env as arm 15c."""
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm15c2"
    assert load_env_cfg(name).commands["twist"].build.__qualname__.startswith("Arm15cCommandCfg")
    rl = load_rl_cfg(name)
    assert rl.save_interval == 5 and rl.max_iterations == 100
