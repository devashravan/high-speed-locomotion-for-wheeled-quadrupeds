"""Arm 15 (24 Nov, ChatGPT round 5 + Claude): curriculum-only forward-high payload training from arm 12 @50. No new rewards.
Loaded launch cohort (flat) and loaded uneven cohort (scaled arm-8 course), exact 10 kg, COM (+0.07 alpha, 0, +0.14) m, levels
promoted when >= 85 % of the last 200 completed episodes of a cohort succeed."""
import torch


def test_level_tables():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm15_env_cfg as a15
    assert [a15.LAUNCH_LEVELS[i][0] for i in range(5)] == [0.5, 0.75, 1.0, 1.0, 1.0]
    assert [a15.LAUNCH_LEVELS[i][1] for i in range(5)] == [(2.5, 4.0)] * 3 + [(2.5, 5.0), (2.5, 6.0)]
    assert [a15.UNEVEN_LEVELS[i][:2] for i in range(6)] == [(0.5, 0.03), (0.75, 0.03), (1.0, 0.03), (1.0, 0.06),
                                                           (1.0, 0.10), (1.0, 0.10)]
    assert [a15.UNEVEN_LEVELS[i][2] for i in range(6)] == [(3.0, 4.0)] * 5 + [(3.0, 6.0)]


def test_course_heights_and_rows():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm15_env_cfg as a15
    assert [a15.course_height(c) for c in range(6)] == [0.03, 0.03, 0.06, 0.06, 0.10, 0.10]
    assert set(a15.courses_for_height(0.03)) == {0, 1} and set(a15.courses_for_height(0.10)) == {4, 5}


def test_promotion_needs_200_episodes_at_85_percent():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm15_env_cfg as a15
    tr = a15.LevelTracker(max_level=4)
    tr.record(torch.ones(150, dtype=torch.bool))
    assert tr.level == 0                                       # too few episodes
    tr.record(torch.tensor([True] * 20 + [False] * 30))        # 200 episodes, 170/200 = 85 %
    assert tr.level == 1 and tr.window == []                   # promoted, window cleared
    tr.record(torch.tensor([True] * 160 + [False] * 40))       # 80 %: no promotion
    assert tr.level == 1
    tr.level = 4
    tr.record(torch.ones(400, dtype=torch.bool))
    assert tr.level == 4                                       # capped, never demotes


def test_rehearsal_levels_twenty_percent_below_current():
    """ChatGPT round 5b correction 1: 20 % of episodes rehearse mastered levels; only current-level episodes count."""
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm15_env_cfg as a15
    torch.manual_seed(0)
    lv = a15.assign_levels(20000, 3, "cpu")
    assert float((lv == 3).float().mean()) > 0.78 and float((lv == 3).float().mean()) < 0.82
    assert set(lv.unique().tolist()) == {0, 1, 2, 3}
    assert bool((a15.assign_levels(500, 0, "cpu") == 0).all())


def test_start_levels_from_environment(monkeypatch):
    """A resume must not restart the cohort levels at 0 (they live in env memory): A15_START_LAUNCH / A15_START_UNEVEN."""
    import types as T
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm15_env_cfg as a15
    monkeypatch.setenv("A15_START_LAUNCH", "2")
    monkeypatch.setenv("A15_START_UNEVEN", "1")
    env = T.SimpleNamespace(num_envs=4, device="cpu")
    lv = a15._levels(env)
    assert lv["launch"].level == 2 and lv["uneven"].level == 1


def test_line_hold_matches_the_evaluator():
    """ChatGPT round 7 (a): the uneven cohort gets the team eval's line hold: wz += clip(2.0 * wrap(ref - atan2(dy, 2.0)
    - yaw), -1, 1) (teammate A's scripts/eval_scenario_dhav1w.py, heading_gain 2.0, lookahead 2.0, heading_wz_max 1.0)."""
    import math
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm15_env_cfg as a15
    yaw = torch.tensor([0.0, 0.0, 0.2, 0.0, 3.0])
    dy = torch.tensor([0.0, 1.0, 0.0, -10.0, 0.0])
    wz = a15.line_hold_wz(yaw, dy)
    assert abs(float(wz[0])) < 1e-6
    assert abs(float(wz[1]) - (-2.0 * math.atan2(1.0, 2.0))) < 1e-5          # left of the line -> turn right
    assert abs(float(wz[2]) - (-0.4)) < 1e-5
    assert float(wz[3]) == 1.0 and float(wz[4]) == -1.0                       # capped at +-1 rad/s, angle wrapped


def test_uneven_table_follows_the_command_class(monkeypatch):
    """A continuation task can carry its own uneven level table (command class attribute, copied onto the env at build);
    trackers, the course height and the dash speed all read it. Without one, arm 15's table is used."""
    import types as T
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm15_env_cfg as a15
    monkeypatch.delenv("A15_START_UNEVEN", raising=False)
    plain = T.SimpleNamespace(num_envs=2, device="cpu")
    assert a15.uneven_levels(plain) is a15.UNEVEN_LEVELS and a15._levels(plain)["uneven"].max_level == 5
    table = {0: (1.0, 0.03, (3.0, 4.0)), 1: (1.0, 0.03, (3.0, 5.0)), 2: (1.0, 0.06, (3.0, 6.0))}
    env = T.SimpleNamespace(num_envs=2, device="cpu", _xt_a15_uneven_levels=table)
    assert a15.uneven_levels(env) is table and a15._levels(env)["uneven"].max_level == 2


def test_arm15b_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm15_env_cfg as a15
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm15b"
    cfg = load_env_cfg(name)
    assert cfg.commands["twist"].build.__qualname__.startswith("Arm15bCommandCfg")
    assert a15.Arm15bCommand.line_hold and not a15.Arm15Command.line_hold
    base = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm15")
    assert set(cfg.rewards) == set(base.rewards)                # still no new reward terms
    assert load_rl_cfg(name).max_iterations == 100


def test_arm15_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm15_env_cfg as a15
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm15"
    cfg = load_env_cfg(name)
    sub = cfg.scene.terrain.terrain_generator.sub_terrains
    assert a15.LOADED in sub and abs(sub[a15.LOADED].proportion - 0.04) < 1e-9
    assert abs(sub["flat"].proportion - 0.36) < 1e-9
    base = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm12")
    assert set(cfg.rewards) == set(base.rewards)                # curriculum only: no new reward terms
    assert "a15_payload" in cfg.events and "a15_levels" in cfg.curriculum
    assert {"a15_lane_exit", "a15_finish"} <= set(cfg.terminations)
    rl = load_rl_cfg(name)
    assert rl.max_iterations == 150 and rl.save_interval == 25
