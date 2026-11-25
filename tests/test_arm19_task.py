"""Arm 19 (24 Nov, ChatGPT round 14): loaded pothole curriculum. Every forward-high 10 kg fall on the evaluator's 10 cm uneven
deck starts with a front wheel dropping into a 5-10 cm pothole while the other front wheel is in swing; the policy keeps
commanding the knee fold (not torque-limited). No candidate ever trained full load over deep holes. From 16b @349: the uneven
cohort carries full 10 kg (75 % forward-high, 25 % centred) on a full-height deck + bumps with pothole DEPTH as the curriculum
axis 3 / 5 / 7 / 10 cm (70 % current, 20 % full depth, 10 % previous), a guaranteed pothole across the path in the first 5 m,
commands 50 % U(3, 6) / 25 % 4.0 / 25 % 6.0, promotion on forward-high episodes only (85 % of 200 and 80 % of the last 50 at
6.0), success = 50 m, no fall, no lane exit, rough average speed >= 2.5 m/s. No new reward terms."""
import math

import mujoco
import numpy as np
import torch


def test_depth_table_and_courses():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm19_env_cfg as a19
    assert [a19.UNEVEN_LEVELS_19[i][1] for i in range(4)] == [0.03, 0.05, 0.07, 0.10]
    assert all(a19.UNEVEN_LEVELS_19[i][0] == 1.0 and a19.UNEVEN_LEVELS_19[i][2] == (3.0, 6.0) for i in range(4))
    assert [a19.course_depth(c) for c in range(6)] == [0.03, 0.05, 0.07, 0.10, 0.10, 0.10]
    assert a19.courses_for_depth(0.10) == [3, 4, 5] and a19.courses_for_depth(0.05) == [1]


def _course_heights(depth_course, phase, seed=0):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm19_env_cfg as a19
    cfg = a19._PotholeCourseCfg(num_rows=20, proportion=1.0, size=(24.0, 24.0))
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    row = 3 * depth_course + phase
    cfg.function(row / 19.0, spec, np.random.default_rng(seed))
    hf = spec.hfields[-1]
    peak = hf.size[2]
    h = np.asarray(hf.userdata, dtype=np.float64).reshape(hf.nrow, hf.ncol) * peak
    return h


def test_guaranteed_pothole_on_path_full_deck():
    """Full-height deck (10 cm) and bumps at every level; a hole crosses the centre line (+-0.3 m) within 1-5 m of rough."""
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm19_env_cfg as a19
    for course, depth in ((0, 0.03), (3, 0.10)):
        for seed in range(5):
            h = _course_heights(course, 1, seed)                  # phase 1: ramp + deck, the first rough tile
            ny, nx = h.shape
            x = np.linspace(0, 24.0, nx)
            y = np.linspace(0, 2 * a19.HALF_WIDTH_M, ny)
            lane = np.abs(y - a19.HALF_WIDTH_M) < 0.3
            first = (x > 1.0) & (x < 5.0)
            low = h[np.ix_(lane, first)] < 0.10 - 0.5 * depth + 1e-6
            assert low.any(), (course, seed)
            deck_cells = h[np.ix_(lane, (x > 1.0) & (x < 20.0))]
            assert np.median(deck_cells) >= 0.10 - 1e-6            # the deck is full height whatever the depth level
            assert h[:, x > 1.0].min() >= 0.10 - depth - 1e-6      # past the 1 m ramp: no hole deeper than the level's depth


def test_challenge_level_sampling():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm15_env_cfg as a15
    torch.manual_seed(0)
    n = 40000

    def frac(lv, k):
        return float((lv == k).float().mean())

    lv = a15.challenge_levels(n, 1, 3, "cpu")
    assert 0.68 < frac(lv, 1) < 0.72 and 0.18 < frac(lv, 3) < 0.22 and 0.08 < frac(lv, 0) < 0.12
    lv0 = a15.challenge_levels(n, 0, 3, "cpu")
    assert 0.78 < frac(lv0, 0) < 0.82 and 0.18 < frac(lv0, 3) < 0.22
    lv3 = a15.challenge_levels(n, 3, 3, "cpu")
    assert 0.88 < frac(lv3, 3) < 0.92 and 0.08 < frac(lv3, 2) < 0.12


def test_promotion_rule_forward_high_and_six():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm15_env_cfg as a15
    tr = a15.LevelTracker(max_level=3, top_from=0, top_window=50, top_frac=0.80)
    tr.record(torch.ones(200, dtype=torch.bool), top=torch.zeros(200, dtype=torch.bool))
    assert tr.level == 0                                           # no 6.0 episodes yet
    tr.record(torch.tensor([True] * 40 + [False] * 10), top=torch.ones(50, dtype=torch.bool))   # 80 % at 6.0, 190/200 overall
    assert tr.level == 1


def test_commands_and_success():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm19_env_cfg as a19
    torch.manual_seed(0)
    n = 40000
    v = a19.sample_pothole_speed(torch.rand(n), torch.rand(n))
    assert 0.23 < float((v == 4.0).float().mean()) < 0.27 + 0.02 and 0.23 < float((v == 6.0).float().mean()) < 0.27
    assert float(v.min()) >= 3.0 and float(v.max()) <= 6.0
    ok = a19.pothole_success(fell=torch.tensor([False, True, False, False, False]),
                             lane=torch.tensor([False, False, True, False, False]),
                             x=torch.tensor([55.0, 55.0, 55.0, 45.0, 55.0]),
                             rough_v=torch.tensor([3.0, 3.0, 3.0, 3.0, 2.0]))
    assert ok.tolist() == [True, False, False, False, False]


def test_arm19_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm19_env_cfg as a19
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm19"
    cfg = load_env_cfg(name)
    base = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm16b")
    assert set(cfg.rewards) == set(base.rewards)                    # no new reward terms (16b margin kept)
    assert "a19_levels" in cfg.curriculum and "a15_levels" not in cfg.curriculum
    sub = cfg.scene.terrain.terrain_generator.sub_terrains[a19.LOADED]
    assert isinstance(sub, a19._PotholeCourseCfg) and math.isclose(sub.proportion, 0.04)
    assert cfg.events["a15_payload"].func is a19._a19_payload
    c = a19.Arm19Command
    assert c.line_hold and c.launch_frozen and not c.uneven_frozen and c.uneven_challenge
    assert c.uneven_levels is a19.UNEVEN_LEVELS_19
    rl = load_rl_cfg(name)
    assert rl.max_iterations == 100 and rl.save_interval == 5
