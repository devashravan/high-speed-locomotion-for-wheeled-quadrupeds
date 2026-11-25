"""Arm 13 (24 Nov, agreed by Claude + ChatGPT): arm 12 @50 + top-speed push recovery (eval group D) in two unloaded flat
cohorts: a push cohort with the evaluator-aligned recovery cost, and a cruise cohort with a 0.5 s speed-ripple cost (stage 2)."""
import types as T

import torch


def test_recovery_cost_matches_the_d_band():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm13_env_cfg as a13
    err = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.8, 0.4])
    win = torch.tensor([True, True, True, True, True, False])
    c = a13.recovery_cost(err, win)
    assert torch.allclose(c, torch.tensor([0.0, 0.0, 0.5, 1.0, 2.0, 0.0]))   # clip((e-0.2)/0.2, 0, 2), window only


def test_ripple_cost_uses_the_half_second_max():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm13_env_cfg as a13
    buf = torch.full((3, a13.DWELL_STEPS), 0.1)
    buf[1, 7] = 0.5                                            # one spike inside the 0.5 s window
    active = torch.tensor([True, True, False])
    c = a13.ripple_cost(buf, active)
    assert torch.allclose(c, torch.tensor([0.0, 1.5, 0.0]))


def test_push_magnitudes_and_count_by_stage():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm13_env_cfg as a13
    torch.manual_seed(0)
    mag, n = a13.draw_pushes(4000, stage=0, device="cpu")
    assert bool(((mag >= 150) & (mag <= 250)).all()) and bool((n == 1).all())
    assert abs(float((mag < 200).float().mean()) - 0.5) < 0.05          # half 150-200, half 200-250
    mag, n = a13.draw_pushes(4000, stage=2, device="cpu")
    assert bool((mag == 250).all()) and set(n.unique().tolist()) == {1, 3}


def test_stage_follows_updates():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm13_env_cfg as a13
    s = a13.STAGE_STEPS
    assert [a13.stage_of(k) for k in (0, s - 1, s, 2 * s - 1, 2 * s, 10 * s)] == [0, 0, 1, 1, 2, 2]


def test_stage_counts_from_this_runs_first_step():
    """A full resume restores the env step counter (arm 12 @50 = 2400 steps): stages must count from arm 13's start."""
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm13_env_cfg as a13
    env = T.SimpleNamespace(common_step_counter=2400)
    assert a13.run_stage(env) == 0
    env.common_step_counter = 2400 + a13.STAGE_STEPS
    assert a13.run_stage(env) == 1
    env.common_step_counter = 2400 + 2 * a13.STAGE_STEPS
    assert a13.run_stage(env) == 2


def test_cohorts_from_the_non_anchor_flat_share():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm13_env_cfg as a13
    torch.manual_seed(1)
    n = 20000
    flat = torch.ones(n, dtype=torch.bool)
    flat[: n // 4] = False
    protected = torch.zeros(n, dtype=torch.bool)
    protected[n // 4: n // 2] = True                                    # pure sprint / exam stay as they are
    push, ripple = a13.assign_cohorts(flat, protected)
    free = flat & ~protected
    assert not (push & ripple).any() and not ((push | ripple) & ~free).any()
    assert abs(float(push[free].float().mean()) - a13.PUSH_SHARE) < 0.02
    assert abs(float(ripple[free].float().mean()) - a13.RIPPLE_SHARE) < 0.02


def test_anchor_mask_excludes_both_cohorts():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm13_env_cfg as a13
    env = T.SimpleNamespace(extras={"anchor_mask": torch.tensor([True, True, True, False])},
                            _xt_push_cohort=torch.tensor([False, True, False, False]),
                            _xt_ripple_cohort=torch.tensor([False, False, True, False]))
    a13.exclude_cohorts_from_anchor(env)
    assert env.extras["anchor_mask"].tolist() == [True, False, False, False]


def test_arm13_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm13"
    cfg = load_env_cfg(name)
    assert cfg.rewards["push_recovery"].weight == -0.5 and cfg.rewards["cruise_ripple"].weight == -0.15
    assert cfg.events["cohort_push"].mode == "step"
    assert "anchor_mask" in cfg.terminations
    assert set(cfg.scene.terrain.terrain_generator.sub_terrains) == {"obstacles", "flat", "random_rough"}
    assert load_rl_cfg(name).max_iterations == 150
