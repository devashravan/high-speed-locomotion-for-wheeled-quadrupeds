"""Arm 20j (24 Nov night, the team lead: "do it, but ask design review too"): attribution run for the flat-sprint wheel-spacing guards.
20d @370 was trained before the team lead's spacing rule. Arm 20h added two things at once (Robust3 launch BC + flat-sprint
spacing guards) and lost step spacing (paired 54-run set: lowest-3 mean 150.8 vs 178.9 mm). 20j keeps everything of
20h EXCEPT the launch BC: fore-aft band (0.5 w_v) and 0.28 m min gap (1.0 w_v) on unloaded flat sprints, standing BC,
onset-based sprint anchor, obstacle / payload anchor toward @370 with per-category logging. From 20d @370, 50 updates,
lr 1e-5, freeze 5."""


def test_arm20j_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20e_env_cfg as e
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20h_env_cfg as h
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20j"
    cfg = load_env_cfg(name)
    base = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20h")
    assert set(cfg.rewards) == set(base.rewards)
    assert all(cfg.rewards[k].weight == base.rewards[k].weight and cfg.rewards[k].func is base.rewards[k].func
               for k in base.rewards)
    assert "launch_w" not in cfg.terminations
    assert cfg.terminations["anchor_mask"].func is e._a20e_anchor_mask
    assert cfg.terminations["anchor2_mask"].func is h._a20h_anchor2
    rl = load_rl_cfg(name)
    a = rl.algorithm
    assert a.launch_bc_weight_key is None and a.launch_bc_teacher is None
    assert a.anchor2_mask_key == "anchor2_mask" and a.anchor2_cat_key == "anchor2_cat"
    assert a.stand_bc_mask_key == "stand_mask" and a.anchor_ref_path is None and a.risk_mask_key is None
    assert a.learning_rate == 1e-5 and a.actor_freeze_updates == 5
    assert rl.max_iterations == 50 and rl.save_interval == 5 and rl.experiment_name == "mjlab/dhav1w_phase4_arm20j"


def test_arm20j_control_wiring():
    """design review: matched control - the identical pipeline without the two spacing rewards."""
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20jControl"
    cfg = load_env_cfg(name)
    j = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20j")
    assert set(cfg.rewards) == set(j.rewards) - {"a20h_fore_aft", "a20h_min_gap"}
    assert set(cfg.terminations) == set(j.terminations)
    rl, rj = load_rl_cfg(name), load_rl_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20j")
    for f in ("anchor2_mask_key", "anchor2_cat_key", "stand_bc_mask_key", "launch_bc_weight_key", "learning_rate",
              "actor_freeze_updates", "anchor_lambda", "anchor_mask_key"):
        assert getattr(rl.algorithm, f) == getattr(rj.algorithm, f), f
    assert rl.seed == rj.seed and rl.max_iterations == 25 and rl.experiment_name == "mjlab/dhav1w_phase4_arm20jc"
